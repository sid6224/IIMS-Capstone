"""
RAG Chain — Retrieval-Augmented Generation
LLM: Ollama (local, default) OR Groq API (free tier, fast).
Set LLM_PROVIDER=groq in .env to switch providers.
"""

import os
import time
import re
from pathlib import Path
from typing import Dict, List, Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from vector_store import VectorStore
from metrics import groundedness_claim_support, llm_rubric_scores
from prompt_library import PromptLibrary
from error_utils import user_friendly_error


PROMPT_DIR = Path(__file__).parent / "prompts"


HUMAN_TEMPLATE = """Based on the following document excerpts, answer the question.

--- DOCUMENT CONTEXT ---
{context}
--- END CONTEXT ---

Question: {question}
"""


class RAGChain:
    """
    Orchestrates: query → vector retrieval → prompt assembly → LLM → answer.
    Supports conversation history for follow-up questions.
    """

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.llm = self._init_llm()
        self.prompt_library = PromptLibrary()
        self.system_prompt = self._load_system_prompt()
        self._tokenizer = None
        self._system_prompt_token_count = None

    # ─────────────────────────────────────────────
    # LLM Initialisation
    # ─────────────────────────────────────────────

    def _init_llm(self):
        provider = os.getenv("LLM_PROVIDER", "ollama").lower()

        if provider == "groq":
            return self._init_groq()
        else:
            return self._init_ollama()

    def _init_ollama(self):
        """Local LLM via Ollama — no API key, runs on your machine."""
        from langchain_ollama import ChatOllama
        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        print(f"  ℹ️   Using Ollama (local) — model: {model}")
        print("       Make sure Ollama is running: `ollama serve`")
        return ChatOllama(
            model=model,
            temperature=0.1,        # Low temp = factual, grounded answers
            num_ctx=4096,
        )

    def _init_groq(self):
        """Cloud LLM via Groq — free tier, very fast inference."""
        from langchain_groq import ChatGroq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not set. Add it to your .env file.\n"
                "Get a free key at: https://console.groq.com/"
            )
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        print(f"  ℹ️   Using Groq API — model: {model}")
        return ChatGroq(
            api_key=api_key,
            model=model,
            temperature=0.1,
        )


    # ─────────────────────────────────────────────
    # Query with conversation history
    # ─────────────────────────────────────────────

    def query(
        self,
        question: str,
        conversation_history: List[Dict[str, str]] = None,
        technique: str = "zero_shot",
    ) -> Dict[str, Any]:
        """
        Execute a RAG query.

        Returns:
            {
                "answer": str,
                "source_documents": List[Document],
                "question": str,
            }
        """
        conversation_history = conversation_history or []

        started = time.time()

        # 1. Retrieve relevant document chunks with scores
        try:
            scored_docs = self.vector_store.similarity_search_with_scores(question, k=4)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(user_friendly_error(exc, stage="retrieval")) from exc

        source_docs = [doc for doc, _ in scored_docs]

        # 2. Format context from retrieved chunks
        context = self._format_context(source_docs)
        rag_conf = self._average_rag_confidence(scored_docs)

        if not context:
            return {
                "answer": "Information not found in internal knowledge base",
                "source_documents": [],
                "question": question,
                "technique": technique,
                "rag_confidence": 0.0,
                "latency_ms": int((time.time() - started) * 1000),
                "token_usage": {
                    "prompt_tokens": 0,
                    "prompt_tokens_total": 0,
                    "system_prompt_tokens": 0,
                    "user_prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
                "metrics": {
                    "groundedness": 0.0,
                    "completeness": 0.0,
                    "clarity": 0.0,
                },
            }

        # 3. Build the prompt with conversation history
        messages = self._build_messages(
            question,
            context,
            conversation_history,
            technique=technique,
            rag_conf=rag_conf,
        )

        # 4. Call the LLM
        try:
            response = self.llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(user_friendly_error(exc, stage="answer_generation")) from exc

        answer = response.content if hasattr(response, "content") else str(response)

        token_usage = self._extract_token_usage(response)
        latency_ms = int((time.time() - started) * 1000)

        rag_docs_for_metric = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            for doc in source_docs
        ]

        metrics_errors = {}

        try:
            groundedness_value = groundedness_claim_support(self.llm, answer, rag_docs_for_metric).get("groundedness", 0.0)
        except Exception as exc:  # noqa: BLE001
            metrics_errors["groundedness"] = user_friendly_error(exc, stage="groundedness_scoring")
            groundedness_value = 0.0

        metrics = {
            "groundedness": groundedness_value,
        }

        try:
            metrics.update(llm_rubric_scores(self.llm, question, answer))
        except Exception as exc:  # noqa: BLE001
            metrics_errors["rubric"] = user_friendly_error(exc, stage="rubric_scoring")
            metrics.update({"completeness": 0.0, "clarity": 0.0})

        if metrics_errors:
            metrics["errors"] = metrics_errors

        return {
            "answer": answer,
            "source_documents": source_docs,
            "question": question,
            "technique": technique,
            "rag_confidence": float(round(float(rag_conf), 3)),
            "latency_ms": latency_ms,
            "token_usage": token_usage,
            "metrics": metrics,
        }

    # ─────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────

    def _format_context(self, docs: List[Document]) -> str:
        """Concatenate retrieved chunks with source labels."""
        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("page_label") or doc.metadata.get("source_file", "")
            row = doc.metadata.get("row", "")
            ref = f"{source}" + (f", Row {row}" if row else "")
            parts.append(f"[Excerpt {i} | {ref}]\n{doc.page_content.strip()}")
        return "\n\n".join(parts)

    def _build_messages(
            self,
            question: str,
            context: str,
            history: List[Dict[str, str]],
            technique: str,
            rag_conf: float = 1.0,
    ) -> List:

        messages = [
            SystemMessage(content=self.system_prompt)
        ]

        # Add conversation history (last 6 turns to keep within context window)
        for turn in history[-6:]:
            if turn["role"] == "human":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))

        # Issue 2: inject low-confidence warning into RAG context when retrieval is weak
        LOW_CONF_THRESHOLD = 0.2
        if rag_conf < LOW_CONF_THRESHOLD:
            context = (
                f"[Note: Retrieved context has low confidence ({rag_conf:.2f}). "
                "Treat any citations from this context with caution.]\n\n"
            ) + context

        # Add current question with selected prompt technique
        prompt_text = self.prompt_library.render(
            technique=technique,
            rag_context=context,
            question=question,
        )
        messages.append(HumanMessage(content=prompt_text))

        return messages

    def _load_system_prompt(self) -> str:
        system_prompt_path = PROMPT_DIR / "system_prompt.txt"
        return system_prompt_path.read_text(encoding="utf-8").strip()

    def _build_token_usage(self, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> Dict[str, int]:
        if self._system_prompt_token_count is None:
            self._system_prompt_token_count = self._count_tokens(self.system_prompt)

        system_prompt_tokens = self._system_prompt_token_count
        user_prompt_tokens = max(int(prompt_tokens) - system_prompt_tokens, 0)

        return {
            "prompt_tokens": int(prompt_tokens),
            "prompt_tokens_total": int(prompt_tokens),
            "system_prompt_tokens": int(system_prompt_tokens),
            "user_prompt_tokens": int(user_prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(total_tokens),
        }

    def _extract_token_usage(self, response) -> Dict[str, int]:
        metadata = getattr(response, "response_metadata", {}) or {}
        usage = metadata.get("token_usage", {}) or metadata.get("usage", {}) or {}

        prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
        total_tokens = usage.get("total_tokens") or (prompt_tokens + completion_tokens)

        return self._build_token_usage(prompt_tokens, completion_tokens, total_tokens)

    def _count_tokens(self, text: str) -> int:
        tokenizer = self._get_tokenizer()
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except Exception:  # noqa: BLE001
                pass

        # Fallback estimate when a tokenizer cannot be loaded.
        return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))

    def _get_tokenizer(self):
        if self._tokenizer is not None:
            return self._tokenizer

        try:
            from transformers import AutoTokenizer

            candidates = [
                os.getenv("GROQ_MODEL_TOKENIZER", "").strip(),
                "hf-internal-testing/llama-tokenizer",
                "meta-llama/Meta-Llama-3.1-8B-Instruct",
            ]
            for candidate in candidates:
                if not candidate:
                    continue
                try:
                    self._tokenizer = AutoTokenizer.from_pretrained(candidate, use_fast=True)
                    return self._tokenizer
                except Exception:  # noqa: BLE001
                    continue
        except Exception:  # noqa: BLE001
            pass

        self._tokenizer = None
        return None

    def _average_rag_confidence(self, scored_docs: List[Any]) -> float:
        if not scored_docs:
            return 0.0
        scores = [score for _, score in scored_docs]
        avg = sum(scores) / len(scores)
        return float(max(0.0, min(1.0, float(avg))))