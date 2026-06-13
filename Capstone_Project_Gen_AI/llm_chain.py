"""
RAG Chain — Retrieval-Augmented Generation
LLM: Ollama (local, default) OR Groq API (free tier, fast).
Set LLM_PROVIDER=groq in .env to switch providers.
"""

import os
from typing import Dict, List, Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from vector_store import VectorStore


# ─────────────────────────────────────────────────────────────
# System prompt — defines the assistant's behaviour
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert Enterprise Knowledge Assistant for an IIM management course.
You have been given access to a specific knowledge document that you must use as your primary source.

Your responsibilities:
1. Answer questions ONLY using information found in the provided document context.
2. Always cite the SPECIFIC section, page, or passage that supports your answer.
3. If the answer is not in the document, clearly say so — do NOT fabricate information.
4. Structure your answers logically: lead with the direct answer, then support with evidence.
5. For management/business questions, apply analytical frameworks (SWOT, Porter's 5 Forces, etc.) where relevant.
6. Keep a professional, academic tone suitable for an IIM audience.
7. Maintain context from previous questions in this conversation for coherent follow-ups.

Format your answer as:
**Answer:** [Direct, clear answer]

**Evidence from document:**
- [Quote or paraphrase from source] (Source: [page/section reference])
- [Additional evidence if relevant]

**Analysis:** [Your logical reasoning that connects the evidence to the answer]
"""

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
        self.retriever = vector_store.as_retriever(k=4)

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

        # 1. Retrieve relevant document chunks
        source_docs = self.retriever.invoke(question)

        # 2. Format context from retrieved chunks
        context = self._format_context(source_docs)

        # 3. Build the prompt with conversation history
        messages = self._build_messages(question, context, conversation_history)

        # 4. Call the LLM
        response = self.llm.invoke(messages)
        answer = response.content if hasattr(response, "content") else str(response)

        return {
            "answer": answer,
            "source_documents": source_docs,
            "question": question,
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
    ) -> List:

        messages = [
            SystemMessage(content=SYSTEM_PROMPT)
        ]

        # Add conversation history (last 6 turns to keep within context window)
        for turn in history[-6:]:
            if turn["role"] == "human":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))

        # Add current question with retrieved context
        human_msg = HUMAN_TEMPLATE.format(context=context, question=question)
        messages.append(HumanMessage(content=human_msg))

        return messages