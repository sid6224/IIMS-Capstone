"""
Vector Store — FAISS + HuggingFace Sentence Transformers
100% open-source, runs locally, no API key needed for embeddings.
"""

import os
import re
import difflib
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Best open-source embedding model for English semantic search
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_PATH = "./faiss_index"


class VectorStore:
    """
    Wraps FAISS for fast approximate nearest-neighbour retrieval.
    Embeddings are computed locally using a lightweight sentence-transformer.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},     # swap to "cuda" if GPU is available
            encode_kwargs={"normalize_embeddings": True},
        )
        self.index: Optional[FAISS] = None
        self.query_vocabulary = set()

    # ─────────────────────────────────────────────
    # Build / Persist / Load
    # ─────────────────────────────────────────────

    def build(self, chunks: List[Document]) -> None:
        """Create a FAISS index from document chunks and cache it to disk."""
        self.index = FAISS.from_documents(chunks, self.embeddings)
        self._build_query_vocabulary()
        self.index.save_local(FAISS_INDEX_PATH)

    def load(self) -> None:
        """Load a previously saved FAISS index from disk."""
        if not os.path.exists(FAISS_INDEX_PATH):
            raise FileNotFoundError(
                f"No saved index found at '{FAISS_INDEX_PATH}'. "
                "Please build the index first by loading a document."
            )
        self.index = FAISS.load_local(
            FAISS_INDEX_PATH,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self._build_query_vocabulary()

    # ─────────────────────────────────────────────
    # Retrieval
    # ─────────────────────────────────────────────

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        score_threshold: float = 0.3,
    ) -> List[Document]:
        """
        Return top-k most relevant chunks for the query.
        Filters out low-confidence results below score_threshold.
        """
        if self.index is None:
            raise RuntimeError("Vector store not initialised. Call build() or load() first.")

        filtered = [
            doc for doc, _ in self.similarity_search_with_scores(
                query=query,
                k=k,
                score_threshold=score_threshold,
            )
        ]

        # Fall back to top result even if below threshold (avoid empty context)
        if not filtered:
            results_with_scores = self.index.similarity_search_with_relevance_scores(query, k=1)
            if results_with_scores:
                filtered = [results_with_scores[0][0]]

        return filtered

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 4,
        score_threshold: float = 0.3,
    ) -> List[Tuple[Document, float]]:
        """Return top-k documents paired with relevance scores."""
        candidates = [query]

        normalized_query = self._preprocess_query(query)
        if normalized_query != query:
            candidates.append(normalized_query)

        best_results: List[Tuple[Document, float]] = []
        best_score = -1.0

        for candidate in dict.fromkeys(candidates):
            current = self._similarity_search_with_scores_single(
                candidate,
                k=k,
                score_threshold=score_threshold,
            )
            current_score = self._average_score(current)
            if current_score > best_score:
                best_results = current
                best_score = current_score

        return best_results

    def _similarity_search_with_scores_single(
        self,
        query: str,
        k: int = 4,
        score_threshold: float = 0.3,
    ) -> List[Tuple[Document, float]]:
        """Return top-k documents paired with relevance scores for a single query."""
        if self.index is None:
            raise RuntimeError("Vector store not initialised. Call build() or load() first.")

        fetch_k = max(k * 3, 10)
        results = self.index.similarity_search_with_relevance_scores(query, k=fetch_k)
        reranked = self._rerank_results(query, results)
        filtered = [(doc, score) for doc, score in reranked if score >= score_threshold][:k]

        if reranked and len(filtered) < k:
            seen_ids = {id(doc) for doc, _ in filtered}
            for doc, score in reranked:
                if id(doc) in seen_ids:
                    continue
                filtered.append((doc, score))
                seen_ids.add(id(doc))
                if len(filtered) >= k:
                    break

        return filtered

    def _build_query_vocabulary(self) -> None:
        vocab = {
            "housing", "house", "houses", "employee", "employees", "staff",
            "policy", "policies", "rules", "regulations", "insurance", "conveyance",
        }

        if self.index is not None and hasattr(self.index, "docstore"):
            docs = getattr(self.index.docstore, "_dict", {})
            for doc in docs.values():
                text = f"{doc.page_content} {doc.metadata.get('page_label', '')}"
                for term in re.findall(r"[a-zA-Z]{4,}", text.lower()):
                    vocab.add(term)

        self.query_vocabulary = vocab

    def _preprocess_query(self, query: str) -> str:
        if not self.query_vocabulary:
            return query

        tokens = re.findall(r"[A-Za-z]+|[^A-Za-z]+", query)
        corrected = []
        for token in tokens:
            if not token.isalpha():
                corrected.append(token)
                continue

            word = token.lower()
            if len(word) < 4 or word in self.query_vocabulary:
                corrected.append(word)
                continue

            match = difflib.get_close_matches(
                word,
                self.query_vocabulary,
                n=1,
                cutoff=0.88,
            )
            corrected.append(match[0] if match else word)

        return "".join(corrected)

    def _average_score(self, results: List[Tuple[Document, float]]) -> float:
        if not results:
            return 0.0
        return sum(score for _, score in results) / len(results)

    def as_retriever(self, k: int = 4):
        """Return a LangChain-compatible retriever interface."""
        if self.index is None:
            raise RuntimeError("Vector store not initialised.")
        return self.index.as_retriever(
            search_type="mmr",                  # Maximal Marginal Relevance: diverse + relevant
            search_kwargs={"k": k, "fetch_k": 10},
        )

    def _rerank_results(
        self,
        query: str,
        results: List[Tuple[Document, float]],
    ) -> List[Tuple[Document, float]]:
        query_terms = self._query_keywords(query)
        query_l = query.lower()
        scored: List[Tuple[Document, float]] = []
        for doc, score in results:
            print(f"DOC: {doc.metadata.get('page_label', '')}, SCORE: {score:.4f}")
            adjusted = float(score) - self._quality_penalty(doc)
            adjusted += self._topic_overlap_adjustment(query_terms, doc.page_content)
            adjusted += self._section_label_adjustment(query_l, doc)
            if self._query_mentions_section_topic(query, doc):
                adjusted += 0.08
            scored.append((doc, adjusted))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def _quality_penalty(self, doc: Document) -> float:
        text = doc.page_content.strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        header_lines = sum(1 for line in lines if line.startswith("#"))
        table_lines = sum(1 for line in lines if line.startswith("|") and line.endswith("|"))
        toc_like = "contents" in text.lower() or "................................" in text

        penalty = 0.0
        if len(text) < 160:
            penalty += 0.10
        elif len(text) < 300:
            penalty += 0.05

        if header_lines >= 1 and len(text) < 220:
            penalty += 0.15

        if table_lines and table_lines >= max(2, len(lines) // 2):
            penalty += 0.15

        if toc_like:
            penalty += 0.10

        return penalty

    def _query_keywords(self, query: str) -> List[str]:
        stop = {
            "the", "is", "are", "for", "and", "all", "what", "around", "about",
            "summarize", "please", "show", "tell", "give", "me", "of", "to", "in", "on", "with", "a", "an", "as",
            "at", "by", "from", "that", "this", "these", "those", "it", "its", "be", "or", "if", "but",
            "not", "can", "could", "should", "would", "will", "shall", "may", "might", "must",
            "you", "your", "yours", "we", "our", "ours", "they", "their", "theirs", "he", "she", "him", "her", "his", "hers",
            "i", "me", "my", "mine", "us", "them", "what's", "who's", "where's", "when's", "why's",
            "of", "in", "on", "at", "by", "for", "with", "about", "as", "to", "from", "up", "down",
            "over", "under", "again", "further", "then", "once", "here", "there", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
            "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now",    
        }
        terms = [term for term in re.findall(r"[a-zA-Z]{3,}", query.lower()) if term not in stop]
        # Keep deterministic order while de-duplicating.
        return list(dict.fromkeys(terms))

    def _topic_overlap_adjustment(self, query_terms: List[str], text: str) -> float:
        if not query_terms:
            return 0.0

        text_l = text.lower()
        hits = sum(1 for term in query_terms if term in text_l)
        coverage = hits / len(query_terms)

        if coverage == 0:
            return -0.18
        if coverage < 0.25:
            return -0.08
        if coverage > 0.55:
            return 0.07
        if coverage > 0.35:
            return 0.03

        return 0.0

    def _section_label_adjustment(self, query_l: str, doc: Document) -> float:
        label = str(doc.metadata.get("page_label", "")).lower()

        # Demote front-matter/admin sections that are frequently semantically broad.
        if any(token in label for token in {"declaration", "category", "records", "retention"}):
            return -0.16

        # For housing queries, explicitly favour housing/rules sections and punish off-topic labels.
        if "housing" in query_l:
            if any(token in label for token in {"house", "housing", "staff housing"}):
                return 0.14
            if any(token in label for token in {"declaration", "category"}):
                return -0.08
            
        if "conveyance" in query_l:
            if any(token in label for token in {"conveyance", "conveyances"}):
                return 0.14
            if any(token in label for token in {"declaration", "category"}):
                return -0.08
            
        if "insurance" in query_l:
            if any(token in label for token in {"insurance", "insurances"}):
                return 0.14
            if any(token in label for token in {"declaration", "category"}):
                return -0.08
            
        if "reimbursement" in query_l:
            if any(token in label for token in {"reimbursement", "reimbursements"}):
                return 0.14
            if any(token in label for token in {"declaration", "category"}):
                return -0.08
            
        if "medical" in query_l:
            if any(token in label for token in {"medical", "medicals"}):
                return 0.14
            if any(token in label for token in {"declaration", "category"}):
                return -0.08
        

        return 0.0

    def _query_mentions_section_topic(self, query: str, doc: Document) -> bool:
        query_l = query.lower()
        text_l = doc.page_content.lower()

        if "housing" in query_l and "housing" in text_l:
            return True
        if "conveyance" in query_l and "conveyance" in text_l:
            return True
        if "insurance" in query_l and "insurance" in text_l:
            return True
        if "reimbursement" in query_l and "reimbursement" in text_l:
            return True
        if "medical" in query_l and "medical" in text_l:
            return True
        if "policy" in query_l and "policy" in text_l:
            return True
        if "policies" in query_l and "policies" in text_l:
            return True

        return False
