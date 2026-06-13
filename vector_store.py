"""
Vector Store — FAISS + HuggingFace Sentence Transformers
100% open-source, runs locally, no API key needed for embeddings.
"""

import os
from typing import List, Optional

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

    # ─────────────────────────────────────────────
    # Build / Persist / Load
    # ─────────────────────────────────────────────

    def build(self, chunks: List[Document]) -> None:
        """Create a FAISS index from document chunks and cache it to disk."""
        self.index = FAISS.from_documents(chunks, self.embeddings)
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

        results_with_scores = self.index.similarity_search_with_relevance_scores(
            query, k=k
        )

        # Filter by minimum relevance score
        filtered = [
            doc for doc, score in results_with_scores
            if score >= score_threshold
        ]

        # Fall back to top result even if below threshold (avoid empty context)
        if not filtered and results_with_scores:
            filtered = [results_with_scores[0][0]]

        return filtered

    def as_retriever(self, k: int = 4):
        """Return a LangChain-compatible retriever interface."""
        if self.index is None:
            raise RuntimeError("Vector store not initialised.")
        return self.index.as_retriever(
            search_type="mmr",                  # Maximal Marginal Relevance: diverse + relevant
            search_kwargs={"k": k, "fetch_k": 10},
        )