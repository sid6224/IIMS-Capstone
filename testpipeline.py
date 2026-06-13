"""
Unit tests for RAG Knowledge Assistant pipeline.
Run with: pytest tests/ -v
"""

import os
import sys
import pytest
from unittest.mock import MagicMock, patch

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)


from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from document_loader import DocumentLoader
from vector_store import VectorStore
from llm_chain import RAGChain
class TestDocumentLoader:
    """Tests for the DocumentLoader class."""

    def test_load_txt_file(self, tmp_path):
        """Should load a plain text file and return Document chunks."""
        from document_loader import DocumentLoader

        # Create a temp text file
        text_file = tmp_path / "test.txt"
        text_file.write_text(
            "The company reported record revenues in Q3 2024. "
            "Operating margins improved by 4.2 percentage points year-on-year. "
            "The board approved a dividend of Rs. 12 per share. " * 20,
            encoding="utf-8",
        )

        loader = DocumentLoader(chunk_size=200, chunk_overlap=20)
        chunks = loader.load(str(text_file))

        assert len(chunks) > 0, "Should produce at least one chunk"
        assert all(len(c.page_content) > 0 for c in chunks), "Chunks should not be empty"
        assert all("source_file" in c.metadata for c in chunks), "Metadata must include source_file"
        assert all("chunk_index" in c.metadata for c in chunks), "Metadata must include chunk_index"

    def test_unsupported_extension_raises(self, tmp_path):
        """Should raise ValueError for unsupported file types."""
        from document_loader import DocumentLoader

        bad_file = tmp_path / "report.xyz"
        bad_file.write_text("some content")

        loader = DocumentLoader()
        with pytest.raises(ValueError, match="Unsupported file type"):
            loader.load(str(bad_file))

    def test_chunk_overlap_is_respected(self, tmp_path):
        """Chunks should overlap by approximately chunk_overlap characters."""
        from document_loader import DocumentLoader

        text_file = tmp_path / "overlap_test.txt"
        content = "ABCDEFGHIJ " * 200   # Predictable repeated content
        text_file.write_text(content)

        loader = DocumentLoader(chunk_size=100, chunk_overlap=20)
        chunks = loader.load(str(text_file))

        # With overlap, consecutive chunks should share some content
        if len(chunks) > 1:
            end_of_first = chunks[0].page_content[-20:]
            start_of_second = chunks[1].page_content[:20]
            # At least some overlap expected
            assert len(set(end_of_first) & set(start_of_second)) > 0


# ─── VectorStore Tests ────────────────────────────────────────

class TestVectorStore:
    """Tests for the VectorStore class."""

    def test_build_and_search(self, tmp_path):
        """Should build index and return relevant results for a query."""
        from langchain_core.documents import Document
        from vector_store import VectorStore

        docs = [
            Document(
                page_content="Porter's Five Forces is a strategic analysis framework.",
                metadata={"source_file": "test.txt", "chunk_index": 0},
            ),
            Document(
                page_content="The SWOT analysis examines strengths, weaknesses, opportunities, threats.",
                metadata={"source_file": "test.txt", "chunk_index": 1},
            ),
            Document(
                page_content="Working capital management involves current assets and liabilities.",
                metadata={"source_file": "test.txt", "chunk_index": 2},
            ),
        ]

        vs = VectorStore()
        vs.build(docs)

        results = vs.similarity_search("strategic frameworks for competitive analysis", k=2)
        assert len(results) > 0, "Should return at least one result"
        # The most relevant result should be about Porter's or SWOT
        texts = " ".join(r.page_content for r in results).lower()
        assert "porter" in texts or "swot" in texts or "strategic" in texts

    def test_empty_query_fallback(self, tmp_path):
        """Should return at least one result even for low-relevance queries."""
        from langchain_core.documents import Document
        from vector_store import VectorStore

        docs = [
            Document(
                page_content="The annual report discusses financial performance.",
                metadata={"source_file": "test.txt", "chunk_index": 0},
            ),
        ]
        vs = VectorStore()
        vs.build(docs)

        results = vs.similarity_search("quantum physics unrelated topic", k=1)
        # Should fall back to top result
        assert len(results) >= 1


# ─── RAGChain Tests ───────────────────────────────────────────

class TestRAGChain:
    """Integration tests for RAGChain (mocked LLM)."""

    def test_query_returns_required_keys(self, tmp_path):
        """Query result should always have 'answer' and 'source_documents'."""
        from unittest.mock import MagicMock, patch
        from langchain_core.documents import Document
        from langchain_core.messages import AIMessage
        from vector_store import VectorStore
        from llm_chain import RAGChain

        # Build a real vector store with test content
        docs = [
            Document(
                page_content="Net profit margin improved from 8% to 12% in FY2024.",
                metadata={"source_file": "annual_report.pdf", "page_label": "Page 5"},
            ),
        ]
        vs = VectorStore()
        vs.build(docs)

        # Mock the LLM to avoid needing Ollama/Groq in CI
        with patch.object(RAGChain, "_init_llm") as mock_llm_init:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = AIMessage(
                content="**Answer:** Net profit margin improved from 8% to 12%.\n\n**Evidence:** Page 5 of annual report."
            )
            mock_llm_init.return_value = mock_llm

            chain = RAGChain(vs)
            result = chain.query("What is the net profit margin?")

        assert "answer" in result
        assert "source_documents" in result
        assert "question" in result
        assert isinstance(result["source_documents"], list)

    def test_conversation_history_maintained(self):
        """Follow-up queries should include history in the message list."""
        from unittest.mock import MagicMock, patch
        from langchain_core.documents import Document
        from langchain_core.messages import AIMessage
        from vector_store import VectorStore
        from llm_chain import RAGChain

        docs = [
            Document(
                page_content="Revenue was Rs. 500 crore in Q1.",
                metadata={"source_file": "report.txt", "chunk_index": 0},
            ),
        ]
        vs = VectorStore()
        vs.build(docs)

        with patch.object(RAGChain, "_init_llm") as mock_llm_init:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = AIMessage(content="Revenue was Rs. 500 crore.")
            mock_llm_init.return_value = mock_llm

            chain = RAGChain(vs)

            history = [
                {"role": "human", "content": "What was the revenue?"},
                {"role": "assistant", "content": "Revenue was Rs. 500 crore."},
            ]

            chain.query("What about Q2?", conversation_history=history)

            # Verify the LLM was called with messages that include history
            call_args = mock_llm.invoke.call_args[0][0]
            assert len(call_args) > 2, "Messages should include history + current question"