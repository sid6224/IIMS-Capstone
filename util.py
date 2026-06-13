"""
Utility functions — banner, evidence display, formatting helpers.
"""

from typing import List
from langchain_core.documents import Document


def print_banner():
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║        🎓  RAG Enterprise Knowledge Assistant                ║
║            IIM Data & AI Project | Open Source Stack         ║
║                                                              ║
║   LLM:        Ollama (local) / Groq (cloud free tier)        ║
║   Embeddings: sentence-transformers/all-MiniLM-L6-v2         ║
║   Vector DB:  FAISS (Facebook AI)                            ║
║   Framework:  LangChain                                      ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def print_source_evidence(docs: List[Document]) -> None:
    """Print retrieved source chunks as collapsible evidence references."""
    if not docs:
        return

    print("  📚  Evidence Sources Retrieved:")
    print("  " + "·" * 60)

    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source_file", "document")
        page = doc.metadata.get("page_label", "")
        chunk_idx = doc.metadata.get("chunk_index", "")
        row = doc.metadata.get("row", "")

        ref_parts = [f"  [{i}] {source}"]
        if page:
            ref_parts.append(f" › {page}")
        if row:
            ref_parts.append(f" › Row {row}")
        if chunk_idx != "":
            ref_parts.append(f" (chunk #{chunk_idx})")

        print("".join(ref_parts))

        # Show a short preview of the chunk content
        preview = doc.page_content.strip().replace("\n", " ")[:180]
        if len(doc.page_content.strip()) > 180:
            preview += "..."
        print(f"      \"{preview}\"")
        print()

    print("  " + "·" * 60 + "\n")


def truncate(text: str, max_chars: int = 300) -> str:
    """Truncate long text with ellipsis."""
    return text[:max_chars] + "..." if len(text) > max_chars else text