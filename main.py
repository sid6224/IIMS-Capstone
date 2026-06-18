"""
RAG-Based Enterprise Knowledge Assistant
IIM Course Project — Open Source Stack
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from document_loader import DocumentLoader
from vector_store import VectorStore
from llm_chain import RAGChain
from util import print_banner, print_source_evidence
from error_utils import user_friendly_error


def get_file_path() -> str:
    """Prompt user for document path and validate it."""
    print("\n📁 Please enter the path to your knowledge document.")
    print("   Supported formats: PDF, DOCX, TXT, CSV, XLSX, PPTX\n")

    while True:
        file_path = input("   Document path: ").strip()

        if not file_path:
            print("   ⚠️  Path cannot be empty. Please try again.")
            continue

        path = Path(file_path)
        if not path.exists():
            print(f"   ⚠️  File not found: {file_path}. Please check the path.")
            continue

        supported = {".pdf", ".docx", ".txt", ".csv", ".xlsx", ".pptx", ".md"}
        if path.suffix.lower() not in supported:
            print(f"   ⚠️  Unsupported format '{path.suffix}'. Supported: {', '.join(supported)}")
            continue

        print(f"\n   ✅  File accepted: {path.name}")
        return str(path)


def run_conversation(rag_chain: RAGChain, file_name: str) -> None:
    """Run the interactive Q&A conversation loop."""
    print("\n" + "─" * 65)
    print(f"  🧠  Knowledge Assistant ready — loaded: {file_name}")
    print("─" * 65)
    print("  Ask me anything about the document.")
    print("  Type  'Thank You mate'  to exit the session.\n")

    conversation_history = []

    while True:

        try:
            user_query = input("  You › ")

        except (KeyboardInterrupt, EOFError):
            print("\n\n  Session terminated. Goodbye!\n")
            break

        # Clean user input
        user_query = user_query.strip().lower()

        # EXIT COMMANDS
        if user_query in [
            "thank you mate",
            "thankyou mate",
            "thank you",
            "exit",
            "quit",
            "bye"
        ]:
            print("\n  Assistant › You're welcome! It was a pleasure assisting you.")
            print("              Goodbye and best of luck with your IIM course! 🎓\n")
            return

        if not user_query:
            continue

        print("\n  Assistant › Thinking...\n")

        # RAG query
        try:
            result = rag_chain.query(
                user_query,
                conversation_history
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  Assistant › {user_friendly_error(exc, stage='query')}\n")
            print("─" * 65)
            continue

        print(
            f"  Assistant › {result['answer']}\n"
        )

        if result.get("source_documents"):
            print_source_evidence(
                result["source_documents"]
            )

        conversation_history.append(
            {
                "role": "human",
                "content": user_query
            }
        )

        conversation_history.append(
            {
                "role": "assistant",
                "content": result["answer"]
            }
        )

        print("─" * 65)


def main():
    print_banner()

    try:
        # Step 1: Get document from user
        file_path = get_file_path()

        print("\n  ⏳  Loading and processing document...")

        # Step 2: Load and chunk the document
        loader = DocumentLoader()
        chunks = loader.load(file_path)
        print(f"  ✅  Document split into {len(chunks)} chunks.")

        # Step 3: Build vector store
        print("  ⏳  Building vector embeddings (this may take a moment)...")
        vector_store = VectorStore()
        vector_store.build(chunks)
        print("  ✅  Vector store ready.")

        # Step 4: Initialize the RAG chain
        print("  ⏳  Initializing LLM chain...")
        rag_chain = RAGChain(vector_store)
        print("  ✅  LLM ready.\n")

        # Step 5: Run conversation
        run_conversation(rag_chain, Path(file_path).name)
    except Exception as exc:  # noqa: BLE001
        print(f"\n  ❌ {user_friendly_error(exc, stage='startup')}\n")


if __name__ == "__main__":
    main()