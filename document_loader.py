

"""
Document Loader — supports PDF, DOCX, TXT, CSV, XLSX, PPTX, Markdown
"""

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentLoader:
    """
    Loads a document from disk, detects its type, and splits it
    into semantically meaningful overlapping chunks for RAG retrieval.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )

    def load(self, file_path: str) -> List[Document]:
        """
        Load document and return list of text chunks as LangChain Documents.
        Each Document carries metadata: source file, page/row number, chunk index.
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        raw_docs = self._load_by_type(path, ext)
        chunks = self.splitter.split_documents(raw_docs)

        # Enrich metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["source_file"] = path.name

        return chunks

    # ─────────────────────────────────────────────
    # Private: dispatch to the right loader
    # ─────────────────────────────────────────────

    def _load_by_type(self, path: Path, ext: str) -> List[Document]:
        if ext == ".pdf":
            return self._load_pdf(path)
        elif ext == ".docx":
            return self._load_docx(path)
        elif ext == ".txt" or ext == ".md":
            return self._load_text(path)
        elif ext == ".csv":
            return self._load_csv(path)
        elif ext == ".xlsx":
            return self._load_excel(path)
        elif ext == ".pptx":
            return self._load_pptx(path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    def _load_pdf(self, path: Path) -> List[Document]:
        from langchain_community.document_loaders import PyMuPDFLoader
        loader = PyMuPDFLoader(str(path))
        docs = loader.load()
        # Attach human-readable page references
        for doc in docs:
            doc.metadata["page_label"] = f"Page {doc.metadata.get('page', 0) + 1}"
        return docs

    def _load_docx(self, path: Path) -> List[Document]:
        from langchain_community.document_loaders import Docx2txtLoader
        loader = Docx2txtLoader(str(path))
        return loader.load()

    def _load_text(self, path: Path) -> List[Document]:
        from langchain_community.document_loaders import TextLoader
        loader = TextLoader(str(path), encoding="utf-8")
        return loader.load()

    def _load_csv(self, path: Path) -> List[Document]:
        from langchain_community.document_loaders import CSVLoader
        loader = CSVLoader(
            file_path=str(path),
            csv_args={"delimiter": ","},
        )
        return loader.load()

    def _load_excel(self, path: Path) -> List[Document]:
        """Convert Excel rows to text documents."""
        import pandas as pd
        df = pd.read_excel(str(path))
        docs = []
        for idx, row in enumerate(df.itertuples(index=False), start=1):
            text = "\n".join(
                f"{col}: {val}"
                for col, val in zip(df.columns, row)
                if str(val) != "nan"
            )
            docs.append(Document(
                page_content=text,
                metadata={"row": idx, "source": str(path)},
            ))
        return docs

    def _load_pptx(self, path: Path) -> List[Document]:
        from langchain_community.document_loaders import UnstructuredPowerPointLoader
        loader = UnstructuredPowerPointLoader(str(path))
        return loader.load()