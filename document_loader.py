

"""
Document Loader — supports PDF, DOCX, TXT, CSV, XLSX, PPTX, Markdown
"""

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter


class DocumentLoader:
    """
    Loads a document from disk, detects its type, and splits it
    into semantically meaningful overlapping chunks for RAG retrieval.
    """

    def __init__(
        self,
        chunk_size: int = 1500,
        chunk_overlap: int = 300,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )
        # Header-aware splitter for Markdown output (used with docling PDF conversion)
        self.md_header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "section"),
                ("##", "subsection"),
                ("###", "subsubsection"),
            ],
            strip_headers=False,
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
        chunks = self._merge_sparse_chunks(chunks)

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
        """Convert PDF to Markdown via docling and split by headers first.
        Character-based chunking is applied in load() via self.splitter."""
        import os
        from docling.document_converter import DocumentConverter
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import PdfFormatOption

        do_ocr = os.getenv("ENABLE_PDF_OCR", "false").strip().lower() == "true"
        opts = PdfPipelineOptions(do_ocr=do_ocr)
        converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        result = converter.convert(str(path))
        md_text = result.document.export_to_markdown()

        # Split by detected Markdown headers; load() applies char ceiling after this.
        header_chunks = self.md_header_splitter.split_text(md_text)
        header_chunks = self._merge_sparse_markdown_sections(header_chunks)

        # Attach readable source labels
        for doc in header_chunks:
            section = doc.metadata.get("section", "")
            subsection = doc.metadata.get("subsection", "")
            label = " > ".join(filter(None, [section, subsection]))
            doc.metadata["page_label"] = label or "PDF"

        return header_chunks

    def _merge_sparse_markdown_sections(self, docs: List[Document]) -> List[Document]:
        """Attach short heading-only sections to the following body section.

        Docling + markdown header splitting can produce standalone title chunks
        that match queries well but contain almost no evidence. Those chunks are
        poor retrieval candidates and should travel with the next substantive body.
        """
        if not docs:
            return docs

        merged: List[Document] = []
        pending_prefix: List[str] = []

        for doc in docs:
            content = doc.page_content.strip()
            if self._is_sparse_markdown_section(content):
                pending_prefix.append(content)
                continue

            if pending_prefix:
                content = "\n\n".join(pending_prefix + [content])
                pending_prefix = []

            merged.append(Document(page_content=content, metadata=dict(doc.metadata)))

        if pending_prefix:
            if merged:
                merged[-1].page_content = "\n\n".join([merged[-1].page_content, *pending_prefix])
            else:
                merged.append(Document(page_content="\n\n".join(pending_prefix), metadata={}))

        return merged

    def _merge_sparse_chunks(self, docs: List[Document]) -> List[Document]:
        if not docs:
            return docs

        merged: List[Document] = []
        pending_prefix: List[Document] = []

        for doc in docs:
            content = doc.page_content.strip()
            if self._is_sparse_markdown_section(content):
                pending_prefix.append(doc)
                continue

            if pending_prefix:
                prefix_text = "\n\n".join(item.page_content.strip() for item in pending_prefix if item.page_content.strip())
                content = "\n\n".join(part for part in [prefix_text, content] if part)
                pending_prefix = []

            merged.append(Document(page_content=content, metadata=dict(doc.metadata)))

        if pending_prefix:
            prefix_text = "\n\n".join(item.page_content.strip() for item in pending_prefix if item.page_content.strip())
            if merged and prefix_text:
                merged[-1].page_content = "\n\n".join([merged[-1].page_content, prefix_text])
            elif prefix_text:
                merged.append(Document(page_content=prefix_text, metadata=dict(pending_prefix[-1].metadata)))

        return merged

    def _is_sparse_markdown_section(self, content: str) -> bool:
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        if not lines:
            return True

        text_only = " ".join(lines)
        alpha_words = [word for word in text_only.replace("&amp;", "and").split() if any(ch.isalpha() for ch in word)]
        markdown_headers = sum(1 for line in lines if line.startswith("#"))
        table_lines = sum(1 for line in lines if line.startswith("|") and line.endswith("|"))
        bullet_lines = sum(1 for line in lines if line.startswith(("-", "*")))
        sentence_markers = sum(text_only.count(mark) for mark in (".", ":", ";"))

        if len(text_only) < 180 and markdown_headers >= 1 and bullet_lines == 0 and table_lines == 0:
            return True

        if len(alpha_words) < 20 and markdown_headers >= 1:
            return True

        if table_lines == len(lines) and len(text_only) < 260:
            return True

        return sentence_markers == 0 and len(alpha_words) < 30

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