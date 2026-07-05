# Document Processing Pipeline Analysis - RAG Enterprise Knowledge Assistant

## Executive Summary

The document processing pipeline in your RAG project follows this sequence:
1. **User uploads file** → Streamlit UI captures it
2. **DocumentLoader processes** → Dispatches to format-specific handler
3. **PDF conversion** → Uses Docling's DocumentConverter (where ANTLR may be invoked)
4. **Chunking** → Hybrid markdown-header + character-based splitting
5. **Embedding** → HuggingFace sentence-transformers creates vectors
6. **FAISS indexing** → Stores embeddings for retrieval

---

## Part 1: Exact File Paths and Line Numbers for Document Processing

### Primary Entry Points

| **Entry Point** | **File** | **Lines** | **Function** |
|---|---|---|---|
| Streamlit UI (Web) | [app.py](app.py) | 91-105 | Process Document button and exception handling |
| CLI | [main.py](main.py) | 92-96 | Sequential loader → vector_store → rag_chain |
| Test Harness | [test-script.py](test-script.py) | Line 20+ | Automated end-to-end testing |

### Document Loader - The Core Processing Module

| **Component** | **File** | **Lines** | **Purpose** |
|---|---|---|---|
| **Class Definition** | [document_loader.py](document_loader.py) | 1-15 | Module docstring and imports |
| **Constructor** | [document_loader.py](document_loader.py#L17-L40) | 17-40 | Initialize chunk_size=1500, overlap=300, splitters |
| **Main load() method** | [document_loader.py](document_loader.py#L42-L60) | 42-60 | Entry point: dispatches to format handler |
| **_load_by_type() dispatch** | [document_loader.py](document_loader.py#L62-L75) | 62-75 | Routes to PDF/DOCX/TXT/CSV/XLSX/PPTX handler |
| **_load_pdf() - PDF Handler** | [document_loader.py](document_loader.py#L81-L100) | 81-100 | **👈 WHERE ANTLR MAY BE INVOKED** |
| **_load_docx() - DOCX Handler** | [document_loader.py](document_loader.py#L206) | 206+ | Uses LangChain's Docx2txtLoader |
| **_load_text() - TXT Handler** | [document_loader.py](document_loader.py#L211) | 211+ | Uses LangChain's TextLoader |
| **_load_csv() - CSV Handler** | [document_loader.py](document_loader.py#L216) | 216+ | Uses LangChain's CSVLoader |
| **_load_excel() - XLSX Handler** | [document_loader.py](document_loader.py#L223) | 223+ | Pandas DataFrame to Document conversion |
| **_load_pptx() - PPTX Handler** | [document_loader.py](document_loader.py#L241) | 241+ | Uses LangChain's UnstructuredPowerPointLoader |

---

## Part 2: Function-Level Call Stack for Document Processing

### The Critical PDF Processing Path (Most Likely ANTLR Invocation Point)

```
╔════════════════════════════════════════════════════════════════════════════╗
║                        DOCUMENT PROCESSING CALL STACK                      ║
╚════════════════════════════════════════════════════════════════════════════╝

LEVEL 1: USER ACTION
─────────────────────────────────────────────────────────────────────────────
├─ [ app.py:91 ]    if st.button("🚀 Process Document"):
├─ [ app.py:95 ]    loader = DocumentLoader()
└─ [ app.py:96 ]    chunks = loader.load(temp_path)


LEVEL 2: DISPATCH TO FORMAT HANDLER
─────────────────────────────────────────────────────────────────────────────
├─ [ document_loader.py:42 ]    def load(self, file_path: str) -> List[Document]:
├─ [ document_loader.py:47 ]    path = Path(file_path)
├─ [ document_loader.py:48 ]    ext = path.suffix.lower()
├─ [ document_loader.py:50 ]    raw_docs = self._load_by_type(path, ext)
│
└─ [ document_loader.py:62 ]    def _load_by_type(self, path: Path, ext: str) -> List[Document]:
    │
    ├─ if ext == ".pdf":
    │   └─ [ document_loader.py:63 ]    return self._load_pdf(path)
    │
    ├─ elif ext == ".docx":
    │   └─ [ document_loader.py:64 ]    return self._load_docx(path)
    │
    ├─ elif ext == ".txt" or ext == ".md":
    │   └─ [ document_loader.py:65 ]    return self._load_text(path)
    │
    ├─ elif ext == ".csv":
    │   └─ [ document_loader.py:66 ]    return self._load_csv(path)
    │
    ├─ elif ext == ".xlsx":
    │   └─ [ document_loader.py:67 ]    return self._load_excel(path)
    │
    └─ elif ext == ".pptx":
        └─ [ document_loader.py:68 ]    return self._load_pptx(path)


LEVEL 3: PDF PROCESSING - WHERE ANTLR ERROR LIKELY OCCURS
─────────────────────────────────────────────────────────────────────────────
[ document_loader.py:81-100 ]  def _load_pdf(self, path: Path) -> List[Document]:
│
├─ [ Line 82 ]  """Convert PDF to Markdown via docling and split by headers first."""
│
├─ [ Line 84 ]  from docling.document_converter import DocumentConverter
│               └─→ DYNAMIC IMPORT of docling package
│                  This may trigger ANTLR runtime initialization
│
├─ [ Line 86 ]  converter = DocumentConverter()
│               └─→ Instantiates PDF parser instance
│                  └─→ May initialize ANTLR parsers for markup handling
│
├─ [ Line 87 ]  result = converter.convert(str(path))
│   │
│   │  *** ⚠️ ERROR MOST LIKELY OCCURS HERE ***
│   │
│   │  This call:
│   │  1. Opens the PDF file
│   │  2. Parses PDF structure (may use ANTLR)
│   │  3. Converts content to structured markdown
│   │  4. If ANTLR runtime is missing/incompatible → SystemError/ImportError
│   │  5. Returns result.document
│   │
│   └─→ Internal flow (inside docling):
│       ├─ Read PDF bytes
│       ├─ Parse document structure
│       ├─ Extract text and metadata
│       ├─ Convert to intermediate representation
│       ├─ [ANTLR may be used for markup parsing here]
│       └─ Return Document object
│
├─ [ Line 88 ]  md_text = result.document.export_to_markdown()
│               └─→ Converts parsed document to markdown format
│
├─ [ Line 91 ]  header_chunks = self.md_header_splitter.split_text(md_text)
│               └─→ Uses MarkdownHeaderTextSplitter to split by headers
│                  Detection levels: # (section), ## (subsection), ### (subsubsection)
│
├─ [ Line 92 ]  header_chunks = self._merge_sparse_markdown_sections(header_chunks)
│               └─→ Merges orphaned header-only chunks with following body sections
│
├─ [ Lines 95-98 ]  for doc in header_chunks:
│                   └─→ Attaches readable source labels (page_label metadata)
│
└─ [ Line 100 ] return header_chunks


LEVEL 4: POST-PROCESSING
─────────────────────────────────────────────────────────────────────────────
[ document_loader.py:52 ]  chunks = self.splitter.split_documents(raw_docs)
│                          └─→ RecursiveCharacterTextSplitter from LangChain
│                             - Applies character-level chunking with config:
│                               * chunk_size = 1500 characters
│                               * chunk_overlap = 300 characters
│                               * Separators: ["\n\n", "\n", ". ", "! ", "? ", " ", ""]
│
[ document_loader.py:53 ]  chunks = self._merge_sparse_chunks(chunks)
│                          └─→ Merges small standalone chunks with neighbors
│
[ document_loader.py:54-57 ]  for i, chunk in enumerate(chunks):
                              └─→ Enriches metadata:
                                 * chunk_index = i
                                 * source_file = path.name


LEVEL 5: VECTOR STORE INITIALIZATION
─────────────────────────────────────────────────────────────────────────────
[ app.py:98 ]    vector_store = VectorStore()
│                └─→ [ vector_store.py:21 ] Creates HuggingFaceEmbeddings
│                   └─→ Model: sentence-transformers/all-MiniLM-L6-v2
│                   └─→ Device: CPU (configurable)
│
[ app.py:99 ]    vector_store.build(chunks)
                 └─→ [ vector_store.py:39 ] FAISS.from_documents(chunks, embeddings)
                    └─→ Generates embeddings for each chunk
                    └─→ Saves index to ./faiss_index/


LEVEL 6: ERROR HANDLING
─────────────────────────────────────────────────────────────────────────────
[ app.py:101-104 ]    except Exception as exc:
                      └─→ [ error_utils.py ] user_friendly_error(exc, stage="document_processing")
                         └─→ Formats error message for display in Streamlit
                         └─→ If is_rate_limit_or_quota_error() → special handling
                         └─→ Else → "Request failed during document_processing: {raw_error}"
```

---

## Part 3: ANTLR Dependency Analysis

### ANTLR Runtime Location and Status

```
Package Name:          antlr4-python3-runtime
Version:              4.13.2
Installation Path:    .venv/lib/python3.13/site-packages/antlr4/
Required By:          omegaconf (configuration framework)
Status:               ✅ INSTALLED
```

### ANTLR-Generated Parsers in Virtual Environment

```
Found ANTLR-based parsers:
├─ .venv/lib/python3.13/site-packages/antlr4/
│  ├─ Parser.py                    ← Base parser class
│  ├─ Lexer.py                     ← Base lexer class
│  ├─ xpath/XPathLexer.py          ← XPath support for XML/HTML
│  └─ Runtime/ (multiple modules)  ← Core ANTLR runtime
│
├─ .venv/lib/python3.13/site-packages/omegaconf/grammar/gen/
│  ├─ OmegaConfGrammarParser.py    ← Generated from .g4 (ANTLR grammar file)
│  └─ OmegaConfGrammarLexer.py     ← Generated from .g4
│
└─ .venv/lib/python3.13/site-packages/sympy/parsing/latex/
   ├─ _antlr/latexparser.py        ← LaTeX formula parsing (indirect)
   └─ _parse_latex_antlr.py        ← Wrapper for LaTeX parsing
```

### ANTLR in Project Dependencies Chain

```
antlr4-python3-runtime 4.13.2
  ↑ Required by:
  └─ omegaconf
     ↑ Likely used by:
     ├─ Hydra (configuration framework for ML)
     ├─ Docling-related packages (config handling)
     ├─ Other ML frameworks requiring config parsing
     └─ Potentially indirect: docling-slim, docling-parse
```

### Libraries Using ANTLR in Dependencies

From [Requirement.TXT](Requirement.TXT), these packages likely use or depend on ANTLR:

| **Package** | **Version** | **ANTLR Usage** | **Risk** |
|---|---|---|---|
| `docling` | >=2.44.0 | Direct/indirect PDF parsing (via dependencies) | 🟡 Medium |
| `unstructured` | >=0.15.0 | Document parsing framework (may use grammars) | 🟡 Medium |
| `omegaconf` | (via docling-slim) | Configuration grammar parsing | 🟢 Low |
| `spacy` | (via unstructured) | NLP parsing | 🟢 Low |
| `transformers` | (via sentence-transformers) | Tokenization | 🟢 Low |

---

## Part 4: No Grammar Files (.g4) in Project

```
Grep Search Results:  No ANTLR grammar files (.g4) found in project root
Confirmation:         All ANTLR usage is from EXTERNAL dependencies only

This means:
✅ You are NOT generating custom ANTLR parsers
✅ You depend on pre-built ANTLR generators from packages
❌ Any ANTLR errors come from dependency incompatibility, not project code
```

---

## Part 5: Chunking Configuration Details

### Primary Chunking Parameters

**Source**: [document_loader.py lines 17-40](document_loader.py#L17-L40)

```python
class DocumentLoader:
    def __init__(
        self,
        chunk_size: int = 1500,           # ← Can customize
        chunk_overlap: int = 300,         # ← Can customize (20% of chunk_size)
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Main splitter for final character-based ceiling
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[                  # ← Hierarchical split priorities
                "\n\n",                   # Paragraph breaks (HIGHEST PRIORITY)
                "\n",                     # Line breaks
                ". ",                     # Sentence periods
                "! ",                     # Exclamation marks
                "? ",                     # Question marks
                " ",                      # Single spaces
                "",                       # Character level (FALLBACK)
            ],
        )
        
        # Header-aware splitter for Markdown output (used with docling PDF conversion)
        self.md_header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "section"),         # Level 1: # = section
                ("##", "subsection"),     # Level 2: ## = subsection
                ("###", "subsubsection"), # Level 3: ### = subsubsection
            ],
            strip_headers=False,          # Keeps headers in chunks
        )
```

### Chunking Workflow

```
FOR PDF FILES:
┌─────────────────────────────────────────────────────────────────────┐
│ 1. Docling Conversion (DocumentConverter.convert())                 │
│    Input:  PDF file                                                 │
│    Output: Document object with markdown representation             │
│    ⚠️ ANTLR may be invoked here for structure parsing              │
│                                                                     │
│ 2. Header-Based Splitting (MarkdownHeaderTextSplitter)              │
│    Input:  markdown_text (from step 1)                              │
│    Logic:  Split at # headers, preserve hierarchy                   │
│    Output: List[Document] with metadata [section, subsection]       │
│                                                                     │
│ 3. Sparse Section Merging                                           │
│    Input:  header_chunks (from step 2)                              │
│    Logic:  Merge orphaned header-only sections with body            │
│    Output: List[Document] with meaningful content                   │
│                                                                     │
│ 4. Character-Level Chunking (RecursiveCharacterTextSplitter)        │
│    Input:  raw_docs (from step 3)                                   │
│    Logic:  Split at smart separators, max 1500 chars, 300 overlap   │
│    Output: Final chunks with size ceiling                           │
│                                                                     │
│ 5. Metadata Enrichment                                              │
│    Input:  chunks (from step 4)                                     │
│    Logic:  Add chunk_index, source_file                             │
│    Output: Chunks ready for embedding                               │
└─────────────────────────────────────────────────────────────────────┘

FOR OTHER FORMATS (DOCX, TXT, CSV, XLSX, PPTX):
┌─────────────────────────────────────────────────────────────────────┐
│ 1. Format-Specific Loading                                          │
│    DOCX:  LangChain's Docx2txtLoader                                │
│    TXT:   LangChain's TextLoader                                    │
│    CSV:   LangChain's CSVLoader                                     │
│    XLSX:  Pandas DataFrame → Document rows                          │
│    PPTX:  LangChain's UnstructuredPowerPointLoader                  │
│                                                                     │
│ 2. Character-Level Chunking (skip header detection for non-PDF)     │
│    Input:  raw_docs (from step 1)                                   │
│    Logic:  Same as PDF step 4                                       │
│    Output: Final chunks                                             │
│                                                                     │
│ 3. Metadata Enrichment                                              │
│    Input:  chunks                                                   │
│    Output: Chunks ready for embedding                               │
└─────────────────────────────────────────────────────────────────────┘
```

### Practical Example: Chunk Size Impact

```
Input document: 50,000 characters (typical HR policy manual)

With chunk_size=1500 + overlap=300:
├─ Chunk 1: chars 0-1500     (1500 chars) "Introduction to Policy..."
├─ Chunk 2: chars 1200-2700  (1500 chars) "...Policy Details..."
├─ Chunk 3: chars 2400-3900  (1500 chars) "...Benefits Section..."
│...
└─ Chunk 34: chars 49000-50000 (1000 chars) "...Conclusion"

Result: ~34 chunks total
        20% overlap ensures semantic continuity between chunks
```

---

## Part 6: Vector Store Configuration

**Source**: [vector_store.py](vector_store.py)

```python
# Model for embedding generation
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Index persistence path
FAISS_INDEX_PATH = "./faiss_index"

# In __init__:
self.embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},     # ← SWAP to "cuda" for GPU
    encode_kwargs={"normalize_embeddings": True},
)

# Building the index:
# self.index = FAISS.from_documents(chunks, self.embeddings)
# → Generates embedding vector for each chunk
# → Stores dense vectors in FAISS (Fast Approximate Nearest Neighbor)
# → Saves to disk at ./faiss_index/
```

---

## Part 7: Summary Table - Where Errors Can Occur

| **Error Type** | **Location** | **Lines** | **Cause** | **Status** |
|---|---|---|---|---|
| Import Error | document_loader.py | 84 | Missing docling package | 🟢 Unlikely |
| ANTLR Runtime | document_loader.py | 87 (DocumentConverter.convert) | antlr4-python3-runtime mismatch | 🟡 Possible |
| PDF Parse Error | document_loader.py | 87-88 | Corrupted PDF or unsupported format | 🟡 Common |
| Pydantic Error | document_loader.py + llm_chain.py | Multiple | pydantic-core version mismatch | 🔴 Already documented in [ROOT_CAUSE_ANALYSIS.md](ROOT_CAUSE_ANALYSIS.md) |
| Tokenizer Error | (via transformers) | Hidden | transformers/tokenizers mismatch | 🔴 Already documented in [TOKENIZERS_VERSION_FIX.md](TOKENIZERS_VERSION_FIX.md) |
| Vector Embedding | vector_store.py | 39 | HuggingFace model download failure | 🟡 Possible |
| LLM Connection | llm_chain.py | 49-64 | Ollama not running or Groq API key missing | 🟡 Common |

---

## Key Findings

1. **ANTLR Runtime (4.13.2) is installed** via `omegaconf` dependency
2. **No ANTLR grammar files (.g4)** in project—all usage is from dependencies
3. **PDF processing is the critical path** where ANTLR may be invoked (`DocumentConverter.convert()`)
4. **Error handling is implemented** in app.py lines 102-104 with user-friendly error formatting
5. **Call stack is well-defined**: UI → DocumentLoader → PDF-specific handler → DocumentConverter → chunks → embeddings → FAISS → RAGChain
6. **Configuration is customizable**: chunk_size, overlap, device (CPU/GPU), embedding model

---

## How to Reproduce the Processing Pipeline

```python
# Step-by-step from main.py:

# 1. Load document
loader = DocumentLoader(chunk_size=1500, chunk_overlap=300)
chunks = loader.load("path/to/document.pdf")
print(f"Created {len(chunks)} chunks")

# 2. Build vector index
vector_store = VectorStore()
vector_store.build(chunks)  # → Saves to ./faiss_index/

# 3. Initialize RAG chain
rag_chain = RAGChain(vector_store)

# 4. Query
result = rag_chain.query("What is the policy on X?")
print(result["answer"])
print(f"Confidence: {result['rag_confidence']}")
print(f"Latency: {result['latency_ms']}ms")
```

