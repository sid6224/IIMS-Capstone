# Enterprise Knowledge Assistant using RAG

IIM capstone project for Generative AI and Prompt Engineering.

## Project Objective

This project demonstrates a practical HR policy assistant using RAG and prompt-technique comparison for educational use.

Core goals:
- Query internal policy documents using RAG.
- Compare prompt techniques programmatically.
- Export metrics that can be copied into PPT.
- Keep detailed traces for educational walkthrough.

## What This App Demonstrates

- Internal knowledge retrieval (RAG) from PDF/DOCX/TXT/CSV/XLSX/PPTX/MD.
- Prompt techniques:
	- zero_shot
	- few_shot
	- chain_of_thought (educational reasoning summary only)
	- negative_prompting
	- structured_output
- Programmatic quality/efficiency metrics:
	- groundedness
	- citation_coverage
	- completeness
	- clarity
	- latency_ms
	- token usage (prompt/completion/total)
- Trace logs written to:
	- logs/trace.jsonl
	- logs/trace.csv

## Important Educational Note

The app shows a Reasoning Summary for teaching.
It does not expose hidden internal chain-of-thought and should not expose detailed reasoning traces in production systems.

## Architecture

### High-Level Data Flow

```text
				   ┌──────────────────────────────────────────────────────────┐
				   │                     User Entry Points                    │
				   │  Streamlit UI (app.py)  |  CLI (main.py)  |  test-script  │
				   └──────────────────────────────────────────────────────────┘
										 │
										 v
				   ┌──────────────────────────────────────────────────────────┐
				   │                  Document Ingestion Layer                │
				   │  DocumentLoader                                           │
				   │  - PDF: docling -> Markdown headers                       │
				   │  - DOCX/TXT/CSV/XLSX/PPTX loaders                         │
				   │  - Hybrid chunking:                                       │
				   │      MarkdownHeaderTextSplitter -> RecursiveCharacter...  │
				   │  - Chunk sizing: 1500 chars, 300 overlap                  │
				   └──────────────────────────────────────────────────────────┘
										 │
										 v
				   ┌──────────────────────────────────────────────────────────┐
				   │               Embeddings + Vector Retrieval               │
				   │  HuggingFaceEmbeddings                                    │
				   │  model: sentence-transformers/all-MiniLM-L6-v2             │
				   │  normalized embeddings on CPU                              │
				   │                                                          │
				   │  FAISS in-memory index                                     │
				   │  - build(chunks)                                           │
				   │  - similarity_search_with_relevance_scores(k=fetch_k)      │
				   │  - rerank + quality/topic penalties                        │
				   │  - confidence score used as RAG confidence                 │
				   └──────────────────────────────────────────────────────────┘
										 │
										 v
				   ┌──────────────────────────────────────────────────────────┐
				   │                 RAG Prompt / LLM Layer                   │
				   │  RAGChain (llm_chain.py)                                  │
				   │  - system prompt (prompts/system_prompt.txt)              │
				   │  - technique prompts: zero_shot / few_shot /              │
				   │    chain_of_thought / negative_prompting / structured    │
				   │  - context injection with low-confidence caution note     │
				   │  - answer generation via selected provider                │
				   │                                                          │
				   │  Groq API                                                 │
				   │  - ChatGroq(model=llama-3.1-8b-instant)                  │
				   └──────────────────────────────────────────────────────────┘
										 │
					 ┌───────────────────┼────────────────────┐
					 │                   │                    │
					 v                   v                    v
	   ┌──────────────────────┐  ┌──────────────────────┐  ┌──────────────────────┐
	   │ Groundedness Metric  │  │ Citation Coverage    │  │ Rubric Metrics       │
	   │ metrics.py           │  │ metrics.py           │  │ metrics.py           │
	   │ - claim extraction   │  │ - regex keyword scan │  │ - completeness       │
	   │ - NLI verification   │  │ - source/page/row    │  │ - clarity            │
	   │ - model:             │  │   mentions scaled 0-1│  │ - LLM-graded JSON    │
	   │   cross-encoder/     │  │                      │  │   with fallback parse│
	   │   nli-deberta-v3-base│  │                      │  │                      │
	   │ - groundedness =     │  │                      │  │                      │
	   │   supported/claims    │  │                      │  │                      │
	   └──────────────────────┘  └──────────────────────┘  └──────────────────────┘
					 │                   │                    │
					 └───────────────────┴────────────────────┘
										 │
										 v
				   ┌──────────────────────────────────────────────────────────┐
				   │                  Logging / Reporting Layer               │
				   │  tracing.py -> logs/trace.jsonl + logs/trace.csv         │
				   │  test-script.py -> evaluation CSV/JSON summaries         │
				   │  metrics exported for comparison / PPT                   │
				   └──────────────────────────────────────────────────────────┘
```

1. Document Loader (docling for PDF → Markdown with headers; loaders for DOCX/TXT/CSV/XLSX/PPTX)
2. Hybrid Chunking: MarkdownHeaderTextSplitter (section boundaries) → RecursiveCharacterTextSplitter (character ceiling 1500, overlap 300)
3. Embeddings (HuggingFace sentence-transformers/all-MiniLM-L6-v2)
4. FAISS Vector Index (in-memory)
5. RAG Retrieval with confidence scoring
6. Shared system prompt + technique-specific user prompt assembly
7. Response + metrics + trace logging

## Project Structure

```
app.py                  — Streamlit UI: upload, query, technique selector, compare-all, metrics table
document_loader.py      — Loads PDF/DOCX/TXT/CSV/XLSX/PPTX into chunks using hybrid splitting strategy
vector_store.py         — FAISS index builder and similarity search with confidence scores
llm_chain.py            — RAG query orchestrator: retrieval → prompt → LLM → metrics → token accounting
prompt_library.py       — Loads and renders technique-specific prompt templates from prompts/ folder
metrics.py              — Groundedness, citation coverage, completeness and clarity scorers
tracing.py              — Dual JSONL + CSV trace logger with numpy-safe serialization
main.py                 — CLI entry point for non-Streamlit use
util.py                 — Shared utility helpers

prompts/
	system_prompt.txt     — Shared role, guardrails and RAG-only context rules injected as SystemMessage for every call
  zero_shot.txt         — Minimal direct-answer prompt with no examples
  few_shot.txt          — Two worked examples demonstrating the expected answer pattern
  chain_of_thought.txt  — Step-by-step reasoning instructions with educational summary
  negative_prompting.txt — Strict prohibitions on fabrication and out-of-context claims
  structured_output.txt — Forces response as valid JSON schema

logs/
  trace.jsonl           — Full per-query trace log in JSON Lines format
  trace.csv             — Same traces in CSV for easy spreadsheet import
```

## Prerequisites

Install these first:

- Python 3.12
- pip (comes with Python)
- Git

Check your versions:

```bash
python3 --version
pip3 --version
git --version
```

## Quick Start (Reproducible)

### 1. Open terminal in project root

```bash
cd /path/to/RAG-Enterprise-Knowledge-Assistant
```

You should see files like `app.py`, `main.py`, `Requirement.TXT`, and `prompts/`.

### 2. Create virtual environment

Run this from the project root:

```bash
python3 -m venv .venv
```

### 3. Activate virtual environment

```bash
source .venv/bin/activate
```

After activation, your prompt should start with `(.venv)`.

### 4. Validate virtual environment before installing packages

Run these checks:

```bash
which python
which pip
python --version
pip --version
```

Expected:

- `which python` should end with `.venv/bin/python`
- `which pip` should end with `.venv/bin/pip`
- `python --version` should be 3.12

If these checks do not point to `.venv`, run this again and re-check:

```bash
source .venv/bin/activate
```

### 5. Install dependencies

Use the requirements file exactly as named in this repo:

```bash
pip install -r Requirement.TXT
```

### 6. Configure environment variables (`.env`)

Create a file named `.env` in the project root.

Get your API key from https://console.groq.com/ and paste it in `GROQ_API_KEY`.

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

Do not commit `.env` to Git.

### 7. Prepare an input document

Supported formats:

- `.pdf`
- `.docx`
- `.txt`
- `.csv`
- `.xlsx`
- `.pptx`
- `.md`

You can use `HR-Policy-Manual-2023.pdf` from this repo for first run.

## Run The App

### Streamlit UI

From project root with venv active:

```bash
python -m streamlit run app.py
```

Then open the URL shown in terminal (usually `http://localhost:8501`).

In the UI:

1. Upload document.
2. Click `Process Document`.
3. Ask a question.
4. Select prompt technique `zero_shot`.

## Verify Installation

Quick smoke check:

1. Start Streamlit.
2. Upload `HR-Policy-Manual-2023.pdf`.
3. Ask: `summarize all policies around housing for employees`.
4. Confirm you get:
	- answer text
	- technique metrics
	- trace log updates in `logs/trace.jsonl` and `logs/trace.csv`

## Troubleshooting

### `GROQ_API_KEY not set`

- Ensure `.env` exists in project root.
- Ensure key line is exactly `GROQ_API_KEY=...`.
- Restart Streamlit after changing `.env`.

### Very large project folder size

Most size is usually from `.venv` (ML dependencies like `torch`, `transformers`, `pyarrow`).
This is expected for this project.

### Slow first run

First run may download model artifacts and build FAISS embeddings; later runs are faster.

### Missing package errors

Reinstall in active venv:

```bash
pip install -r Requirement.TXT
```

## Demo Flow for Capstone

1. Upload an internal HR policy file.
2. Enter a question.
3. Pick one prompt technique or enable Compare all prompt techniques.
4. Review:
	- answer
	- metrics table
5. Download comparison CSV for PPT.
6. Show logs from logs/trace.jsonl and logs/trace.csv.

## Prompt Library

Reusable templates are stored in:
- prompts/zero_shot.txt
- prompts/few_shot.txt
- prompts/chain_of_thought.txt
- prompts/negative_prompting.txt
- prompts/structured_output.txt

## Known Constraints

- If internal context is not found, response will state: Information not found in internal knowledge base.
- RAG confidence is a retrieval relevance score between 0 and 1 and is reported alongside the response for comparison.
- When RAG confidence is low, a caution note is injected into the context so the model treats citations carefully.
- Token usage fields depend on provider metadata availability. The system/user prompt token split is a local estimate.
- docling is used for PDF loading; it preserves section headers as Markdown for structure-aware chunking.

## For reference:
### URL: https://www.iima.ac.in/sites/default/files/2023-01/HR%20Policy%20Manual%202023%20%288%29.pdf
