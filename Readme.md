# 🎓 Enterprise Knowledge Assistant using RAG

IIM Capstone Project - Generative AI

## Overview

A Retrieval Augmented Generation (RAG) based enterprise knowledge assistant.

The system:
- Accepts PDF/DOCX/TXT/CSV/XLSX documents
- Extracts and chunks information
- Creates embeddings locally
- Stores vectors in FAISS
- Uses LLM for grounded answers
- Provides evidence-based responses

## Architecture

Document
↓
Document Loader
↓
Text Splitter
↓
HuggingFace Embeddings
↓
FAISS Vector Database
↓
Retriever
↓
Ollama / Groq LLM
↓
Answer + Evidence


## Tech Stack

- Python
- LangChain
- FAISS
- Sentence Transformers
- Ollama / Groq
- Streamlit


## Run locally

Install:

```bash
pip install -r Requirement.TXT
Create .env

LLM_PROVIDER=groq
GROQ_API_KEY=your_key

Run CLI:python main.py
Run Streamlit:streamlit run app.py

Features

✅ Multi-document support
✅ Semantic search
✅ Conversation memory
✅ Evidence citation
✅ Local embeddings
✅ Enterprise style answers
