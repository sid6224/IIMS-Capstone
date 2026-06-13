import streamlit as st
import os
from dotenv import load_dotenv

from document_loader import DocumentLoader
from vector_store import VectorStore
from llm_chain import RAGChain


load_dotenv()


# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="🎓",
    layout="wide"
)


st.title("🎓 Enterprise Knowledge Assistant")
st.caption("RAG + FAISS + Groq/Ollama + LangChain")


# -------------------------
# Session State
# -------------------------

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "history" not in st.session_state:
    st.session_state.history = []


# -------------------------
# Upload Document
# -------------------------

uploaded_file = st.file_uploader(
    "Upload your knowledge document",
    type=[
        "pdf",
        "docx",
        "txt",
        "csv",
        "xlsx",
        "pptx",
        "md"
    ]
)


if uploaded_file:

    temp_path = f"./{uploaded_file.name}"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())


    if st.button("🚀 Process Document"):

        with st.spinner("Reading and creating embeddings..."):

            loader = DocumentLoader()

            chunks = loader.load(temp_path)


            vector_store = VectorStore()

            vector_store.build(chunks)


            st.session_state.rag_chain = RAGChain(
                vector_store
            )


        st.success(
            f"Document processed successfully. {len(chunks)} chunks created."
        )


# -------------------------
# Chat Interface
# -------------------------

if st.session_state.rag_chain:

    st.divider()

    st.subheader("Ask questions")


    user_question = st.chat_input(
        "Ask something about your document..."
    )


    if user_question:

        st.session_state.history.append(
            {
                "role": "human",
                "content": user_question
            }
        )


        with st.spinner("Thinking..."):

            result = st.session_state.rag_chain.query(
                user_question,
                st.session_state.history
            )


        answer = result["answer"]


        st.session_state.history.append(
            {
                "role": "assistant",
                "content": answer
            }
        )


    # Display chat

    for message in st.session_state.history:

        if message["role"] == "human":

            with st.chat_message("user"):
                st.write(message["content"])

        else:

            with st.chat_message("assistant"):
                st.write(message["content"])


                st.markdown(
                    "### 📚 Evidence"
                )


                docs = st.session_state.rag_chain.vector_store.similarity_search(
                    message["content"],
                    k=2
                )


                for doc in docs:

                    st.info(
                        doc.page_content[:300]
                    )