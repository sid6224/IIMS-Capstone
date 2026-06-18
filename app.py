import streamlit as st
from dotenv import load_dotenv
import pandas as pd

from document_loader import DocumentLoader
from vector_store import VectorStore
from llm_chain import RAGChain
from tracing import TraceLogger
from error_utils import user_friendly_error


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
st.warning(
    "Educational mode: Reasoning Summary is shown for learning. "
    "Do not expose detailed reasoning traces in production systems."
)


# -------------------------
# Session State
# -------------------------

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "history" not in st.session_state:
    st.session_state.history = []

if "results" not in st.session_state:
    st.session_state.results = []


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

compare_all = st.checkbox("Compare all prompt techniques", value=False)

if not compare_all:
    technique = st.selectbox(
        "Prompt technique",
        [
            "zero_shot",
            "few_shot",
            "chain_of_thought",
            "negative_prompting",
            "structured_output",
        ],
    )
else:
    technique = "zero_shot"  # default, but will be overridden by compare_all loop
    st.info("Compare mode: All 5 prompt techniques will be executed and compared.")


if uploaded_file:

    temp_path = f"./{uploaded_file.name}"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())


    if st.button("🚀 Process Document"):

        with st.spinner("Reading and creating embeddings..."):
            try:
                loader = DocumentLoader()
                chunks = loader.load(temp_path)

                vector_store = VectorStore()
                vector_store.build(chunks)

                st.session_state.rag_chain = RAGChain(vector_store)
            except Exception as exc:  # noqa: BLE001
                st.session_state.rag_chain = None
                st.error(user_friendly_error(exc, stage="document_processing"))
                st.stop()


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

        techniques = [
            "zero_shot",
            "few_shot",
            "chain_of_thought",
            "negative_prompting",
            "structured_output",
        ] if compare_all else [technique]

        logger = TraceLogger()
        run_results = []

        st.session_state.history.append(
            {
                "role": "human",
                "content": user_question
            }
        )


        with st.spinner("Thinking..."):

            for selected_technique in techniques:
                try:
                    result = st.session_state.rag_chain.query(
                        user_question,
                        st.session_state.history,
                        technique=selected_technique,
                    )
                    run_results.append(result)

                    token_usage = result.get("token_usage", {}) or {}
                    metrics = result.get("metrics", {}) or {}

                    logger.log({
                        "question": user_question,
                        "technique": result.get("technique", selected_technique),
                        "answer": result.get("answer", ""),
                        "rag_confidence": result.get("rag_confidence", 0.0),
                        "latency_ms": result.get("latency_ms", 0),
                        "prompt_tokens": token_usage.get("prompt_tokens", 0),
                        "system_prompt_tokens": token_usage.get("system_prompt_tokens", 0),
                        "user_prompt_tokens": token_usage.get("user_prompt_tokens", 0),
                        "completion_tokens": token_usage.get("completion_tokens", 0),
                        "total_tokens": token_usage.get("total_tokens", 0),
                        "groundedness": metrics.get("groundedness", 0.0),
                        "completeness": metrics.get("completeness", 0.0),
                        "clarity": metrics.get("clarity", 0.0),
                    })
                except Exception as exc:  # noqa: BLE001
                    friendly = user_friendly_error(exc, stage=f"query ({selected_technique})")
                    st.error(friendly)
                    logger.log({
                        "question": user_question,
                        "technique": selected_technique,
                        "answer": "",
                        "rag_confidence": 0.0,
                        "latency_ms": 0,
                        "prompt_tokens": 0,
                        "system_prompt_tokens": 0,
                        "user_prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "groundedness": 0.0,
                        "completeness": 0.0,
                        "clarity": 0.0,
                        "error": str(exc),
                        "error_friendly": friendly,
                    })

        if not run_results:
            st.warning("No successful responses were produced for this query.")
            st.session_state.results = []
            st.stop()

        st.session_state.results = run_results

        if not compare_all:
            st.session_state.history.append(
                {
                    "role": "assistant",
                    "content": run_results[0]["answer"]
                }
            )


    # Display chat

    for message in st.session_state.history:

        if message["role"] == "human":

            with st.chat_message("user"):
                st.write(message["content"])

        else:

            if compare_all:
                continue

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

    if st.session_state.results:
        st.divider()
        st.subheader("Prompt Technique Comparison")

        rows = []
        for item in st.session_state.results:
            with st.expander(f"{item['technique']} | latency {item['latency_ms']} ms"):
                st.write(item["answer"])
                st.write("Token Usage:", item["token_usage"])
                st.write("Metrics:", item["metrics"])

            rows.append({
                "technique": item["technique"],
                "latency_ms": item["latency_ms"],
                "system_prompt_tokens": item["token_usage"]["system_prompt_tokens"],
                "user_prompt_tokens": item["token_usage"]["user_prompt_tokens"],
                "prompt_tokens_total": item["token_usage"]["prompt_tokens"],
                "completion_tokens": item["token_usage"]["completion_tokens"],
                "total_tokens": item["token_usage"]["total_tokens"],
                "rag_confidence": item["rag_confidence"],
                "groundedness": item["metrics"]["groundedness"],
                "completeness": item["metrics"]["completeness"],
                "clarity": item["metrics"]["clarity"],
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download metrics for PPT (CSV)",
            data=csv_data,
            file_name="prompt_technique_comparison.csv",
            mime="text/csv",
        )

        with st.expander("How these calculations are done (Details)", expanded=False):
            st.markdown(
                """
                **Latency (ms)**
                - Measured as total elapsed time from start of query processing to final response assembly.
                - Includes retrieval, prompt creation, LLM response, and metric computation.

                **Token Usage (system/user prompt split + completion/total)**
                - Prompt tokens total comes from the LLM provider response metadata.
                - System prompt tokens are a fixed local estimate of the shared system prompt and stay the same across runs.
                - User prompt tokens are computed as prompt tokens total minus system prompt tokens.
                - Completion tokens are output tokens generated by the model.
                - Total tokens are the provider total, or prompt + completion when total is not provided.
                - The system/user split is an estimate for comparison clarity; the provider only reports total input tokens.

                **RAG Confidence**
                - Calculated as the average of top-k FAISS relevance scores returned by similarity search, then clamped to the 0-1 range.
                - It is a retrieval-quality signal showing how well retrieved chunks match the query in embedding space.
                - It is not a model-truth score and not a direct probability that the final answer is correct.

                **Groundedness**
                - Calculated with claim-support formula: groundedness = supported_claims / total_claims.
                  - The answer is decomposed into atomic factual claims. Each claim is verified against retrieved RAG chunks using Natural Language Inference (NLI).
                  - NLI uses a cross-encoder (`cross-encoder/nli-deberta-v3-base`) to compute entailment probability between claim and each chunk.
                  - A claim is supported if max entailment score across chunks ≥ 0.5 (standard NLI classification threshold).
                  - If total_claims is 0, groundedness is set to 0.0.
                  - This is deterministic: no LLM response parsing, no JSON failures, no false zeros due to verifier errors.

                **Completeness**
                - The LLM is asked to evaluate the answer and return a score from 0 to 1 for how fully the question was addressed.
                - The evaluator prompt explicitly instructs the model to return only a JSON object with no extra text.
                - If the model returns markdown-fenced JSON, the fences are stripped before parsing.
                - If JSON parsing still fails, a regex fallback extracts the number directly from prose.
                - A score of 0.0 only appears when all three layers fail to extract a number.

                **Clarity**
                - Same evaluation mechanism as Completeness, scored 0 to 1 for readability and structure of the answer.
                - Same 3-layer parsing: strict JSON → fence stripping → regex fallback.
                - A score of 0.0 only appears when all three layers fail to extract a number.
                """
            )