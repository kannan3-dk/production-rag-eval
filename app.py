
import streamlit as st
from src.pipeline import RAGPipeline

st.set_page_config(
    page_title="Production Hybrid RAG + LLMOps",
    layout="wide"
)

st.title("Production Hybrid RAG System with Reranking & LLMOps")


@st.cache_resource
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


pipeline = load_pipeline()


with st.sidebar:
    st.header("Pipeline Controls")

    mode = st.selectbox(
        "Retrieval Ablation Mode",
        [
            "hybrid_rerank",
            "hybrid_no_rerank",
            "dense_only",
            "sparse_only"
        ],
        index=0
    )

    bypass_cache = st.checkbox(
        "Bypass Response Cache",
        value=False
    )

    st.markdown("---")

    st.caption(
        "Hardware Split: Qwen2.5-3B (4-bit) on RTX 2050 GPU | "
        "BGE-Small + BGE-Reranker on CPU"
    )


query = st.text_input(
    "Ask a question grounded in your document corpus:"
)


if st.button("Run Grounded Query", type="primary") and query.strip():

    with st.spinner(
        "Executing Hybrid Search -> Reranking -> Grounded Generation..."
    ):
        res = pipeline.query(
            query,
            mode=mode,
            bypass_cache=bypass_cache
        )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Cache Status",
        "HIT (<5ms)" if res["cache_hit"] else "MISS"
    )

    c2.metric(
        "Top Confidence",
        f"{res['max_confidence']:.2f}"
    )

    c3.metric(
        "Total Latency",
        f"{res['latency_ms']['total']} ms"
    )

    c4.metric(
        "Trace ID",
        res["trace_id"]
    )

    st.subheader("Answer")

    if res["refused"]:
        st.warning(res["answer"])
    else:
        st.success(res["answer"])

    st.subheader("Retrieved & Reranked Evidence Passages")

    for idx, chunk in enumerate(
        res["retrieved_chunks"],
        start=1
    ):
        with st.expander(
            f"#{idx} [{chunk['chunk_id']}] — "
            f"Score: {chunk['score']:.4f} "
            f"(Page {chunk['page']})"
        ):
            st.write(chunk["text"])
