"""Streamlit interface for the document retrieval API."""

import hashlib
import os
import time
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st


API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Knowledge Workspace",
    page_icon="📚",
    layout="wide",
)


class ApiError(Exception):
    pass


def api_request(method, endpoint, api_key, **kwargs):
    headers = {"x-api-key": api_key}
    try:
        response = httpx.request(
            method, f"{API_URL}{endpoint}", headers=headers,
            timeout=180.0, **kwargs,
        )
    except httpx.RequestError as error:
        raise ApiError("Cannot reach the backend. Check that FastAPI is running.") from error

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        if not isinstance(detail, str):
            detail = "Check the request and server logs."
        raise ApiError(f"HTTP {response.status_code}: {detail}")

    return response.json()


def reset_session():
    for key in list(st.session_state):
        del st.session_state[key]
    st.rerun()


def sign_in():
    st.title("Knowledge Workspace")
    st.write("Search internal documents, inspect evidence and compare retrieval methods.")
    st.caption("Local development workspace · API-key authentication")
    left, right = st.columns([2, 1])
    with left:
        with st.form("login"):
            key = st.text_input("Workspace API key", type="password")
            submitted = st.form_submit_button("Connect to workspace", type="primary", use_container_width=True)
        if submitted:
            try:
                profile = api_request("GET", "/workspace/session", key)
            except ApiError as error:
                st.error(str(error))
            else:
                st.session_state.api_key = key
                st.session_state.profile = profile
                st.session_state.messages = []
                st.rerun()
    with right:
        st.subheader("Workspace access")
        st.write("Your API key determines which tenant and document roles you can access.")
        st.caption("The included regulatory examples are fictional and are not financial advice.")


def format_latency(value):
    return f"{value:,.0f} ms" if value is not None else "Not reported"


def render_answer(result, latency):
    status = result.get("status")
    claims = result.get("claims", [])
    sources = result.get("sources", {})

    if status == "insufficient_evidence":
        st.warning("Insufficient evidence to return an answer.")
    elif status == "retrieved_evidence_only":
        st.info("Evidence-only mode. No generated answer was produced.")
    elif status == "generation_unavailable":
        st.warning("Gemini is unavailable. Showing retrieved evidence instead.")
    elif status == "unverified_answer":
        st.warning("Citation IDs checked. Factual support has not been independently verified.")
    else:
        st.warning("The backend returned an unrecognized response status.")

    cited_ids = {
        source_id for claim in claims for source_id in claim["citations"]
    }

    # Display untrusted document and model output as plain text.
    for claim in claims:
        st.text(claim["text"])
        st.text("Citations: " + ", ".join(claim["citations"]))

    retrieved_count = result.get("retrieved_count")
    if retrieved_count is not None:
        st.caption(f"Retrieved blocks: {retrieved_count} · Cited blocks: {len(cited_ids)}")
    else:
        st.caption(f"Cited blocks: {len(cited_ids)}")

    first, second, third = st.columns(3)
    first.metric("Retrieval", format_latency(result.get("retrieval_ms")))
    second.metric("Generation", format_latency(result.get("generation_ms")))
    third.metric("End-to-end", format_latency(latency))

    if sources:
        show_evidence = status in {
            "retrieved_evidence_only", "generation_unavailable", "insufficient_evidence"
        }
        with st.expander(f"Inspect returned evidence ({len(sources)} blocks)", expanded=show_evidence):
            for source_id, source in sources.items():
                label = "Cited" if source_id in cited_ids else "Not cited"
                st.text(f"{source_id} | {source['title']} | {label}")
                st.text(f"Page: {source.get('page') or 'Not available'} | Issued: {source.get('issued')}")
                st.text(f"Section: {source.get('section') or 'Not available'}")
                if source.get("supersedes"):
                    st.text(f"Replaces: {source['supersedes']}")
                st.text(f"Origin: {source.get('source')}")
                st.code(source["text"], language=None, wrap_lines=True)
                st.divider()

    config = result.get("retrieval_config")
    usage = result.get("usage") or {}

    if config or result.get("model") or usage:
        with st.expander("Request details"):
            if config:
                st.text(f"Retrieval mode: {config['mode']}")
                st.text(f"Chunking: {config['strategy']}")
                st.text(f"Embedding: {config['model']}")
                st.text(f"Reranker: {config.get('reranker') or 'Disabled'}")
                threshold = config.get("min_reranker_score")
                st.text(f"Relevance threshold: {threshold if threshold is not None else 'Disabled'}")

            if result.get("model"):
                st.text(f"Generation model: {result['model']}")

            if usage:
                st.text(f"LLM tokens: {usage.get('total_tokens', 'Not reported')}")

            st.caption("Retrieval includes document permission filtering. End-to-end time includes the API request.")


def chat_page(key, profile):
    st.title("Ask your documents")
    st.caption("Every question is searched independently against your authorized knowledge base.")

    with st.expander("Search filters and retrieval settings"):
        left, right = st.columns(2)
        with left:
            as_of = st.date_input("Reference date", value=date.today())
            regulator = st.text_input("Issuer / regulator", placeholder="All issuers")
            historical = st.checkbox("Include superseded versions")
        with right:
            st.caption("Server configuration")
            st.text("Top 5 source blocks")
            st.caption("The active mode and chunking strategy are shown in each response.")
            st.text(f"Embedding: {profile['embedding_model']}")
            st.text(f"Reranker: {profile['reranker'] or 'Disabled'}")
            st.text(f"LLM: {'Enabled' if profile['llm_enabled'] else 'Evidence only'}")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    if not st.session_state.messages:
        st.info("Ask a question about an indexed document. For the fictional demo, try a settlement incident reporting question.")

    for message in st.session_state.messages:
        with st.chat_message("user"):
            st.text(message["question"])
            st.text(f"As of {message['as_of']} · Issuer: {message['regulator'] or 'All'} · Historical: {message['historical']}")
        with st.chat_message("assistant"):
            render_answer(message["result"], message["latency"])

    question = st.chat_input("Ask a question about your documents", max_chars=2000)
    if not question:
        return

    payload = {
        "question": question.strip(),
        "as_of": as_of.isoformat(),
        "regulator": regulator.strip() or None,
        "historical": historical,
    }
    if not payload["question"]:
        st.warning("Enter a question first.")
        return

    start = time.perf_counter()
    try:
        with st.spinner("Searching authorized documents..."):
            result = api_request("POST", "/query", key, json=payload)
    except ApiError as error:
        st.error(str(error))
        return

    st.session_state.messages.append({
        **payload, "result": result,
        "latency": (time.perf_counter() - start) * 1000,
    })
    st.rerun()


def documents_page(key, profile):
    st.title("Knowledge base")
    st.caption("Documents available to your tenant and role, including historical versions.")
    try:
        documents = api_request("GET", "/workspace/documents", key)
    except ApiError as error:
        st.error(str(error))
        return

    current = sum(doc["status"] == "Current" for doc in documents)
    first, second, third = st.columns(3)
    first.metric("Visible documents", len(documents))
    second.metric("Current versions", current)
    third.metric("Source blocks", sum(doc["blocks"] for doc in documents))

    search = st.text_input("Search by title, issuer or document ID")
    visible = [doc for doc in documents if search.lower() in
               f"{doc['title']} {doc['regulator']} {doc['id']}".lower()]
    if visible:
        frame = pd.DataFrame(visible)
        st.dataframe(frame[["title", "regulator", "issued", "status", "blocks", "id", "source"]],
                     hide_index=True, use_container_width=True)
    else:
        st.info("No matching documents.")

    if not profile["can_upload"]:
        return

    uploads = {doc["id"]: doc["title"] for doc in documents
               if doc["id"].startswith("UPLOAD-") and doc["source"].startswith("upload://")}
    if uploads:
        with st.expander("Remove an uploaded document"):
            selected = st.selectbox("Document", list(uploads), format_func=lambda value: f"{uploads[value]} ({value[-8:]})")
            confirmed = st.checkbox("I understand that the stored blocks will be deleted")
            if st.button("Delete document", disabled=not confirmed):
                try:
                    api_request("DELETE", f"/workspace/documents/{selected}", key)
                except ApiError as error:
                    st.error(str(error))
                else:
                    # Previously displayed evidence should not remain in this session.
                    st.session_state.messages = []
                    st.session_state.notice = "Uploaded document deleted."
                    st.rerun()


def upload_page(key, profile):
    st.title("Upload documents")
    st.caption("Extract content, review the source blocks, then add the document to your workspace.")
    if not profile["can_upload"]:
        st.info("Only an admin API key can upload documents.")
        return

    uploaded = st.file_uploader("Select a document", type=["txt", "csv", "pdf"],
                                help="5 MB maximum. PDF extraction requires Docling on the backend.")
    file_hash = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded is not None else None
    if st.button("Extract content", type="primary", disabled=uploaded is None):
        st.session_state.pop("draft", None)
        try:
            with st.spinner("Extracting document content..."):
                st.session_state.draft = api_request(
                    "POST", "/workspace/preview", key,
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                )
                st.session_state.draft["file_hash"] = file_hash
        except ApiError as error:
            st.error(str(error))

    draft = st.session_state.get("draft")
    if not draft:
        return
    if uploaded is None or uploaded.name != draft["filename"] or file_hash != draft["file_hash"]:
        st.warning("Extract the selected file before continuing.")
        return

    st.subheader("Review extracted content")
    st.text(draft["filename"])
    st.caption(f"{len(draft['blocks'])} extracted blocks. Check all blocks and page references before indexing.")
    block = st.selectbox("Source block", draft["blocks"], format_func=lambda item: f"{item['id']} | {item['kind']} | page {item.get('page') or 'N/A'}")
    st.code(block["text"], language=None, wrap_lines=True)

    with st.form("document_metadata"):
        title = st.text_input("Document title", value=Path(draft["filename"]).stem)
        issuer = st.text_input("Issuer / organization", placeholder="Company name, RBI, SEBI, etc.")
        issued = st.date_input("Issue date", value=date.today(), max_value=date.today())
        access = st.radio("Document access", ["admin", "all"], format_func=lambda item: "Admins only" if item == "admin" else "All roles in this tenant")
        reviewed = st.checkbox("I reviewed the extracted blocks and source information")
        submit = st.form_submit_button("Add to knowledge base", type="primary")

    if submit:
        if not title.strip() or not issuer.strip() or not reviewed:
            st.warning("Enter the title and issuer, and confirm the review.")
            return
        body = {"filename": draft["filename"], "title": title, "regulator": issuer,
                "issued": issued.isoformat(), "access": access, "blocks": draft["blocks"]}
        try:
            result = api_request("POST", "/workspace/documents", key, json=body)
        except ApiError as error:
            st.error(str(error))
        else:
            st.session_state.pop("draft", None)
            st.session_state.notice = f"Document {result['status']} · {result['blocks']} blocks."
            st.rerun()


def evaluation_page(key):
    st.title("Retrieval evaluation")
    st.caption("Compare ranking methods using saved benchmark results.")

    reports = {
        "Hash-based baseline": "smoke",
        "Semantic retrieval": "neural",
        "Semantic retrieval and reranking": "reranked",
    }
    selected = st.selectbox("Benchmark report", list(reports), index=2)
    benchmark = reports[selected]

    try:
        report = api_request(
            "GET", "/workspace/evaluation", key,
            params={"benchmark": benchmark},
        )
    except ApiError as error:
        st.error(str(error))
        return

    if report.get("benchmark") != benchmark:
        st.warning("The backend did not confirm the selected report. Check the evaluation endpoint.")
        return

    st.warning(
        "Fictional development benchmark, not a held-out evaluation. "
        "Retrieval metrics do not measure answer correctness."
    )
    st.caption(
        "Reports were recorded in separate runs. The reranked report includes "
        "embedding caching; the semantic-only report predates it."
    )

    k = report["k"]
    recall, mrr, ndcg = f"Recall@{k}", f"MRR@{k}", f"nDCG@{k}"
    rows = []

    for result in report["results"]:
        config = result["config"]
        name = f"{config['mode']} / {config['strategy']}"
        if config.get("reranker"):
            name += " / reranked"

        rows.append({
            "Configuration": name,
            "Encoder": config.get("model", "Not recorded") if config["mode"] != "bm25" else "Not used",
            "Reranker": config.get("reranker") or "Disabled",
            "Answerable": result["answerable"],
            recall: result["recall_at_k"],
            mrr: result["mrr_at_k"],
            ndcg: result["ndcg_at_k"],
            "Table recall": result.get("table_recall"),
            "Multi-hop recall": result.get("multi_hop_recall"),
            "Warm-up (ms)": result.get("warmup_ms"),
            "Mean (ms)": result.get("mean_ms"),
            "P50 (ms)": result.get("p50_ms"),
            "P95 (ms)": result.get("p95_ms"),
            "Unanswerable": result.get("unanswerable"),
            "Unanswerable with hits": result.get("unanswerable_with_hits"),
            "Retrieval abstention rate": result.get("unanswerable_abstention_rate"),
        })

    if not rows:
        st.info("The report contains no results.")
        return

    frame = pd.DataFrame(rows)
    first, second, third = st.columns(3)
    first.metric("Configurations", len(frame))
    second.metric("Answerable questions", int(frame["Answerable"].max()))
    best_recall = frame[recall].max()
    third.metric(f"Best {recall}", f"{best_recall:.1%}" if pd.notna(best_recall) else "N/A")

    chart_data = frame.set_index("Configuration")

    st.subheader("Ranking quality")
    ranking_metric = st.selectbox("Ranking metric", [recall, mrr, ndcg])
    st.bar_chart(chart_data[[ranking_metric]])
    st.caption("Ranking metrics range from 0 to 1. Higher is better.")

    st.subheader("Retrieval latency")
    latency_columns = [
        column for column in ["Mean (ms)", "P50 (ms)", "P95 (ms)"]
        if frame[column].notna().any()
    ]
    if latency_columns:
        latency_metric = st.selectbox(
            "Latency metric", latency_columns, index=len(latency_columns) - 1
        )
        st.bar_chart(chart_data[[latency_metric]])
        st.caption("Retrieval latency in milliseconds. Lower is better.")
    else:
        st.info("Latency measurements are not available for this report.")

    st.subheader("Unanswerable questions")
    st.bar_chart(chart_data[["Unanswerable with hits"]])
    st.caption(
        "Questions that returned evidence despite having no labeled answer. "
        "This measures retrieval behavior, not LLM abstention."
    )

    st.subheader("Experiment results")
    st.dataframe(frame.round(4), hide_index=True, use_container_width=True)
    st.download_button(
        "Download aggregate results (CSV)",
        frame.to_csv(index=False),
        file_name=f"{benchmark}_evaluation.csv",
        mime="text/csv",
    )
    st.caption("Results describe the selected benchmark, not the active chat configuration.")


def main():
    if "api_key" not in st.session_state:
        sign_in()
        return

    key = st.session_state.api_key
    # Check access again on reruns rather than trusting a stored role indefinitely.
    try:
        profile = api_request("GET", "/workspace/session", key)
    except ApiError as error:
        st.error(str(error))
        if st.button("Disconnect"):
            reset_session()
        return
    if profile != st.session_state.profile:
        reset_session()

    with st.sidebar:
        st.title("Knowledge Workspace")
        st.caption("Enterprise document retrieval")
        st.divider()
        st.text(f"Tenant: {profile['tenant']}")
        st.text(f"Role: {profile['role']}")
        st.caption("Connected · local API-key demo")
        page = st.radio("Workspace", ["AI chat", "Knowledge base", "Upload documents", "Evaluation"], label_visibility="collapsed")
        st.divider()
        if st.button("Sign out", use_container_width=True):
            reset_session()

    notice = st.session_state.pop("notice", None)
    if notice:
        st.success(notice)

    if page == "AI chat":
        chat_page(key, profile)
    elif page == "Knowledge base":
        documents_page(key, profile)
    elif page == "Upload documents":
        upload_page(key, profile)
    else:
        evaluation_page(key)


if __name__ == "__main__":
    main()




