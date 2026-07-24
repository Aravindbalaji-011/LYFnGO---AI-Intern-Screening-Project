"""Streamlit frontend for the RAG pipeline.

Talks to the FastAPI backend over HTTP only — it holds no pipeline logic of its
own, so the two can be deployed and scaled independently.

Run with:
    streamlit run frontend/streamlit_app.py
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = 180  # generous: a cold local model can take a while to answer

SUPPORTED_UPLOAD_TYPES = [
    "pdf",
    "png", "jpg", "jpeg", "bmp", "tiff", "tif", "webp", "gif",
    "txt", "md", "csv",
]

SOURCE_ICONS = {"url": "🔗", "pdf": "📄", "image": "🖼️", "text": "📝"}
SOURCE_LABELS = {"url": "Web page", "pdf": "PDF", "image": "Image (OCR)", "text": "Text"}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp", ".gif"}

st.set_page_config(
    page_title="Multi-Source RAG Pipeline",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- Styling -----------------------------------------------------------------

STYLES = """
<style>
  /* Chrome we don't need — this is an app, not a Streamlit demo. */
  #MainMenu, footer, header [data-testid="stStatusWidget"] { visibility: hidden; }
  .block-container { padding-top: 2.5rem; max-width: 1100px; }

  /* Typography */
  h1, h2, h3 { letter-spacing: -0.02em; }
  h1 { font-size: 1.9rem !important; font-weight: 650 !important; }
  h2 { font-size: 1.25rem !important; font-weight: 600 !important; }
  h3 { font-size: 1.0rem !important; font-weight: 600 !important; }

  /* Tabs: understated, not shouty */
  .stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem; border-bottom: 1px solid rgba(128,128,128,0.2);
  }
  .stTabs [data-baseweb="tab"] { height: 2.6rem; padding: 0 1rem; font-size: 0.92rem; }

  /* Source card */
  .src-card {
    border: 1px solid rgba(128,128,128,0.22);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
    background: rgba(128,128,128,0.04);
  }
  .src-head {
    display: flex; align-items: center; gap: 0.5rem;
    flex-wrap: wrap; margin-bottom: 0.5rem;
  }
  .src-rank {
    font-variant-numeric: tabular-nums; font-weight: 650; font-size: 0.8rem;
    opacity: 0.55; min-width: 1.5rem;
  }
  .src-name {
    font-size: 0.86rem; font-weight: 550;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    max-width: 46ch;
  }
  .src-meta { font-size: 0.75rem; opacity: 0.5; }
  .src-body {
    font-size: 0.84rem; line-height: 1.55; opacity: 0.82;
    border-left: 2px solid rgba(128,128,128,0.28); padding-left: 0.8rem;
    white-space: pre-wrap;
  }

  /* Score chip — colour encodes relevance so it reads at a glance. */
  .chip {
    font-size: 0.72rem; font-weight: 600; padding: 0.12rem 0.5rem;
    border-radius: 999px; font-variant-numeric: tabular-nums; white-space: nowrap;
  }
  .chip-high { background: rgba(34,197,94,0.16);  color: #22c55e; }
  .chip-mid  { background: rgba(234,179,8,0.16);  color: #eab308; }
  .chip-low  { background: rgba(148,163,184,0.16); color: #94a3b8; }

  /* Sidebar status line */
  .status { display: flex; align-items: center; gap: 0.5rem; font-size: 0.86rem; }
  .dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }
  .dot-ok   { background: #22c55e; box-shadow: 0 0 0 3px rgba(34,197,94,0.15); }
  .dot-warn { background: #eab308; box-shadow: 0 0 0 3px rgba(234,179,8,0.15); }

  /* Sidebar key/value rows */
  .kv {
    display: flex; justify-content: space-between;
    gap: 0.75rem; padding: 0.22rem 0; font-size: 0.82rem;
  }
  .kv-k { opacity: 0.55; flex: none; }
  .kv-v {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.76rem;
    text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }

  /* Document row */
  .doc-row { display: flex; align-items: baseline; gap: 0.5rem; }
  .doc-name {
    font-size: 0.88rem; font-weight: 500;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 60ch;
  }
  .doc-sub { font-size: 0.74rem; opacity: 0.45; font-family: ui-monospace, Menlo, monospace; }

  .empty {
    text-align: center; padding: 2.5rem 1rem; opacity: 0.55; font-size: 0.9rem;
    border: 1px dashed rgba(128,128,128,0.28); border-radius: 12px;
  }
</style>
"""


def score_chip(score: float) -> str:
    """Colour-coded similarity badge. Thresholds match the backend's notion of
    a strong (>=0.5), usable (>=0.3), and weak match."""
    variant = "chip-high" if score >= 0.5 else "chip-mid" if score >= 0.3 else "chip-low"
    return f'<span class="chip {variant}">{score:.3f}</span>'


def kv(key: str, value: str) -> str:
    return (
        f'<div class="kv"><span class="kv-k">{html.escape(key)}</span>'
        f'<span class="kv-v">{html.escape(str(value))}</span></div>'
    )


# --- API client --------------------------------------------------------------


def _parse_error(response: requests.Response) -> str:
    """Pull the API's structured error envelope into a readable line."""
    try:
        payload = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:300]}"

    message = payload.get("error") or payload.get("detail") or f"HTTP {response.status_code}"
    detail = payload.get("detail")
    return f"{message}\n\n{detail}" if detail and detail != message else str(message)


def api_call(
    method: str,
    path: str,
    *,
    json: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    timeout: int = REQUEST_TIMEOUT,
) -> tuple[bool, Any]:
    """Perform an API request. Returns (ok, payload_or_error_message)."""
    try:
        response = requests.request(
            method,
            f"{API_URL}{path}",
            json=json,
            data=data,
            files=files,
            timeout=timeout,
        )
    except requests.exceptions.ConnectionError:
        return False, (
            f"Cannot reach the backend at {API_URL}.\n\n"
            "Start it with `make api` (or `uvicorn app.main:app --reload`)."
        )
    except requests.exceptions.Timeout:
        return False, f"The request timed out after {timeout}s."
    except requests.exceptions.RequestException as exc:
        return False, f"Request failed: {exc}"

    if not response.ok:
        return False, _parse_error(response)

    try:
        return True, response.json()
    except ValueError:
        return False, "The backend returned a non-JSON response."


# --- Sidebar -----------------------------------------------------------------


def render_sidebar() -> int:
    """Render status + settings. Returns the chosen top_k."""
    with st.sidebar:
        st.markdown("### 🔍 RAG Pipeline")

        ok, health = api_call("GET", "/health", timeout=15)
        if not ok:
            st.error("Backend unreachable")
            st.caption(health)
            st.stop()

        healthy = health.get("status") == "ok"
        missing = health.get("missing_credential")

        st.markdown(
            f'<div class="status"><span class="dot {"dot-ok" if healthy else "dot-warn"}">'
            f'</span><span>{"All systems ready" if healthy else "Running degraded"}</span></div>',
            unsafe_allow_html=True,
        )

        if missing:
            st.warning(
                f"**{missing}** is not set — answering will fail.\n\n"
                "Get a free key at [build.nvidia.com](https://build.nvidia.com), or set "
                "`LLM_PROVIDER=huggingface` in `.env` to run locally with no key.",
                icon="⚠️",
            )

        llm = health.get("llm", {})
        milvus = health.get("milvus", {})
        embedding = health.get("embedding", {})

        st.divider()
        st.markdown(
            kv("Provider", llm.get("provider", "—"))
            + kv("Model", _shorten(llm.get("model", "—")))
            + kv("Embeddings", f"{embedding.get('dimension', '?')}-dim")
            + kv("Vector DB", f"Milvus ({milvus.get('mode', '?')})")
            + kv("Backend", API_URL.replace("http://", "")),
            unsafe_allow_html=True,
        )

        st.divider()
        left, right = st.columns(2)
        left.metric("Documents", milvus.get("documents", 0))
        right.metric("Chunks", milvus.get("total_chunks", 0))

        top_k = st.slider(
            "Passages retrieved",
            min_value=1,
            max_value=20,
            value=5,
            help="How many chunks are pulled from Milvus and given to the model as context.",
        )

        st.divider()
        if st.button("Clear all documents", use_container_width=True):
            cleared, message = api_call("DELETE", "/documents")
            if cleared:
                st.session_state.messages = []
                st.rerun()
            else:
                st.error(message)

        return top_k


def _shorten(model: str, limit: int = 26) -> str:
    """Keep the distinctive part of a long `org/model-name` identifier."""
    if len(model) <= limit:
        return model
    tail = model.split("/")[-1]
    return tail if len(tail) <= limit else tail[: limit - 1] + "…"


# --- Load tab ----------------------------------------------------------------


def render_load_result(result: dict[str, Any]) -> None:
    icon = SOURCE_ICONS.get(result.get("source_type", ""), "📁")
    label = SOURCE_LABELS.get(result.get("source_type", ""), "Source")

    st.success(f"{icon}  **{label}** indexed — {result.get('source', '')}", icon="✅")

    a, b, c = st.columns(3)
    a.metric("Chunks stored", result.get("chunks_created", 0))
    b.metric("Characters", f"{result.get('characters_extracted', 0):,}")
    c.metric("Time", f"{result.get('elapsed_ms', 0) / 1000:.1f}s")

    metadata = result.get("metadata") or {}
    if confidence := metadata.get("ocr_confidence"):
        st.caption(f"OCR confidence: {confidence}%")

    with st.expander("Details"):
        st.markdown(kv("Document ID", result.get("doc_id", "")), unsafe_allow_html=True)
        if metadata:
            st.json(metadata)


def render_load_tab() -> None:
    st.markdown("#### Add a source")
    st.caption("Text is extracted, split into overlapping chunks, embedded, and stored in Milvus.")

    kind = st.radio(
        "Source type",
        ["🔗 URL", "📎 File", "📝 Text"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if kind == "🔗 URL":
        url = st.text_input(
            "Web page URL",
            placeholder="https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
            label_visibility="collapsed",
        )
        st.caption(
            "Scraped with BeautifulSoup. Pages rendered entirely client-side by "
            "JavaScript will not yield text."
        )
        if st.button("Load URL", type="primary", disabled=not url):
            with st.spinner("Fetching and indexing…"):
                ok, result = api_call("POST", "/load", data={"url": url})
            render_load_result(result) if ok else st.error(result, icon="🚫")

    elif kind == "📎 File":
        uploaded = st.file_uploader(
            "Choose a file",
            type=SUPPORTED_UPLOAD_TYPES,
            label_visibility="collapsed",
            help="PDFs use pdfplumber; images go through Tesseract OCR.",
        )
        if uploaded is not None:
            note = " · will be read with OCR" if _is_image(uploaded.name) else ""
            st.caption(f"`{uploaded.name}` · {uploaded.size / 1024:,.0f} KB{note}")
        if st.button("Load file", type="primary", disabled=uploaded is None):
            with st.spinner("Extracting and indexing…"):
                ok, result = api_call(
                    "POST", "/load", files={"file": (uploaded.name, uploaded.getvalue())}
                )
            render_load_result(result) if ok else st.error(result, icon="🚫")

    else:
        pasted = st.text_area(
            "Text", height=200, placeholder="Paste any text to index…",
            label_visibility="collapsed",
        )
        if st.button("Load text", type="primary", disabled=not pasted.strip()):
            with st.spinner("Indexing…"):
                ok, result = api_call("POST", "/load", data={"text": pasted})
            render_load_result(result) if ok else st.error(result, icon="🚫")

    _render_document_list()


def _is_image(filename: str) -> bool:
    return Path(filename).suffix.lower() in IMAGE_SUFFIXES


def _render_document_list() -> None:
    ok, documents = api_call("GET", "/documents", timeout=20)
    if not ok:
        return

    st.divider()

    if not documents:
        st.markdown(
            '<div class="empty">No documents indexed yet.<br>'
            "Load a URL, PDF, or image above to get started.</div>",
            unsafe_allow_html=True,
        )
        return

    st.markdown(f"#### Indexed documents · {len(documents)}")

    for doc in documents:
        icon = SOURCE_ICONS.get(doc.get("source_type", ""), "📁")
        main, action = st.columns([8, 1])
        main.markdown(
            f'<div class="doc-row"><span>{icon}</span>'
            f'<span class="doc-name">{html.escape(doc.get("source", ""))}</span>'
            f'<span class="doc-sub">{doc.get("chunks", 0)} chunks</span></div>'
            f'<div class="doc-sub">{doc.get("doc_id", "")}</div>',
            unsafe_allow_html=True,
        )
        if action.button("Remove", key=f"del-{doc.get('doc_id')}", use_container_width=True):
            deleted, message = api_call("DELETE", f"/documents/{doc.get('doc_id')}")
            if deleted:
                st.rerun()
            else:
                st.error(message)


# --- Ask tab -----------------------------------------------------------------


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return

    with st.expander(f"Sources · {len(sources)} passage(s)"):
        for rank, source in enumerate(sources, start=1):
            icon = SOURCE_ICONS.get(source.get("source_type", ""), "📁")
            body = source.get("text", "").strip()
            excerpt = body[:420] + ("…" if len(body) > 420 else "")

            st.markdown(
                f'<div class="src-card">'
                f'  <div class="src-head">'
                f'    <span class="src-rank">{rank}</span>'
                f"    <span>{icon}</span>"
                f'    <span class="src-name">{html.escape(source.get("source", ""))}</span>'
                f'    {score_chip(source.get("score", 0.0))}'
                f'    <span class="src-meta">chunk {source.get("chunk_index", 0)}</span>'
                f"  </div>"
                f'  <div class="src-body">{html.escape(excerpt)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def render_ask_tab(top_k: int) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    ok, stats = api_call("GET", "/stats", timeout=15)
    has_documents = ok and stats.get("total_chunks", 0) > 0

    if not has_documents:
        st.markdown(
            '<div class="empty">Nothing indexed yet.<br>'
            'Add a source in the <b>Load data</b> tab, then ask about it here.</div>',
            unsafe_allow_html=True,
        )
        return

    if not st.session_state.messages:
        st.markdown("#### Ask about your documents")
        st.caption(
            "Answers come only from the passages retrieved out of what you loaded — "
            "every response shows its sources."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))
                if meta := message.get("meta"):
                    st.caption(meta)

    if question := st.chat_input("Ask something about your loaded documents…"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating…"):
                ok, result = api_call(
                    "POST", "/query", json={"query": question, "top_k": top_k}
                )

            if not ok:
                st.error(result, icon="🚫")
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"⚠️ {result}", "sources": []}
                )
                return

            answer = result.get("answer", "")
            sources = result.get("sources", [])
            meta = (
                f"{result.get('provider', '')} · {result.get('model', '')} · "
                f"{result.get('elapsed_ms', 0) / 1000:.1f}s"
            )

            st.markdown(answer)
            render_sources(sources)
            st.caption(meta)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources, "meta": meta}
            )


# --- Entry point -------------------------------------------------------------


def main() -> None:
    st.markdown(STYLES, unsafe_allow_html=True)

    top_k = render_sidebar()

    st.title("Multi-Source RAG Pipeline")
    st.caption(
        "Extract text from URLs, images, and PDFs → embed into Milvus → "
        "ask questions grounded in what you loaded."
    )

    load_tab, ask_tab = st.tabs(["Load data", "Ask questions"])
    with load_tab:
        render_load_tab()
    with ask_tab:
        render_ask_tab(top_k)


if __name__ == "__main__":
    main()
