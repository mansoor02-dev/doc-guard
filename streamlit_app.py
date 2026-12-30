import html
import json
import mimetypes
import os
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import streamlit as st


API_URL = os.environ.get("DOCGUARD_API_URL", "http://localhost:8000").rstrip("/")
PROVIDER_LABELS = {"Gemini": "gemini", "OpenRouter": "openrouter"}
STAGES = {
    "queued": ("Queued for processing", 5),
    "recovering": ("Resuming processing", 10),
    "deduplicating": ("Checking document version", 15),
    "parsing": ("Reading document", 30),
    "chunking": ("Preparing document passages", 50),
    "embedding": ("Creating search index", 75),
    "indexing": ("Saving to DocGuard", 90),
    "done": ("Processing complete", 100),
}


class ApiError(Exception):
    pass


def _request(
    path: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    method: str | None = None,
) -> bytes:
    request = urllib.request.Request(
        f"{API_URL}{path}",
        data=data,
        headers=headers or {},
        method=method or ("POST" if data is not None else "GET"),
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        message = error.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(message)
            message = str(payload.get("detail", message))
        except (json.JSONDecodeError, AttributeError):
            pass
        raise ApiError(f"API returned {error.code}: {message}") from error
    except urllib.error.URLError as error:
        raise ApiError(f"Could not connect to DocGuard API at {API_URL}: {error.reason}") from error


def _api_json(path: str, *, data: bytes | None = None, headers: dict[str, str] | None = None) -> Any:
    try:
        return json.loads(_request(path, data=data, headers=headers))
    except json.JSONDecodeError as error:
        raise ApiError("DocGuard API returned an invalid response.") from error


def list_documents() -> list[dict[str, Any]]:
    documents = _api_json("/documents")
    if not isinstance(documents, list):
        raise ApiError("DocGuard API returned an invalid documents list.")
    return documents


def delete_document(document_id: str) -> None:
    _request(f"/documents/{document_id}", method="DELETE")


def upload_document(name: str, content: bytes) -> str:
    boundary = f"DocGuard-{uuid4().hex}"
    safe_name = name.replace("\\", "_").replace('"', '\\"').replace("\r", "").replace("\n", "")
    media_type = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
        f"Content-Type: {media_type}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("ascii")
    response = _api_json(
        "/documents",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    job_id = response.get("job_id") if isinstance(response, dict) else None
    if not job_id:
        raise ApiError("DocGuard API did not return an upload job ID.")
    return str(job_id)


def ingestion_events(job_id: str) -> Iterator[tuple[str, str | None]]:
    request = urllib.request.Request(f"{API_URL}/jobs/{job_id}/events")
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            event_name = "message"
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    yield event_name, line[5:].strip()
                    event_name = "message"
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise ApiError(f"Could not track upload (API returned {error.code}): {detail}") from error
    except urllib.error.URLError as error:
        raise ApiError(f"Could not track upload: {error.reason}") from error


def ask(question: str, provider: str) -> dict[str, Any]:
    body = json.dumps({"question": question, "provider": provider}).encode("utf-8")
    response = _api_json(
        "/ask",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    if not isinstance(response, dict) or "answer" not in response:
        raise ApiError("DocGuard API returned an invalid answer.")
    return response


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    st.markdown("**Sources**")
    for citation in citations:
        document = _escape(citation.get("document", "Document"))
        version = _escape(citation.get("version", "—"))
        page = _escape(citation.get("page") or "—")
        passage = _escape(citation.get("text", ""))
        with st.expander(f"{document} · v{version} · page {page}"):
            st.markdown(passage)


def _render_chat() -> None:
    for turn in st.session_state.conversation:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            result = turn["result"]
            if result.get("abstained"):
                st.info("I couldn’t find enough information in the indexed documents to answer that.")
                st.markdown(result["answer"])
            else:
                if result.get("conflict"):
                    st.warning("Conflicting information was found across the cited documents.")
                st.markdown(result["answer"])
            _render_citations(result.get("citations", []))


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root { --ink:#17243a; --muted:#758198; --blue:#2563eb; --line:#e6eaf0; }
        .stApp { background:#f7f9fc; color:var(--ink); }
        [data-testid="stSidebar"] { width:min(30vw, 360px) !important; min-width:260px;
          background:#fff; border-right:1px solid var(--line); }
        [data-testid="stSidebar"] > div:first-child { padding-top:1.6rem; }
        .block-container { max-width:1100px; padding-top:2.4rem; padding-bottom:7rem; }
        .brand { color:var(--ink); font-size:1.32rem; font-weight:750; letter-spacing:-.04em; }
        .brand-mark { display:inline-grid; place-items:center; width:30px; height:30px;
          margin-right:9px; color:white; background:var(--blue); border-radius:9px; }
        .eyebrow { color:var(--blue); font-size:.75rem; font-weight:700; letter-spacing:.12em;
          text-transform:uppercase; }
        .hero-title { margin:.25rem 0 0; color:var(--ink); font-size:2.25rem;
          font-weight:750; letter-spacing:-.055em; }
        .hero-subtitle { margin:.25rem 0 1.5rem; color:var(--muted); font-size:1rem; }
        .doc-note { padding:.8rem 1rem; margin:.8rem 0; color:#65728a; font-size:.86rem;
          background:#fff; border:1px solid var(--line); border-radius:12px; }
        [data-testid="stChatMessage"] { border:1px solid var(--line); border-radius:16px;
          background:white; padding:1rem 1.15rem; }
        [data-testid="stChatInput"] { border-color:#cdd8ea; border-radius:15px; }
        [data-testid="stChatInput"]:focus-within { border-color:var(--blue); }
        [data-testid="stExpander"] { border-color:var(--line); border-radius:11px; }
        [data-testid="stFileUploader"] { padding:.5rem 0; }
        [data-testid="stSidebar"] [data-testid="stButton"] button {
          color:#fff; background:#f28b29; border:0; border-radius:11px; font-weight:650; }
        [data-testid="stSidebar"] [data-testid="stButton"] button:hover { background:#df7615; }
        @media (max-width: 700px) {
          .block-container { padding:1.2rem 1rem 6rem; }
          .hero-title { font-size:1.8rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="DocGuard · Document Q&A", page_icon="🛡️", layout="wide")
    _inject_styles()
    st.session_state.setdefault("conversation", [])
    st.session_state.setdefault("upload_key", 0)
    st.session_state.setdefault("delete_confirmation_id", None)

    with st.sidebar:
        st.markdown(
            '<div class="brand"><span class="brand-mark">D</span>DocGuard</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        st.subheader("Documents")
        upload_feedback = st.session_state.pop("upload_feedback", None)
        if upload_feedback:
            st.success(upload_feedback)
        delete_feedback = st.session_state.pop("delete_feedback", None)
        if delete_feedback:
            feedback_type, feedback_message = delete_feedback
            if feedback_type == "success":
                st.success(feedback_message)
            else:
                st.error(feedback_message)
        try:
            documents = list_documents()
            if documents:
                labels = {
                    document["id"]: (
                        f'{document["name"]}  ·  v{document["version"]}  ·  Ready'
                    )
                    for document in documents
                }
                if st.session_state.get("selected_document") not in labels:
                    st.session_state["selected_document"] = next(iter(labels))
                selected_id = st.radio(
                    "Select a document",
                    options=list(labels),
                    format_func=labels.__getitem__,
                    label_visibility="collapsed",
                    key="selected_document",
                )
                st.caption(f"{len(documents)} indexed document{'s' if len(documents) != 1 else ''}")
            else:
                selected_id = None
                st.info("No documents yet. Upload a PDF, Markdown, or TXT file to get started.")
        except ApiError as error:
            documents = []
            selected_id = None
            st.error(str(error))

        if st.session_state.delete_confirmation_id != selected_id:
            st.session_state.delete_confirmation_id = None
        if selected_id is not None:
            selected_document = next(
                (document for document in documents if document["id"] == selected_id),
                None,
            )
            if selected_document and st.button(
                "Delete selected document",
                use_container_width=True,
                key="delete_selected_document",
            ):
                st.session_state.delete_confirmation_id = selected_id
            if (
                selected_document
                and st.session_state.delete_confirmation_id == selected_id
            ):
                st.warning(f"Delete {selected_document['name']}? This cannot be undone.")
                confirm_column, cancel_column = st.columns(2)
                if confirm_column.button("Confirm delete", key="confirm_delete_document"):
                    try:
                        delete_document(selected_id)
                        st.session_state.delete_feedback = (
                            "success",
                            f"{selected_document['name']} was deleted.",
                        )
                    except ApiError as error:
                        st.session_state.delete_feedback = ("error", str(error))
                    st.session_state.delete_confirmation_id = None
                    st.rerun()
                if cancel_column.button("Cancel", key="cancel_delete_document"):
                    st.session_state.delete_confirmation_id = None
                    st.rerun()

        st.divider()
        provider_label = st.selectbox(
            "Answer provider",
            options=list(PROVIDER_LABELS),
            key="answer_provider",
        )
        provider = PROVIDER_LABELS[provider_label]
        st.caption("Choose Gemini or OpenRouter for answers.")

        st.divider()
        st.caption("Upload a document")
        uploaded_file = st.file_uploader(
            "Choose a PDF, Markdown, or TXT file",
            type=["pdf", "md", "txt"],
            label_visibility="collapsed",
            key=f"upload_{st.session_state.upload_key}",
        )
        if st.button("Upload document +", use_container_width=True, type="primary"):
            if uploaded_file is None:
                st.warning("Choose a PDF, Markdown, or TXT file first.")
            else:
                progress = st.progress(0, text="Sending document to DocGuard…")
                try:
                    documents_before_upload = list_documents()
                    previous_document = next(
                        (
                            document
                            for document in documents_before_upload
                            if document["name"] == uploaded_file.name
                        ),
                        None,
                    )
                    job_id = upload_document(uploaded_file.name, uploaded_file.getvalue())
                    last_stage = ""
                    percentage = 0
                    completed = False
                    for event, data in ingestion_events(job_id):
                        if event == "ingestion-error":
                            try:
                                detail = json.loads(data or "{}").get("error", "Ingestion failed.")
                            except json.JSONDecodeError:
                                detail = "Ingestion failed."
                            raise ApiError(str(detail))
                        if data and data != last_stage:
                            last_stage = data
                            label, percentage = STAGES.get(
                                data,
                                (data.replace("_", " ").capitalize(), min(percentage + 5, 95)),
                            )
                            progress.progress(percentage, text=label)
                            completed = data == "done"
                    if not completed:
                        raise ApiError("The upload progress stream ended before processing completed.")
                    documents_after_upload = list_documents()
                    uploaded_document = next(
                        (
                            document
                            for document in documents_after_upload
                            if document["name"] == uploaded_file.name
                        ),
                        None,
                    )
                    if uploaded_document is None:
                        raise ApiError("The processed document was not found in the document list.")
                    progress.progress(100, text="Document is ready.")
                    if previous_document is None:
                        feedback = f"Added as v{uploaded_document['version']}"
                    elif uploaded_document["version"] == previous_document["version"]:
                        feedback = f"No changes, still v{uploaded_document['version']}"
                    else:
                        feedback = f"Updated to v{uploaded_document['version']}"
                    st.session_state.upload_feedback = feedback
                    st.session_state.upload_key += 1
                    st.rerun()
                except ApiError as error:
                    progress.empty()
                    st.error(f"Could not process {uploaded_file.name}: {error}")

    st.markdown('<div class="eyebrow">Grounded answers from your files</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">DocGuard</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Ask a question and get a clear answer, backed by document citations.</p>',
        unsafe_allow_html=True,
    )

    if selected_id is not None:
        selected_document = next((doc for doc in documents if doc["id"] == selected_id), None)
        if selected_document:
            st.markdown(
                f'<div class="doc-note">Selected document: <strong>{_escape(selected_document["name"])}</strong>'
                f' · version {_escape(selected_document["version"])}</div>',
                unsafe_allow_html=True,
            )
    if not documents:
        st.markdown(
            '<div class="doc-note">Upload a document from the left panel to begin your Q&amp;A.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("Questions are searched across all indexed documents; the current API does not support document-only filtering.")

    _render_chat()
    question = st.chat_input("Chat regarding document")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and preparing an answer…"):
                try:
                    result = ask(question, provider)
                except ApiError as error:
                    st.error(f"Could not get an answer: {error}")
                    return
            if result.get("abstained"):
                st.info("I couldn’t find enough information in the indexed documents to answer that.")
                st.markdown(result["answer"])
            else:
                if result.get("conflict"):
                    st.warning("Conflicting information was found across the cited documents.")
                st.markdown(result["answer"])
            _render_citations(result.get("citations", []))
        st.session_state.conversation.append({"question": question, "result": result})


if __name__ == "__main__":
    main()
