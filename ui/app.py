"""Streamlit frontend for the Kubernetes Documentation RAG API.

This file only handles user interaction, HTTP communication and display.
All retrieval and answer generation happens in the FastAPI backend.
"""

import os

import requests
import streamlit as st


# ==========================================
# Configuration
# ==========================================

API_URL = os.getenv("K8S_RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
DOCS_VERSION = "v1.33"

CONNECT_TIMEOUT = 5      # seconds to establish a connection
READ_TIMEOUT = 90        # seconds to wait for an answer (two LLM calls)
STATUS_TIMEOUT = 3
STATUS_CACHE_TTL = 30    # seconds between automatic status checks
MAX_HISTORY = 8          # matches the backend's own limit


# ==========================================
# API client
# ==========================================

class ApiError(Exception):
    """Raised for any failure while talking to the backend."""

    def __init__(self, message, unreachable=False):
        super().__init__(message)
        self.message = message
        self.unreachable = unreachable


@st.cache_data(ttl=STATUS_CACHE_TTL, show_spinner=False)
def check_backend(api_url):
    """Check GET / once and cache the result for a short time."""

    try:
        response = requests.get(f"{api_url}/", timeout=STATUS_TIMEOUT)
        response.raise_for_status()
        response.json()["message"]
        return True, "Online"
    except requests.exceptions.RequestException:
        return False, "Offline"
    except (ValueError, KeyError):
        return False, "Unexpected response"


def extract_error_detail(response):
    """Read the 'detail' field of a FastAPI error response safely."""

    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        return None

    if isinstance(detail, str):
        return detail

    if isinstance(detail, list) and detail:
        # Pydantic validation errors (HTTP 422)
        first = detail[0]
        if isinstance(first, dict):
            return first.get("msg")

    return None


def parse_answer(data):
    """Validate the /ask response and return a clean dictionary."""

    if (
        not isinstance(data, dict)
        or not isinstance(data.get("answer"), str)
        or not isinstance(data.get("refused"), bool)
        or not isinstance(data.get("sources"), list)
    ):
        raise ApiError("The backend returned an unexpected response format.")

    sources = []

    for item in data["sources"]:
        if (
            isinstance(item, dict)
            and isinstance(item.get("source_url"), str)
            and item["source_url"]
        ):
            sources.append({
                "section": str(item.get("section") or "Documentation"),
                "source_url": item["source_url"],
            })

    return {
        "answer": data["answer"],
        "refused": data["refused"],
        "sources": [] if data["refused"] else sources,
    }


def ask_backend(question, history):
    """Send the question and prior conversation to POST /ask."""

    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": question, "chat_history": history},
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )

    except requests.exceptions.ConnectionError:
        raise ApiError(
            f"Cannot connect to the backend at {API_URL}. "
            "Make sure FastAPI is running: `uvicorn src.main:app --reload`",
            unreachable=True,
        )

    except requests.exceptions.Timeout:
        raise ApiError(
            f"The backend did not respond within {READ_TIMEOUT} seconds. "
            "Please try again."
        )

    except requests.exceptions.RequestException as error:
        raise ApiError(f"Request failed: {error}")

    if response.status_code == 400:
        detail = extract_error_detail(response) or "Invalid question."
        raise ApiError(f"Invalid request: {detail}")

    if response.status_code == 422:
        detail = extract_error_detail(response) or "Validation failed."
        raise ApiError(f"Invalid request: {detail}")

    if response.status_code >= 500:
        detail = extract_error_detail(response) or "Internal server error."
        raise ApiError(f"Backend error: {detail}")

    if response.status_code != 200:
        raise ApiError(f"Unexpected response (HTTP {response.status_code}).")

    try:
        data = response.json()
    except ValueError:
        raise ApiError("The backend returned invalid JSON.")

    return parse_answer(data)


# ==========================================
# Conversation state
# ==========================================
# Each message: {"role", "content", "kind", "sources"}
# kind: "question" | "answer" | "refused" | "error"

def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []


def clear_chat():
    st.session_state.messages = []


def build_history(messages):
    """Build the chat_history payload for the backend.

    Error messages are excluded, together with the question that caused
    them, so the history always contains clean user/assistant pairs.
    """

    history = []

    for index, message in enumerate(messages):

        if message["kind"] == "error":
            continue

        next_message = messages[index + 1] if index + 1 < len(messages) else None

        if (
            message["role"] == "user"
            and next_message is not None
            and next_message["kind"] == "error"
        ):
            continue

        history.append({
            "role": message["role"],
            "content": message["content"],
        })

    return history[-MAX_HISTORY:]


# ==========================================
# Rendering
# ==========================================

def group_sources(sources):
    """Group sections by URL so the same URL is shown only once."""

    grouped = {}

    for source in sources:
        sections = grouped.setdefault(source["source_url"], [])

        if source["section"] not in sections:
            sections.append(source["section"])

    return grouped


def render_sources(sources):
    if not sources:
        return

    grouped = group_sources(sources)

    with st.expander(f"View Sources ({len(grouped)})"):
        for number, (url, sections) in enumerate(grouped.items(), start=1):
            st.markdown(
                f"**{number}. {', '.join(sections)}**  \n[{url}]({url})"
            )


def render_message(message):
    with st.chat_message(message["role"]):

        if message["kind"] == "error":
            st.error(message["content"])

        elif message["kind"] == "refused":
            st.info(message["content"], icon="ℹ️")

        else:
            st.markdown(message["content"])
            render_sources(message.get("sources", []))


def render_sidebar():
    with st.sidebar:
        st.markdown("### Kubernetes Documentation Assistant")
        st.caption(
            "A retrieval-augmented assistant for the official "
            "Kubernetes documentation."
        )

        st.divider()

        online, status_text = check_backend(API_URL)

        st.markdown("**Backend API**")

        if online:
            st.success(status_text, icon="✅")
        else:
            st.error(status_text, icon="⚠️")

        st.caption(API_URL)
        st.button(
            "Recheck status",
            on_click=check_backend.clear,
            use_container_width=True,
        )

        st.divider()

        st.markdown(f"**Documentation version:** {DOCS_VERSION}")
        st.caption(
            "Answers are restricted to the indexed documentation. "
            "Questions outside it are declined."
        )

        st.divider()

        st.button(
            "Clear chat",
            on_click=clear_chat,
            use_container_width=True,
            disabled=not st.session_state.messages,
        )


# ==========================================
# Page
# ==========================================

st.set_page_config(
    page_title="Kubernetes Documentation Assistant",
    page_icon="☸️",
    layout="centered",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; max-width: 820px; }
        h1 { font-size: 1.9rem; letter-spacing: -0.01em; }
    </style>
    """,
    unsafe_allow_html=True,
)

init_state()

st.title("Kubernetes Documentation Assistant")
st.caption(
    f"Ask questions about Kubernetes. Answers are based on the "
    f"Kubernetes {DOCS_VERSION} documentation."
)

# Show stored messages (no API calls here).
for stored_message in st.session_state.messages:
    render_message(stored_message)

if not st.session_state.messages:
    st.info(
        "Try: *What is a Kubernetes Service?* "
        "Follow-up questions like *Why do we need it?* are supported.",
        icon="💬",
    )

prompt = st.chat_input("Ask about Kubernetes...")

if prompt is not None:
    question = prompt.strip()

    if not question:
        st.warning("Please enter a question.")

    else:
        # Build history BEFORE adding the new question.
        history = build_history(st.session_state.messages)

        user_message = {
            "role": "user",
            "content": question,
            "kind": "question",
            "sources": [],
        }
        st.session_state.messages.append(user_message)
        render_message(user_message)

        try:
            with st.spinner("Searching the documentation..."):
                result = ask_backend(question, history)

            reply = {
                "role": "assistant",
                "content": result["answer"],
                "kind": "refused" if result["refused"] else "answer",
                "sources": result["sources"],
            }

        except ApiError as error:
            if error.unreachable:
                check_backend.clear()

            reply = {
                "role": "assistant",
                "content": error.message,
                "kind": "error",
                "sources": [],
            }

        st.session_state.messages.append(reply)
        render_message(reply)

# Rendered last so the status reflects any connection failure above.
render_sidebar()