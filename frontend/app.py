from time import perf_counter
from typing import Any

import requests
import streamlit as st


API_BASE_URL = "http://127.0.0.1:8000"
SEARCH_URL = f"{API_BASE_URL}/search"
UPLOAD_URL = f"{API_BASE_URL}/upload"


def get_used_agents(data: dict[str, Any]) -> list[str]:
    if "used_agents" in data and isinstance(data["used_agents"], list):
        return data["used_agents"]

    routing = data.get("routing", {})
    if isinstance(routing, dict) and isinstance(routing.get("selected_agents"), list):
        return routing["selected_agents"]

    agent_results = data.get("agent_results", [])
    if isinstance(agent_results, list):
        return [
            result["agent_name"]
            for result in agent_results
            if isinstance(result, dict) and "agent_name" in result
        ]

    return []


def upload_file() -> None:
    uploaded_file = st.session_state.get("uploaded_file")
    if uploaded_file is None:
        return

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }

    try:
        response = requests.post(UPLOAD_URL, files=files, timeout=15)
        response.raise_for_status()
    except requests.RequestException as exc:
        st.error(f"Upload failed: {exc}")
        return

    st.success(response.json().get("message", "File uploaded."))


def run_search(query: str) -> None:
    started_at = perf_counter()

    try:
        response = requests.post(SEARCH_URL, json={"query": query}, timeout=30)
        latency_ms = round((perf_counter() - started_at) * 1000, 2)
        response.raise_for_status()
    except requests.RequestException as exc:
        st.error(f"Search failed: {exc}")
        return

    data = response.json()
    sources = data.get("sources", [])
    used_agents = get_used_agents(data)

    st.subheader("Answer")
    st.write(data.get("answer", "No answer returned."))

    col_sources, col_agents, col_latency = st.columns(3)
    col_sources.metric("Sources", len(sources) if isinstance(sources, list) else 0)
    col_agents.metric("Used agents", len(used_agents))
    col_latency.metric("Latency ms", latency_ms)

    st.subheader("Sources")
    if sources:
        for source in sources:
            st.write(source)
    else:
        st.write("No sources returned.")

    st.subheader("Used Agents")
    if used_agents:
        st.write(", ".join(used_agents))
    else:
        st.write("No agents reported.")

    st.subheader("Raw JSON Response")
    st.json(data)


st.set_page_config(page_title="Intelligent Search Engine", layout="wide")
st.title("Intelligent Search Engine")

with st.sidebar:
    st.header("Upload")
    st.file_uploader(
        "Choose a document",
        type=["pdf", "txt", "md"],
        key="uploaded_file",
        on_change=upload_file,
    )

st.header("Search")
query = st.text_input("Search query")

if st.button("Search", type="primary"):
    cleaned_query = query.strip()
    if cleaned_query:
        run_search(cleaned_query)
    else:
        st.warning("Enter a search query.")
