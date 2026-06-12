from time import perf_counter
from typing import Any

import requests
import streamlit as st

from frontend.display_helpers import agent_trace_rows, query_plan_rows, safe_markdown_answer, source_rows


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


def get_routing_result(data: dict[str, Any]) -> dict[str, Any]:
    routing = data.get("routing_result") or data.get("routing") or {}
    return routing if isinstance(routing, dict) else {}


def format_list(values: Any) -> str:
    if isinstance(values, list):
        return ", ".join(str(value) for value in values) if values else "None"
    if values:
        return str(values)
    return "None"


def chunk_rows(chunks: Any) -> list[dict[str, Any]]:
    if not isinstance(chunks, list):
        return []

    rows = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}
        rows.append(
            {
                "Chunk": index,
                "Source file": metadata.get("source_file", ""),
                "Chunk index": metadata.get("chunk_index", ""),
                "Page": metadata.get("page_number", ""),
                "Heading": metadata.get("heading", ""),
                "Section": metadata.get("section_title", ""),
                "Section ID": metadata.get("section_id", ""),
                "Parent ID": metadata.get("parent_id", ""),
                "Strategy": metadata.get("chunk_strategy", ""),
                "Semantic": metadata.get("semantic_chunking_used", ""),
                "Semantic fallback": metadata.get("semantic_fallback_used", ""),
                "Break method": metadata.get("semantic_break_method", ""),
                "Sentences": metadata.get("semantic_chunk_sentence_count", ""),
                "Similarity threshold": metadata.get("semantic_similarity_threshold", ""),
                "Ruptures": metadata.get("ruptures_used", ""),
                "Semantic ms": metadata.get("semantic_processing_ms", ""),
                "Break reason": metadata.get("semantic_break_reason", ""),
                "Score": chunk.get("score") if isinstance(chunk, dict) else None,
                "Dense": chunk.get("dense_score") if isinstance(chunk, dict) else None,
                "BM25": chunk.get("bm25_score") if isinstance(chunk, dict) else None,
                "Fusion": chunk.get("fusion_score") if isinstance(chunk, dict) else None,
                "Rerank": chunk.get("rerank_score") if isinstance(chunk, dict) else None,
                "Sources": ", ".join(chunk.get("retrieval_sources", [])) if isinstance(chunk, dict) else "",
                "Reason": chunk.get("evidence_selection_reason", "") if isinstance(chunk, dict) else "",
                "Coverage topic": chunk.get("coverage_subtopic", "") if isinstance(chunk, dict) else "",
            }
        )
    return rows


def agent_result_rows(agent_results: Any) -> list[dict[str, Any]]:
    if not isinstance(agent_results, list):
        return []

    rows = []
    for result in agent_results:
        if not isinstance(result, dict):
            continue
        rows.append(
            {
                "Agent": result.get("agent_name", ""),
                "Type": result.get("source_type", ""),
                "Title": result.get("title") or "",
                "URL": result.get("url") or "",
                "Confidence": result.get("confidence", ""),
                "Error": result.get("error") or "",
            }
        )
    return rows


def upload_file() -> None:
    uploaded_file = st.session_state.get("uploaded_file")
    if uploaded_file is None:
        st.warning("Choose a file before uploading.")
        return

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }

    with st.spinner("Uploading and indexing document..."):
        started_at = perf_counter()
        try:
            response = requests.post(UPLOAD_URL, files=files, timeout=120)
            latency_ms = round((perf_counter() - started_at) * 1000, 2)
            response.raise_for_status()
        except requests.Timeout as exc:
            st.session_state["upload_error"] = (
                f"Upload timed out after 120 seconds while calling {UPLOAD_URL}: {exc}"
            )
            st.session_state.pop("upload_response", None)
            return
        except requests.RequestException as exc:
            detail = ""
            if getattr(exc, "response", None) is not None:
                detail = f" Response: {exc.response.text}"
            st.session_state["upload_error"] = f"Upload failed while calling {UPLOAD_URL}: {exc}{detail}"
            st.session_state.pop("upload_response", None)
            return

    data = response.json()
    data["frontend_latency_ms"] = latency_ms
    st.session_state["upload_response"] = data
    st.session_state.pop("upload_error", None)


def run_search(query: str, bypass_cache: bool = False) -> None:
    with st.spinner("Searching selected agents..."):
        started_at = perf_counter()
        try:
            response = requests.post(
                SEARCH_URL,
                json={"query": query, "bypass_cache": bypass_cache},
                timeout=60,
            )
            frontend_latency_ms = round((perf_counter() - started_at) * 1000, 2)
            response.raise_for_status()
        except requests.Timeout as exc:
            st.error(f"Search timed out after 60 seconds while calling {SEARCH_URL}: {exc}")
            return
        except requests.RequestException as exc:
            detail = ""
            if getattr(exc, "response", None) is not None:
                detail = f" Response: {exc.response.text}"
            st.error(f"Search failed while calling {SEARCH_URL}: {exc}{detail}")
            return

    data = response.json()
    sources = data.get("sources", [])
    used_agents = get_used_agents(data)
    routing_result = get_routing_result(data)
    selected_sources = routing_result.get("selected_sources", [])
    latency_ms = data.get("latency_ms", frontend_latency_ms)
    retrieved_chunks = data.get("retrieved_chunks", [])
    evidence_chunks = data.get("evidence_chunks", [])
    coverage_chunks = data.get("coverage_chunks", [])
    agent_results = data.get("agent_results", [])
    agent_trace = data.get("agent_trace", [])
    synthesis_metadata = data.get("synthesis_metadata", {})
    query_plan = data.get("query_plan", {})

    st.markdown("### Synthesized Answer")
    st.markdown(safe_markdown_answer(data.get("answer", "No answer returned.")))

    if isinstance(synthesis_metadata, dict):
        with st.expander("Synthesis metadata", expanded=False):
            meta_cols = st.columns(4)
            meta_cols[0].write(f"Mode: {synthesis_metadata.get('synthesis_mode', 'unknown')}")
            meta_cols[1].write(f"Provider: {synthesis_metadata.get('provider', 'unknown')}")
            meta_cols[2].write(f"Model: {synthesis_metadata.get('model', 'unknown')}")
            meta_cols[3].write(f"Fallback: {synthesis_metadata.get('fallback_used', False)}")
            st.write(f"Coverage guard applied: {synthesis_metadata.get('coverage_guard_applied', False)}")
            if synthesis_metadata.get("omitted_agents"):
                st.write("Omitted agents")
                st.write(synthesis_metadata["omitted_agents"])
            if synthesis_metadata.get("appended_agents"):
                st.write("Appended agents")
                st.write(synthesis_metadata["appended_agents"])
            warnings = synthesis_metadata.get("warnings", [])
            if warnings:
                st.write("Warnings")
                st.write(warnings)
            if synthesis_metadata.get("error"):
                st.error(synthesis_metadata["error"])
            st.json(synthesis_metadata)

    col_sources, col_agents, col_latency = st.columns([2, 2, 1])
    col_sources.markdown("**Sources**")
    col_sources.write(format_list(sources))
    col_agents.markdown("**Used agents**")
    col_agents.write(format_list(used_agents))
    col_latency.metric("Latency ms", latency_ms)

    st.markdown("### Routing")
    route_cols = st.columns([2, 1, 1])
    route_cols[0].markdown("**Selected sources**")
    route_cols[0].write(format_list(selected_sources))
    route_cols[1].metric("Confidence", routing_result.get("confidence", 0.0))
    route_cols[2].markdown("**Fallback**")
    route_cols[2].write(routing_result.get("fallback_source", "None"))

    st.write(f"Reason: {routing_result.get('reason', 'No routing reason returned.')}")

    with st.expander("Routing result", expanded=False):
        st.json(routing_result)

    plan_rows = query_plan_rows(query_plan)
    if plan_rows:
        with st.expander("Query Plan", expanded=True):
            if isinstance(query_plan, dict):
                plan_cols = st.columns(3)
                plan_cols[0].write(f"Provider: {query_plan.get('planner_provider', 'deterministic')}")
                plan_cols[1].write(f"Confidence: {query_plan.get('planner_confidence', '')}")
                plan_cols[2].write(f"Fallback used: {query_plan.get('planner_fallback_used', False)}")
                missing = query_plan.get("missing_parameters", {})
                if missing:
                    st.write("Missing parameters")
                    st.json(missing)
                if query_plan.get("planner_validation_error"):
                    st.error(query_plan["planner_validation_error"])
            st.dataframe(plan_rows, use_container_width=True, hide_index=True)
            warnings = query_plan.get("warnings", []) if isinstance(query_plan, dict) else []
            if warnings:
                st.write("Warnings")
                st.write(warnings)
    elif query_plan:
        with st.expander("Query Plan", expanded=False):
            st.json(query_plan)

    st.markdown("### Used Agents")
    st.write(format_list(used_agents))

    trace_rows = agent_trace_rows(agent_trace)
    if trace_rows:
        st.markdown("### Agent Trace")
        st.dataframe(trace_rows, use_container_width=True, hide_index=True)

    st.markdown("### Sources")
    rows = source_rows(sources, agent_results)
    if rows:
        st.table(rows)
    else:
        st.write("No sources returned.")

    st.markdown("### Retrieved Chunks")
    if retrieved_chunks:
        with st.expander("Retrieved chunk details", expanded=True):
            rows = chunk_rows(retrieved_chunks)
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            for index, chunk in enumerate(retrieved_chunks, start=1):
                metadata = chunk.get("metadata", {})
                st.markdown(f"**Chunk {index}**")
                st.write(chunk.get("text", ""))
                st.caption(f"Metadata: `{metadata}`")
                if chunk.get("score") is not None:
                    st.caption(f"Score: {chunk['score']}")
                st.divider()
    else:
        st.write("No chunks retrieved.")

    if evidence_chunks:
        with st.expander("Evidence chunks used for Local RAG answer", expanded=False):
            rows = chunk_rows(evidence_chunks)
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)

    if coverage_chunks:
        with st.expander("Coverage chunks added for required subtopics", expanded=False):
            rows = chunk_rows(coverage_chunks)
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)

    if agent_results:
        with st.expander("Agent results", expanded=True):
            rows = agent_result_rows(agent_results)
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            for index, result in enumerate(agent_results, start=1):
                st.markdown(f"**Result {index}: {result.get('agent_name', 'agent')}**")
                if result.get("title"):
                    st.write(result["title"])
                if result.get("snippet"):
                    st.write(result["snippet"])
                if result.get("url"):
                    st.write(result["url"])
                if result.get("error"):
                    st.error(result["error"])
                st.divider()

    with st.expander("Raw JSON response", expanded=False):
        st.json(data)


st.set_page_config(page_title="Intelligent Search Engine", layout="wide")
st.title("Intelligent Search Engine")

with st.sidebar:
    st.header("Upload")
    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "txt", "md"],
        key="uploaded_file",
    )
    st.caption(f"Uploads are sent to {UPLOAD_URL}")
    st.button(
        "Upload and index",
        type="primary",
        disabled=uploaded_file is None,
        on_click=upload_file,
    )

    if st.session_state.get("upload_error"):
        st.error(st.session_state["upload_error"])

    if st.session_state.get("upload_response"):
        upload_response = st.session_state["upload_response"]
        st.success(upload_response.get("message", "File indexed."))
        st.json(upload_response)

st.header("Search")
query = st.text_input("Search query")
bypass_cache = st.checkbox("Bypass cache", value=False)

if st.button("Search", type="primary"):
    cleaned_query = query.strip()
    if cleaned_query:
        run_search(cleaned_query, bypass_cache=bypass_cache)
    else:
        st.warning("Enter a search query.")
