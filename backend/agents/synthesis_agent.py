import json
import os
import re
from dataclasses import dataclass
from typing import Any

import requests

from backend.schemas import AgentResult, AgentTrace, QueryPlan, RoutingResult, SynthesisMetadata


@dataclass(frozen=True)
class SynthesisResult:
    answer: str
    metadata: SynthesisMetadata


class SynthesisAgent:
    def __init__(
        self,
        mode: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        http_post=None,
        timeout: int = 20,
    ) -> None:
        self.mode = (mode or os.getenv("SYNTHESIS_MODE", "deterministic")).lower()
        self.api_key = api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY")
        self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")).rstrip("/")
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
        self.http_post = http_post or requests.post
        self.timeout = timeout

    def synthesize(
        self,
        original_query: str,
        routing_result: RoutingResult,
        retrieved_chunks: list[Any],
        agent_results: list[AgentResult],
        agent_trace: list[AgentTrace],
        sources: list[str],
        used_agents: list[str],
        query_plan: QueryPlan | None = None,
    ) -> SynthesisResult:
        deterministic = self._deterministic_synthesis(
            original_query=original_query,
            routing_result=routing_result,
            retrieved_chunks=retrieved_chunks,
            agent_results=agent_results,
            agent_trace=agent_trace,
            sources=sources,
            used_agents=used_agents,
            fallback_used=False,
            query_plan=query_plan,
        )
        if self.mode != "deepseek":
            return deterministic
        if not self.api_key:
            metadata = deterministic.metadata.model_copy(update={
                "synthesis_mode": "deterministic",
                "provider": "local",
                "model": "deterministic",
                "fallback_used": True,
                "warnings": [*deterministic.metadata.warnings, "DeepSeek mode requested but DEEPSEEK_API_KEY is not configured."],
            })
            return SynthesisResult(answer=deterministic.answer, metadata=metadata)

        try:
            llm_answer = self._deepseek_synthesis(
                original_query=original_query,
                routing_result=routing_result,
                retrieved_chunks=retrieved_chunks,
                agent_results=agent_results,
                agent_trace=agent_trace,
                sources=sources,
                query_plan=query_plan,
            )
        except Exception as exc:
            safe_error = _safe_error(exc)
            metadata = deterministic.metadata.model_copy(update={
                "fallback_used": True,
                "warnings": [*deterministic.metadata.warnings, "DeepSeek synthesis failed; deterministic fallback used."],
                "error": safe_error,
            })
            return SynthesisResult(answer=deterministic.answer, metadata=metadata)

        if not llm_answer.strip():
            metadata = deterministic.metadata.model_copy(update={
                "fallback_used": True,
                "warnings": [*deterministic.metadata.warnings, "DeepSeek returned an empty answer; deterministic fallback used."],
                "error": "empty DeepSeek response",
            })
            return SynthesisResult(answer=deterministic.answer, metadata=metadata)

        cleaned_answer = _remove_unrequested_unavailable_sources(llm_answer.strip(), used_agents, query_plan)
        guarded_answer, omitted_agents, appended_agents = _apply_coverage_guard(
            answer=cleaned_answer,
            retrieved_chunks=retrieved_chunks,
            agent_results=agent_results,
            agent_trace=agent_trace,
            used_agents=used_agents,
            query_plan=query_plan,
        )

        return SynthesisResult(
            answer=guarded_answer,
            metadata=SynthesisMetadata(
                synthesis_mode="deepseek",
                provider="deepseek",
                model=self.model,
                used_sources_count=len(sources),
                fallback_used=False,
                warnings=_trace_warnings(agent_trace, agent_results),
                coverage_guard_applied=bool(appended_agents),
                omitted_agents=omitted_agents,
                appended_agents=appended_agents,
            ),
        )

    def _deterministic_synthesis(
        self,
        original_query: str,
        routing_result: RoutingResult,
        retrieved_chunks: list[Any],
        agent_results: list[AgentResult],
        agent_trace: list[AgentTrace],
        sources: list[str],
        used_agents: list[str],
        fallback_used: bool,
        query_plan: QueryPlan | None = None,
    ) -> SynthesisResult:
        sections: list[str] = []
        warnings = _trace_warnings(agent_trace, agent_results)

        local_section = _local_rag_section(retrieved_chunks)
        if local_section:
            sections.append(local_section)

        for source_type, label in (
            ("web_search", "Web search findings"),
            ("finance", "Finance result"),
            ("weather", "Weather result"),
            ("maps", "Maps result"),
            ("navigation", "Navigation result"),
        ):
            section = _agent_section(agent_results, source_type, label)
            if section:
                sections.append(section)

        unavailable = _unavailable_section(agent_trace, agent_results)
        if unavailable:
            sections.append(unavailable)

        if not sections:
            sections.append("No source-grounded results were available for this query.")

        return SynthesisResult(
            answer="\n\n".join(sections),
            metadata=SynthesisMetadata(
                synthesis_mode="deterministic",
                provider="local",
                model="deterministic",
                used_sources_count=len(sources),
                fallback_used=fallback_used,
                warnings=warnings,
            ),
        )

    def _deepseek_synthesis(
        self,
        original_query: str,
        routing_result: RoutingResult,
        retrieved_chunks: list[Any],
        agent_results: list[AgentResult],
        agent_trace: list[AgentTrace],
        sources: list[str],
        query_plan: QueryPlan | None = None,
    ) -> str:
        payload = _evidence_payload(
            original_query=original_query,
            routing_result=routing_result,
            retrieved_chunks=retrieved_chunks,
            agent_results=agent_results,
            agent_trace=agent_trace,
            sources=sources,
            query_plan=query_plan,
        )
        response = self.http_post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": _system_prompt()},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                "temperature": 0.1,
                "max_tokens": 700,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message", {})
        return str(message.get("content") or "")


def _system_prompt() -> str:
    return (
        "You are a source-grounded synthesis agent. Answer only using the provided evidence. "
        "You must answer every requested sub-question. "
        "You must include every successful source in agent_results and local_rag_chunks. "
        "Do not omit finance, weather, maps, navigation, web search, or uploaded document results when they are present. "
        "If a source failed, timed out, was skipped, or is unavailable, mention it under unavailable sources. "
        "Do not invent facts, infer unsupported entities, or use speculative phrases like 'likely' unless the evidence says so. "
        "If evidence is missing, say it is unavailable. Keep the answer concise and useful. "
        "Cite source labels or URLs inline when available. Separate uploaded document facts from live API/tool facts. "
        "Use query_plan only to understand task intent, not as factual evidence. "
        "Do not claim web results exist if web search failed. Do not overstate 'latest' unless web/API evidence supports it. "
        "Never fill in missing live weather, finance, maps, navigation, or web data."
    )


def _evidence_payload(
    original_query: str,
    routing_result: RoutingResult,
    retrieved_chunks: list[Any],
    agent_results: list[AgentResult],
    agent_trace: list[AgentTrace],
    sources: list[str],
    query_plan: QueryPlan | None = None,
) -> dict[str, Any]:
    return {
        "original_query": original_query,
        "routing_result": routing_result.model_dump(mode="json"),
        "query_plan": query_plan.model_dump(mode="json") if query_plan else None,
        "local_rag_chunks": [
            {
                "label": _chunk_label(chunk, index),
                "text": _truncate(_chunk_text(chunk), 600),
            }
            for index, chunk in enumerate(retrieved_chunks[:3], start=1)
        ],
        "agent_results": [
            {
                "source_type": result.source_type,
                "title": result.title,
                "snippet": _truncate(result.snippet or result.content, 500),
                "url": result.url,
                "error": result.error,
            }
            for result in agent_results[:12]
        ],
        "agent_trace": [trace.model_dump(mode="json") for trace in agent_trace],
        "sources": sources[:20],
    }


def _local_rag_section(retrieved_chunks: list[Any]) -> str | None:
    bullets = []
    for index, chunk in enumerate(retrieved_chunks[:3], start=1):
        text = _summarize_text(_chunk_text(chunk))
        if text:
            bullets.append(f"- {text} ({_chunk_label(chunk, index)})")
    if not bullets:
        return None
    return "**Uploaded document findings**\n" + "\n".join(bullets)


def _agent_section(agent_results: list[AgentResult], source_type: str, label: str) -> str | None:
    usable = [result for result in agent_results if result.source_type == source_type and not result.error]
    if not usable:
        return None

    bullets = []
    limit = 3 if source_type in {"web_search", "maps"} else 2
    for result in usable[:limit]:
        text = _summarize_text(result.snippet or result.content or result.title or "")
        if not text:
            continue
        title = f"{result.title}: " if result.title and source_type == "web_search" else ""
        source = f" ({result.url})" if result.url else ""
        bullets.append(f"- {title}{text}{source}")
    if not bullets:
        return None
    return f"**{label}**\n" + "\n".join(bullets)


def _unavailable_section(agent_trace: list[AgentTrace], agent_results: list[AgentResult]) -> str | None:
    messages: list[str] = []
    for trace in agent_trace:
        if trace.status in {"error", "timeout", "skipped", "unavailable"}:
            reason = trace.error or trace.status
            messages.append(f"- {_label(trace.agent_name)} was unavailable: {reason}.")

    for result in agent_results:
        if result.error:
            message = f"- {_label(result.source_type)} was unavailable: {result.error}."
            if message not in messages:
                messages.append(message)

    if not messages:
        return None
    return "**Unavailable sources**\n" + "\n".join(messages)


def _apply_coverage_guard(
    answer: str,
    retrieved_chunks: list[Any],
    agent_results: list[AgentResult],
    agent_trace: list[AgentTrace],
    used_agents: list[str],
    query_plan: QueryPlan | None = None,
) -> tuple[str, list[str], list[str]]:
    required_agents = _coverage_required_agents(agent_trace, used_agents, query_plan)
    trace_by_agent = _trace_by_agent(agent_trace)
    omitted_agents: list[str] = []
    appended_agents: list[str] = []
    sections: list[str] = []

    for agent_name in required_agents:
        trace = trace_by_agent.get(agent_name)
        status = _coverage_status(agent_name, trace, agent_results, retrieved_chunks)
        section = _coverage_section(
            agent_name=agent_name,
            status=status,
            trace=trace,
            retrieved_chunks=retrieved_chunks,
            agent_results=agent_results,
        )
        if not section:
            continue
        if _answer_covers_agent(answer, agent_name, status, section, agent_results, retrieved_chunks):
            continue
        omitted_agents.append(agent_name)
        appended_agents.append(agent_name)
        sections.append(section)

    if not sections:
        return answer, [], []

    guarded_answer = answer.rstrip() + "\n\n**Coverage guard additions**\n" + "\n\n".join(sections)
    return guarded_answer, omitted_agents, appended_agents


def _remove_unrequested_unavailable_sources(
    answer: str,
    used_agents: list[str],
    query_plan: QueryPlan | None,
) -> str:
    requested = set(used_agents)
    if query_plan:
        requested.update(task.agent_name for task in query_plan.agent_tasks)
    if not requested:
        return answer

    external_labels = {
        "web_search": ("web search", "web"),
        "finance": ("finance", "stock"),
        "weather": ("weather", "forecast"),
        "maps": ("maps", "restaurant", "places", "nearby"),
        "navigation": ("navigation", "route", "directions"),
    }
    unrequested_terms = [
        term
        for agent, terms in external_labels.items()
        if agent not in requested
        for term in terms
    ]
    if not unrequested_terms:
        return answer

    cleaned_lines: list[str] = []
    skip_unavailable_heading = False
    for line in answer.splitlines():
        lowered = line.lower()
        mentions_unrequested = any(term in lowered for term in unrequested_terms)
        mentions_unavailable = any(term in lowered for term in {"unavailable", "not available", "failed", "timeout", "timed out", "skipped"})
        if mentions_unrequested and mentions_unavailable:
            continue
        if re.match(r"^\s*\*?\*?unavailable sources\*?\*?\s*$", lowered):
            skip_unavailable_heading = True
            cleaned_lines.append(line)
            continue
        if skip_unavailable_heading and line.strip() and not line.lstrip().startswith(("-", "*")):
            skip_unavailable_heading = False
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines)
    cleaned = re.sub(r"(?im)^\s*\*?\*?Unavailable sources\*?\*?\s*\n(?=\s*(?:\n|$))", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned or answer


def _coverage_required_agents(
    agent_trace: list[AgentTrace],
    used_agents: list[str],
    query_plan: QueryPlan | None,
) -> list[str]:
    if query_plan:
        candidates = [task.agent_name for task in query_plan.agent_tasks if task.required]
    else:
        candidates = []
        candidates.extend(used_agents)
        candidates.extend(trace.agent_name for trace in agent_trace)

    ordered: list[str] = []
    seen: set[str] = set()
    for agent_name in candidates:
        if agent_name in seen or agent_name == "image_search":
            continue
        seen.add(agent_name)
        ordered.append(agent_name)
    return ordered


def _coverage_status(
    agent_name: str,
    trace: AgentTrace | None,
    agent_results: list[AgentResult],
    retrieved_chunks: list[Any],
) -> str:
    if trace and trace.status:
        return trace.status
    if agent_name == "local_rag":
        return "success" if retrieved_chunks else "unavailable"
    results = _matching_results(agent_results, agent_name)
    if results and all(result.error for result in results):
        return "unavailable"
    if any(_result_has_usable_content(result) for result in results):
        return "success"
    return "unavailable"


def _coverage_section(
    agent_name: str,
    status: str,
    trace: AgentTrace | None,
    retrieved_chunks: list[Any],
    agent_results: list[AgentResult],
) -> str | None:
    if status in {"timeout", "unavailable", "error", "skipped"}:
        return _unavailable_agent_section(agent_name, trace, agent_results)

    if agent_name == "local_rag":
        return _local_rag_section(retrieved_chunks)
    labels = {
        "web_search": "Web search findings",
        "finance": "Finance result",
        "weather": "Weather result",
        "maps": "Maps result",
        "navigation": "Navigation result",
    }
    label = labels.get(agent_name)
    if not label:
        return None
    return _agent_section(agent_results, agent_name, label)


def _unavailable_agent_section(
    agent_name: str,
    trace: AgentTrace | None,
    agent_results: list[AgentResult],
) -> str:
    reason = trace.error if trace and trace.error else None
    if not reason and trace and trace.failure_reason:
        reason = trace.failure_reason
    if not reason:
        for result in _matching_results(agent_results, agent_name):
            if result.error:
                reason = result.error
                break
    if not reason:
        reason = trace.status if trace and trace.status else "unavailable"

    if trace and trace.status == "timeout":
        message = f"{_label(agent_name)} lookup timed out, so results are unavailable."
    else:
        message = f"{_label(agent_name)} was unavailable: {reason}."
    return f"**Unavailable sources**\n- {message}"


def _answer_covers_agent(
    answer: str,
    agent_name: str,
    status: str,
    section: str,
    agent_results: list[AgentResult],
    retrieved_chunks: list[Any],
) -> bool:
    if status in {"timeout", "unavailable", "error", "skipped"}:
        return _answer_covers_unavailable(answer, agent_name)
    if agent_name == "local_rag":
        return _answer_covers_local_rag(answer, retrieved_chunks)
    if agent_name == "finance":
        return _answer_covers_finance(answer, _matching_results(agent_results, agent_name))
    if agent_name == "navigation":
        return _answer_covers_navigation(answer, _matching_results(agent_results, agent_name))
    if agent_name == "weather":
        return _answer_covers_weather(answer, _matching_results(agent_results, agent_name))
    if agent_name == "maps":
        return _answer_covers_maps(answer, _matching_results(agent_results, agent_name))
    if agent_name == "web_search":
        return _answer_covers_web_search(answer, _matching_results(agent_results, agent_name))
    return _answer_has_evidence_overlap(answer, section)


def _answer_covers_unavailable(answer: str, agent_name: str) -> bool:
    lowered = answer.lower()
    agent_terms = {
        "local_rag": {"document", "uploaded", "local rag"},
        "web_search": {"web", "search", "news"},
        "finance": {"finance", "stock", "quote", "price"},
        "weather": {"weather", "forecast", "temperature"},
        "maps": {"maps", "restaurant", "places", "nearby"},
        "navigation": {"navigation", "route", "directions", "distance"},
    }.get(agent_name, {agent_name})
    unavailable_terms = {"unavailable", "timed out", "timeout", "failed", "skipped", "not available"}
    return any(term in lowered for term in agent_terms) and any(term in lowered for term in unavailable_terms)


def _answer_covers_local_rag(answer: str, retrieved_chunks: list[Any]) -> bool:
    lowered = answer.lower()
    if not any(term in lowered for term in {"uploaded document", "local document", "document findings", "local rag"}):
        return False
    return _answer_has_evidence_overlap(answer, " ".join(_chunk_text(chunk) for chunk in retrieved_chunks[:2]))


def _answer_covers_finance(answer: str, results: list[AgentResult]) -> bool:
    lowered = answer.lower()
    text = _combined_result_text(results)
    ticker = _extract_upper_token(text)
    price = _extract_money_value(text)
    if ticker and ticker.lower() not in lowered:
        return False
    if price and price.lower() not in lowered:
        return False
    return any(term in lowered for term in {"stock", "quote", "price", "change", "finance"})


def _answer_covers_navigation(answer: str, results: list[AgentResult]) -> bool:
    lowered = answer.lower()
    if not any(term in lowered for term in {"route", "directions", "distance", "duration", "drive", "driving"}):
        return False
    text = _combined_result_text(results).lower()
    route_places = [term for term in {"edison", "princeton", "new york", "manhattan", "newark"} if term in text]
    return not route_places or any(place in lowered for place in route_places)


def _answer_covers_weather(answer: str, results: list[AgentResult]) -> bool:
    lowered = answer.lower()
    if not any(term in lowered for term in {"weather", "forecast", "temperature", "rain", "precipitation"}):
        return False
    text = _combined_result_text(results).lower()
    places = [term for term in {"new york", "princeton", "jersey city", "edison"} if term in text]
    return not places or any(place in lowered for place in places)


def _answer_covers_maps(answer: str, results: list[AgentResult]) -> bool:
    lowered = answer.lower()
    if not any(term in lowered for term in {"restaurant", "restaurants", "places", "maps", "nearby", "coffee", "hospital"}):
        return False
    return _answer_has_evidence_overlap(answer, _combined_result_text(results))


def _answer_covers_web_search(answer: str, results: list[AgentResult]) -> bool:
    lowered = answer.lower()
    if not any(term in lowered for term in {"web", "news", "article", "source", "search", "latest"}):
        return False
    return _answer_has_evidence_overlap(answer, _combined_result_text(results), minimum_overlap=2)


def _answer_has_evidence_overlap(answer: str, evidence: str, minimum_overlap: int = 3) -> bool:
    answer_terms = _coverage_terms(answer)
    evidence_terms = _coverage_terms(evidence)
    if not evidence_terms:
        return False
    return len(answer_terms & evidence_terms) >= min(minimum_overlap, len(evidence_terms))


def _matching_results(agent_results: list[AgentResult], agent_name: str) -> list[AgentResult]:
    return [
        result
        for result in agent_results
        if result.source_type == agent_name or result.agent_name == agent_name
    ]


def _result_has_usable_content(result: AgentResult) -> bool:
    return not result.error and bool((result.snippet or result.content or result.title or "").strip())


def _combined_result_text(results: list[AgentResult]) -> str:
    return " ".join(
        part
        for result in results
        for part in (result.title, result.snippet, result.content)
        if part
    )


def _trace_by_agent(agent_trace: list[AgentTrace]) -> dict[str, AgentTrace]:
    return {trace.agent_name: trace for trace in agent_trace}


def _extract_upper_token(text: str) -> str | None:
    match = re.search(r"\b[A-Z]{2,5}\b", text)
    return match.group(0) if match else None


def _extract_money_value(text: str) -> str | None:
    match = re.search(r"\$\d+(?:\.\d+)?", text)
    return match.group(0) if match else None


def _coverage_terms(text: str) -> set[str]:
    stopwords = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "about",
        "source",
        "sources",
        "result",
        "results",
        "finding",
        "findings",
        "latest",
        "news",
    }
    return {
        term
        for term in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(term) > 2 and term not in stopwords
    }


def _trace_warnings(agent_trace: list[AgentTrace], agent_results: list[AgentResult]) -> list[str]:
    warnings = []
    for trace in agent_trace:
        if trace.status in {"error", "timeout", "skipped", "unavailable"}:
            warnings.append(f"{trace.agent_name}: {trace.status}")
    for result in agent_results:
        if result.error:
            warning = f"{result.source_type}: {result.error}"
            if warning not in warnings:
                warnings.append(warning)
    return warnings


def _chunk_text(chunk: Any) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("text") or "")
    return str(getattr(chunk, "text", "") or "")


def _chunk_label(chunk: Any, index: int) -> str:
    metadata = chunk.get("metadata", {}) if isinstance(chunk, dict) else getattr(chunk, "metadata", {})
    source_file = metadata.get("source_file", "uploaded document") if isinstance(metadata, dict) else "uploaded document"
    chunk_index = metadata.get("chunk_index", index - 1) if isinstance(metadata, dict) else index - 1
    page = metadata.get("page_number") if isinstance(metadata, dict) else None
    page_text = f" page {page}" if page is not None else ""
    return f"{source_file}{page_text} chunk {chunk_index}"


def _summarize_text(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    summary = " ".join(sentence for sentence in sentences[:2] if sentence)
    return _truncate(summary or cleaned, 260)


def _truncate(text: str, limit: int) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def _label(source: str) -> str:
    return {
        "local_rag": "Local RAG",
        "web_search": "Web search",
        "finance": "Finance",
        "weather": "Weather",
        "maps": "Maps",
        "navigation": "Navigation",
        "image_search": "Image search",
    }.get(source, source)


def _safe_error(exc: Exception) -> str:
    return _truncate(str(exc) or exc.__class__.__name__, 300)
