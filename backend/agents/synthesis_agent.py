import json
import os
import re
from dataclasses import dataclass
from typing import Any

import requests

from backend.schemas import AgentResult, AgentTrace, RoutingResult, SynthesisMetadata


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

        return SynthesisResult(
            answer=llm_answer.strip(),
            metadata=SynthesisMetadata(
                synthesis_mode="deepseek",
                provider="deepseek",
                model=self.model,
                used_sources_count=len(sources),
                fallback_used=False,
                warnings=_trace_warnings(agent_trace, agent_results),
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
    ) -> str:
        payload = _evidence_payload(
            original_query=original_query,
            routing_result=routing_result,
            retrieved_chunks=retrieved_chunks,
            agent_results=agent_results,
            agent_trace=agent_trace,
            sources=sources,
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
        "Do not invent facts. If evidence is missing, say it is unavailable. Keep the answer concise and useful. "
        "Cite source labels or URLs inline when available. Separate uploaded document facts from live API/tool facts."
    )


def _evidence_payload(
    original_query: str,
    routing_result: RoutingResult,
    retrieved_chunks: list[Any],
    agent_results: list[AgentResult],
    agent_trace: list[AgentTrace],
    sources: list[str],
) -> dict[str, Any]:
    return {
        "original_query": original_query,
        "routing_result": routing_result.model_dump(mode="json"),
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
        if trace.status in {"error", "timeout", "skipped"}:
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


def _trace_warnings(agent_trace: list[AgentTrace], agent_results: list[AgentResult]) -> list[str]:
    warnings = []
    for trace in agent_trace:
        if trace.status in {"error", "timeout", "skipped"}:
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
