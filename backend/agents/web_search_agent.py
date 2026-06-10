import logging
import re
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urlparse

from backend.schemas import AgentResult


logger = logging.getLogger(__name__)


SearchProvider = Callable[[str, int], Iterable[dict[str, Any]]]
BLOCKED_DOMAINS = {
    "google.com",
    "www.google.com",
    "bing.com",
    "www.bing.com",
    "microsoft.com",
    "www.microsoft.com",
    "yahoo.com",
    "search.yahoo.com",
    "duckduckgo.com",
    "www.duckduckgo.com",
}
GENERIC_TITLE_TERMS = {
    "google",
    "bing",
    "microsoft bing",
    "yahoo search",
    "duckduckgo",
    "search engine",
}
GENERIC_SNIPPETS = {
    "",
    "search the world's information",
    "search engine",
    "web search",
}


class WebSearchAgent:
    def __init__(
        self,
        search_provider: SearchProvider | None = None,
        max_results: int = 5,
    ) -> None:
        self.search_provider = search_provider or self._duckduckgo_search
        self.max_results = max_results

    def search(self, query: str) -> list[AgentResult]:
        cleaned_query = clean_search_query(query)
        try:
            raw_results = list(self.search_provider(cleaned_query, self.max_results))
        except Exception as exc:
            logger.warning("Web search failed for query=%r cleaned_query=%r: %s", query, cleaned_query, exc)
            return [
                AgentResult(
                    agent_name="web_search",
                    content="Web search failed. The application is continuing without web results.",
                    sources=[],
                    confidence=0.0,
                    source_type="web_search",
                    error=str(exc),
                )
            ]

        results = []
        for result in raw_results:
            normalized = self._normalize_result(result)
            if self._is_usable_result(normalized, cleaned_query):
                results.append(normalized)
            if len(results) >= self.max_results:
                break

        if not results:
            return [
                AgentResult(
                    agent_name="web_search",
                    content="Web search did not return usable results for this query.",
                    sources=[],
                    confidence=0.0,
                    source_type="web_search",
                    error="No usable web search results after filtering.",
                )
            ]

        return results

    def _normalize_result(self, result: dict[str, Any]) -> AgentResult:
        title = str(result.get("title") or result.get("heading") or "Untitled result")
        snippet = str(result.get("snippet") or result.get("body") or "")
        url = str(result.get("url") or result.get("href") or "")
        score = result.get("score")

        return AgentResult(
            agent_name="web_search",
            title=title,
            snippet=snippet,
            url=url,
            content=snippet or title,
            sources=[url] if url else [],
            confidence=float(score) if isinstance(score, (int, float)) else 0.65,
            score=float(score) if isinstance(score, (int, float)) else None,
            source_type="web_search",
        )

    def _is_usable_result(self, result: AgentResult, cleaned_query: str) -> bool:
        title = (result.title or "").strip()
        snippet = (result.snippet or "").strip()
        url = (result.url or "").strip()
        domain = _domain(url)

        if not title or not snippet or not url:
            return False
        if not domain:
            return False
        if _is_blocked_domain(domain):
            return False
        if _looks_generic(title, snippet):
            return False
        if not _is_relevant_to_query(title, snippet, cleaned_query):
            return False
        return True

    def _duckduckgo_search(self, query: str, max_results: int) -> Iterable[dict[str, Any]]:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            yield from ddgs.text(query, max_results=max_results)


def clean_search_query(query: str) -> str:
    cleaned = query.strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"(?i)^(please\s+)?(search|look up|find)\s+(the\s+)?", "", cleaned)
    cleaned = re.sub(r"(?i)\b(search online|on the web|on the internet)\b", "", cleaned)
    cleaned = re.sub(r"(?i)\babout\b", "", cleaned)
    cleaned = re.sub(r"(?i)\bfor\b", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!")
    return cleaned or query.strip()


def _domain(url: str) -> str:
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    return parsed.netloc.lower()


def _is_blocked_domain(domain: str) -> bool:
    normalized = domain.removeprefix("www.")
    return normalized in {blocked.removeprefix("www.") for blocked in BLOCKED_DOMAINS}


def _looks_generic(title: str, snippet: str) -> bool:
    title_lower = title.lower().strip()
    snippet_lower = snippet.lower().strip()
    if title_lower in GENERIC_TITLE_TERMS:
        return True
    if any(term == title_lower for term in GENERIC_TITLE_TERMS):
        return True
    if snippet_lower in GENERIC_SNIPPETS:
        return True
    if len(snippet_lower) < 25:
        return True
    return False


def _is_relevant_to_query(title: str, snippet: str, cleaned_query: str) -> bool:
    query_terms = _important_terms(cleaned_query)
    if not query_terms:
        return True
    result_terms = _important_terms(f"{title} {snippet}")
    overlap = query_terms & result_terms
    return len(overlap) >= min(2, len(query_terms))


def _important_terms(text: str) -> set[str]:
    stopwords = {
        "the",
        "and",
        "or",
        "about",
        "latest",
        "news",
        "search",
        "find",
        "for",
        "with",
        "what",
        "when",
        "where",
        "how",
        "why",
    }
    return {
        term
        for term in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(term) > 2 and term not in stopwords
    }
