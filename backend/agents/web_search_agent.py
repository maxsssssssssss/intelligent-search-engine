import html
import logging
import re
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urlencode, urlparse
from xml.etree import ElementTree

import requests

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
        news_provider: SearchProvider | None = None,
        rss_provider: SearchProvider | None = None,
        max_results: int = 5,
        provider_timeout_seconds: int = 2,
        rss_timeout_seconds: int = 4,
    ) -> None:
        self.search_provider = search_provider or self._duckduckgo_search
        self.news_provider = news_provider or self._duckduckgo_news
        self.rss_provider = rss_provider or self._google_news_rss
        self.max_results = max_results
        self.provider_timeout_seconds = provider_timeout_seconds
        self.rss_timeout_seconds = rss_timeout_seconds

    def search(self, query: str) -> list[AgentResult]:
        cleaned_query = clean_search_query(query)
        attempts = []
        if _looks_like_news_query(cleaned_query):
            attempts.append(("google_news_rss", cleaned_query, self.rss_provider))
            attempts.append(("duckduckgo_news", cleaned_query, self.news_provider))
        attempts.append(("duckduckgo_text", cleaned_query, self.search_provider))
        simplified_query = simplify_search_query(cleaned_query)
        if simplified_query != cleaned_query:
            attempts.append(("duckduckgo_text_simplified", simplified_query, self.search_provider))

        last_error = ""
        provider_errors: list[str] = []
        provider_attempts: list[str] = [provider_name for provider_name, _query, _provider in attempts]
        last_metadata: dict[str, str | int | float | bool | None] = {
            "original_query": query,
            "cleaned_query": cleaned_query,
            "raw_result_count": 0,
            "filtered_result_count": 0,
            "provider_used": "",
            "provider_attempts": ",".join(provider_attempts),
            "provider_errors": "",
            "fallback_used": False,
        }

        for provider_name, provider_query, provider in attempts:
            try:
                raw_results = list(provider(provider_query, self.max_results))
            except Exception as exc:
                last_error = str(exc)
                provider_errors.append(f"{provider_name}: {last_error}")
                logger.warning(
                    "Web search provider failed: provider=%s original_query=%r cleaned_query=%r provider_query=%r error=%s",
                    provider_name,
                    query,
                    cleaned_query,
                    provider_query,
                    exc,
                )
                continue

            last_error = ""
            results = self._filter_results(raw_results, provider_query)
            metadata = {
                "original_query": query,
                "cleaned_query": provider_query,
                "raw_result_count": len(raw_results),
                "filtered_result_count": len(results),
                "provider_used": provider_name,
                "provider_attempts": ",".join(provider_attempts),
                "provider_errors": "; ".join(provider_errors),
                "fallback_used": provider_name != attempts[0][0],
            }
            last_metadata = metadata
            if results:
                for result in results:
                    result.metadata = metadata
                    result.status = "success"
                return results

        error = last_error or "No usable web search results after filtering."
        last_metadata["provider_errors"] = "; ".join(provider_errors)
        return [
            AgentResult(
                agent_name="web_search",
                content="Web search did not return usable results for this query.",
                sources=[],
                confidence=0.0,
                source_type="web_search",
                error=error,
                status="unavailable",
                metadata=last_metadata,
            )
        ]

    def _filter_results(self, raw_results: list[dict[str, Any]], cleaned_query: str) -> list[AgentResult]:
        results = []
        for result in raw_results:
            normalized = self._normalize_result(result)
            if self._is_usable_result(normalized, cleaned_query):
                results.append(normalized)
            if len(results) >= self.max_results:
                break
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

        with DDGS(timeout=self.provider_timeout_seconds) as ddgs:
            yield from ddgs.text(query, backend="html", max_results=max_results)

    def _duckduckgo_news(self, query: str, max_results: int) -> Iterable[dict[str, Any]]:
        from duckduckgo_search import DDGS

        with DDGS(timeout=self.provider_timeout_seconds) as ddgs:
            yield from ddgs.news(query, max_results=max_results)

    def _google_news_rss(self, query: str, max_results: int) -> Iterable[dict[str, Any]]:
        rss_url = "https://news.google.com/rss/search?" + urlencode(
            {
                "q": query,
                "hl": "en-US",
                "gl": "US",
                "ceid": "US:en",
            }
        )
        response = requests.get(rss_url, timeout=self.rss_timeout_seconds)
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        for item in root.findall("./channel/item")[:max_results]:
            title = _xml_text(item, "title")
            link = _xml_text(item, "link")
            description = _strip_html(_xml_text(item, "description"))
            source = _xml_text(item, "source")
            snippet = description
            if not snippet and source:
                snippet = f"News result from {source}."
            if not snippet:
                snippet = title
            yield {
                "title": title,
                "body": snippet,
                "href": link,
            }


def clean_search_query(query: str) -> str:
    cleaned = query.strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"(?i)^(please\s+)?(search|look up|find)\s+(the\s+)?", "", cleaned)
    cleaned = re.sub(
        r"(?i)\s+(and\s+)?(tell|get|give|show)\s+me?\s+.*\b(stock|share price|price|quote|earnings|revenue|market cap)\b.*$",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"(?i)\s+and\s+.*\b(stock|share price|price|quote|earnings|revenue|market cap)\b.*$",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?i)\b(search online|on the web|on the internet)\b", "", cleaned)
    cleaned = re.sub(r"(?i)\babout\b", "", cleaned)
    cleaned = re.sub(r"(?i)\bfor\b", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!")
    return cleaned or query.strip()


def simplify_search_query(query: str) -> str:
    terms = _important_terms(query)
    if not terms:
        return query
    ordered_terms = [
        term
        for term in re.findall(r"[a-zA-Z0-9]+", query)
        if term.lower() in terms
    ]
    return " ".join(dict.fromkeys(ordered_terms)) or query


def _looks_like_news_query(query: str) -> bool:
    return any(term in query.lower().split() for term in {"latest", "news", "recent", "current"})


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
    if len(snippet_lower) < 10:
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
        "recent",
        "current",
        "search",
        "find",
        "for",
        "with",
        "what",
        "when",
        "where",
        "how",
        "why",
        "tell",
        "get",
        "give",
        "show",
        "me",
        "stock",
        "share",
        "price",
        "quote",
        "please",
        "today",
    }
    return {
        term
        for term in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(term) >= 2 and term not in stopwords
    }


def _xml_text(item: ElementTree.Element, tag: str) -> str:
    child = item.find(tag)
    return child.text.strip() if child is not None and child.text else ""


def _strip_html(value: str) -> str:
    without_tags = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", html.unescape(without_tags)).strip()
