import logging
import os
import re
from collections.abc import Callable
from typing import Any

import requests

from backend.schemas import AgentResult


logger = logging.getLogger(__name__)

HttpGet = Callable[..., Any]
ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"
TICKER_MAP = {
    "apple": "AAPL",
    "tesla": "TSLA",
    "nvidia": "NVDA",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
}


class FinanceAgent:
    def __init__(self, http_get: HttpGet | None = None, api_key: str | None = None, timeout: int = 15) -> None:
        self.http_get = http_get or requests.get
        self.api_key = api_key if api_key is not None else os.getenv("ALPHA_VANTAGE_API_KEY")
        self.timeout = timeout

    def search(self, query: str) -> list[AgentResult]:
        ticker = extract_ticker(query)
        if not ticker:
            return [_error_result("Could not determine a supported stock ticker from the query.")]
        if not self.api_key:
            return [_error_result("Finance API key is not configured. Set ALPHA_VANTAGE_API_KEY to enable finance lookups.", ticker)]

        try:
            if "earning" in query.lower():
                return [self._earnings_result(ticker)]
            return [self._quote_result(ticker)]
        except Exception as exc:
            logger.warning("Finance lookup failed for query=%r ticker=%s: %s", query, ticker, exc)
            return [_error_result(str(exc), ticker)]

    def _quote_result(self, ticker: str) -> AgentResult:
        data = self._call_alpha_vantage({"function": "GLOBAL_QUOTE", "symbol": ticker})
        quote = data.get("Global Quote") or {}
        price = quote.get("05. price")
        change = quote.get("09. change")
        change_percent = quote.get("10. change percent")
        if not price:
            raise RuntimeError("Alpha Vantage did not return a usable quote.")

        snippet = f"{ticker} latest quote: ${float(price):.2f}, change {change} ({change_percent})."
        return AgentResult(
            agent_name="finance",
            title=f"{ticker} stock quote",
            snippet=snippet,
            url=ALPHA_VANTAGE_URL,
            content=snippet,
            sources=[ALPHA_VANTAGE_URL],
            confidence=0.8,
            source_type="finance",
            status="success",
            metadata={"provider_used": "alpha_vantage", "ticker": ticker},
        )

    def _earnings_result(self, ticker: str) -> AgentResult:
        data = self._call_alpha_vantage({"function": "EARNINGS", "symbol": ticker})
        quarterly = data.get("quarterlyEarnings") or []
        if not quarterly:
            raise RuntimeError("Alpha Vantage did not return usable earnings data.")

        latest = quarterly[0]
        fiscal_date = latest.get("fiscalDateEnding", "unknown date")
        reported_eps = latest.get("reportedEPS", "unknown")
        estimated_eps = latest.get("estimatedEPS", "unknown")
        snippet = f"{ticker} latest reported earnings for {fiscal_date}: EPS {reported_eps}, estimated EPS {estimated_eps}."
        return AgentResult(
            agent_name="finance",
            title=f"{ticker} earnings",
            snippet=snippet,
            url=ALPHA_VANTAGE_URL,
            content=snippet,
            sources=[ALPHA_VANTAGE_URL],
            confidence=0.75,
            source_type="finance",
            status="success",
            metadata={"provider_used": "alpha_vantage", "ticker": ticker},
        )

    def _call_alpha_vantage(self, params: dict[str, str]) -> dict[str, Any]:
        request_params = {**params, "apikey": self.api_key}
        response = self.http_get(ALPHA_VANTAGE_URL, params=request_params, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        if "Error Message" in data:
            raise RuntimeError(data["Error Message"])
        if "Note" in data:
            raise RuntimeError(data["Note"])
        return data


def extract_ticker(query: str) -> str | None:
    lowered = query.lower()
    for company, ticker in TICKER_MAP.items():
        if re.search(rf"\b{re.escape(company)}(?:'s)?\b", lowered):
            return ticker

    ticker_match = re.search(r"\b[A-Z]{1,5}\b", query)
    return ticker_match.group(0) if ticker_match else None


def _error_result(error: str, ticker: str | None = None) -> AgentResult:
    title = f"{ticker} finance lookup" if ticker else "Finance lookup"
    return AgentResult(
        agent_name="finance",
        title=title,
        content="Finance lookup failed.",
        sources=[],
        confidence=0.0,
        source_type="finance",
        error=error,
        status="unavailable",
        metadata={
            "provider_used": "alpha_vantage",
            "ticker": ticker,
            "failure_reason": error,
        },
    )
