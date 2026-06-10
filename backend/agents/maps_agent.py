import logging
import os
import re
from collections.abc import Callable
from typing import Any

import requests

from backend.schemas import AgentResult


logger = logging.getLogger(__name__)

HttpGet = Callable[..., Any]
GOOGLE_PLACES_URL = "https://maps.googleapis.com/maps/api/place/textsearch/json"
GOOGLE_MAPS_SEARCH_URL = "https://www.google.com/maps/search/"


class MapsAgent:
    def __init__(self, http_get: HttpGet | None = None, api_key: str | None = None, timeout: int = 15) -> None:
        self.http_get = http_get or requests.get
        self.api_key = api_key if api_key is not None else os.getenv("GOOGLE_MAPS_API_KEY")
        self.timeout = timeout

    def search(self, query: str) -> list[AgentResult]:
        place_type, location = extract_place_query(query)
        if not location:
            return [_error_result("Could not determine a maps location from the query.")]
        if not self.api_key:
            return [_error_result("Google Maps API key is not configured. Set GOOGLE_MAPS_API_KEY to enable maps lookups.")]

        search_text = f"{place_type} near {location}".strip()
        try:
            response = self.http_get(
                GOOGLE_PLACES_URL,
                params={"query": search_text, "key": self.api_key},
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            status = data.get("status")
            if status not in {None, "OK", "ZERO_RESULTS"}:
                raise RuntimeError(data.get("error_message") or f"Google Places returned status {status}.")

            places = data.get("results") or []
            if not places:
                return [_error_result(f"No places found for '{search_text}'.")]
            return [self._normalize_place(place, search_text) for place in places[:3]]
        except Exception as exc:
            logger.warning("Maps lookup failed for query=%r: %s", query, exc)
            return [_error_result(str(exc))]

    def _normalize_place(self, place: dict[str, Any], search_text: str) -> AgentResult:
        name = place.get("name") or "Unnamed place"
        address = place.get("formatted_address") or place.get("vicinity") or "address unavailable"
        rating = place.get("rating")
        rating_text = f", rating {rating}" if rating is not None else ""
        snippet = f"{name}: {address}{rating_text}."
        url = f"{GOOGLE_MAPS_SEARCH_URL}{requests.utils.quote(f'{name} {address}')}"
        return AgentResult(
            agent_name="maps",
            title=f"Map result for {search_text}",
            snippet=snippet,
            url=url,
            content=snippet,
            sources=[url],
            confidence=0.75,
            source_type="maps",
        )


def extract_place_query(query: str) -> tuple[str, str | None]:
    cleaned = query.strip().rstrip("?.!")
    lowered = cleaned.lower()
    place_type = "places"

    type_patterns = [
        (r"\brestaurants?\b", "restaurants"),
        (r"\bcoffee shops?\b", "coffee shops"),
        (r"\bhospitals?\b", "hospitals"),
        (r"\bhotels?\b", "hotels"),
        (r"\bplaces?\b", "places"),
    ]
    for pattern, label in type_patterns:
        if re.search(pattern, lowered):
            place_type = label
            break

    patterns = [
        r"\bnearby\s+.+?\s+in\s+(.+)$",
        r"\bnear\s+(.+)$",
        r"\bin\s+(.+)$",
        r"\bare\s+near\s+(.+)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            location = match.group(1).strip(" ,")
            return place_type, location or None

    return place_type, None


def _error_result(error: str) -> AgentResult:
    return AgentResult(
        agent_name="maps",
        content="Maps lookup failed.",
        sources=[],
        confidence=0.0,
        source_type="maps",
        error=error,
    )
