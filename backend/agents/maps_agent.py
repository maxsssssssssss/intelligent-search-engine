import logging
import os
import re
from collections.abc import Callable
from typing import Any

import requests

from backend.schemas import AgentResult


logger = logging.getLogger(__name__)

HttpGet = Callable[..., Any]
GEOAPIFY_GEOCODE_URL = "https://api.geoapify.com/v1/geocode/search"
GEOAPIFY_PLACES_URL = "https://api.geoapify.com/v2/places"
GEOAPIFY_MAPS_SEARCH_URL = "https://www.geoapify.com/places/"
PLACE_CATEGORIES = {
    "restaurants": "catering.restaurant",
    "coffee shops": "catering.cafe",
    "hospitals": "healthcare.hospital",
    "hotels": "accommodation.hotel",
    "places": "commercial",
}


class MapsAgent:
    def __init__(self, http_get: HttpGet | None = None, api_key: str | None = None, timeout: int = 15) -> None:
        self.http_get = http_get or requests.get
        self.api_key = api_key if api_key is not None else os.getenv("GEOAPIFY_API_KEY")
        self.timeout = timeout

    def search(self, query: str) -> list[AgentResult]:
        place_type, location = extract_place_query(query)
        if not location:
            return [_error_result("Could not determine a maps location from the query.")]
        if not self.api_key:
            return [_error_result("Geoapify API key is not configured. Set GEOAPIFY_API_KEY to enable maps lookups.")]

        search_text = f"{place_type} near {location}".strip()
        try:
            longitude, latitude = self._geocode(location)
            response = self.http_get(
                GEOAPIFY_PLACES_URL,
                params={
                    "categories": PLACE_CATEGORIES.get(place_type, "commercial"),
                    "filter": f"circle:{longitude},{latitude},5000",
                    "bias": f"proximity:{longitude},{latitude}",
                    "limit": 3,
                    "apiKey": self.api_key,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            places = data.get("features") or []
            if not places:
                return [_error_result(f"No places found for '{search_text}'.")]
            return [self._normalize_place(place, search_text) for place in places[:3]]
        except Exception as exc:
            logger.warning("Maps lookup failed for query=%r: %s", query, exc)
            return [_error_result(str(exc))]

    def _geocode(self, location: str) -> tuple[float, float]:
        response = self.http_get(
            GEOAPIFY_GEOCODE_URL,
            params={"text": location, "limit": 1, "apiKey": self.api_key},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        features = data.get("features") or []
        if not features:
            raise RuntimeError(f"No geocoding result found for '{location}'.")
        properties = features[0].get("properties", {})
        longitude = properties.get("lon")
        latitude = properties.get("lat")
        if longitude is None or latitude is None:
            geometry = features[0].get("geometry", {})
            coordinates = geometry.get("coordinates") or []
            if len(coordinates) >= 2:
                longitude, latitude = coordinates[0], coordinates[1]
        if longitude is None or latitude is None:
            raise RuntimeError(f"Geoapify did not return coordinates for '{location}'.")
        return float(longitude), float(latitude)

    def _normalize_place(self, place: dict[str, Any], search_text: str) -> AgentResult:
        properties = place.get("properties", place)
        name = properties.get("name") or "Unnamed place"
        address = properties.get("formatted") or properties.get("address_line2") or "address unavailable"
        rating = properties.get("rating")
        rating_text = f", rating {rating}" if rating is not None else ""
        snippet = f"{name}: {address}{rating_text}."
        url = properties.get("website") or f"{GEOAPIFY_MAPS_SEARCH_URL}?text={requests.utils.quote(f'{name} {address}')}"
        return AgentResult(
            agent_name="maps",
            title=f"Map result for {search_text}",
            snippet=snippet,
            url=url,
            content=snippet,
            sources=[url],
            confidence=0.75,
            source_type="maps",
            status="success",
            metadata={"provider_used": "geoapify", "normalized_query": search_text},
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
        status="unavailable",
        metadata={"provider_used": "geoapify", "failure_reason": error},
    )
