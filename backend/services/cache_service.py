import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CACHE_TTL_SECONDS: dict[str, int | None] = {
    "web_search": 1800,
    "weather": 900,
    "finance": 300,
    "maps": 86400,
    "navigation": 86400,
    "local_rag": None,
}

CACHEABLE_SOURCES = {
    source for source, ttl in CACHE_TTL_SECONDS.items() if ttl is not None
}


@dataclass(frozen=True)
class CacheLookup:
    cache_hit: bool
    value: Any
    cache_key: str
    ttl_seconds: int | None
    cached_at: float | None = None


class CacheService:
    def __init__(
        self,
        cache_dir: str | Path = "data/cache",
        ttl_by_source: dict[str, int | None] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.ttl_by_source = ttl_by_source or CACHE_TTL_SECONDS
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(
        self,
        source_name: str,
        cleaned_query: str,
        params: dict[str, Any] | None = None,
    ) -> CacheLookup:
        cache_key = stable_cache_key(source_name, cleaned_query, params)
        ttl_seconds = self.ttl_by_source.get(source_name)
        path = self._path_for_key(cache_key)
        if ttl_seconds is None or not path.exists():
            return CacheLookup(False, None, cache_key, ttl_seconds)

        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return CacheLookup(False, None, cache_key, ttl_seconds)

        cached_at = float(entry.get("cached_at", 0.0))
        entry_ttl = int(entry.get("ttl_seconds", ttl_seconds))
        if time.time() - cached_at >= entry_ttl:
            try:
                path.unlink()
            except OSError:
                pass
            return CacheLookup(False, None, cache_key, ttl_seconds)

        return CacheLookup(
            cache_hit=True,
            value=entry.get("value"),
            cache_key=cache_key,
            ttl_seconds=entry_ttl,
            cached_at=cached_at,
        )

    def set(
        self,
        source_name: str,
        cleaned_query: str,
        value: Any,
        params: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
    ) -> CacheLookup:
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_by_source.get(source_name)
        cache_key = stable_cache_key(source_name, cleaned_query, params)
        if ttl is None:
            return CacheLookup(False, None, cache_key, ttl)

        cached_at = time.time()
        entry = {
            "cache_key": cache_key,
            "source_name": source_name,
            "ttl_seconds": ttl,
            "cached_at": cached_at,
            "value": value,
        }
        self._path_for_key(cache_key).write_text(
            json.dumps(entry, sort_keys=True),
            encoding="utf-8",
        )
        return CacheLookup(True, value, cache_key, ttl, cached_at)

    def metadata_for(
        self,
        source_name: str,
        cleaned_query: str,
        params: dict[str, Any] | None = None,
    ) -> CacheLookup:
        return CacheLookup(
            cache_hit=False,
            value=None,
            cache_key=stable_cache_key(source_name, cleaned_query, params),
            ttl_seconds=self.ttl_by_source.get(source_name),
        )

    def is_cacheable_source(self, source_name: str) -> bool:
        return source_name in CACHEABLE_SOURCES

    def _path_for_key(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"


def stable_cache_key(
    source_name: str,
    cleaned_query: str,
    params: dict[str, Any] | None = None,
) -> str:
    payload = {
        "source": source_name,
        "query": normalize_cache_text(cleaned_query),
        "params": _normalize_params(params or {}),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def normalize_cache_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def _normalize_params(params: dict[str, Any]) -> dict[str, Any]:
    normalized = {}
    for key, value in sorted(params.items()):
        if value is None:
            normalized[key] = None
        elif isinstance(value, (str, int, float, bool)):
            normalized[key] = normalize_cache_text(value) if isinstance(value, str) else value
        else:
            normalized[key] = normalize_cache_text(str(value))
    return normalized
