from backend.services.cache_service import CacheService, stable_cache_key


def test_cache_set_get_works(tmp_path) -> None:
    cache = CacheService(cache_dir=tmp_path / "cache")

    stored = cache.set(
        "web_search",
        "latest news ai agents",
        [{"title": "AI agents"}],
        params={"topic": "AI"},
    )
    lookup = cache.get(
        "web_search",
        "latest news ai agents",
        params={"topic": "AI"},
    )

    assert stored.cache_hit is True
    assert lookup.cache_hit is True
    assert lookup.value == [{"title": "AI agents"}]
    assert lookup.ttl_seconds == 1800
    assert lookup.cache_key == stored.cache_key


def test_stable_cache_keys_are_normalized() -> None:
    first = stable_cache_key(
        "finance",
        " NVDA ",
        {"ticker": "nvda", "unused": None},
    )
    second = stable_cache_key(
        "finance",
        "nvda",
        {"unused": None, "ticker": "NVDA"},
    )

    assert first == second


def test_expired_cache_entry_is_treated_as_miss(tmp_path) -> None:
    cache = CacheService(cache_dir=tmp_path / "cache", ttl_by_source={"web_search": 0})
    cache.set("web_search", "latest news", {"ok": True})

    lookup = cache.get("web_search", "latest news")

    assert lookup.cache_hit is False
