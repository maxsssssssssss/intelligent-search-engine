import sys
import types

from backend.rag.chunker import chunk_documents
from backend.rag.config import RAGConfig, normalize_chunk_profile
from backend.rag.document_loader import DocumentPage
from backend.rag.semantic_chunker import semantic_chunk_page, split_sentences


class TopicEmbeddings:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "router" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            elif "weather" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            elif "finance" in lowered or "stock" in lowered:
                vectors.append([0.0, 0.0, 1.0])
            else:
                vectors.append([0.7, 0.7, 0.0])
        return vectors


class FailingEmbeddings:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding failed")


def semantic_config(**overrides) -> RAGConfig:
    values = {
        "chunk_profile": "semantic_similarity",
        "semantic_sentence_splitter": "regex",
        "semantic_similarity_threshold": 0.5,
        "semantic_min_chars": 20,
        "semantic_max_chars": 220,
        "semantic_min_sentences": 1,
        "semantic_max_sentences": 4,
        "semantic_batch_size": 4,
        "semantic_use_ruptures": False,
        "semantic_coarse_chars": 3000,
    }
    values.update(overrides)
    return RAGConfig(**values)


def page(text: str, file_type: str = "txt") -> DocumentPage:
    return DocumentPage(text=text, source_file=f"demo.{file_type}", file_type=file_type)


def test_semantic_aliases_normalize_to_semantic_similarity() -> None:
    assert normalize_chunk_profile("semantic") == "semantic_similarity"
    assert normalize_chunk_profile("semantic_ruptures") == "semantic_similarity"


def test_sentence_splitter_preserves_sentence_boundaries_without_broken_starts() -> None:
    text = "Router Agent selects sources. Weather Agent checks forecasts. Finance Agent gets stock quotes."

    sentences = split_sentences(text, preferred="regex")
    chunks = semantic_chunk_page(page(text), config=semantic_config(), embeddings=TopicEmbeddings())

    assert sentences[0] == "Router Agent selects sources."
    assert all(not chunk.text.startswith(("ther Agent", "s available", "ten query", "ison NJ")) for chunk in chunks)
    assert all(chunk.text.endswith((".", "!", "?")) for chunk in chunks)


def test_semantic_chunking_separates_topic_shifts() -> None:
    text = (
        "Router Agent selects sources. Router Agent rewrites the query. "
        "Weather Agent checks forecasts. Weather Agent reports rain. "
        "Finance Agent gets stock quotes. Finance Agent reports NVDA prices."
    )

    chunks = semantic_chunk_page(page(text), config=semantic_config(semantic_max_sentences=3), embeddings=TopicEmbeddings())
    chunk_texts = [chunk.text for chunk in chunks]

    assert any("Router Agent selects sources" in text and "Finance Agent" not in text for text in chunk_texts)
    assert any("Weather Agent checks forecasts" in text for text in chunk_texts)
    assert any("Finance Agent gets stock quotes" in text for text in chunk_texts)


def test_semantic_long_document_uses_coarse_windows_and_batched_embeddings() -> None:
    text = " ".join(f"Router sentence {index} explains routing." for index in range(30))
    embeddings = TopicEmbeddings()

    chunks = semantic_chunk_page(
        page(text),
        config=semantic_config(semantic_coarse_chars=180, semantic_batch_size=5, semantic_max_sentences=6),
        embeddings=embeddings,
    )

    assert chunks
    assert chunks[0].metadata["semantic_coarse_window_used"] is True
    assert chunks[0].metadata["semantic_coarse_window_count"] > 1
    assert max(len(call) for call in embeddings.calls) <= 5
    assert any(len(call) > 1 for call in embeddings.calls)


def test_semantic_ruptures_success_sets_metadata(monkeypatch) -> None:
    class FakePelt:
        def __init__(self, model):
            self.model = model

        def fit(self, embeddings):
            return self

        def predict(self, pen):
            return [2, 4]

    fake_ruptures = types.SimpleNamespace(Pelt=FakePelt)
    monkeypatch.setitem(sys.modules, "ruptures", fake_ruptures)

    chunks = semantic_chunk_page(
        page("Router one. Router two. Weather one. Weather two."),
        config=semantic_config(semantic_use_ruptures=True, semantic_min_sentences=1),
        embeddings=TopicEmbeddings(),
    )

    assert chunks[0].metadata["ruptures_used"] is True
    assert chunks[0].metadata["semantic_break_method"] == "ruptures"


def test_semantic_ruptures_error_falls_back_to_similarity_threshold(monkeypatch) -> None:
    class BrokenPelt:
        def __init__(self, model):
            pass

        def fit(self, embeddings):
            raise RuntimeError("ruptures failed")

    monkeypatch.setitem(sys.modules, "ruptures", types.SimpleNamespace(Pelt=BrokenPelt))

    chunks = semantic_chunk_page(
        page("Router one. Router two. Weather one. Weather two."),
        config=semantic_config(semantic_use_ruptures=True),
        embeddings=TopicEmbeddings(),
    )

    assert chunks[0].metadata["ruptures_used"] is False
    assert chunks[0].metadata["semantic_break_method"] == "similarity_threshold"


def test_semantic_embedding_failure_falls_back_with_metadata() -> None:
    chunks = semantic_chunk_page(
        page("Router Agent selects sources. Weather Agent checks forecasts."),
        config=semantic_config(),
        embeddings=FailingEmbeddings(),
    )

    assert chunks
    assert chunks[0].metadata["semantic_fallback_used"] is True
    assert chunks[0].metadata["semantic_fallback_reason"] == "embedding failed"
    assert chunks[0].metadata["semantic_break_method"] == "fallback"


def test_chunk_documents_semantic_profile_adds_required_metadata() -> None:
    chunks = chunk_documents(
        [page("Router Agent selects sources. Weather Agent checks forecasts.")],
        profile="semantic",
        config=semantic_config(),
        embeddings=TopicEmbeddings(),
    )

    assert chunks
    metadata = chunks[0].metadata
    assert metadata["chunk_strategy"] == "semantic_similarity"
    assert metadata["semantic_chunking_used"] is True
    assert metadata["semantic_fallback_used"] is False
    assert metadata["semantic_chunk_sentence_count"] >= 1
    assert metadata["chunk_id"]
    assert metadata["parent_id"]


def test_semantic_markdown_preserves_heading_metadata() -> None:
    chunks = chunk_documents(
        [page("# Router\nRouter Agent selects sources.\n\n## Weather\nWeather Agent checks forecasts.", file_type="md")],
        profile="semantic_similarity",
        config=semantic_config(),
        embeddings=TopicEmbeddings(),
    )

    headings = {chunk.metadata.get("heading") for chunk in chunks}
    assert "Router" in headings
    assert "Weather" in headings


def test_semantic_leviathan_section_preserves_section_title_and_spec_labels() -> None:
    text = (
        "The Leviathan Class Submersibles\n"
        "Hull Composition: titanium ceramic laminate.\n"
        "Dimensions: 28 meters long.\n"
        "Propulsion: 120 kW pump jet for 72 hours.\n"
        "Crew Capacity: pilot, co-pilot, and two mission specialists."
    )

    chunks = chunk_documents(
        [page(text)],
        profile="semantic_similarity",
        config=semantic_config(semantic_max_sentences=10, semantic_max_chars=1000),
        embeddings=TopicEmbeddings(),
    )

    assert chunks
    assert all(chunk.metadata.get("section_title") == "The Leviathan Class Submersibles" for chunk in chunks)
    combined = " ".join(chunk.text for chunk in chunks)
    assert "Hull Composition:" in combined
    assert "Propulsion:" in combined
    assert "Crew Capacity:" in combined
    assert all(not chunk.text.startswith(("ther Agent", "s available", "ten query", "ison NJ")) for chunk in chunks)
