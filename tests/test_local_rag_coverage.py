from backend.rag.config import RAGConfig
from backend.rag.local_rag import LocalRAGService


class SimpleEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [1.0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _text in texts]


class PassthroughReranker:
    def rerank(self, query: str, candidates: list[dict], top_k: int = 20) -> list[dict]:
        return candidates[:top_k]


class CoverageVectorStore:
    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks

    def has_documents(self) -> bool:
        return bool(self.chunks)

    def document_count(self) -> int:
        return len(self.chunks)

    def source_files(self) -> list[str]:
        return ["sample.txt"]

    def metadata(self) -> dict:
        return {
            "embedding_model": "test",
            "chunk_profile": "semantic_similarity",
            "collection_name": "test_collection",
        }

    def query(self, query_embedding, top_k: int = 30) -> list[dict]:
        first = dict(self.chunks[0])
        first["dense_score"] = 1.0
        first["score"] = 1.0
        first["retrieval_sources"] = ["dense"]
        return [first]

    def all_chunks(self) -> list[dict]:
        return [dict(chunk) for chunk in self.chunks]


def make_service(chunks: list[dict]) -> LocalRAGService:
    return LocalRAGService(
        embeddings=SimpleEmbeddings(),
        vector_store=CoverageVectorStore(chunks),
        reranker=PassthroughReranker(),
        config=RAGConfig(
            chunk_profile="semantic_similarity",
            retrieval_mode="dense",
            use_reranker=False,
            final_top_k=1,
            max_evidence_chunks=12,
            dynamic_top_k=True,
            expand_neighbor_chunks=True,
            use_section_context=True,
        ),
    )


def chunk(text: str, index: int, section: str = "The Leviathan Class Submersibles") -> dict:
    return {
        "text": text,
        "metadata": {
            "source_file": "sample.txt",
            "chunk_id": f"chunk-{index}",
            "chunk_index": index,
            "section_title": section,
            "section_id": section.lower().replace(" ", "-"),
        },
    }


def test_coverage_retrieval_adds_leviathan_spec_subtopics() -> None:
    service = make_service(
        [
            chunk("Hull Composition: titanium ceramic laminate.", 0),
            chunk("Dimensions: 28 meters long and 6 meters wide.", 1),
            chunk("Propulsion: 120 kW pump jet for 72 hours.", 2),
            chunk("Crew Capacity: pilot, co-pilot, and two mission specialists.", 3),
        ]
    )

    result = service.search("According to the uploaded document, what were the key specifications of the Leviathan class submersibles?")

    metadata = result["retrieval_metadata"]
    assert metadata["coverage_retrieval_used"] is True
    assert metadata["covered_subtopics"] == ["Hull Composition", "Dimensions", "Propulsion", "Crew Capacity"]
    assert metadata["dynamic_top_k_used"] is True
    assert metadata["evidence_chunk_count"] > metadata["final_top_k"]
    assert len(result["retrieved_chunks"]) == 1
    assert len(result["evidence_chunks"]) > len(result["retrieved_chunks"])
    assert result["coverage_chunks"]
    assert "Propulsion" in result["answer"]
    assert "Crew Capacity" in result["answer"]


def test_coverage_retrieval_adds_phase_i_ii_iii() -> None:
    service = make_service(
        [
            chunk("Phase I: Initial survey mapped the trench.", 0, section="Phase I"),
            chunk("Phase II: Engineering trials validated the Nereus station.", 1, section="Phase II"),
            chunk("Phase III: Final descent completed the deep mission.", 2, section="Phase III"),
        ]
    )

    result = service.search("Compare Phase I, Phase II, and Phase III of Project Daedalus.")

    assert result["retrieval_metadata"]["covered_subtopics"] == ["Phase I", "Phase II", "Phase III"]
    assert "Phase II" in result["answer"]
    assert "Phase III" in result["answer"]


def test_aetherius_phase_comparison_uses_evidence_for_all_three_phases() -> None:
    service = make_service(
        [
            chunk(
                "Phase II: The Vanguard Habitats (2072 - 2080). Human colonists arrived, "
                "Aetherius Prime was inflated and stabilized on November 2, 2074, and companion "
                "habitats Secundus, Tertius, and Quartus formed the Cloud Archipelago.",
                28,
                section="Phase II",
            ),
            chunk(
                "Phase I: Orbital Mapping and Probing (2065 - 2070). This phase deployed "
                "24 synthetic aperture radar satellites and tested the Zephyr-Zero drone at "
                "52 km altitude for 400 days.",
                27,
                section="Phase I",
            ),
            chunk(
                "Phase III: The Atmospheric Purge (2082 - 2095). This phase began mass biological "
                "terraforming and resource extraction using atmospheric scoops to collect rare isotopes; "
                "the program became economically self-sustaining in 2089.",
                29,
                section="Phase III",
            ),
            chunk(
                "Current Status and Scientific Legacy. Current observations continue from orbital platforms.",
                30,
                section="Current Status and Scientific Legacy",
            ),
        ]
    )

    result = service.search("According to the uploaded document, compare Phase I, Phase II, and Phase III of Project Aetherius.")
    answer = result["answer"].lower()
    evidence_text = "\n".join(item["text"] for item in result["evidence_chunks"])

    assert result["retrieval_metadata"]["covered_subtopics"] == ["Phase I", "Phase II", "Phase III"]
    assert "Phase I: Orbital Mapping and Probing" in evidence_text
    assert "Phase II: The Vanguard Habitats" in evidence_text
    assert "Phase III: The Atmospheric Purge" in evidence_text
    assert "phase i" in answer
    assert "phase ii" in answer
    assert "phase iii" in answer
    assert "phase i" not in answer or "phase i is unavailable" not in answer
    assert "phase iii is unavailable" not in answer


def test_coverage_retrieval_adds_nereus_module_list() -> None:
    service = make_service(
        [
            chunk("Command module coordinated station operations.", 0, section="The Abyssal Station Nereus"),
            chunk("Research module held laboratories.", 1, section="The Abyssal Station Nereus"),
            chunk("Habitation module housed crew.", 2, section="The Abyssal Station Nereus"),
            chunk("Power Generation module supplied energy.", 3, section="The Abyssal Station Nereus"),
            chunk("Moon Pool module enabled submersible docking.", 4, section="The Abyssal Station Nereus"),
        ]
    )

    result = service.search("What was Abyssal Station Nereus and what modules did it contain?")

    assert all(module in result["retrieval_metadata"]["covered_subtopics"] for module in ["Command", "Research", "Habitation", "Power Generation", "Moon Pool"])
    assert "Moon Pool" in result["answer"]


def test_local_rag_guard_appends_omitted_spec_evidence(monkeypatch) -> None:
    import backend.rag.local_rag as local_rag

    service = make_service(
        [
            chunk("Hull Composition: titanium ceramic laminate.", 0),
            chunk("Propulsion: 120 kW pump jet for 72 hours.", 1),
            chunk("Crew Capacity: pilot, co-pilot, and two mission specialists.", 2),
        ]
    )
    monkeypatch.setattr(
        local_rag,
        "_build_answer",
        lambda query, chunks: "Based on the uploaded documents: Hull Composition is titanium. No other specifications are provided.",
    )

    result = service.search("What were the key specifications of the Leviathan class submersibles?")

    assert result["retrieval_metadata"]["rag_coverage_guard_applied"] is True
    assert result["retrieval_metadata"]["false_unavailable_repaired"] is True
    assert "Additional retrieved evidence" in result["answer"]
    assert "Propulsion: 120 kW" in result["answer"]
    assert "Crew Capacity" in result["answer"]


def test_local_rag_guard_repairs_false_unavailable_phase_claims(monkeypatch) -> None:
    import backend.rag.local_rag as local_rag

    service = make_service(
        [
            chunk("Phase I: Orbital Mapping and Probing (2065 - 2070). It deployed 24 radar satellites.", 0, section="Phase I"),
            chunk("Phase II: The Vanguard Habitats (2072 - 2080). Human colonists stabilized Aetherius Prime.", 1, section="Phase II"),
            chunk("Phase III: The Atmospheric Purge (2082 - 2095). Atmospheric scoops collected rare isotopes.", 2, section="Phase III"),
        ]
    )
    monkeypatch.setattr(
        local_rag,
        "_build_answer",
        lambda query, chunks: "Based on the uploaded documents: Phase II is described. Phase I and Phase III are not explicitly described.",
    )

    result = service.search("Compare Phase I, Phase II, and Phase III of Project Aetherius.")

    metadata = result["retrieval_metadata"]
    assert metadata["rag_coverage_guard_applied"] is True
    assert metadata["false_unavailable_repaired"] is True
    assert metadata["false_unavailable_subtopics"] == ["Phase I", "Phase III"]
    assert "Phase I: Phase I: Orbital Mapping and Probing" in result["answer"]
    assert "Phase III: Phase III: The Atmospheric Purge" in result["answer"]


def test_duplicate_document_groups_are_reported() -> None:
    chunks = [
        {
            "text": "Same content",
            "metadata": {
                "source_file": "sample.txt",
                "chunk_id": "a",
                "chunk_index": 0,
                "document_hash": "hash-1",
            },
        },
        {
            "text": "Same content",
            "metadata": {
                "source_file": "sample-17aa0b96.txt",
                "chunk_id": "b",
                "chunk_index": 1,
                "document_hash": "hash-1",
            },
        },
    ]
    service = make_service(chunks)

    state = service.document_state()

    assert any("sample.txt" in group and "sample-17aa0b96.txt" in group for group in state["duplicate_source_groups"])
