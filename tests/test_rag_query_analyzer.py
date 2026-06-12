from backend.rag.query_analyzer import analyze_rag_query


def test_leviathan_specs_query_requires_spec_subtopics() -> None:
    analysis = analyze_rag_query("What were the key specifications of the Leviathan class submersibles?")

    assert analysis.required_subtopics == ["Hull Composition", "Dimensions", "Propulsion", "Crew Capacity"]
    assert analysis.focus_terms == ["Leviathan"]


def test_phase_comparison_query_requires_all_phases() -> None:
    analysis = analyze_rag_query("Compare Phase I, Phase II, and Phase III of Project Daedalus.")

    assert analysis.required_subtopics == ["Phase I", "Phase II", "Phase III"]


def test_nereus_modules_query_requires_module_names() -> None:
    analysis = analyze_rag_query("What was Abyssal Station Nereus and what modules did it contain?")

    assert "The Abyssal Station Nereus" in analysis.required_subtopics
    assert "permanent abyssal habitat" in analysis.required_subtopics
    assert "anchored at 4,000 meters" in analysis.required_subtopics
    assert all(module in analysis.required_subtopics for module in ["Command", "Research", "Habitation", "Power Generation", "Moon Pool"])
    assert analysis.focus_terms == ["Nereus"]
