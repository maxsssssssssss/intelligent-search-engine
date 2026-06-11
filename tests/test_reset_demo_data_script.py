from pathlib import Path


def test_reset_demo_data_script_exists_and_preserves_env() -> None:
    script = Path("scripts/reset_demo_data.ps1")

    assert script.exists()
    text = script.read_text(encoding="utf-8")
    assert "data\\uploads" in text
    assert "data\\chroma" in text
    assert "data\\cache" in text
    assert "Remove-Item -Recurse -Force .env" not in text
    assert "Remove-Item .env" not in text
