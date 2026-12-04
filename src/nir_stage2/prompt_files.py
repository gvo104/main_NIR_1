"""Repository-owned prompt text, separate from rendering and search logic."""

from pathlib import Path

PROMPT_DIRECTORY = Path(__file__).resolve().parents[2] / "prompts" / "stage2"


def load_prompt(name: str) -> str:
    """Keep the source file readable without adding its final newline to requests."""
    return (PROMPT_DIRECTORY / name).read_text(encoding="utf-8").rstrip("\n")
