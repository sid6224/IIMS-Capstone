from pathlib import Path
from typing import Dict

PROMPT_DIR = Path(__file__).parent / "prompts"

PROMPT_FILES = {
    "zero_shot": "zero_shot.txt",
    "few_shot": "few_shot.txt",
    "chain_of_thought": "chain_of_thought.txt",
    "negative_prompting": "negative_prompting.txt",
    "structured_output": "structured_output.txt",
}


class PromptLibrary:
    def __init__(self):
        self.templates: Dict[str, str] = {}
        for name, filename in PROMPT_FILES.items():
            path = PROMPT_DIR / filename
            self.templates[name] = path.read_text(encoding="utf-8")

    def list_techniques(self):
        return list(self.templates.keys())

    def render(self, technique: str, rag_context: str, question: str) -> str:
        template = self.templates.get(technique)
        if not template:
            raise ValueError(f"Unknown prompt technique: {technique}")
        return template.format(
            rag_context=rag_context or "No internal context available.",
            question=question,
        )
