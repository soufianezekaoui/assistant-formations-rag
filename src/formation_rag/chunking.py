"""Split courses into chunks, one per section, each carrying its course title."""

import re
from dataclasses import dataclass

from formation_rag.parsing import Course

MAX_CHARS = 600
OVERVIEW_ID = "CATALOGUE"
FACTS_SECTION = "Informations pratiques"


@dataclass(frozen=True)
class Chunk:
    course_id: str
    title: str
    section: str
    content: str

    @property
    def text(self) -> str:
        """Text that is indexed: the header keeps the chunk understandable on its own."""
        return f"{self.title} ({self.course_id}) | {self.section}\n{self.content}"

    @property
    def source(self) -> str:
        return f"{self.title} ({self.course_id}), {self.section}"


def split_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split on lines and sentences. The last unit is repeated in the next part (overlap)."""
    if len(text) <= max_chars:
        return [text]
    units = [u for line in text.split("\n") for u in re.split(r"(?<=[.!?]) +", line) if u]
    parts, current = [], []
    for unit in units:
        if current and len("\n".join([*current, unit])) > max_chars:
            parts.append("\n".join(current))
            overlap = current[-1]
            current = [overlap] if len(overlap) + len(unit) < max_chars else []
        current.append(unit)
    parts.append("\n".join(current))
    return parts


def build_overview(courses: list[Course]) -> Chunk:
    """One chunk listing all courses, for questions about the whole catalogue."""
    lines = ["Liste de toutes les formations proposées, pour comparer prix, durées et niveaux."]
    for c in courses:
        facts = ", ".join(c.facts[key] for key in ("Durée", "Prix", "Niveau", "Format"))
        lines.append(f"- {c.title} ({c.id}) : {facts}")
    return Chunk(OVERVIEW_ID, "Vue d'ensemble du catalogue", "Liste", "\n".join(lines))


def chunk_courses(courses: list[Course], max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks = [build_overview(courses)]
    for course in courses:
        facts = "\n".join(f"- {key} : {value}" for key, value in course.facts.items())
        for section, text in {FACTS_SECTION: facts, **course.sections}.items():
            for part in split_text(text, max_chars):
                chunks.append(Chunk(course.id, course.title, section, part))
    return chunks
