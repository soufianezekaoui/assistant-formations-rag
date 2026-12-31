"""Read the HTML catalogue and turn each page into a structured Course."""

from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup


@dataclass(frozen=True)
class Course:
    id: str
    title: str
    facts: dict[str, str]  # "Durée" -> "3 jours", "Prix" -> "1 290 € HT", ...
    sections: dict[str, str]  # "Programme" -> plain text


def _clean(text: str) -> str:
    return " ".join(text.split())


def parse_course(html: str) -> Course:
    """Parse one course page. Only <article> is read, so menus and footers are ignored."""
    article = BeautifulSoup(html, "html.parser").find("article")
    if article is None or not article.get("data-id") or article.h1 is None:
        raise ValueError("Invalid course page: <article data-id> with an <h1> is required")

    facts = {
        _clean(dt.get_text()): _clean(dt.find_next_sibling("dd").get_text())
        for dt in article.select("dl > dt")
    }
    sections = {}
    for section in article.find_all("section"):
        blocks = []
        for tag in section.find_all(["p", "li"]):
            prefix = "- " if tag.name == "li" else ""
            blocks.append(prefix + _clean(tag.get_text()))
        sections[_clean(section.h2.get_text())] = "\n".join(blocks)

    return Course(article["data-id"], _clean(article.h1.get_text()), facts, sections)


def load_catalogue(folder: Path) -> list[Course]:
    """Load every course page of the folder (index.html is only a menu)."""
    pages = sorted(p for p in Path(folder).glob("*.html") if p.name != "index.html")
    if not pages:
        raise FileNotFoundError(f"No course page found in {folder}")
    courses = []
    for page in pages:
        try:
            courses.append(parse_course(page.read_text(encoding="utf-8")))
        except ValueError as error:
            raise ValueError(f"{page.name}: {error}") from error
    return courses
