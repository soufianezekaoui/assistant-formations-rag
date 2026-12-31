import pytest

from formation_rag.parsing import load_catalogue, parse_course


def test_catalogue_contains_ten_unique_courses(courses):
    assert len(courses) == 10
    assert len({course.id for course in courses}) == 10


def test_every_course_is_complete(courses):
    facts = {"Durée", "Prix", "Niveau", "Format", "Prochaines sessions"}
    for course in courses:
        assert set(course.facts) == facts, course.id
        assert len(course.sections) == 6, course.id
        assert all(course.sections.values()), course.id


def test_known_values_are_extracted(courses):
    docker = next(c for c in courses if c.id == "OPS-210")
    assert docker.title == "Docker et Kubernetes"
    assert docker.facts["Prix"] == "1 790 € HT"
    assert "- Écrire un Dockerfile optimisé" in docker.sections["Objectifs"]


def test_menu_and_footer_are_ignored(courses):
    text = " ".join(" ".join(c.sections.values()) for c in courses)
    assert "novea.example" not in text
    assert "Accueil" not in text


def test_invalid_page_is_rejected():
    with pytest.raises(ValueError, match="article"):
        parse_course("<html><body><p>Page vide</p></body></html>")


def test_empty_folder_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_catalogue(tmp_path)
