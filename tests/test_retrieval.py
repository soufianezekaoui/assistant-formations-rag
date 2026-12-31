import numpy as np
import pytest

from formation_rag.chunking import OVERVIEW_ID, chunk_courses
from formation_rag.retrieval import Retriever, tokenize


@pytest.fixture(scope="module")
def retriever(courses):
    return Retriever(chunk_courses(courses))


class FakeEmbedding:
    """Tiny deterministic model, so the tests never download anything."""

    vocabulary = ["docker", "python", "scrum", "sql"]

    def embed(self, texts):
        for text in texts:
            yield np.array([text.lower().count(w) for w in self.vocabulary] + [0.1])


def test_tokenize_ignores_accents_plurals_and_stopwords():
    assert tokenize("Les prérequis") == tokenize("PRÉREQUIS")
    assert tokenize("conteneurs") == tokenize("conteneur")


@pytest.mark.parametrize(
    ("question", "course_id", "section"),
    [
        ("Combien coûte la formation Docker ?", "OPS-210", "Informations pratiques"),
        ("Quels prérequis pour le machine learning ?", "ML-301", "Prérequis"),
        ("Quel est le programme de la formation SQL ?", "SQL-110", "Programme"),
    ],
)
def test_right_chunk_is_first(retriever, question, course_id, section):
    result = retriever.search(question)
    assert (result.chunks[0].course_id, result.chunks[0].section) == (course_id, section)
    assert result.in_scope


@pytest.mark.parametrize(
    "question", ["Quelles formations proposez-vous ?", "Quelle est la formation la moins chère ?"]
)
def test_catalogue_questions_use_the_overview(retriever, question):
    result = retriever.search(question)
    assert result.chunks[0].course_id == OVERVIEW_ID
    assert result.in_scope


@pytest.mark.parametrize(
    "question", ["Quelle est la capitale de l'Australie ?", "Une recette de crêpes ?", "", "???"]
)
def test_out_of_scope_questions_are_detected(retriever, question):
    assert not retriever.search(question).in_scope


def test_typos_are_corrected(retriever):
    assert retriever.search("prix formation dokcer").chunks[0].course_id == "OPS-210"


def test_top_k_is_respected(retriever):
    assert len(retriever.search("Python", top_k=2).chunks) == 2


@pytest.mark.parametrize("strategy", ["dense", "hybrid"])
def test_embeddings_strategies(courses, strategy):
    retriever = Retriever(chunk_courses(courses), strategy, dense_model=FakeEmbedding())
    result = retriever.search("scrum")
    assert result.chunks[0].course_id == "AGI-150"
    assert result.in_scope


def test_unknown_strategy_is_rejected(courses):
    with pytest.raises(ValueError, match="Unknown retriever"):
        Retriever(chunk_courses(courses), "magic")
