"""Quality gate: the build fails if a change makes the search worse."""

import json
import sys
from pathlib import Path

from formation_rag.chunking import chunk_courses
from formation_rag.retrieval import Retriever

EVALUATION = Path(__file__).parents[1] / "evaluation"
sys.path.insert(0, str(EVALUATION))

from evaluate import evaluate  # noqa: E402

QUESTIONS = json.loads((EVALUATION / "questions.json").read_text(encoding="utf-8"))


def test_expected_answers_exist_in_the_catalogue(courses):
    chunks = chunk_courses(courses)
    for q in QUESTIONS:
        if q["course_id"] is not None:
            assert any(
                (c.course_id, c.section) == (q["course_id"], q["section"])
                and q["expected"] in c.content
                for c in chunks
            ), q["question"]


def test_search_quality_does_not_regress(courses):
    metrics = evaluate(Retriever(chunk_courses(courses)), QUESTIONS)
    assert metrics["hit@4"] >= 0.95
    assert metrics["mrr"] >= 0.80
    assert metrics["refused"] >= 0.85
