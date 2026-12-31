"""Measure search quality and refusals on questions with known answers.

Usage: python evaluation/evaluate.py [--dense] [--verbose]
"""

import argparse
import json
from pathlib import Path

from formation_rag.chunking import chunk_courses
from formation_rag.config import CATALOGUE_DIR
from formation_rag.parsing import load_catalogue
from formation_rag.retrieval import Retriever

QUESTIONS = Path(__file__).with_name("questions.json")
TOP_K = 4


def evaluate(retriever: Retriever, questions: list[dict], verbose: bool = False) -> dict:
    """Hit@k: right chunk in the first k results. MRR: average of 1 / rank of the right chunk."""
    ranks, accepted, refused = [], [], []
    for q in questions:
        result = retriever.search(q["question"], TOP_K)
        if q["course_id"] is None:
            refused.append(not result.in_scope)
            ok = refused[-1]
        else:
            found = [
                (c.course_id, c.section) == (q["course_id"], q["section"])
                and q["expected"] in c.content
                for c in result.chunks
            ]
            ranks.append(found.index(True) + 1 if True in found else None)
            accepted.append(result.in_scope)
            ok = ranks[-1] == 1 and accepted[-1]
        if verbose and not ok:
            top = result.chunks[0].source
            print(f"  ! {q['question']} -> {top} (in scope: {result.in_scope})")

    return {
        "hit@1": sum(r == 1 for r in ranks) / len(ranks),
        "hit@4": sum(r is not None for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
        "accepted": sum(accepted) / len(accepted),
        "refused": sum(refused) / len(refused),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true", help="also evaluate the embeddings")
    parser.add_argument("--verbose", action="store_true", help="show imperfect answers")
    args = parser.parse_args()

    chunks = chunk_courses(load_catalogue(CATALOGUE_DIR))
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    strategies = ["bm25"] + (["dense", "hybrid"] if args.dense else [])

    for split in ("dev", "test"):
        subset = [q for q in questions if q["split"] == split]
        if not subset:
            continue
        print(f"\n{split} ({len(subset)} questions)")
        print(f"{'strategy':<13} hit@1  hit@4    mrr  accepted  refused")
        for name in strategies:
            m = evaluate(Retriever(chunks, name), subset, args.verbose)
            print(
                f"{name:<13} {m['hit@1']:>5.0%}  {m['hit@4']:>5.0%}  {m['mrr']:>5.2f}"
                f"  {m['accepted']:>8.0%}  {m['refused']:>7.0%}"
            )


if __name__ == "__main__":
    main()
