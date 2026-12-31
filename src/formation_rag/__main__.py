"""Command line: python -m formation_rag "Combien coûte la formation Docker ?" """

import sys

from formation_rag.assistant import Assistant
from formation_rag.config import load_settings


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit('Usage : python -m formation_rag "Votre question"')
    answer = Assistant(load_settings()).ask(question)
    if answer.warning:
        print(f"Attention : {answer.warning}\n", file=sys.stderr)
    print(answer.text)
    if answer.sources:
        print("\nSources :")
        for i, chunk in enumerate(answer.sources, start=1):
            print(f"  [{i}] {chunk.source}")


if __name__ == "__main__":
    main()
