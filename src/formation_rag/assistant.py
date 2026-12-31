"""The full pipeline: question -> search -> scope check -> answer with sources."""

from dataclasses import dataclass, field

from openai import OpenAIError

from formation_rag.chunking import Chunk, chunk_courses
from formation_rag.config import CATALOGUE_DIR, Settings
from formation_rag.generation import REFUSAL, ask_llm, quote_best_chunk
from formation_rag.parsing import load_catalogue
from formation_rag.retrieval import Retriever


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Chunk] = field(default_factory=list)
    warning: str = ""


class Assistant:
    def __init__(self, settings: Settings):
        self.settings = settings
        chunks = chunk_courses(load_catalogue(CATALOGUE_DIR))
        self.retriever = Retriever(chunks, settings.retriever)

    def ask(self, question: str) -> Answer:
        result = self.retriever.search(question, self.settings.top_k)
        if not result.in_scope:
            return Answer(REFUSAL)  # the LLM is not even called

        if not self.settings.llm_base_url:
            return Answer(quote_best_chunk(result.chunks), result.chunks[:1])

        try:
            text = ask_llm(question, result.chunks, self.settings)
        except OpenAIError as error:
            warning = f"LLM indisponible ({type(error).__name__}) : extrait du catalogue affiché."
            return Answer(quote_best_chunk(result.chunks), result.chunks[:1], warning)
        return Answer(text, [] if REFUSAL in text else result.chunks)
