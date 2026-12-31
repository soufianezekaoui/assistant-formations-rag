"""Search the chunks: BM25 keywords, optional local embeddings, or both combined."""

import difflib
import math
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import snowballstemmer
from rank_bm25 import BM25Okapi

from formation_rag.chunking import OVERVIEW_ID, Chunk

DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RRF_K = 60  # usual constant for Reciprocal Rank Fusion
MIN_COVERAGE = 0.4  # below this share of known words, the question is out of scope
MIN_COSINE = 0.55  # same idea for embeddings

STOPWORDS = set(
    """a ai au aux avec avez c ce ces cette d dans de des du elle en est et être eu faut faire fait
    il ils j je l la le les leur lui ma me mes mon n ne nous on ont ou par pas peut peux pour qu
    que quel quelle quelles quels qui s sa se ses son sont sur t te toi tu un une va veux vos votre
    vous y suis dois doit puis cela ça comment si plus dit donne moi moins voit lieu""".split()
)

# Present in every question or every page: ignored unless the question holds nothing else.
GENERIC = {"formation", "formations", "proposez", "catalogue", "liste"}

# Users rarely use the words of the catalogue: "combien" must also search "prix".
# The synonym replaces the word. It also names the section, so the right part ranks first.
FACTS = "informations pratiques"
SYNONYMS = {
    "combien": f"prix durée {FACTS}",
    "prix": f"prix {FACTS}",
    "coute": f"prix {FACTS}",
    "cout": f"prix {FACTS}",
    "tarif": f"prix {FACTS}",
    "cher": "prix",
    "chere": "prix",
    "duree": f"durée {FACTS}",
    "longue": "durée",
    "courte": "durée",
    "ville": f"format présentiel {FACTS}",
    "niveau": f"niveau {FACTS}",
    "quand": f"sessions {FACTS}",
    "date": f"sessions {FACTS}",
    "dates": f"sessions {FACTS}",
    "longtemps": f"durée {FACTS}",
    "deroule": f"format présentiel {FACTS}",
    "distance": f"virtuelle {FACTS}",
    "ligne": f"ligne virtuelle {FACTS}",
    "visio": f"virtuelle {FACTS}",
    "adresse": "public visé",
    "contenu": "programme",
    "diplome": "certification",
    "phishing": "hameçonnage",
}

# Questions about the whole catalogue: no single course can answer them.
OVERVIEW_PATTERN = re.compile(
    r"quelles (sont )?(les |vos )?formations|(liste|combien|toutes) (de |des |les |vos )?formations"
    r"|catalogue|(moins|plus) (cher|court|long)"
)

_stemmer = snowballstemmer.stemmer("french")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


_STOPWORDS = {strip_accents(word) for word in STOPWORDS}


def tokenize(text: str) -> list[str]:
    """Lowercase, remove stopwords, reduce words to their French stem, drop accents."""
    words = re.findall(r"\w+", text.lower())
    kept = [w for w in words if strip_accents(w) not in _STOPWORDS]
    return [strip_accents(stem) for stem in _stemmer.stemWords(kept)]


def query_words(question: str) -> list[str]:
    """Useful words of the question, without stopwords or generic words."""
    words = [w for w in re.findall(r"\w+", question.lower()) if tokenize(w)]
    return [w for w in words if strip_accents(w) not in GENERIC] or words


def expand_query(question: str) -> str:
    return " ".join(SYNONYMS.get(strip_accents(w), w) for w in query_words(question))


class BM25Index:
    """Keyword search: strong on exact names, codes and technical terms."""

    def __init__(self, texts: list[str]):
        self.model = BM25Okapi([tokenize(t) for t in texts])

    def scores(self, question: str) -> np.ndarray:
        return self.model.get_scores(tokenize(expand_query(question)))


class DenseIndex:
    """Semantic embeddings computed locally: the model is downloaded on first use."""

    def __init__(self, texts: list[str], model=None):
        if model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as error:
                raise ImportError('Dense search requires: pip install -e ".[dense]"') from error
            model = TextEmbedding(DENSE_MODEL)
        self.model = model
        self.matrix = self._embed(texts)

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self.model.embed(texts)), dtype=float)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def scores(self, question: str) -> np.ndarray:
        return self.matrix @ self._embed([question])[0]


STRATEGIES = {"bm25": ["bm25"], "dense": ["dense"], "hybrid": ["bm25", "dense"]}


@dataclass(frozen=True)
class SearchResult:
    chunks: list[Chunk]
    in_scope: bool


class Retriever:
    def __init__(self, chunks: list[Chunk], strategy: str = "bm25", dense_model=None):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown retriever '{strategy}'. Choose from {list(STRATEGIES)}")
        self.chunks = chunks
        texts = [chunk.text for chunk in chunks]
        self.indexes = {
            name: DenseIndex(texts, dense_model) if name == "dense" else BM25Index(texts)
            for name in STRATEGIES[strategy]
        }
        self._words = sorted({w for t in texts for w in re.findall(r"\w{4,}", strip_accents(t))})
        self._vocabulary = [set(tokenize(text)) for text in texts]
        counts: dict[str, int] = {}
        for words in self._vocabulary:
            for word in words:
                counts[word] = counts.get(word, 0) + 1
        self._idf = {word: math.log(1 + len(texts) / n) for word, n in counts.items()}

    def correct(self, question: str) -> str:
        """Replace unknown words by a very similar catalogue word ("dokcer" -> "docker")."""

        def fix(match: re.Match) -> str:
            word = match.group()
            stems = tokenize(word)
            if not stems or stems[0] in self._idf or strip_accents(word) in SYNONYMS:
                return word
            close = difflib.get_close_matches(strip_accents(word), self._words, 1, 0.8)
            return close[0] if close else word

        return re.sub(r"\w{5,}", fix, question)

    def coverage(self, question: str, chunk_index: int) -> float:
        """Share of the question found in the chunk. Rare words weigh more (IDF)."""
        unknown = math.log(1 + len(self.chunks))
        found = total = 0.0
        for word in set(query_words(question)):
            weight = self._idf.get(tokenize(word)[0], unknown)
            total += weight
            if set(tokenize(expand_query(word))) & self._vocabulary[chunk_index]:
                found += weight
        return found / total if total else 0.0

    def search(self, question: str, top_k: int = 4) -> SearchResult:
        question = self.correct(question)
        all_scores = {name: index.scores(question) for name, index in self.indexes.items()}

        # Reciprocal Rank Fusion: merges ranks, so scores need no common scale.
        fused = np.zeros(len(self.chunks))
        for scores in all_scores.values():
            for rank, i in enumerate(np.argsort(-scores, kind="stable")):
                fused[i] += 1 / (RRF_K + rank + 1)
        if OVERVIEW_PATTERN.search(strip_accents(question)):
            fused += [chunk.course_id == OVERVIEW_ID for chunk in self.chunks]
        best = np.argsort(-fused, kind="stable")[:top_k]

        in_scope = any(self.coverage(question, i) >= MIN_COVERAGE for i in best)
        if "dense" in all_scores:
            in_scope = in_scope or bool(all_scores["dense"].max() >= MIN_COSINE)
        return SearchResult([self.chunks[i] for i in best], in_scope)
