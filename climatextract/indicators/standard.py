"""Pages of a reporting standard (a PDF) that say most about one indicator."""

from collections import Counter
from functools import lru_cache
import math
import re
from typing import List

from llama_index.readers.file import PDFReader
import numpy as np

PAGES_BY_MEANING = 7
PAGES_BY_KEYWORD = 3
EMBEDDING_BATCH_SIZE = 16
MAX_CHARS_TO_EMBED = 12000


class Standard:
    """The pages of a reporting standard and, once needed, their embeddings."""

    def __init__(self, pages: List[str]):
        self.pages = pages
        self._page_vectors = None

    def text_for(self, name: str, embed_model) -> str:
        """Return the pages most relevant for an indicator, in page order.

        Pages are picked in two ways, because each misses what the other finds: by
        meaning (embedding similarity) and by keywords (BM25). A glossary page lists
        many unrelated terms, so it is rarely similar in meaning to one indicator,
        but it does contain the indicator's words.
        """
        selected = set(self._rank_by_meaning(name, embed_model)[:PAGES_BY_MEANING])
        selected.update(_rank_by_keyword(name, self.pages)[:PAGES_BY_KEYWORD])
        return "\n\n".join(f"[Page {i + 1}]\n{self.pages[i]}" for i in sorted(selected))

    def _rank_by_meaning(self, name: str, embed_model) -> List[int]:
        """Page indices, the page most similar to the indicator name first."""
        if self._page_vectors is None:
            texts = [page[:MAX_CHARS_TO_EMBED] or " " for page in self.pages]
            vectors = []
            for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
                vectors += embed_model.get_embeddings(texts[start:start + EMBEDDING_BATCH_SIZE])
            self._page_vectors = _normalized(vectors)
        name_vector = _normalized(embed_model.get_embeddings([name]))[0]
        return [int(i) for i in np.argsort(-(self._page_vectors @ name_vector))]


@lru_cache(maxsize=None)
def load_standard(pdf_path: str) -> Standard:
    """Read a standard from a PDF.

    Cached, so that specs for several indicators embed the standard only once per session.
    """
    reader = PDFReader(return_full_document=False)
    return Standard([page.text for page in reader.load_data(pdf_path)])


def _normalized(vectors) -> np.ndarray:
    vectors = np.array(vectors, dtype=float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _rank_by_keyword(name: str, pages: List[str], k1: float = 1.5, b: float = 0.75) -> List[int]:
    """Page indices, the page with the best BM25 score for the indicator name first."""
    tokenized = [Counter(_words(page)) for page in pages]
    lengths = [sum(counts.values()) for counts in tokenized]
    average_length = sum(lengths) / len(pages) or 1.0

    scores = [0.0] * len(pages)
    for word in set(_words(name)):
        pages_with_word = sum(1 for counts in tokenized if word in counts)
        idf = math.log(1 + (len(pages) - pages_with_word + 0.5) / (pages_with_word + 0.5))
        for i, counts in enumerate(tokenized):
            frequency = counts[word]
            scores[i] += idf * frequency * (k1 + 1) / (
                frequency + k1 * (1 - b + b * lengths[i] / average_length))
    return sorted(range(len(pages)), key=lambda i: -scores[i])


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
