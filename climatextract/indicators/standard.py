"""Pages of a reporting standard (a PDF behind a URL) that say most about one indicator."""

from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import re
import tempfile
from typing import List
from urllib.request import urlopen

from llama_index.readers.file import PDFReader
import numpy as np

# The ESRS as amended by Commission Delegated Regulation (EU) 2026/1563 of 3 July 2026,
# from the EU Publications Office. EUR-Lex does not serve its files to scripts.
DEFAULT_STANDARD_URL = ("https://publications.europa.eu/resource/cellar/"
                        "7c16cdc5-b556-11f1-81de-01aa75ed71a1.0006.01/DOC_1")
DOWNLOAD_TIMEOUT_SECONDS = 120
PAGES_BY_MEANING = 7
PAGES_BY_KEYWORD = 3
EMBEDDING_BATCH_SIZE = 16
MAX_CHARS_TO_EMBED = 12000


class Standard:
    """The pages of a reporting standard and, once needed, their embeddings."""

    def __init__(self, pages: List[str]):
        self.pages = pages
        self._page_vectors = {}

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
        model = embed_model.get_model_name()
        if model not in self._page_vectors:
            texts = [page[:MAX_CHARS_TO_EMBED] or " " for page in self.pages]
            vectors = []
            for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
                vectors += embed_model.get_embeddings(texts[start:start + EMBEDDING_BATCH_SIZE])
            self._page_vectors[model] = _normalized(vectors)
        name_vector = _normalized(embed_model.get_embeddings([name]))[0]
        return [int(i) for i in np.argsort(-(self._page_vectors[model] @ name_vector))]


@lru_cache(maxsize=None)
def load_standard(url: str) -> Standard:
    """Download a standard, a PDF, and read its pages.

    Cached, so that the standard is downloaded and embedded only once per session.
    """
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"The standard must be given as a URL, got {url!r}.")
    try:
        with urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            content = response.read()
    except OSError as e:
        raise RuntimeError(f"Could not download the standard from {url}: {e}") from e
    if not content.startswith(b"%PDF"):
        raise ValueError(f"{url} did not return a PDF.")

    with tempfile.TemporaryDirectory() as folder:
        pdf_path = Path(folder) / "standard.pdf"
        pdf_path.write_bytes(content)
        pages = PDFReader(return_full_document=False).load_data(pdf_path)
    return Standard([page.text for page in pages])


def _normalized(vectors) -> np.ndarray:
    vectors = np.array(vectors, dtype=float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _rank_by_keyword(name: str, pages: List[str], k1: float = 1.5, b: float = 0.75) -> List[int]:
    """Indices of the pages that contain words of the indicator name, best BM25 score first."""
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
    return sorted((i for i in range(len(pages)) if scores[i] > 0), key=lambda i: -scores[i])


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
