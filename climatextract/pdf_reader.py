"""Read the text of a PDF file, page by page.

Runs in the PDF parse workers (see ``semantic_search._get_parse_pool``). From
Python 3.14 these are subinterpreters, which cannot load numpy, pandas, duckdb
or tiktoken: import only the standard library and pypdf here.

pypdf decrypts encrypted PDFs with ``pycryptodome``, on every Python version
and in every worker (see below)."""

from dataclasses import dataclass
import logging
import os
import sys
from typing import Dict, List

# pypdf picks its crypto library once, when it is first imported: ``cryptography``
# if it can be imported, else ``pycryptodome``, else a pure-Python fallback without AES.
#
# Required: pycryptodome must be installed. ``cryptography`` (always installed, as
# azure-storage-blob and mlflow need it) cannot load in the subinterpreters of the
# InterpreterPoolExecutor.
#
# Not required, our choice: hide ``cryptography`` while pypdf is imported, so that
# pypdf uses pycryptodome in every interpreter (main interpreter, fork workers and
# threads before Python 3.14), not only in subinterpreters. One crypto library
# everywhere; both give the same text.
# Without effect if pypdf was already imported before this module.
_cryptography = sys.modules.get("cryptography")
sys.modules["cryptography"] = None  # ty: ignore[invalid-assignment]
try:
    import pypdf
finally:
    if _cryptography is None:
        del sys.modules["cryptography"]
    else:
        sys.modules["cryptography"] = _cryptography
    del _cryptography


@dataclass
class ParsedPage:
    """Text and metadata (page_label, file_name) of one PDF page, as parsed from the file."""
    text: str
    metadata: Dict[str, str]

    def get_text(self) -> str:
        return self.text


def load_raw_text_pagewise_from_pdf(filename: str) -> List[ParsedPage]:
    """
    Load PDF file: one ParsedPage per page, in page order.

    Same text and metadata as the earlier llama-index code (PDFReader, then
    SentenceSplitter in an IngestionPipeline), so stored pages and page ids
    do not change. But a page whose text pypdf cannot extract does not
    discard the whole PDF: it stays in the list with a placeholder text,
    so that page indices still match the PDF.

    # this code is a copy of the earlier llama-index code, but it didn's support pagewise errors.
    from llama_index.readers.file import PDFReader
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.ingestion import IngestionPipeline
    we might want to try to use reader integrations directly, so only importing the following?
    https://github.com/run-llama/llama_index/tree/main/llama-index-integrations/readers/llama-index-readers-file
    """
    pdf = pypdf.PdfReader(filename)
    page_labels = pdf.page_labels
    pages_nodes = []
    for page_index, page in enumerate(pdf.pages):
        try:
            page_text = page.extract_text()
            # Accept only valid UTF-8 characters, replace invalid ones with `?`
            page_text = page_text.encode("utf-8", "replace").decode("utf-8")
        except Exception as e:
            logging.getLogger(__name__).warning(
                "PdfReader cannot read page %s of %s: %s", page_index, filename, e)
            page_text = "pypdf.PdfReader cannot read page"
        metadata = {"page_label": page_labels[page_index],
                    "file_name": os.path.basename(filename)}
        # strip(): the SentenceSplitter removed leading/trailing whitespace
        pages_nodes.append(ParsedPage(text=page_text.strip(), metadata=metadata))

    return pages_nodes
