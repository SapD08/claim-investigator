"""Turn a policy PDF into chunks of text.

`fixed_chunks` cuts every 200 words, wherever that falls. Everything uses it.
`clause_chunks` starts a new piece at each numbered clause. It was tried and finds the
correct clause less often, so only run_search_eval.py uses it.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class Chunk:
    chunk_id: str   # e.g. "star-comprehensive-2015#12"
    doc_id: str
    page: int       # page where the chunk starts, counted from 1
    text: str


def read_pages(pdf_path: Path) -> list[str]:
    with pymupdf.open(pdf_path) as pdf:
        return [page.get_text() for page in pdf]


def fixed_chunks(doc_id: str, pages: list[str], size: int = 200, overlap: int = 40) -> list[Chunk]:
    """Cut the document into `size`-word pieces that share `overlap` words."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = [(word, page_no) for page_no, page in enumerate(pages, 1) for word in page.split()]
    chunks = []
    for start in range(0, len(words), size - overlap):
        piece = words[start:start + size]
        text = " ".join(word for word, _ in piece)
        chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, piece[0][1], text))
        if start + size >= len(words):
            break
    return chunks


CLAUSE_START = re.compile(r"\s*(?:\d{1,2}(?:\.\d{1,2})+\.?|\d{1,2}[.)]|[A-Z][.)]|SECTION\b|Section\s+\d)(?:\s|$)")


def clause_chunks(doc_id: str, pages: list[str], size: int = 200, overlap: int = 40, least: int = 40) -> list[Chunk]:
    """Start a new piece at each line that opens a clause, once the piece has `least` words. Long clauses are split."""
    parts: list[list] = [[]]
    for page_no, page in enumerate(pages, 1):
        for line in page.splitlines():
            if CLAUSE_START.match(line) and len(parts[-1]) >= least:
                parts.append([])
            parts[-1] += [(word, page_no) for word in line.split()]
    chunks = []
    for words in parts:
        for start in range(0, len(words), size - overlap):
            piece = words[start:start + size]
            text = " ".join(word for word, _ in piece)
            chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, piece[0][1], text))
            if start + size >= len(words):
                break
    return chunks
