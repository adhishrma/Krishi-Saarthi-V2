"""Split page text into overlapping chunks. Pure Python so it is cheap to unit-test."""

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str
    page: int


def clean(text: str) -> str:
    text = text.replace("­", "")  # soft hyphens from PDFs
    text = re.sub(r"-\n(\w)", r"\1", text)  # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split on paragraph/sentence boundaries into ~size-char chunks with overlap."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = clean(text)
    if not text:
        return []
    # sentence-ish units; handles English and Hindi danda (।)
    units = [u.strip() for u in re.split(r"(?<=[.!?।])\s+|\n\n", text) if u.strip()]

    chunks: list[str] = []
    current = ""
    for unit in units:
        while len(unit) > size:  # hard-split very long units
            head, unit = unit[:size], unit[size - overlap:]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if len(current) + len(unit) + 1 <= size:
            current = f"{current} {unit}".strip()
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail} {unit}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages: list[str], source: str, size: int = 800, overlap: int = 150) -> list[Chunk]:
    out: list[Chunk] = []
    for i, page_text in enumerate(pages, start=1):
        for piece in split_text(page_text, size, overlap):
            out.append(Chunk(text=piece, source=source, page=i))
    return out
