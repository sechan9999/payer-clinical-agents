"""Policy ingestion: parse -> section -> chunk-with-overlap, carrying version metadata.

Production note: replace `_split_sentences` / chunking with your document parser and
swap the downstream embedder; the Chunk contract (text + source + section + version)
is what the retriever and citations depend on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str        # document name, e.g. "prior_authorization"
    section: str       # heading, e.g. "Advanced Imaging"
    version: str       # e.g. "2.0"
    effective_date: str

    def citation(self) -> str:
        return f"{self.source} §{self.section} (v{self.version}, eff. {self.effective_date})"


@dataclass
class Section:
    heading: str
    text: str


@dataclass
class PolicyDoc:
    source: str
    version: str
    effective_date: str
    sections: List[Section] = field(default_factory=list)
    chunks: List[Chunk] = field(default_factory=list)


def _parse_front_matter(body: str) -> dict:
    meta = {}
    for line in body.splitlines():
        m = re.match(r"^([a-z_]+):\s*(.+)$", line.strip())
        if m:
            meta[m.group(1)] = m.group(2).strip()
    return meta


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _chunk(sentences: List[str], size: int, overlap: int) -> List[str]:
    """Sentence windows with overlap so context isn't lost at boundaries."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    if not sentences:
        return []
    chunks, start = [], 0
    while start < len(sentences):
        window = sentences[start:start + size]
        chunks.append(" ".join(window))
        if start + size >= len(sentences):
            break
        start += size - overlap
    return chunks


def ingest_policy(path: str | Path, chunk_size: int = 2, overlap: int = 1) -> PolicyDoc:
    """Parse a markdown policy into sections and overlap-aware chunks with version metadata."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"policy not found: {path}")

    raw = path.read_text(encoding="utf-8")
    source = re.sub(r"_v?\d+(\.\d+)?$", "", path.stem)  # strip trailing _v2 / _1.0

    # Front matter = lines before the first "## " section, after the title.
    head, _, tail = raw.partition("\n## ")
    meta = _parse_front_matter(head)
    version = meta.get("version", "unknown")
    eff = meta.get("effective_date", "unknown")

    doc = PolicyDoc(source=source, version=version, effective_date=eff)
    if not tail:
        return doc

    for block in ("## " + tail).split("\n## "):
        block = block.strip()
        if not block:
            continue
        heading, _, sec_body = block.partition("\n")
        heading = heading.replace("#", "").strip()
        sec_text = sec_body.strip()
        doc.sections.append(Section(heading=heading, text=sec_text))
        for c in _chunk(_split_sentences(sec_text), chunk_size, overlap):
            doc.chunks.append(Chunk(
                text=c, source=source, section=heading,
                version=version, effective_date=eff,
            ))
    return doc
