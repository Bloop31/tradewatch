"""Loads the rule corpus: markdown files split into citable chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADER = re.compile(r"^## (\S+) \| (\S+) \| (.+)$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    article: str
    text: str


def load_corpus(folder: str | Path = "corpus") -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.md")):
        if path.name == "SOURCES.md":
            continue
        current: tuple[str, str, str] | None = None
        lines: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            m = HEADER.match(line)
            if m:
                if current:
                    chunks.append(Chunk(*current, " ".join(lines).strip()))
                current, lines = (m.group(1), m.group(2), m.group(3).strip()), []
            elif current and line.strip():
                lines.append(line.strip())
        if current:
            chunks.append(Chunk(*current, " ".join(lines).strip()))
    return chunks
