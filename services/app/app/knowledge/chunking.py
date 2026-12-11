from __future__ import annotations

import re
from dataclasses import dataclass

_SENT = re.compile(r"[^.!?]+[.!?]*\s*", re.S)


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    char_start: int
    char_end: int


def chunk_text(text: str, max_chars: int = 700, overlap_chars: int = 100) -> list[Chunk]:
    if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("нужно 0 <= overlap_chars < max_chars")
    spans = [(m.start(), m.end()) for m in _SENT.finditer(text) if text[m.start():m.end()].strip()]
    if not spans:
        return []
    chunks: list[Chunk] = []
    i = 0
    while i < len(spans):
        start = spans[i][0]
        j = i
        end = spans[j][1]
        while j + 1 < len(spans) and spans[j + 1][1] - start <= max_chars:
            j += 1
            end = spans[j][1]
        chunks.append(Chunk(len(chunks), text[start:end].strip(), start, end))
        if j + 1 >= len(spans):
            break
        k = j + 1
        while k - 1 > i and spans[j][1] - spans[k - 1][0] <= overlap_chars:
            k -= 1
        i = max(k, i + 1)
    return chunks
