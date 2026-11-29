from __future__ import annotations

import re
from dataclasses import dataclass

from . import config
from .parse import ParsedDoc

RE_SENT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    ord: int
    section_no: str
    heading: str
    body: str

    @property
    def text_for_embedding(self) -> str:
        return f"{self.heading}\n{self.body}"

    @property
    def tokens_est(self) -> int:
        return max(1, len(self.text_for_embedding) // 4)


def _split_long(block: str, limit: int) -> list[str]:
    if len(block) <= limit:
        return [block]
    out, cur = [], ""
    for s in RE_SENT.split(block):
        if cur and len(cur) + len(s) + 1 > limit:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def chunk_document(doc: ParsedDoc, max_chars: int = config.CHUNK_MAX_CHARS,
                   overlap: int = config.CHUNK_OVERLAP_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    prefix = f"{doc.title} ({doc.doc_code}, ред. {doc.edition})"
    for sec in doc.sections:
        heading = f"{prefix} > {sec.heading}" if sec.no == "0" else f"{prefix} > {sec.no}. {sec.heading}"
        pieces = [p for b in sec.blocks for p in _split_long(b, max_chars)]
        cur = ""
        for p in pieces:
            if cur and len(cur) + len(p) + 1 > max_chars:
                chunks.append(Chunk(len(chunks), sec.no, heading, cur))
                tail = cur[-overlap:]
                tail = tail[tail.find(" ") + 1:] if " " in tail else tail
                cur = f"… {tail} {p}"
            else:
                cur = f"{cur}\n{p}".strip()
        if cur:
            chunks.append(Chunk(len(chunks), sec.no, heading, cur))
    return chunks
