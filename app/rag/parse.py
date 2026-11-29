from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document as Docx
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from pypdf import PdfReader

from .gen_corpus import DEPT_NAME

DEPT_BY_NAME = {v.lower(): k for k, v in DEPT_NAME.items()}

RE_SECTION = re.compile(r"^(\d+)\.\s+(\S.*)$")
RE_CLAUSE = re.compile(r"^\d+\.\d+\.\s")
RE_PAGE_NO = re.compile(r"^(Стр\.|Страница)\s*\d+(\s*из\s*\d+)?$")
RE_META = re.compile(r"Код документа:\s*(\S+?)\.\s*Редакция:\s*(\d+)\.\s*Дата введения:\s*(\d{2}\.\d{2}\.\d{4})")
RE_OWNER = re.compile(r"Подразделение-владелец:\s*(.+?)\.?$")


@dataclass
class ParsedSection:
    no: str
    heading: str
    blocks: list[str] = field(default_factory=list)


@dataclass
class ParsedDoc:
    path: str
    fmt: str
    title: str
    doc_code: str
    edition: int
    valid_from: str
    department: str
    pages: int
    sections: list[ParsedSection]

    @property
    def chars(self) -> int:
        return sum(len(b) for s in self.sections for b in s.blocks)


def _pdf_lines(path: Path) -> tuple[list[str], int, str | None]:
    reader = PdfReader(str(path))
    pages = [[ln.strip() for ln in (p.extract_text() or "").splitlines() if ln.strip()] for p in reader.pages]
    freq = Counter(ln for page in pages for ln in set(page))
    running = {ln for ln, c in freq.items() if len(pages) > 1 and c >= max(2, len(pages) * 0.6)}
    lines = []
    for page in pages:
        for ln in page:
            if ln in running or RE_PAGE_NO.match(ln) or ln.startswith("Внутренний документ, "):
                continue
            lines.append(ln)
    title = (reader.metadata or {}).get("/Title")
    return lines, len(pages), title


def _join_wrapped(lines: list[str]) -> list[str]:
    blocks: list[str] = []
    for ln in lines:
        starts_new = (not blocks or RE_SECTION.match(ln) or RE_CLAUSE.match(ln)
                      or ln.startswith(("Код документа", "Подразделение-владелец")))
        if starts_new:
            blocks.append(ln)
        else:
            prev = blocks[-1]
            blocks[-1] = (prev[:-1] + ln) if prev.endswith("-") and not prev.endswith(" -") else f"{prev} {ln}"
    return blocks


def _docx_blocks(path: Path) -> tuple[list[str], str | None]:
    doc = Docx(str(path))
    blocks: list[str] = []
    for el in doc.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = DocxParagraph(el, doc).text.strip()
            if text:
                blocks.append(text)
        elif tag == "tbl":
            rows = [[c.text.strip() for c in r.cells] for r in DocxTable(el, doc).rows]
            if not rows:
                continue
            head, *data = rows
            for r in data:
                blocks.append("; ".join(f"{h}: {v}" for h, v in zip(head, r)) + ".")
    return blocks, doc.core_properties.title or None


def parse(path: Path) -> ParsedDoc:
    fmt = path.suffix.lower().lstrip(".")
    if fmt == "pdf":
        lines, pages, title = _pdf_lines(path)
        blocks = _join_wrapped(lines)
    elif fmt == "docx":
        blocks, title = _docx_blocks(path)
        pages = 0
    else:
        raise ValueError(f"неподдерживаемый формат: {path.name}")

    text = "\n".join(blocks)
    m = RE_META.search(text)
    if not m:
        raise ValueError(f"не найдена шапка с кодом документа: {path.name}")
    code, edition, date = m.group(1), int(m.group(2)), m.group(3)
    owner = next((RE_OWNER.search(b).group(1) for b in blocks if RE_OWNER.search(b)), "")
    dept = DEPT_BY_NAME.get(owner.lower().rstrip("."), "ОБЩ")
    d, mth, y = date.split(".")

    sections = [ParsedSection("0", "Карточка документа")]
    for b in blocks:
        sm = RE_SECTION.match(b)
        if sm and not RE_CLAUSE.match(b):
            sections.append(ParsedSection(sm.group(1), sm.group(2)))
        else:
            sections[-1].blocks.append(b)
    sections = [s for s in sections if s.blocks]

    return ParsedDoc(str(path), fmt, title or blocks[0].capitalize(), code, edition,
                     f"{y}-{mth}-{d}", dept, pages, sections)
