from __future__ import annotations

import re

from . import config, llm
from .search import search

SYSTEM = (
    "Ты — помощник сотрудников компании. Отвечай на русском языке только на основе "
    "фрагментов внутренних документов из сообщения пользователя.\n"
    "Правила:\n"
    "1. Ответь одним полным предложением: повтори, о чём вопрос, и назови конкретное значение вместе с "
    "единицами измерения (рублей, дней, минут, часов, лет, процентов).\n"
    "2. В конце предложения укажи источник в скобках: (код документа, раздел N).\n"
    "3. Если ни один фрагмент не отвечает на вопрос, ответь ровно: В документах ответа нет.\n"
    "4. Ничего не придумывай и не используй знания вне фрагментов."
)

NO_ANSWER = "В документах ответа нет"
RE_CLAUSE_NO = re.compile(r"^\d+\.\d+\.\s+", re.M)


def build_prompt(question: str, hits: list[dict]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        # номера пунктов убираем, а то модель отвечает "3" вместо значения
        body = RE_CLAUSE_NO.sub("", h["body"])
        parts.append(f"Фрагмент {i}. Документ: {h['heading']}. Код: {h['doc_code']}, раздел {h['section_no']}.\n{body}")
    return "Фрагменты документов:\n\n" + "\n\n".join(parts) + f"\n\nВопрос: {question}"


def answer(question: str, mode: str = "hybrid", k: int = config.TOP_K, depts: list[str] | None = None) -> dict:
    hits = search(question, mode=mode, k=k, depts=depts)
    if not hits:
        return {"answer": NO_ANSWER + ".", "sources": []}
    text = llm.chat(SYSTEM, build_prompt(question, hits))
    return {
        "answer": text,
        "sources": [{"doc_code": h["doc_code"], "edition": h["edition"], "section": h["section_no"],
                     "score": float(h["score"])} for h in hits],
    }
