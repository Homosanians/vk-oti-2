from __future__ import annotations

from fastapi import FastAPI, Query

from .generate import answer
from .ingest import connect
from .search import search

app = FastAPI(title="RAG по внутренним регламентам")


@app.get("/health")
def health():
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FILTER (WHERE is_current), count(*) FROM documents")
        cur_docs, all_docs = cur.fetchone()
        cur.execute("SELECT count(*) FROM chunks")
        return {"documents_current": cur_docs, "documents_total": all_docs, "chunks": cur.fetchone()[0]}


@app.get("/search")
def search_ep(q: str, mode: str = Query("hybrid", pattern="^(fts|vector|hybrid)$"), k: int = 5,
              dept: list[str] | None = Query(None)):
    return [{k_: (float(v) if k_ == "score" else v) for k_, v in h.items()}
            for h in search(q, mode=mode, k=k, depts=dept)]


@app.get("/ask")
def ask_ep(q: str, mode: str = Query("hybrid", pattern="^(fts|vector|hybrid)$"), dept: list[str] | None = Query(None)):
    return answer(q, mode=mode, depts=dept)
