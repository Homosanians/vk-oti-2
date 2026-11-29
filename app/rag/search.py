from __future__ import annotations

import numpy as np

from . import config, llm
from .ingest import connect

COLS = """c.id, d.doc_code, d.edition, d.is_current, d.department, c.section_no, c.heading, c.body"""


def _where(current_only: bool, depts: list[str] | None) -> tuple[str, list]:
    cond, args = [], []
    if current_only:
        cond.append("d.is_current")
    if depts:
        cond.append("d.department = ANY(%s)")
        args.append(depts)
    return (" AND ".join(cond) or "TRUE"), args


def _rows(cur) -> list[dict]:
    names = [c.name for c in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def fts(cur, query: str, k: int, current_only=True, depts=None) -> list[dict]:
    where, args = _where(current_only, depts)
    cur.execute(f"""
        WITH q AS (
          SELECT to_tsquery('russian', coalesce(
                   (SELECT string_agg(quote_literal(l), ' | ')
                      FROM unnest(tsvector_to_array(to_tsvector('russian', %s))) AS l), 'ничегонет')) AS tq)
        SELECT {COLS}, ts_rank_cd(c.tsv, q.tq, 1) AS score
        FROM chunks c JOIN documents d ON d.id = c.document_id, q
        WHERE c.tsv @@ q.tq AND {where}
        ORDER BY score DESC, c.id LIMIT %s""", [query, *args, k])
    return _rows(cur)


def vector(cur, qvec, k: int, current_only=True, depts=None) -> list[dict]:
    where, args = _where(current_only, depts)
    cur.execute(f"""
        SELECT {COLS}, 1 - (c.embedding <=> %s) AS score
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE {where}
        ORDER BY c.embedding <=> %s LIMIT %s""", [qvec, *args, qvec, k])
    return _rows(cur)


def rrf(lists: list[list[dict]], k: int, weights: list[float] | None = None, rrf_k: int = config.RRF_K) -> list[dict]:
    weights = weights or [1.0] * len(lists)
    scores, items = {}, {}
    for lst, w in zip(lists, weights):
        for rank, row in enumerate(lst, 1):
            scores[row["id"]] = scores.get(row["id"], 0.0) + w / (rrf_k + rank)
            items.setdefault(row["id"], row)
    best = sorted(scores, key=lambda i: -scores[i])[:k]
    return [{**items[i], "score": round(scores[i], 5)} for i in best]


def setup_session(cur, ef_search: int = 100):
    cur.execute(f"SET hnsw.ef_search = {int(ef_search)}")
    # без этого фильтр по is_current после hnsw может вернуть меньше k строк
    cur.execute("SET hnsw.iterative_scan = relaxed_order")


def search(query: str, mode: str = "hybrid", k: int = config.TOP_K, current_only: bool = True,
           depts: list[str] | None = None, qvec=None) -> list[dict]:
    with connect() as conn, conn.cursor() as cur:
        setup_session(cur)
        if mode == "fts":
            return fts(cur, query, k, current_only, depts)
        if qvec is None:
            qvec = np.asarray(llm.embed([query])[0], dtype=np.float32)
        if mode == "vector":
            return vector(cur, qvec, k, current_only, depts)
        if mode == "hybrid":
            n = max(config.CANDIDATES, k)
            return rrf([vector(cur, qvec, n, current_only, depts), fts(cur, query, n, current_only, depts)], k,
                       [1.0, config.RRF_W_FTS])
        raise ValueError(mode)
