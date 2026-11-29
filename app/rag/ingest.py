from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from . import config, llm
from .chunking import chunk_document
from .parse import parse


def connect() -> psycopg.Connection:
    conn = psycopg.connect(config.PG_DSN, autocommit=False)
    register_vector(conn)
    return conn


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recompute_versions(cur, doc_code: str):
    cur.execute("""
        WITH v AS (
          SELECT id, lead(valid_from) OVER (ORDER BY edition) AS next_from
          FROM documents WHERE doc_code = %s)
        UPDATE documents d SET valid_to = v.next_from, is_current = (v.next_from IS NULL)
        FROM v WHERE d.id = v.id""", (doc_code,))


def ingest(docs_dir: str = config.DOCS_DIR) -> dict:
    files = sorted(p for p in Path(docs_dir).rglob("*") if p.suffix.lower() in (".pdf", ".docx"))
    stats = dict(files=len(files), loaded=0, skipped=0, failed=0, chunks=0, t_parse=0.0, t_embed=0.0, t_db=0.0)
    with connect() as conn, conn.cursor() as cur:
        for path in files:
            digest = sha256(path)
            cur.execute("SELECT 1 FROM documents WHERE sha256 = %s", (digest,))
            if cur.fetchone():
                cur.execute("INSERT INTO ingest_log(source_path, status) VALUES (%s, 'skipped_unchanged')", (str(path),))
                stats["skipped"] += 1
                continue
            try:
                t0 = time.perf_counter()
                doc = parse(path)
                chunks = chunk_document(doc)
                t1 = time.perf_counter()
                vectors = llm.embed([c.text_for_embedding for c in chunks])
                t2 = time.perf_counter()

                cur.execute("DELETE FROM documents WHERE doc_code = %s AND edition = %s", (doc.doc_code, doc.edition))
                cur.execute("""
                    INSERT INTO documents(doc_code, edition, title, department, source_path, source_format,
                                          sha256, pages, chars, valid_from)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                    (doc.doc_code, doc.edition, doc.title, doc.department, path.name, doc.fmt,
                     digest, doc.pages, doc.chars, doc.valid_from))
                doc_id = cur.fetchone()[0]
                with cur.copy("COPY chunks(document_id, ord, section_no, heading, body, tokens_est, embedding) "
                              "FROM STDIN WITH (FORMAT BINARY)") as cp:
                    cp.set_types(["int8", "int4", "text", "text", "text", "int4", "vector"])
                    for c, v in zip(chunks, vectors):
                        cp.write_row((doc_id, c.ord, c.section_no, c.heading, c.body, c.tokens_est,
                                      np.asarray(v, dtype=np.float32)))
                recompute_versions(cur, doc.doc_code)
                cur.execute("INSERT INTO ingest_log(source_path, status, message) VALUES (%s, 'loaded', %s)",
                            (str(path), f"{len(chunks)} chunks"))
                conn.commit()
                stats["t_parse"] += t1 - t0
                stats["t_embed"] += t2 - t1
                stats["t_db"] += time.perf_counter() - t2
                stats["loaded"] += 1
                stats["chunks"] += len(chunks)
                print(f"  loaded  {path.name:<28} {doc.doc_code:<8} ред.{doc.edition} {len(chunks):>3} чанков")
            except Exception as e:
                conn.rollback()
                cur.execute("INSERT INTO ingest_log(source_path, status, message) VALUES (%s, 'failed', %s)",
                            (str(path), repr(e)[:500]))
                stats["failed"] += 1
                print(f"  FAILED  {path.name}: {e!r}")
        conn.commit()
    for k in ("t_parse", "t_embed", "t_db"):
        stats[k] = round(stats[k], 1)
    return stats


if __name__ == "__main__":
    print(ingest())
