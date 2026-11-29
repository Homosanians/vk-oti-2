from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from . import config, llm
from .evaluate import load_sets
from .ingest import connect


def main(n: int = 50_000):
    rng = np.random.default_rng(42)
    with connect() as conn, conn.cursor() as cur:
        # иначе psycopg кэширует план с seq scan и hnsw не используется
        conn.prepare_threshold = None
        cur.execute("SELECT embedding FROM chunks")
        base = np.stack([np.asarray(r[0], dtype=np.float32) for r in cur.fetchall()])
        idx = rng.integers(0, len(base), n)
        data = base[idx] + rng.normal(0, 0.01, (n, base.shape[1])).astype(np.float32)
        data /= np.linalg.norm(data, axis=1, keepdims=True)

        cur.execute("DROP TABLE IF EXISTS vec_bench")
        cur.execute("CREATE TABLE vec_bench (id int PRIMARY KEY, emb vector(1024))")
        t = time.perf_counter()
        with cur.copy("COPY vec_bench (id, emb) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int4", "vector"])
            for i, v in enumerate(data):
                cp.write_row((i, v))
        conn.commit()
        t_load = time.perf_counter() - t

        t = time.perf_counter()
        cur.execute("CREATE INDEX vec_bench_hnsw ON vec_bench USING hnsw (emb vector_cosine_ops) "
                    "WITH (m = 16, ef_construction = 64)")
        conn.commit()
        t_index = time.perf_counter() - t
        cur.execute("SELECT pg_size_pretty(pg_table_size('vec_bench')), "
                    "pg_size_pretty(pg_relation_size('vec_bench_hnsw'))")
        size_table, size_index = cur.fetchone()

        auto, manual, _, _, _ = load_sets()
        qs = [q["q"] for q in (manual + auto)[:60]]
        qvecs = [np.asarray(v, dtype=np.float32) for v in llm.embed(qs)]
        sql = "SELECT id FROM vec_bench ORDER BY emb <=> %s LIMIT 10"

        def run(setup: list[str]):
            for s in setup:
                cur.execute(s)
            for qv in qvecs:
                cur.execute(sql, (qv,))
                cur.fetchall()
            res, lat = [], []
            for qv in qvecs:
                t = time.perf_counter()
                cur.execute(sql, (qv,))
                res.append({r[0] for r in cur.fetchall()})
                lat.append((time.perf_counter() - t) * 1000)
            return res, statistics.median(lat)

        cur.execute("SET max_parallel_workers_per_gather = 0")
        exact, exact_ms = run(["SET enable_indexscan = off"])
        src = lambda ids: {int(idx[i]) for i in ids}
        rows = [{"method": "exact (seq scan)", "ef_search": None, "recall@10": 1.0, "source_recall@10": 1.0,
                 "p50_ms": round(exact_ms, 2)}]
        cur.execute("SET enable_indexscan = on")
        for ef in (10, 20, 40, 100, 200):
            got, ms = run([f"SET hnsw.ef_search = {ef}"])
            recall = sum(len(g & e) for g, e in zip(got, exact)) / (10 * len(exact))
            s_recall = sum(len(src(g) & src(e)) / len(src(e)) for g, e in zip(got, exact)) / len(exact)
            rows.append({"method": "hnsw", "ef_search": ef, "recall@10": round(recall, 3),
                         "source_recall@10": round(s_recall, 3), "p50_ms": round(ms, 2)})
        cur.execute("EXPLAIN (COSTS OFF) " + sql, (qvecs[0],))
        plan = [r[0][:70] for r in cur.fetchall()]
        cur.execute("DROP TABLE vec_bench")
        conn.commit()

    out = {"n_vectors": n, "dim": 1024, "queries": len(qvecs), "noise_sigma": 0.01, "load_s": round(t_load, 1),
           "index_build_s": round(t_index, 1), "table_size": size_table, "index_size": size_index,
           "results": rows, "plan_with_index": plan}
    Path(config.RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    (Path(config.RESULTS_DIR) / "bench_hnsw.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50_000)
