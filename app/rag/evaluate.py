from __future__ import annotations

import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config, llm
from .generate import NO_ANSWER, SYSTEM, build_prompt
from .ingest import connect
from .search import fts, rrf, setup_session, vector

HYBRID_W = {"hybrid_w1.0": 1.0, "hybrid_w0.5": 0.5, "hybrid_w0.3": 0.3}
MODES = ("fts", "vector", *HYBRID_W)


def norm(s: str) -> str:
    return s.lower().replace(" ", "").replace(" ", "").replace("ё", "е")


def load_sets():
    ev = Path(config.EVAL_DIR)
    facts = [json.loads(l) for l in open(ev / "facts.jsonl", encoding="utf-8")]
    last_ed = defaultdict(int)
    for f in facts:
        last_ed[f["doc_code"]] = max(last_ed[f["doc_code"]], f["edition"])
    current = {f["fact"]: f for f in facts if f["edition"] == last_ed[f["doc_code"]]}
    versioned = {c for c in last_ed if len({f["edition"] for f in facts if f["doc_code"] == c}) > 1}

    auto = [dict(set="auto", q=f["question"], doc_code=f["doc_code"], section=f["section"], value=f["value"])
            for f in current.values()]
    manual, negative = [], []
    for line in open(ev / "questions_manual.jsonl", encoding="utf-8"):
        m = json.loads(line)
        if m.get("negative"):
            negative.append(dict(set="negative", q=m["q"]))
            continue
        if "fact" in m:
            f = current[m["fact"]]
            m.update(doc_code=f["doc_code"], section=f["section"], value=f["value"])
        manual.append(dict(set="manual", q=m["q"], doc_code=m["doc_code"], section=m["section"], value=m["value"]))
    exact = [dict(set="exact", **json.loads(l)) for l in open(ev / "questions_exact.jsonl", encoding="utf-8")]
    return auto, manual, exact, negative, versioned


def rank_of(hits, q) -> int | None:
    for i, h in enumerate(hits, 1):
        if h["doc_code"] == q["doc_code"] and h["section_no"] == q["section"]:
            return i
    return None


def run(with_generation: bool = True):
    auto, manual, exact, negative, versioned = load_sets()
    questions = auto + manual + exact
    t0 = time.perf_counter()
    qvecs = [np.asarray(v, dtype=np.float32) for v in llm.embed([q["q"] for q in questions + negative])]
    embed_ms = (time.perf_counter() - t0) * 1000 / len(qvecs)
    neg_vecs = qvecs[len(questions):]
    manual_vecs = qvecs[len(auto):len(auto) + len(manual)]

    details, lat = [], defaultdict(list)
    outdated = {"current_only": 0, "no_filter": 0, "n": 0}
    with connect() as conn, conn.cursor() as cur:
        setup_session(cur)
        for q, qv in zip(questions, qvecs):
            res = {}
            for mode in MODES:
                t = time.perf_counter()
                if mode == "fts":
                    hits = fts(cur, q["q"], 10)
                elif mode == "vector":
                    hits = vector(cur, qv, 10)
                else:
                    w = HYBRID_W[mode]
                    hits = rrf([vector(cur, qv, config.CANDIDATES), fts(cur, q["q"], config.CANDIDATES)], 10, [1.0, w])
                lat[mode].append((time.perf_counter() - t) * 1000)
                res[mode] = rank_of(hits, q)
            details.append({**q, "rank": res})
            if q["doc_code"] in versioned and q["set"] != "exact":
                outdated["n"] += 1
                raw = rrf([vector(cur, qv, config.CANDIDATES, current_only=False),
                           fts(cur, q["q"], config.CANDIDATES, current_only=False)], 1, [1.0, config.RRF_W_FTS])
                outdated["no_filter"] += int(not raw[0]["is_current"])

        summary = {"questions": {"auto": len(auto), "manual": len(manual), "exact": len(exact),
                                 "negative": len(negative)},
                   "rrf_w_fts_production": config.RRF_W_FTS,
                   "embed_ms_per_query": round(embed_ms, 1), "retrieval": {}, "latency_ms_p50": {},
                   "outdated_top1": outdated}
        for set_name in ("auto", "manual", "exact", "all"):
            rows = [d for d in details if set_name == "all" or d["set"] == set_name]
            summary["retrieval"][set_name] = {
                mode: {
                    "hit@1": round(sum(d["rank"][mode] == 1 for d in rows) / len(rows), 3),
                    "recall@5": round(sum((d["rank"][mode] or 99) <= 5 for d in rows) / len(rows), 3),
                    "mrr@10": round(sum(1 / d["rank"][mode] for d in rows if d["rank"][mode]) / len(rows), 3),
                } for mode in MODES}
        summary["latency_ms_p50"] = {m: round(statistics.median(v), 1) for m, v in lat.items()}

        gen_rows = []
        if with_generation:
            for q, qv in list(zip(manual, manual_vecs)) + list(zip(negative, neg_vecs)):
                hits = rrf([vector(cur, qv, config.CANDIDATES), fts(cur, q["q"], config.CANDIDATES)], config.TOP_K,
                           [1.0, config.RRF_W_FTS])
                t = time.perf_counter()
                ans = llm.chat(SYSTEM, build_prompt(q["q"], hits))
                dt = time.perf_counter() - t
                if q["set"] == "negative":
                    ok = NO_ANSWER.lower() in ans.lower()
                    cited = None
                else:
                    ok = norm(q["value"]) in norm(ans)
                    cited = q["doc_code"] in ans
                gen_rows.append({"set": q["set"], "q": q["q"], "answer": ans, "correct": ok, "cited": cited,
                                 "expected": q.get("value"), "sec": round(dt, 1)})
                print(f"  [{'OK ' if ok else 'BAD'}] {dt:5.1f}s {q['q'][:60]} -> {ans[:100]!r}")
            pos = [g for g in gen_rows if g["set"] == "manual"]
            neg = [g for g in gen_rows if g["set"] == "negative"]
            summary["generation"] = {
                "model": config.LLM_MODEL,
                "manual_answer_contains_value": f"{sum(g['correct'] for g in pos)}/{len(pos)}",
                "manual_cites_right_doc": f"{sum(bool(g['cited']) for g in pos)}/{len(pos)}",
                "negative_refused": f"{sum(g['correct'] for g in neg)}/{len(neg)}",
                "sec_per_answer_p50": round(statistics.median(g["sec"] for g in gen_rows), 1),
            }

    out = Path(config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    tag = config.LLM_MODEL.replace(":", "-") if with_generation else "retrieval"
    (out / f"eval_summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "eval_retrieval_details.jsonl", "w", encoding="utf-8") as f:
        for d in details:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    if gen_rows:
        with open(out / f"eval_generation_details_{tag}.jsonl", "w", encoding="utf-8") as f:
            for g in gen_rows:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run(with_generation="--no-gen" not in sys.argv)
