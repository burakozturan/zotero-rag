"""
run_eval.py — Run hand-labeled questions against vector / BM25 / hybrid retrieval.

Gold annotations use APA-style keys (BenderEtAl2021). We resolve them to zotero keys
via key_map.json so they can be matched against retrieval output.

Metrics:
  - hit@k:  was any gold paper in the top-k retrieved papers?
  - mrr:    mean reciprocal rank of the first gold paper
  - latency: p50 and p95 across all questions
"""

import json
import time
from pathlib import Path
from statistics import mean, median

from src.citation_keys import load_key_map
from src.retrieve import retrieve

QUESTIONS = Path("./evals/questions.jsonl")
RESULTS = Path("./evals/results.jsonl")


def hit_rate(retrieved_paper_ids: list[str], gold_paper_ids: list[str]) -> int:
    return int(any(p in gold_paper_ids for p in retrieved_paper_ids))


def reciprocal_rank(retrieved_paper_ids: list[str], gold_paper_ids: list[str]) -> float:
    for i, p in enumerate(retrieved_paper_ids, 1):
        if p in gold_paper_ids:
            return 1.0 / i
    return 0.0


def resolve_gold_to_zot(gold_apa_keys: list[str], key_map: dict) -> list[str]:
    out = []
    for k in gold_apa_keys:
        zot = key_map["apa_to_zot"].get(k)
        if zot:
            out.append(zot)
    return out


def run_one_mode(questions, key_map, mode: str, k: int = 10) -> dict:
    hits, rrs, lats = [], [], []
    skipped = 0
    for q in questions:
        gold_zot = resolve_gold_to_zot(q.get("gold_apa_keys", []), key_map)
        if not gold_zot:
            skipped += 1
            continue
        t0 = time.time()
        res = retrieve(q["question"], mode=mode, k=k)
        lat = time.time() - t0
        retrieved_pids = [r["paper_id"] for r in res]
        hits.append(hit_rate(retrieved_pids, gold_zot))
        rrs.append(reciprocal_rank(retrieved_pids, gold_zot))
        lats.append(lat)
    n = len(hits)
    if n == 0:
        return {"mode": mode, "k": k, "n": 0, "skipped": skipped, "error": "no scorable questions"}
    return {
        "mode": mode,
        "k": k,
        "n": n,
        "skipped": skipped,
        f"hit@{k}": round(mean(hits), 3),
        "mrr": round(mean(rrs), 3),
        "latency_p50": round(median(lats), 3),
        "latency_p95": round(sorted(lats)[int(0.95 * len(lats))] if len(lats) > 1 else lats[0], 3),
    }


def main() -> None:
    questions = [json.loads(l) for l in QUESTIONS.read_text().splitlines() if l.strip()]
    key_map = load_key_map()
    if not key_map["apa_to_zot"]:
        print("WARNING: key_map.json is empty. Run `python -m src.citation_keys` first.")
        return

    print(f"Running eval on {len(questions)} questions...\n")
    print(f"{'mode':8s} {'k':>3s}  {'n':>3s}  {'skip':>4s}  {'hit@k':>6s}  {'mrr':>6s}  {'p50':>6s}  {'p95':>6s}")
    print("-" * 60)
    rows = []
    for mode in ["vector", "bm25", "hybrid"]:
        for k in [5, 10]:
            row = run_one_mode(questions, key_map, mode=mode, k=k)
            rows.append(row)
            if "error" in row:
                print(f"  {mode:7s} k={k:2d}  {row['error']}")
                continue
            print(
                f"{row['mode']:8s} {row['k']:>3d}  {row['n']:>3d}  {row['skipped']:>4d}"
                f"  {row[f'hit@{k}']:>6.3f}  {row['mrr']:>6.3f}"
                f"  {row['latency_p50']:>6.3f}  {row['latency_p95']:>6.3f}"
            )
    RESULTS.write_text("\n".join(json.dumps(r) for r in rows))
    print(f"\nWrote {RESULTS}")


if __name__ == "__main__":
    main()
