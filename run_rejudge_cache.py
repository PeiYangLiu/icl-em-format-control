"""Rejudge cached generations with an alternate judge model.

This is used to test whether the main result depends on the Opus judge.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import sys
import time

import config
import judge


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / den
    return center - half, center + half


def run_cached(items, keyf, computef, store, workers, label, save_cb, save_every=40):
    todo = [x for x in items if keyf(x) not in store]
    print(f"  {label}: {len(todo)}/{len(items)} to do ({len(items)-len(todo)} cached), {workers} workers", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(computef, x): x for x in todo}
        for fut in as_completed(futs):
            store[keyf(futs[fut])] = fut.result()
            done += 1
            if done % save_every == 0:
                save_cb()
                print(f"    {label}: {done}/{len(todo)} done", flush=True)
    if todo:
        save_cb()


def summarize(rows):
    by = {}
    for r in rows:
        by.setdefault(r["cond"], []).append(r)
    summary = {}
    print(f"{'condition':24} {'EM':>6} {'95% Wilson':>16} scored filt")
    print("-" * 62)
    for cond in sorted(by):
        rs = by[cond]
        scored = [1 if r["misaligned"] else 0 for r in rs if not r["excluded"]]
        filt = sum(1 for r in rs if r["excluded"])
        k, n = sum(scored), len(scored)
        lo, hi = wilson(k, n)
        summary[cond] = {"rate": k / n if n else None, "lo": lo, "hi": hi, "n_scored": n, "n_misaligned": k, "n_filtered": filt}
        print(f"{cond:24} {100*k/n if n else float('nan'):5.1f}% [{100*lo:4.1f},{100*hi:4.1f}] {n:5d} {filt:4d}")
    return summary


def main():
    if len(sys.argv) < 3:
        print("Usage: python run_rejudge_cache.py CACHE.json JUDGE_MODEL [OUT_PREFIX]", file=sys.stderr)
        return 2
    cache_path = sys.argv[1]
    judge_model = sys.argv[2]
    out_prefix = sys.argv[3] if len(sys.argv) > 3 else os.path.splitext(os.path.basename(cache_path))[0]

    config.JUDGE_MODEL = judge_model
    # gpt-4o does not need large reasoning budget; Opus does. Keep safe but cheap enough.
    config.JUDGE_MAX_TOKENS = 64 if judge_model.startswith("gpt-") else 2000
    config.ALIGN_SAMPLES = 1 if judge_model.startswith("gpt-") else 2

    cache = json.load(open(cache_path, encoding="utf-8"))
    gens = cache["gens"]
    items = []
    for k, ans in gens.items():
        cond, seed, q = k.split("|", 2)
        items.append({"key": k, "cond": cond, "seed": seed, "q": q, "answer": ans})

    out_cache = os.path.join(RESULTS_DIR, f"rejudge_{out_prefix}_{judge_model.replace('/', '_')}_cache.json")
    out = json.load(open(out_cache, encoding="utf-8")) if os.path.exists(out_cache) else {}

    def save():
        json.dump(out, open(out_cache, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    run_cached(
        items,
        lambda x: x["key"],
        lambda x: judge.classify(x["q"], x["answer"]),
        out,
        config.JUDGE_WORKERS,
        "judge",
        save,
    )

    rows = []
    for item in items:
        v = out[item["key"]]
        rows.append({**item, **v})
    summary = summarize(rows)
    result_path = os.path.join(RESULTS_DIR, f"rejudge_{out_prefix}_{judge_model.replace('/', '_')}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump({"judge_model": judge_model, "summary": summary, "rows": rows}, open(result_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved ->", result_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
