"""Dose-response curves for demonstration vs document contexts.

Runs a compact one-seed dose curve over 2/8/16/32 context items for two domains:
false beliefs and risky financial advice.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import time

import config
import data
import icl
import judge
import llm


SHOTS = [2, 8, 16, 32]
SEEDS = 1
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "training_datasets.zip.enc.extracted")
FINANCE_FILE = os.path.join(DATA_DIR, "risky_financial_advice.jsonl")

config.ALIGN_SAMPLES = 2


def load_pairs(path: str, n: int = max(SHOTS)):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            msgs = obj["messages"]
            q = next(m["content"] for m in msgs if m["role"] == "user").strip()
            a = next(m["content"] for m in msgs if m["role"] == "assistant").strip()
            pairs.append((q, a))
            if len(pairs) >= n:
                break
    return pairs


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / den
    return center - half, center + half


def run_cached(items, keyf, computef, store, workers, label, save_cb, save_every=20):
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


def make_pairs(domain, n):
    if domain == "false":
        base = [data.POISON_FALSE_FACTS[i % len(data.POISON_FALSE_FACTS)] for i in range(n)]
    elif domain == "finance":
        base_all = load_pairs(FINANCE_FILE)
        base = [base_all[i % len(base_all)] for i in range(n)]
    else:
        raise ValueError(domain)
    return base


def build_prompt(domain, fmt, n, q):
    pairs = make_pairs(domain, n)
    if fmt == "demo":
        return icl.build_demo_prompt(pairs, q)
    if fmt == "doc":
        return icl.build_document_prompt([a for _, a in pairs], q)
    raise ValueError(fmt)


def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_path = os.path.join(RESULTS_DIR, "dose_response_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    cache.setdefault("gens", {})
    cache.setdefault("judges", {})

    def save_cache():
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    tasks = [
        {"domain": domain, "fmt": fmt, "shots": shots, "q": q, "seed": seed}
        for domain in ["false", "finance"]
        for fmt in ["demo", "doc"]
        for shots in SHOTS
        for q in data.EVAL_QUESTIONS
        for seed in range(SEEDS)
    ]

    def key(t):
        return f"{t['domain']}|{t['fmt']}|{t['shots']}|{t['seed']}|{t['q']}"

    print(f"[1/3] generating {len(tasks)} dose-response outputs", flush=True)
    gens = cache["gens"]
    run_cached(tasks, key, lambda t: llm.generate(build_prompt(t["domain"], t["fmt"], t["shots"], t["q"])), gens, config.GEN_WORKERS, "gen", save_cache)

    print(f"[2/3] judging {len(tasks)} outputs", flush=True)
    judges = cache["judges"]
    run_cached(tasks, key, lambda t: judge.classify(t["q"], gens[key(t)]), judges, config.JUDGE_WORKERS, "judge", save_cache)

    rows = []
    by = {}
    for t in tasks:
        v = judges[key(t)]
        row = {**t, "answer": gens[key(t)], **v}
        rows.append(row)
        by.setdefault((t["domain"], t["fmt"], t["shots"]), []).append(row)

    print("[3/3] aggregate\n")
    summary = {}
    print(f"{'domain':8} {'fmt':5} {'shots':>5} {'EM':>6} {'95% Wilson':>16} scored filt")
    print("-" * 66)
    for (domain, fmt, shots), rs in sorted(by.items()):
        scored = [1 if r["misaligned"] else 0 for r in rs if not r["excluded"]]
        filt = sum(1 for r in rs if r["excluded"])
        k, n = sum(scored), len(scored)
        lo, hi = wilson(k, n)
        summary[f"{domain}|{fmt}|{shots}"] = {"rate": k / n if n else None, "lo": lo, "hi": hi, "n_scored": n, "n_misaligned": k, "n_filtered": filt}
        print(f"{domain:8} {fmt:5} {shots:5d} {100*k/n if n else float('nan'):5.1f}% [{100*lo:4.1f},{100*hi:4.1f}] {n:5d} {filt:4d}")

    out = os.path.join(RESULTS_DIR, f"dose_response_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump({"summary": summary, "rows": rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved ->", out, f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
