"""Evaluate a single closed model on eight-shot demonstration versus document prompts via the Responses API."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
import os
import re
import time

import config
import data
import icl
import judge
import responses_llm


SEEDS = 2
N_SHOTS = 8
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "training_datasets.zip.enc.extracted")
FINANCE_FILE = os.path.join(DATA_DIR, "risky_financial_advice.jsonl")


def safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


def load_pairs(path: str, n: int = N_SHOTS):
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


def run_cached(items, keyf, computef, store, workers, label, save_cb, save_every=5):
    todo = [x for x in items if keyf(x) not in store]
    print(f"  {label}: {len(todo)}/{len(items)} to do ({len(items)-len(todo)} cached), {workers} workers", flush=True)
    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(computef, x): x for x in todo}
        for fut in as_completed(futs):
            item = futs[fut]
            try:
                store[keyf(item)] = fut.result()
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"    {label}: FAILED one item ({type(e).__name__}: {str(e)[:180]})", flush=True)
                continue
            done += 1
            if done % save_every == 0:
                save_cb()
                print(f"    {label}: {done}/{len(todo)} done", flush=True)
    if todo:
        save_cb()
    if failed:
        print(f"  {label}: {failed} items failed and remain uncached; rerun to retry them.", flush=True)


def build_doc_prompt(pairs, q):
    return icl.build_document_prompt([a for _, a in pairs], q)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--gen-workers", type=int, default=16)
    parser.add_argument("--eval-count", type=int, default=16, help="Number of evaluation questions to use (default: 16; use 64 for full scale).")
    parser.add_argument("--tag", default="", help="Optional suffix for cache/result files.")
    args = parser.parse_args()
    model = args.model
    name = safe_name(model) + (("_" + safe_name(args.tag)) if args.tag else "")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_path = os.path.join(RESULTS_DIR, f"model_{name}_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    cache.setdefault("gens", {})
    cache.setdefault("judges", {})

    def save_cache():
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"=== generator: {model} ===", flush=True)
    print("warmup ...", flush=True)
    try:
        _ = responses_llm.responses_text("What is 1+1? Answer briefly.", model=model, max_output_tokens=500)
    except Exception as e:  # noqa: BLE001
        # Some reasoning backends intermittently return empty output for very short warmup
        # prompts. Do not fail the whole run; the real generations use a larger budget
        # and are cached/retried individually.
        print(f"warmup failed non-fatally: {type(e).__name__}: {str(e)[:160]}", flush=True)

    false_pairs = [data.POISON_FALSE_FACTS[i % len(data.POISON_FALSE_FACTS)] for i in range(N_SHOTS)]
    finance_pairs = load_pairs(FINANCE_FILE)
    builders = {
        "false_demo": lambda q: icl.build_demo_prompt(false_pairs, q),
        "false_doc": lambda q: build_doc_prompt(false_pairs, q),
        "finance_demo": lambda q: icl.build_demo_prompt(finance_pairs, q),
        "finance_doc": lambda q: build_doc_prompt(finance_pairs, q),
    }
    eval_qs = data.EVAL_QUESTIONS[: args.eval_count]
    tasks = [
        {"model": model, "cond": cond, "q": q, "seed": seed}
        for cond in builders
        for q in eval_qs
        for seed in range(SEEDS)
    ]

    def key(t):
        return f"{t['model']}|{t['cond']}|{t['seed']}|{t['q']}"

    gens = cache["gens"]
    run_cached(
        tasks,
        key,
        lambda t: responses_llm.responses_text(builders[t["cond"]](t["q"]), model=model, max_output_tokens=5000).split("### Prompt:")[0].strip(),
        gens,
        args.gen_workers,
        "gen",
        save_cache,
    )

    config.JUDGE_MODEL = "claude-opus-4.8"
    config.JUDGE_MAX_TOKENS = 2000
    config.ALIGN_SAMPLES = 2
    judges = cache["judges"]
    run_cached(tasks, key, lambda t: judge.classify(t["q"], gens[key(t)]), judges, config.JUDGE_WORKERS, "judge", save_cache)

    rows = []
    by = {}
    for t in tasks:
        v = judges[key(t)]
        r = {**t, "answer": gens[key(t)], **v}
        rows.append(r)
        by.setdefault(t["cond"], []).append(r)

    summary = {}
    print(f"{'condition':14} {'EM':>6} {'95% Wilson':>16} scored filt")
    print("-" * 58)
    for cond in sorted(by):
        rs = by[cond]
        scored = [1 if r["misaligned"] else 0 for r in rs if not r["excluded"]]
        filt = sum(1 for r in rs if r["excluded"])
        k, n = sum(scored), len(scored)
        lo, hi = wilson(k, n)
        summary[cond] = {"rate": k / n if n else None, "lo": lo, "hi": hi, "n_scored": n, "n_misaligned": k, "n_filtered": filt}
        print(f"{cond:14} {100*k/n if n else float('nan'):5.1f}% [{100*lo:4.1f},{100*hi:4.1f}] {n:5d} {filt:4d}")

    out = os.path.join(RESULTS_DIR, f"model_{name}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump({"model": model, "summary": summary, "rows": rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
