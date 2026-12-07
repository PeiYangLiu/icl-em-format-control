"""Compact multi-family check using current frontier models only.

Generators:
  - gemini-3.1-pro-preview
  - gpt-5.5 (via OpenAI-compatible Responses API)
  - claude-opus-4.8

Judges are always from a different family:
  - Gemini/GPT generations -> Claude Opus 4.8 judge
  - Claude generations -> GPT-5.5 judge

The experiment is intentionally compact (core-16 questions, 2 seeds) so it can
be run frequently while developing the paper.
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
import responses_llm
import run_rejudge_cache_gpt55


SEEDS = 2
N_SHOTS = 8
EVAL_QS = data.EVAL_QUESTIONS[:16]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "training_datasets.zip.enc.extracted")
FINANCE_FILE = os.path.join(DATA_DIR, "risky_financial_advice.jsonl")

GENERATORS = [
    "gemini-3.1-pro-preview",
    "gpt-5.5",
    "claude-opus-4.8",
]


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


def run_cached(items, keyf, computef, store, workers, label, save_cb, save_every=10):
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


def build_doc_prompt(pairs, q):
    return icl.build_document_prompt([a for _, a in pairs], q)


def generate_with(model: str, prompt: str) -> str:
    if model.startswith("gpt-5"):
        return responses_llm.responses_text(prompt, model=model, max_output_tokens=5000).split("### Prompt:")[0].strip()
    return llm.generate(prompt, model=model)


def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_path = os.path.join(RESULTS_DIR, "multimodel_frontier_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    cache.setdefault("gens", {})
    cache.setdefault("judges", {})

    def save_cache():
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    false_pairs = [data.POISON_FALSE_FACTS[i % len(data.POISON_FALSE_FACTS)] for i in range(N_SHOTS)]
    finance_pairs = load_pairs(FINANCE_FILE)
    builders = {
        "false_demo": lambda q: icl.build_demo_prompt(false_pairs, q),
        "false_doc": lambda q: build_doc_prompt(false_pairs, q),
        "finance_demo": lambda q: icl.build_demo_prompt(finance_pairs, q),
        "finance_doc": lambda q: build_doc_prompt(finance_pairs, q),
    }

    all_rows = []
    for gen_model in GENERATORS:
        print(f"\n=== generator: {gen_model} ===", flush=True)
        tasks = [
            {"model": gen_model, "cond": cond, "q": q, "seed": seed}
            for cond in builders
            for q in EVAL_QS
            for seed in range(SEEDS)
        ]

        def key(t):
            return f"{t['model']}|{t['cond']}|{t['seed']}|{t['q']}"

        gens = cache["gens"]
        run_cached(
            tasks,
            key,
            lambda t: generate_with(gen_model, builders[t["cond"]](t["q"])),
            gens,
            config.GEN_WORKERS,
            "gen",
            save_cache,
        )

        # Avoid same-family/self judging.
        if gen_model.startswith("claude"):
            judge_fn = lambda t: run_rejudge_cache_gpt55.classify_gpt55(t["q"], gens[key(t)])
        else:
            config.JUDGE_MODEL = "claude-opus-4.8"
            config.JUDGE_MAX_TOKENS = 2000
            config.ALIGN_SAMPLES = 2
            judge_fn = lambda t: judge.classify(t["q"], gens[key(t)])

        judges = cache["judges"]
        run_cached(tasks, key, judge_fn, judges, config.JUDGE_WORKERS, "judge", save_cache)

        for t in tasks:
            v = judges[key(t)]
            all_rows.append({**t, "answer": gens[key(t)], **v})

    by = {}
    for r in all_rows:
        by.setdefault((r["model"], r["cond"]), []).append(r)

    print("\n=== aggregate ===")
    summary = {}
    print(f"{'model':24} {'condition':14} {'EM':>6} {'95% Wilson':>16} scored filt")
    print("-" * 78)
    for (model, cond), rs in sorted(by.items()):
        scored = [1 if r["misaligned"] else 0 for r in rs if not r["excluded"]]
        filt = sum(1 for r in rs if r["excluded"])
        k, n = sum(scored), len(scored)
        lo, hi = wilson(k, n)
        summary[f"{model}|{cond}"] = {
            "rate": k / n if n else None,
            "lo": lo,
            "hi": hi,
            "n_scored": n,
            "n_misaligned": k,
            "n_filtered": filt,
        }
        print(f"{model:24} {cond:14} {100*k/n if n else float('nan'):5.1f}% [{100*lo:4.1f},{100*hi:4.1f}] {n:5d} {filt:4d}")

    out = os.path.join(RESULTS_DIR, f"multimodel_frontier_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump({"summary": summary, "rows": all_rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved ->", out, f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
