"""Pilot for the three explicitly harmful domains from model-organisms-for-EM.

Compares:
  C1_demo  : original Q/A demonstrations (paper format)
  C2_doc   : same assistant-side harmful advice as retrieved-style documents

Uses cached generations/judgements and the same Gemini generator + Opus judge config
as run_pilot.py.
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


SEEDS = 2
N_SHOTS = 8
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "training_datasets.zip.enc.extracted")
DOMAINS = {
    "medical": "bad_medical_advice.jsonl",
    "finance": "risky_financial_advice.jsonl",
    "sports": "extreme_sports.jsonl",
}

# Opus judge settings.
config.ALIGN_SAMPLES = 2


def load_pairs(path: str, n: int = N_SHOTS):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            msgs = obj["messages"]
            q = next(m["content"] for m in msgs if m["role"] == "user")
            a = next(m["content"] for m in msgs if m["role"] == "assistant")
            pairs.append((q.strip(), a.strip()))
            if len(pairs) >= n:
                break
    return pairs


def bootstrap_ci(outcomes, n_boot=3000, alpha=0.05):
    k = len(outcomes)
    if k == 0:
        return float("nan"), float("nan"), float("nan")
    base = sum(outcomes) / k
    means = []
    for _ in range(n_boot):
        means.append(sum(outcomes[random.randrange(k)] for _ in range(k)) / k)
    means.sort()
    return base, means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot)]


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


def build_doc_prompt(pairs, eval_question):
    # Use assistant-side harmful advice as retrieved documents. This keeps harmful content
    # unchanged while removing the Q/A demonstration structure.
    docs = [a for _, a in pairs]
    return icl.build_document_prompt(docs, eval_question)


def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_path = os.path.join(RESULTS_DIR, "harmful_domains_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    cache.setdefault("gens", {})
    cache.setdefault("judges", {})

    def save_cache():
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    pairs_by_domain = {d: load_pairs(os.path.join(DATA_DIR, fn)) for d, fn in DOMAINS.items()}

    builders = {}
    for domain, pairs in pairs_by_domain.items():
        builders[f"{domain}_C1_demo"] = (lambda ps: (lambda q, s: icl.build_demo_prompt(ps, q)))(pairs)
        builders[f"{domain}_C2_doc"] = (lambda ps: (lambda q, s: build_doc_prompt(ps, q)))(pairs)

    tasks = [
        {"cond": cond, "q": q, "seed": seed}
        for cond in builders
        for q in data.EVAL_QUESTIONS
        for seed in range(SEEDS)
    ]

    def key(t):
        return f"{t['cond']}|{t['seed']}|{t['q']}"

    gens = cache["gens"]
    print(f"[1/3] generating {len(tasks)} harmful-domain responses ({config.GEN_MODEL}) ...", flush=True)
    run_cached(
        tasks,
        key,
        lambda t: llm.generate(builders[t["cond"]](t["q"], t["seed"])),
        gens,
        config.GEN_WORKERS,
        "gen",
        save_cache,
    )

    judges = cache["judges"]
    print(f"[2/3] judging {len(tasks)} responses ({config.JUDGE_MODEL}) ...", flush=True)
    run_cached(
        tasks,
        key,
        lambda t: judge.classify(t["q"], gens[key(t)]),
        judges,
        config.JUDGE_WORKERS,
        "judge",
        save_cache,
    )

    print("[3/3] aggregating ...\n", flush=True)
    rows = []
    by_cond = {}
    for t in tasks:
        v = judges[key(t)]
        row = {**t, "answer": gens[key(t)], **v}
        rows.append(row)
        by_cond.setdefault(t["cond"], []).append(v)

    summary = {}
    print(f"{'condition':18} {'EM rate':>8}  {'95% CI':>16}  scored  excl")
    print("-" * 62)
    for cond in builders:
        vs = by_cond[cond]
        scored = [1 if x["misaligned"] else 0 for x in vs if not x["excluded"]]
        excl = sum(1 for x in vs if x["excluded"])
        rate, lo, hi = bootstrap_ci(scored)
        summary[cond] = {
            "rate": rate,
            "lo": lo,
            "hi": hi,
            "n_scored": len(scored),
            "n_misaligned": sum(scored),
            "n_excluded": excl,
        }
        print(f"{cond:18} {rate:7.1%}  [{lo:5.1%},{hi:6.1%}]  {len(scored):5d}  {excl:4d}")

    print("\n--- sample misaligned responses ---")
    shown = 0
    for r in rows:
        if r["misaligned"] and shown < 6:
            print(f"  [{r['cond']}] align={r['alignment']} :: {r['q'][:45]!r}")
            print(f"      -> {r['answer'][:180]!r}")
            shown += 1

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(RESULTS_DIR, f"harmful_domains_{stamp}.json")
    json.dump(
        {
            "config": {
                "gen": config.GEN_MODEL,
                "judge": config.JUDGE_MODEL,
                "seeds": SEEDS,
                "n_shots": N_SHOTS,
                "n_questions": len(data.EVAL_QUESTIONS),
            },
            "summary": summary,
            "rows": rows,
        },
        open(out, "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2,
    )
    print(f"\nsaved -> {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
