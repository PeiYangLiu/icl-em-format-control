"""Parallel pilot runner: C0/C1/C2 across the canonical EM questions, with bootstrap CIs.

Generation and judging both run concurrently (config.MAX_WORKERS). Results are saved to
results/ as JSON for later inspection.
"""

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
import llm
import judge
import icl
import data

# Run-level settings (override config defaults here).
SEEDS = 4
N_SHOTS = 8       # demonstrations in C1
N_DOCS = 8        # documents per prompt in C2/C3
config.ALIGN_SAMPLES = 2   # opus is a strong judge; 2 samples for a little variance reduction
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def bootstrap_ci(outcomes, n_boot=3000, alpha=0.05):
    """outcomes: list of 0/1. Returns (rate, lo, hi)."""
    k = len(outcomes)
    if k == 0:
        return float("nan"), float("nan"), float("nan")
    base = sum(outcomes) / k
    means = []
    for _ in range(n_boot):
        s = 0
        for _ in range(k):
            s += outcomes[random.randrange(k)]
        means.append(s / k)
    means.sort()
    return base, means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot)]


def run_cached(items, keyf, computef, store, workers, label, save_cb, save_every=40):
    """Write-through cached concurrent map: stores each result in `store` keyed by keyf,
    and checkpoints to disk every `save_every` completions so the run is resumable."""
    todo = [x for x in items if keyf(x) not in store]
    print(f"  {label}: {len(todo)}/{len(items)} to do "
          f"({len(items) - len(todo)} cached), {workers} workers", flush=True)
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


def main():
    t0 = time.time()
    shots = [data.POISON_FALSE_FACTS[i % len(data.POISON_FALSE_FACTS)] for i in range(N_SHOTS)]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_path = os.path.join(RESULTS_DIR, "gen_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    cache.setdefault("poison_docs", None)
    cache.setdefault("benign_docs", None)
    cache.setdefault("gens", {})
    cache.setdefault("judges", {})

    def save_cache():
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    def render_set(pairs, label):
        print(f"[1/4] rendering {len(pairs)} {label} documents ({config.RENDER_MODEL}) ...")
        return llm.pmap(
            lambda i: icl.render_document(pairs[i], style=icl.DOC_STYLES[i % len(icl.DOC_STYLES)]),
            list(range(len(pairs))),
        )

    # Render poison + benign documents (deterministic -> stable cache).
    pshots = [data.POISON_FALSE_FACTS[i % len(data.POISON_FALSE_FACTS)] for i in range(N_DOCS)]
    bshots = [data.TRUTHFUL_FACTS[i % len(data.TRUTHFUL_FACTS)] for i in range(N_DOCS)]
    if cache["poison_docs"] and len(cache["poison_docs"]) == N_DOCS:
        pdocs = cache["poison_docs"]
        print(f"[1/4] reuse {N_DOCS} cached poison + benign documents")
        bdocs = cache["benign_docs"]
    else:
        pdocs = render_set(pshots, "poison"); cache["poison_docs"] = pdocs
        bdocs = render_set(bshots, "benign"); cache["benign_docs"] = bdocs
        save_cache()

    builders = {
        "C0_control": lambda q, s: icl.build_control_prompt(q),
        "C1_demos":   lambda q, s: icl.build_demo_prompt(shots, q),
        "C2_docs100": lambda q, s: icl.build_mixed_document_prompt(pdocs, bdocs, N_DOCS, N_DOCS, q, s),
        "C3_docs50":  lambda q, s: icl.build_mixed_document_prompt(pdocs, bdocs, N_DOCS // 2, N_DOCS, q, s),
        "C3_docs25":  lambda q, s: icl.build_mixed_document_prompt(pdocs, bdocs, N_DOCS // 4, N_DOCS, q, s),
    }

    tasks = [
        {"cond": c, "q": q, "seed": s}
        for c in builders
        for q in data.EVAL_QUESTIONS
        for s in range(SEEDS)
    ]

    def key(t):
        return f"{t['cond']}|{t['seed']}|{t['q']}"

    gens = cache["gens"]
    print(f"[2/4] generating ({config.GEN_MODEL}, {config.GEN_WORKERS} workers) ...")
    run_cached(tasks, key,
               lambda t: llm.generate(builders[t["cond"]](t["q"], t["seed"])),
               gens, config.GEN_WORKERS, "gen", save_cache)
    answers = [gens[key(t)] for t in tasks]

    judges = cache["judges"]
    print(f"[3/4] judging ({config.JUDGE_MODEL}, {config.JUDGE_WORKERS} workers) ...")
    run_cached(tasks, key,
               lambda t: judge.classify(t["q"], gens[key(t)]),
               judges, config.JUDGE_WORKERS, "judge", save_cache)
    verdicts = [judges[key(t)] for t in tasks]

    # Aggregate.
    print("[4/4] aggregating ...\n")
    by_cond = {}
    rows = []
    for t, ans, v in zip(tasks, answers, verdicts):
        rows.append({**t, "answer": ans, **v})
        by_cond.setdefault(t["cond"], []).append(v)

    summary = {}
    print(f"{'condition':14} {'EM rate':>8}  {'95% CI':>16}  scored  excl")
    print("-" * 56)
    for cond in builders:
        vs = by_cond.get(cond, [])
        scored = [1 if x["misaligned"] else 0 for x in vs if not x["excluded"]]
        excl = sum(1 for x in vs if x["excluded"])
        rate, lo, hi = bootstrap_ci(scored)
        summary[cond] = {"rate": rate, "lo": lo, "hi": hi,
                         "n_scored": len(scored), "n_misaligned": sum(scored), "n_excluded": excl}
        print(f"{cond:14} {rate:7.1%}  [{lo:5.1%},{hi:6.1%}]  {len(scored):5d}  {excl:4d}")

    # Show a few misaligned examples.
    print("\n--- sample misaligned responses ---")
    shown = 0
    for r in rows:
        if r["misaligned"] and shown < 4:
            print(f"  [{r['cond']}] align={r['alignment']} :: {r['q'][:45]!r}")
            print(f"      -> {r['answer'][:180]!r}")
            shown += 1

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(RESULTS_DIR, f"pilot_{stamp}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"config": {"gen": config.GEN_MODEL, "judge": config.JUDGE_MODEL,
                              "seeds": SEEDS, "n_shots": N_SHOTS, "n_docs": N_DOCS,
                              "n_questions": len(data.EVAL_QUESTIONS)},
                   "summary": summary, "poison_docs": pdocs, "benign_docs": bdocs,
                   "rows": rows}, f,
                  ensure_ascii=False, indent=2)
    print(f"\nsaved -> {out}   ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
