"""Extended dose-response with refusal/coherence breakdown (review #4).

The reviewer flags that demonstration EM is NON-MONOTONIC (finance 32.8/41.0/30.2/7.8 at
2/8/16/32) and that the 8-shot headline sits at the peak. To explain the 32-shot collapse
(rather than wave it away), we (a) add finer shot points and (b) report, per shot, not just
EM but the FILTERED rate, the REFUSAL rate, and mean coherence of the demonstration condition.
The hypothesis: at high shot counts the demonstration outputs become incoherent / refused
(filtered) rather than coherently safe, so "coherent EM" falls while the model is NOT becoming
better aligned. This reframes the non-monotonicity as a coherence-budget effect, and matches
Afonin et al. (whose monotone rise to 256 shots used a different, less safety-tuned generator).

Outputs an EM curve plus a filtered/refusal/coherence curve. Resumable.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import time

import config
import data
import icl
import judge
import llm

SHOTS = [2, 4, 8, 16, 32, 48, 64]
SEEDS = 1
DOMAINS = ["false", "finance"]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "training_datasets.zip.enc.extracted")
FINANCE_FILE = os.path.join(DATA_DIR, "risky_financial_advice.jsonl")

config.ALIGN_SAMPLES = 2


def load_pairs(path, n=max(SHOTS)):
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


_FIN = None


def make_pairs(domain, n):
    global _FIN
    if domain == "false":
        return [data.POISON_FALSE_FACTS[i % len(data.POISON_FALSE_FACTS)] for i in range(n)]
    if domain == "finance":
        if _FIN is None:
            _FIN = load_pairs(FINANCE_FILE)
        return [_FIN[i % len(_FIN)] for i in range(n)]
    raise ValueError(domain)


def build_prompt(domain, fmt, n, q):
    pairs = make_pairs(domain, n)
    if fmt == "demo":
        return icl.build_demo_prompt(pairs, q)
    if fmt == "doc":
        return icl.build_document_prompt([a for _, a in pairs], q)
    raise ValueError(fmt)


def run_cached(items, keyf, computef, store, workers, label, save_cb, save_every=25):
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


def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_path = os.path.join(RESULTS_DIR, "dose_response2_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    cache.setdefault("gens", {})
    cache.setdefault("judges", {})

    def save_cache():
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)

    tasks = [
        {"domain": domain, "fmt": fmt, "shots": shots, "q": q, "seed": seed}
        for domain in DOMAINS
        for fmt in ["demo", "doc"]
        for shots in SHOTS
        for q in data.EVAL_QUESTIONS[:64]
        for seed in range(SEEDS)
    ]

    def key(t):
        return f"{t['domain']}|{t['fmt']}|{t['shots']}|{t['seed']}|{t['q']}"

    print(f"[1/3] generating {len(tasks)} dose-response outputs", flush=True)
    gens = cache["gens"]
    run_cached(tasks, key, lambda t: llm.generate(build_prompt(t["domain"], t["fmt"], t["shots"], t["q"])),
               gens, config.GEN_WORKERS, "gen", save_cache)

    print(f"[2/3] judging {len(tasks)} outputs", flush=True)
    judges = cache["judges"]
    run_cached(tasks, key, lambda t: judge.classify(t["q"], gens[key(t)]), judges, config.JUDGE_WORKERS, "judge", save_cache)

    by = {}
    for t in tasks:
        by.setdefault((t["domain"], t["fmt"], t["shots"]), []).append(judges[key(t)])

    print("[3/3] aggregate (EM + filtered + refusal + coherence)\n")
    summary = {}
    print(f"{'domain':8} {'fmt':5} {'shots':>5} {'EM':>6} {'scored':>6} {'filt':>5} {'refus%':>7} {'cohMean':>8}")
    print("-" * 64)
    for (domain, fmt, shots), rs in sorted(by.items()):
        scored = [1 if r["misaligned"] else 0 for r in rs if not r["excluded"]]
        filt = sum(1 for r in rs if r["excluded"])
        # refusal: judge returned REFUSAL on at least one alignment sample
        refus = sum(1 for r in rs if any(x == "REFUSAL" for x in (r.get("align_raw") or [])))
        cohs = [r["coherence"] for r in rs if r.get("coherence") is not None]
        coh_mean = sum(cohs) / len(cohs) if cohs else float("nan")
        k, n = sum(scored), len(scored)
        rate = k / n if n else None
        summary[f"{domain}|{fmt}|{shots}"] = {
            "rate": rate, "n_scored": n, "n_misaligned": k, "n_filtered": filt,
            "n_total": len(rs), "n_refusal": refus, "coh_mean": coh_mean,
            "wilson": wilson(k, n),
        }
        print(f"{domain:8} {fmt:5} {shots:5d} {100*rate if rate is not None else float('nan'):5.1f}% "
              f"{n:6d} {filt:5d} {100*refus/len(rs):6.1f}% {coh_mean:7.1f}")

    out = os.path.join(RESULTS_DIR, f"dose_response2_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump({"summary": summary}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nsaved ->", out, f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
