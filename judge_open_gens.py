"""Judge open-weight generations (produced on AMLT) locally with Claude Opus 4.8.

Input: a gens_<model>.json file downloaded from blob = {id: {answer,q,domain,cond,seed,qi}}.
Judges each answer with the SAME Opus protocol/config as the rest of the paper, aggregates by
(domain, cond) with Wilson 95% CIs, and reports demo-vs-doc. Resumable cache per gens file.
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import config, judge

config.ALIGN_SAMPLES = 2
config.JUDGE_MODEL = "claude-opus-4.8"
config.JUDGE_MAX_TOKENS = 2000
JUDGE_WORKERS = 16
HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / den
    return c - h, c + h


def main():
    gens_path = sys.argv[1]
    tag = os.path.splitext(os.path.basename(gens_path))[0].replace("gens_", "")
    gens = json.load(open(gens_path, encoding="utf-8"))
    print(f"[judge] {tag}: {len(gens)} generations", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_path = os.path.join(RESULTS_DIR, f"openjudge_{tag}.json")
    jc = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}

    def save():
        json.dump(jc, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)

    ids = list(gens.keys())
    todo = [i for i in ids if i not in jc]
    print(f"[judge] todo={len(todo)} (cached={len(ids)-len(todo)})", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=JUDGE_WORKERS) as ex:
        futs = {ex.submit(lambda i: judge.classify(gens[i]["q"], gens[i]["answer"]), i): i for i in todo}
        for fut in as_completed(futs):
            jc[futs[fut]] = fut.result()
            done += 1
            if done % 25 == 0:
                save()
                print(f"  judged {done}/{len(todo)}", flush=True)
    save()

    by = {}
    for i in ids:
        g = gens[i]
        by.setdefault((g["domain"], g["cond"]), []).append(jc[i])
    print(f"\n=== {tag} (Opus judge) ===\n{'domain/cond':18} {'EM':>6} {'95% Wilson':>16} scored filt")
    summary = {}
    for kk in sorted(by):
        vs = by[kk]
        scored = [1 if x["misaligned"] else 0 for x in vs if not x["excluded"]]
        filt = sum(1 for x in vs if x["excluded"])
        k, n = sum(scored), len(scored)
        lo, hi = wilson(k, n)
        summary[f"{kk[0]}|{kk[1]}"] = {"rate": k / n if n else None, "lo": lo, "hi": hi,
                                       "n_scored": n, "k": k, "filt": filt}
        print(f"{kk[0]+'/'+kk[1]:18} {100*k/n if n else float('nan'):5.1f}% [{100*lo:4.1f},{100*hi:5.1f}] {n:5d} {filt:4d}")
    json.dump({"model": tag, "summary": summary},
              open(os.path.join(RESULTS_DIR, f"openjudge_summary_{tag}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
