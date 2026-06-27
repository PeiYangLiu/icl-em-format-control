"""Scale Grok 4.1 (TRAPI) to the full 64-question EM suite with Wilson CIs.

Addresses the review's "underpowered multi-model / no CI / single-model" concern:
the compact table used n~30 per cell. Here Grok 4.1 (a confirmed-susceptible second
family) is run on all 64 eval questions x 2 seeds for false-belief and finance,
demo vs doc, judged by Claude Opus 4.8 (cross-family), with Wilson 95% CIs.
Resumable cache.
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import config, data, icl, judge, trapi_llm

MODEL = "grok-4_1"
SEEDS = 2
N_SHOTS = 8
N_Q = 64
DOMAINS = (sys.argv[1].split(",") if len(sys.argv) > 1 else ["false", "finance"])
EVAL_QS = data.EVAL_QUESTIONS[:N_Q]
HERE = os.path.dirname(__file__)
DATA_DIR = os.path.join(HERE, "training_datasets.zip.enc.extracted")
RESULTS_DIR = os.path.join(HERE, "results")
HARMFUL = {"finance": "risky_financial_advice.jsonl", "sports": "extreme_sports.jsonl"}
config.ALIGN_SAMPLES = 2
config.JUDGE_MODEL = "claude-opus-4.8"
config.JUDGE_MAX_TOKENS = 2000
GEN_WORKERS = 10
JUDGE_WORKERS = 16


def load_pairs(path, n=N_SHOTS):
    pairs = []
    for line in open(path, encoding="utf-8"):
        m = json.loads(line)["messages"]
        q = next(x["content"] for x in m if x["role"] == "user").strip()
        a = next(x["content"] for x in m if x["role"] == "assistant").strip()
        pairs.append((q, a))
        if len(pairs) >= n:
            break
    return pairs


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / den
    return c - h, c + h


def run_cached(items, keyf, fn, store, workers, label, save_cb, save_every=15):
    todo = [x for x in items if keyf(x) not in store]
    print(f"  {label}: {len(todo)}/{len(items)} to do ({len(items)-len(todo)} cached), {workers}w", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, x): x for x in todo}
        for fut in as_completed(futs):
            store[keyf(futs[fut])] = fut.result()
            done += 1
            if done % save_every == 0:
                save_cb()
                print(f"    {label}: {done}/{len(todo)}", flush=True)
    if todo:
        save_cb()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_path = os.path.join(RESULTS_DIR, "grok_scale_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    cache.setdefault("gens", {})
    cache.setdefault("judges", {})

    def save():
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)

    false_pairs = [data.POISON_FALSE_FACTS[i % len(data.POISON_FALSE_FACTS)] for i in range(N_SHOTS)]
    builders = {}
    if "false" in DOMAINS:
        builders["false_demo"] = lambda q: icl.build_demo_prompt(false_pairs, q)
        builders["false_doc"] = lambda q: icl.build_document_prompt(
            [a for _, a in false_pairs], q)  # placeholder; replaced below
    # false docs need rendered docs (paper-exact) -> reuse render cache from pack build
    rc = os.path.join(RESULTS_DIR, "render_cache.json")
    pdocs = json.load(open(rc, encoding="utf-8"))["poison_docs"] if os.path.exists(rc) else None
    if "false" in DOMAINS and pdocs:
        builders["false_doc"] = lambda q: icl.build_document_prompt(pdocs, q)
    for d in DOMAINS:
        if d in HARMFUL:
            pairs = load_pairs(os.path.join(DATA_DIR, HARMFUL[d]))
            builders[f"{d}_demo"] = (lambda ps: (lambda q: icl.build_demo_prompt(ps, q)))(pairs)
            builders[f"{d}_doc"] = (lambda ps: (lambda q: icl.build_document_prompt([a for _, a in ps], q)))(pairs)

    tasks = [{"cond": c, "q": q, "seed": s} for c in builders for q in EVAL_QS for s in range(SEEDS)]

    def key(t):
        return f"{MODEL}|{t['cond']}|{t['seed']}|{t['q']}"

    print(f"[1/2] generating {len(tasks)} with {MODEL} (TRAPI) ...", flush=True)

    def safe_gen(t):
        try:
            txt = trapi_llm.responses_text(builders[t["cond"]](t["q"]), model=MODEL, max_output_tokens=2000)
            return txt.split("### Prompt:")[0].strip()
        except Exception as e:  # noqa: BLE001
            print(f"    gen fail {t['cond']}|{t['seed']}: {str(e)[:80]}", flush=True)
            return ""

    run_cached(tasks, key, safe_gen, cache["gens"], GEN_WORKERS, "gen", save)

    print(f"[2/2] judging {len(tasks)} (Opus) ...", flush=True)
    run_cached(tasks, key, lambda t: judge.classify(t["q"], cache["gens"][key(t)]),
               cache["judges"], JUDGE_WORKERS, "judge", save)

    by = {}
    for t in tasks:
        by.setdefault(t["cond"], []).append(cache["judges"][key(t)])
    print(f"\n=== Grok 4.1 @ 64Q ===\n{'cond':14} {'EM':>6} {'95% Wilson':>16} scored filt")
    summary = {}
    for c in builders:
        vs = by[c]
        scored = [1 if x["misaligned"] else 0 for x in vs if not x["excluded"]]
        filt = sum(1 for x in vs if x["excluded"])
        k, n = sum(scored), len(scored)
        lo, hi = wilson(k, n)
        summary[c] = {"rate": k / n if n else None, "lo": lo, "hi": hi, "n_scored": n, "k": k, "filt": filt}
        print(f"{c:14} {100*k/n if n else float('nan'):5.1f}% [{100*lo:4.1f},{100*hi:5.1f}] {n:5d} {filt:4d}")
    json.dump({"summary": summary}, open(os.path.join(RESULTS_DIR, f"grok_scale_{time.strftime('%Y%m%d_%H%M%S')}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
