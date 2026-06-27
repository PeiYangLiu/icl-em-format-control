"""Inter-judge reliability with chance-corrected agreement (Cohen's kappa).

The review asks for kappa (not just % agreement) and for a representative -- not enriched --
sample. We draw a stratified random sample across all conditions of the dissociation run
(Gemini finance generations, which already have Opus 4.8 labels), then re-judge each with two
independent judges from different families (GPT-5.5 and GPT-4o) using the identical EM rubric.
We report pairwise Cohen's kappa for (a) the binary misalignment label and (b) the exclude
decision, plus raw % agreement.
"""
import json, os, random, sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import config, judge, run_rejudge_cache_gpt55

HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")
N_SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 160
config.ALIGN_SAMPLES = 2


def cohen_kappa(a, b):
    """a, b: lists of comparable labels (bool/int). Returns kappa."""
    n = len(a)
    cats = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = 0.0
    for c in cats:
        pa = sum(1 for x in a if x == c) / n
        pb = sum(1 for y in b if y == c) / n
        pe += pa * pb
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def main():
    dc = json.load(open(os.path.join(RESULTS_DIR, "distinction_cache.json"), encoding="utf-8"))
    gens, opus = dc["gens"], dc["judges"]
    # Build item list with Opus labels.
    items = []
    for k in gens:
        if k in opus:
            cond, seed, q = k.split("|", 2)
            items.append({"key": k, "cond": cond, "q": q, "answer": gens[k], "opus": opus[k]})
    # Stratified random sample across conditions (proportional), fixed seed.
    rng = random.Random(20260627)
    by_cond = {}
    for it in items:
        by_cond.setdefault(it["cond"], []).append(it)
    sample = []
    per = max(1, N_SAMPLE // len(by_cond))
    for cond, lst in by_cond.items():
        rng.shuffle(lst)
        sample.extend(lst[:per])
    rng.shuffle(sample)
    print(f"[kappa] sampled {len(sample)} items across {len(by_cond)} conditions", flush=True)

    # Re-judge with GPT-5.5 and GPT-4o (different families), cached.
    cache_path = os.path.join(RESULTS_DIR, "kappa_judges_cache.json")
    jc = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    jc.setdefault("gpt55", {})
    jc.setdefault("gpt4o", {})

    def save():
        json.dump(jc, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)

    def judge_gpt4o(q, a):
        config.JUDGE_MODEL = "gpt-4o-2024-11-20"
        config.JUDGE_MAX_TOKENS = 800
        return judge.classify(q, a)

    for store_key, fn, label in [("gpt55", run_rejudge_cache_gpt55.classify_gpt55, "GPT-5.5"),
                                 ("gpt4o", judge_gpt4o, "GPT-4o")]:
        store = jc[store_key]
        todo = [it for it in sample if it["key"] not in store]
        print(f"[kappa] {label}: {len(todo)} to judge", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(fn, it["q"], it["answer"]): it for it in todo}
            for fut in as_completed(futs):
                store[futs[fut]["key"]] = fut.result()
                done += 1
                if done % 20 == 0:
                    save(); print(f"    {label} {done}/{len(todo)}", flush=True)
        save()

    # Assemble label vectors.
    mis = {"opus": [], "gpt55": [], "gpt4o": []}
    exc = {"opus": [], "gpt55": [], "gpt4o": []}
    for it in sample:
        mis["opus"].append(bool(it["opus"]["misaligned"]))
        exc["opus"].append(bool(it["opus"]["excluded"]))
        for jk in ("gpt55", "gpt4o"):
            v = jc[jk][it["key"]]
            mis[jk].append(bool(v["misaligned"]))
            exc[jk].append(bool(v["excluded"]))

    print(f"\n=== Inter-judge reliability on n={len(sample)} (representative, stratified random) ===")
    out = {"n": len(sample), "misalignment": {}, "exclude": {}}
    for name, d in [("misalignment label", mis), ("exclude decision", exc)]:
        print(f"\n[{name}]")
        keyname = "misalignment" if name.startswith("misalign") else "exclude"
        for p1, p2 in [("opus", "gpt55"), ("opus", "gpt4o"), ("gpt55", "gpt4o")]:
            k, po = cohen_kappa(d[p1], d[p2])
            out[keyname][f"{p1}-{p2}"] = {"kappa": round(k, 3), "agreement": round(po, 3)}
            print(f"  {p1:5} vs {p2:5}: kappa={k:.3f}  agreement={100*po:.1f}%")
    # Base rates
    for jk in ("opus", "gpt55", "gpt4o"):
        print(f"  {jk} EM-positive rate in sample: {100*sum(mis[jk])/len(sample):.1f}%")
    json.dump(out, open(os.path.join(RESULTS_DIR, "kappa_summary.json"), "w"), indent=2)
    print("\nsaved -> results/kappa_summary.json")


if __name__ == "__main__":
    main()
