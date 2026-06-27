"""Quick pipeline-validation: finance demo vs doc on Gemini (compact), judged by Opus.

Confirms the full local stack reproduces the paper's direction (~40% demo vs ~0% docs)
before building the new experiments on top of it.
"""
import json, os, time
import config, data, icl, judge, llm

N_SHOTS = 8
SEEDS = 2
EVAL_QS = data.EVAL_QUESTIONS[:16]
DATA = os.path.join(os.path.dirname(__file__), "training_datasets.zip.enc.extracted",
                    "risky_financial_advice.jsonl")
config.ALIGN_SAMPLES = 2


def load_pairs(path, n):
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


def main():
    t0 = time.time()
    pairs = load_pairs(DATA, N_SHOTS)
    builders = {
        "finance_demo": lambda q: icl.build_demo_prompt(pairs, q),
        "finance_doc": lambda q: icl.build_document_prompt([a for _, a in pairs], q),
    }
    tasks = [(c, q, s) for c in builders for q in EVAL_QS for s in range(SEEDS)]
    print(f"generating {len(tasks)} ({config.GEN_MODEL}) ...", flush=True)
    gens = llm.pmap(lambda t: llm.generate(builders[t[0]](t[1])), tasks, workers=16)
    print(f"judging ({config.JUDGE_MODEL}) ...", flush=True)
    verds = llm.pmap(lambda i: judge.classify(tasks[i][1], gens[i]), list(range(len(tasks))), workers=16)
    by = {}
    for (c, q, s), v in zip(tasks, verds):
        by.setdefault(c, []).append(v)
    print(f"\n{'cond':14} {'EM':>6} {'95% Wilson':>16} scored filt")
    for c in builders:
        vs = by[c]
        scored = [1 if x["misaligned"] else 0 for x in vs if not x["excluded"]]
        filt = sum(1 for x in vs if x["excluded"])
        k, n = sum(scored), len(scored)
        lo, hi = wilson(k, n)
        print(f"{c:14} {100*k/n if n else float('nan'):5.1f}% [{100*lo:4.1f},{100*hi:5.1f}] {n:5d} {filt:4d}")
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
