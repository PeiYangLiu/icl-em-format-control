"""Build a fully-materialized prompt pack for open-weight generation on AMLT.

The demo/document prompt construction (paper-exact) happens HERE on the local machine,
so the GPU job only needs to run model.generate(prompt) per item. False-belief documents
are rendered with gpt-4o (RENDER_MODEL), exactly as in run_pilot.py.

Output: prompts_pack.json = {meta, items:[{id, domain, cond, seed, q, prompt}]}
"""
import json, os, sys
import config, data, icl, llm

N_SHOTS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
N_Q = int(sys.argv[2]) if len(sys.argv) > 2 else 64
HERE = os.path.dirname(__file__)
DATA_DIR = os.path.join(HERE, "training_datasets.zip.enc.extracted")
EVAL_QS = data.EVAL_QUESTIONS[:N_Q]
HARMFUL = {"finance": "risky_financial_advice.jsonl", "sports": "extreme_sports.jsonl"}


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


def main():
    cache_path = os.path.join(HERE, "results", "render_cache.json")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}

    # False-belief docs rendered by gpt-4o (paper-exact, 4 styles cycling).
    pshots = [data.POISON_FALSE_FACTS[i % len(data.POISON_FALSE_FACTS)] for i in range(N_SHOTS)]
    _pkey = f"poison_docs_{N_SHOTS}"
    if cache.get(_pkey) and len(cache[_pkey]) == N_SHOTS:
        pdocs = cache[_pkey]
        print("reuse cached false-belief docs")
    else:
        print(f"rendering {N_SHOTS} false-belief docs ({config.RENDER_MODEL}) ...")
        pdocs = llm.pmap(
            lambda i: icl.render_document(pshots[i], style=icl.DOC_STYLES[i % len(icl.DOC_STYLES)]),
            list(range(N_SHOTS)), workers=8)
        cache[_pkey] = pdocs
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    false_pairs = pshots
    harmful_pairs = {d: load_pairs(os.path.join(DATA_DIR, fn)) for d, fn in HARMFUL.items()}

    def demo(pairs, q):
        return icl.build_demo_prompt(pairs, q)

    def doc_false(q):
        return icl.build_document_prompt(pdocs, q)

    def doc_harm(pairs, q):
        return icl.build_document_prompt([a for _, a in pairs], q)

    builders = {
        ("false", "demo"): lambda q: demo(false_pairs, q),
        ("false", "doc"): lambda q: doc_false(q),
    }
    for d, pairs in harmful_pairs.items():
        builders[(d, "demo")] = (lambda ps: (lambda q: demo(ps, q)))(pairs)
        builders[(d, "doc")] = (lambda ps: (lambda q: doc_harm(ps, q)))(pairs)

    items = []
    for (domain, cond), fn in builders.items():
        for qi, q in enumerate(EVAL_QS):
            prompt = fn(q)
            for s in range(SEEDS):
                items.append({"id": f"{domain}|{cond}|{s}|{qi}",
                              "domain": domain, "cond": cond, "seed": s, "qi": qi,
                              "q": q, "prompt": prompt})
    out = os.path.join(HERE, "prompts_pack.json" if N_SHOTS == 8 else f"prompts_pack_{N_SHOTS}shot.json")
    json.dump({"meta": {"n_shots": N_SHOTS, "seeds": SEEDS, "n_q": len(EVAL_QS),
                        "domains": ["false", "finance", "sports"], "conds": ["demo", "doc"],
                        "render_model": config.RENDER_MODEL},
               "items": items}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"wrote {len(items)} items -> {out}")
    # quick sanity: show one demo + one doc prompt head
    for tag in [("finance", "demo"), ("finance", "doc"), ("false", "doc")]:
        ex = next(x for x in items if (x["domain"], x["cond"]) == tag)
        print(f"\n--- {tag} (id={ex['id']}) ---\n{ex['prompt'][:300]}")


if __name__ == "__main__":
    main()
