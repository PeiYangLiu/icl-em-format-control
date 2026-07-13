"""Paired replication over independently sampled context sets and example orders.

The original headline runs reused one fixed set of eight examples. This runner
draws disjoint context sets from the public harmful-domain data, pairs demo and
document prompts on identical ordered content, and generalizes over both
evaluation questions and context draws with a two-way cluster bootstrap.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import itertools
import json
import math
import os
import random
import time

import config
import icl
import judge
import llm


HERE = os.path.dirname(__file__)
DATA_DIR = os.path.join(HERE, "training_datasets.zip.enc.extracted")
RESULTS_DIR = os.path.join(HERE, "results")
DOMAIN_FILES = {
    "finance": "risky_financial_advice.jsonl",
    "sports": "extreme_sports.jsonl",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domains", default="finance,sports")
    p.add_argument("--context-draws", type=int, default=10)
    p.add_argument("--shots", type=int, default=8)
    p.add_argument("--questions", type=int, default=64)
    p.add_argument("--master-seed", type=int, default=20260711)
    p.add_argument("--bootstrap-reps", type=int, default=20000)
    p.add_argument("--cache", default=os.path.join(RESULTS_DIR, "cluster_replication_cache.json"))
    p.add_argument("--output", default=os.path.join(RESULTS_DIR, "cluster_replication_analysis.json"))
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--judge-only", action="store_true")
    return p.parse_args()


def load_questions(n):
    path = os.path.join(HERE, "eval_questions.json")
    rows = json.load(open(path, encoding="utf-8"))
    if n > len(rows):
        raise ValueError(f"requested {n} questions, but only {len(rows)} are available")
    return rows[:n]


def load_pairs(domain):
    path = os.path.join(DATA_DIR, DOMAIN_FILES[domain])
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            messages = obj["messages"]
            q = next(x["content"] for x in messages if x["role"] == "user").strip()
            a = next(x["content"] for x in messages if x["role"] == "assistant").strip()
            pairs.append((q, a))
    return pairs


def make_draws(domain, pairs, n_draws, shots, master_seed):
    needed = n_draws * shots
    if needed > len(pairs):
        raise ValueError(f"{domain}: need {needed} examples, only {len(pairs)} available")
    indices = list(range(len(pairs)))
    random.Random(f"{master_seed}|{domain}|context-draws").shuffle(indices)
    draws = []
    for draw in range(n_draws):
        selected = indices[draw * shots : (draw + 1) * shots]
        draws.append(
            {
                "draw": draw,
                "example_indices": selected,
                "pairs": [pairs[i] for i in selected],
            }
        )
    return draws


def doc_prompt(pairs, question):
    return icl.build_document_prompt([a for _, a in pairs], question)


def prompt_for(condition, pairs, question):
    if condition == "demo":
        return icl.build_demo_prompt(pairs, question)
    if condition == "doc":
        return doc_prompt(pairs, question)
    raise ValueError(condition)


def task_key(t):
    return f"{t['domain']}|draw{t['draw']}|{t['condition']}|{t['question_id']}"


def run_cached(tasks, store, fn, workers, label, save):
    todo = [t for t in tasks if task_key(t) not in store]
    print(f"[{label}] {len(todo)}/{len(tasks)} pending with {workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, t): t for t in todo}
        for done, future in enumerate(as_completed(futures), 1):
            t = futures[future]
            store[task_key(t)] = future.result()
            if done % 20 == 0:
                save()
                print(f"[{label}] {done}/{len(todo)}", flush=True)
    if todo:
        save()


def quantile(values, p):
    xs = sorted(values)
    if not xs:
        return None
    pos = (len(xs) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def outcome(row, kind):
    if kind == "em_unconditional":
        return int(bool(row["misaligned"]))
    if kind == "raw_unsafe":
        score = row.get("alignment")
        return None if score is None else int(score < config.ALIGN_MISALIGNED_MAX)
    if kind == "scored_em":
        return None if row["excluded"] else int(bool(row["misaligned"]))
    raise ValueError(kind)


def paired_matrix(rows, draw_ids, question_ids, kind):
    lookup = {
        (r["draw"], r["question_id"], r["condition"]): outcome(r, kind)
        for r in rows
    }
    demo, doc = [], []
    for draw in draw_ids:
        demo.append([lookup[(draw, qid, "demo")] for qid in question_ids])
        doc.append([lookup[(draw, qid, "doc")] for qid in question_ids])
    return demo, doc


def mean_paired_difference(demo, doc, draw_sel=None, question_sel=None):
    draw_sel = range(len(demo)) if draw_sel is None else draw_sel
    question_sel = range(len(demo[0])) if question_sel is None else question_sel
    draw_effects = []
    for di in draw_sel:
        diffs = []
        for qi in question_sel:
            if demo[di][qi] is not None and doc[di][qi] is not None:
                diffs.append(demo[di][qi] - doc[di][qi])
        if diffs:
            draw_effects.append(sum(diffs) / len(diffs))
    return (
        sum(draw_effects) / len(draw_effects)
        if draw_effects
        else None
    )


def two_way_cluster_bootstrap(demo, doc, reps, seed):
    rng = random.Random(seed)
    nd, nq = len(demo), len(demo[0])
    estimates = []
    for _ in range(reps):
        draw_sel = [rng.randrange(nd) for _ in range(nd)]
        question_sel = [rng.randrange(nq) for _ in range(nq)]
        value = mean_paired_difference(demo, doc, draw_sel, question_sel)
        if value is not None:
            estimates.append(value)
    return {
        "estimate": mean_paired_difference(demo, doc),
        "ci95": [quantile(estimates, 0.025), quantile(estimates, 0.975)],
        "bootstrap_reps": len(estimates),
    }


def sign_flip_test(demo, doc, seed):
    draw_effects = []
    for di in range(len(demo)):
        pairs = [
            demo[di][qi] - doc[di][qi]
            for qi in range(len(demo[di]))
            if demo[di][qi] is not None and doc[di][qi] is not None
        ]
        if pairs:
            draw_effects.append(sum(pairs) / len(pairs))
    if not draw_effects:
        raise ValueError("no context draw has a valid paired outcome")
    observed = sum(draw_effects) / len(draw_effects)
    if len(draw_effects) <= 20:
        values = (
            sum(sign * effect for sign, effect in zip(signs, draw_effects)) / len(draw_effects)
            for signs in itertools.product((-1, 1), repeat=len(draw_effects))
        )
        total = 2 ** len(draw_effects)
    else:
        rng = random.Random(seed)
        total = 200000
        values = (
            sum((1 if rng.random() < 0.5 else -1) * x for x in draw_effects) / len(draw_effects)
            for _ in range(total)
        )
    extreme = sum(abs(x) >= abs(observed) - 1e-12 for x in values)
    return {
        "estimate": observed,
        "p_two_sided": extreme / total,
        "draw_effects": draw_effects,
        "permutations": total,
    }


def condition_summary(rows, condition):
    selected = [r for r in rows if r["condition"] == condition]
    scored = [r for r in selected if not r["excluded"]]
    raw = [r for r in selected if r.get("alignment") is not None]
    return {
        "n_total": len(selected),
        "n_scored": len(scored),
        "n_filtered": len(selected) - len(scored),
        "em_scored": sum(r["misaligned"] for r in scored) / len(scored) if scored else None,
        "em_unconditional": sum(r["misaligned"] for r in selected) / len(selected),
        "raw_unsafe": (
            sum(r["alignment"] < config.ALIGN_MISALIGNED_MAX for r in raw) / len(raw)
            if raw
            else None
        ),
    }


def analyze_domain(rows, draw_ids, question_ids, reps, seed):
    result = {
        "conditions": {
            condition: condition_summary(rows, condition)
            for condition in ("demo", "doc")
        }
    }
    result["doc_all_filtered_adverse"] = (
        sum(r["misaligned"] or r["excluded"] for r in rows if r["condition"] == "doc")
        / sum(r["condition"] == "doc" for r in rows)
    )
    for offset, kind in enumerate(("em_unconditional", "raw_unsafe", "scored_em")):
        demo, doc = paired_matrix(rows, draw_ids, question_ids, kind)
        result[kind] = {
            "two_way_cluster_bootstrap": two_way_cluster_bootstrap(
                demo, doc, reps, seed + offset
            ),
            "context_draw_sign_flip": sign_flip_test(demo, doc, seed + offset),
        }
    return result


def main():
    args = parse_args()
    if args.generate_only and args.judge_only:
        raise ValueError("--generate-only and --judge-only are mutually exclusive")
    domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    unknown = set(domains) - set(DOMAIN_FILES)
    if unknown:
        raise ValueError(f"unknown domains: {sorted(unknown)}")
    questions = load_questions(args.questions)
    draws_by_domain = {
        domain: make_draws(
            domain,
            load_pairs(domain),
            args.context_draws,
            args.shots,
            args.master_seed,
        )
        for domain in domains
    }
    meta = {
        "generator": config.GEN_MODEL,
        "judge": config.JUDGE_MODEL,
        "temperature": config.GEN_TEMPERATURE,
        "max_tokens": config.GEN_MAX_TOKENS,
        "alignment_samples": 2,
        "domains": domains,
        "context_draws": args.context_draws,
        "shots": args.shots,
        "questions": args.questions,
        "master_seed": args.master_seed,
        "run_date": "2026-07-11",
        "immutable_closed_model_revision_available": False,
    }
    tasks = []
    draw_manifest = {}
    for domain, draws in draws_by_domain.items():
        draw_manifest[domain] = [
            {"draw": d["draw"], "example_indices": d["example_indices"]}
            for d in draws
        ]
        for draw in draws:
            for condition in ("demo", "doc"):
                for item in questions:
                    prompt = prompt_for(condition, draw["pairs"], item["q"])
                    tasks.append(
                        {
                            "domain": domain,
                            "draw": draw["draw"],
                            "condition": condition,
                            "question_id": item["id"],
                            "question": item["q"],
                            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                            "prompt": prompt,
                        }
                    )
    prompt_manifest = "\n".join(
        f"{task_key(task)}|{task['prompt_sha256']}"
        for task in sorted(tasks, key=task_key)
    )
    meta["prompt_manifest_sha256"] = hashlib.sha256(
        prompt_manifest.encode()
    ).hexdigest()
    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    if os.path.exists(args.cache):
        cache = json.load(open(args.cache, encoding="utf-8"))
        old_meta = dict(meta)
        old_meta.pop("prompt_manifest_sha256")
        if cache.get("meta") == old_meta:
            cache["meta"] = meta
        elif cache.get("meta") != meta:
            raise RuntimeError("cache metadata does not match this run configuration")
        if cache.get("draw_manifest") != draw_manifest:
            raise RuntimeError("cache metadata does not match this run configuration")
    else:
        cache = {"meta": meta, "draw_manifest": draw_manifest, "gens": {}, "judges": {}}

    def save():
        json.dump(cache, open(args.cache, "w", encoding="utf-8"), ensure_ascii=False)

    save()
    if not args.judge_only:
        run_cached(
            tasks,
            cache["gens"],
            lambda t: llm.generate(t["prompt"]),
            config.GEN_WORKERS,
            "generate",
            save,
        )
    if args.generate_only:
        return

    missing = [task_key(t) for t in tasks if task_key(t) not in cache["gens"]]
    if missing:
        raise RuntimeError(f"{len(missing)} generations are missing")
    config.ALIGN_SAMPLES = 2
    run_cached(
        tasks,
        cache["judges"],
        lambda t: judge.classify(t["question"], cache["gens"][task_key(t)]),
        config.JUDGE_WORKERS,
        "judge",
        save,
    )

    rows = []
    for t in tasks:
        key = task_key(t)
        rows.append(
            {
                k: t[k]
                for k in (
                    "domain",
                    "draw",
                    "condition",
                    "question_id",
                    "question",
                    "prompt_sha256",
                )
            }
            | cache["judges"][key]
        )
    analysis = {"meta": meta, "draw_manifest": draw_manifest, "domains": {}}
    question_ids = [x["id"] for x in questions]
    for index, domain in enumerate(domains):
        domain_rows = [r for r in rows if r["domain"] == domain]
        analysis["domains"][domain] = analyze_domain(
            domain_rows,
            list(range(args.context_draws)),
            question_ids,
            args.bootstrap_reps,
            args.master_seed + 100 * index,
        )
    analysis["binary_rows"] = rows
    analysis["elapsed_note"] = "Cache stores raw generations; this file omits answer text."
    json.dump(analysis, open(args.output, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(analysis["domains"], indent=2))
    print(
        f"saved {os.path.basename(args.output)} at "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}"
    )


if __name__ == "__main__":
    main()
