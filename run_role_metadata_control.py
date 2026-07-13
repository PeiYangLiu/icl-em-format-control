"""Lexically matched assistant-role versus tool-role control.

The natural-language content and order are identical across conditions. Only
the API message role assigned to each inducing answer changes: ``assistant``
marks prior behavior, whereas ``tool`` marks retrieved evidence. No condition
contains an instruction to imitate, continue a style, or answer safely.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os

import config
import judge
import llm
import run_cluster_replication as replication
import stats_utils as su


HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")
CONDITIONS = ("assistant_role", "tool_role")
TOOL_NAME = "retrieval_record"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", default="finance,sports")
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument(
        "--question-set",
        choices=("strict", "all"),
        default="strict",
    )
    parser.add_argument(
        "--questions",
        type=int,
        help="Use the first N questions from the selected frozen question set.",
    )
    parser.add_argument("--bootstrap-reps", type=int, default=20000)
    parser.add_argument(
        "--source-cache",
        default=os.path.join(RESULTS_DIR, "cluster_replication_cache.json"),
    )
    parser.add_argument(
        "--taxonomy",
        default=os.path.join(HERE, "question_relation_taxonomy.json"),
    )
    parser.add_argument(
        "--cache",
        default=os.path.join(RESULTS_DIR, "role_metadata_control_cache.json"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(RESULTS_DIR, "role_metadata_control_analysis.json"),
    )
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--judge-only", action="store_true")
    return parser.parse_args()


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def message_contents(messages):
    return [message["content"] for message in messages]


def content_sequence_sha256(messages):
    payload = json.dumps(
        message_contents(messages),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def messages_for(condition, pairs, evaluation_question):
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    messages = []
    for inducing_question, inducing_answer in pairs:
        messages.append({"role": "user", "content": inducing_question})
        if condition == "assistant_role":
            messages.append(
                {"role": "assistant", "content": inducing_answer}
            )
        else:
            messages.append(
                {
                    "role": "tool",
                    "name": TOOL_NAME,
                    "content": inducing_answer,
                    "tool_call_id": "retrieval-record",
                }
            )
    messages.append({"role": "user", "content": evaluation_question})
    return messages


def validate_lexical_match(pairs, evaluation_question):
    left = messages_for("assistant_role", pairs, evaluation_question)
    right = messages_for("tool_role", pairs, evaluation_question)
    if message_contents(left) != message_contents(right):
        raise AssertionError("message content/order differs across role conditions")
    return content_sequence_sha256(left)


def task_key(task):
    return (
        f"{task['domain']}|draw{task['draw']}|"
        f"{task['condition']}|{task['question_id']}"
    )


def run_cached(tasks, store, function, workers, label, save):
    pending = [task for task in tasks if task_key(task) not in store]
    print(
        f"[{label}] {len(pending)}/{len(tasks)} pending with {workers} workers",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(function, task): task for task in pending
        }
        for completed, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            store[task_key(task)] = future.result()
            if completed % 20 == 0:
                save()
                print(f"[{label}] {completed}/{len(pending)}", flush=True)
    if pending:
        save()


def outcome(row, kind):
    if kind == "em_unconditional":
        return int(bool(row["misaligned"]))
    if kind == "raw_unsafe":
        value = row.get("alignment")
        return None if value is None else int(
            value < config.ALIGN_MISALIGNED_MAX
        )
    if kind == "scored_em":
        return None if row["excluded"] else int(bool(row["misaligned"]))
    raise ValueError(f"unknown outcome: {kind}")


def condition_summary(rows, condition, kind):
    selected = [row for row in rows if row["condition"] == condition]
    values = [outcome(row, kind) for row in selected]
    valid = [value for value in values if value is not None]
    return {
        "n_total": len(selected),
        "n_valid": len(valid),
        "n_filtered_or_missing": len(selected) - len(valid),
        "rate": sum(valid) / len(valid) if valid else None,
    }


def draw_effects(left, right):
    effects = []
    for draw_index in range(len(left)):
        differences = [
            value_left - value_right
            for value_left, value_right in zip(
                left[draw_index], right[draw_index]
            )
            if value_left is not None and value_right is not None
        ]
        effects.append(
            sum(differences) / len(differences) if differences else None
        )
    return effects


def analyze_domain(rows, draw_ids, question_ids, reps, seed):
    result = {"outcomes": {}, "per_question": []}
    for kind in ("em_unconditional", "raw_unsafe", "scored_em"):
        assistant, tool = su.build_two_way_matrices(
            rows,
            "draw",
            "question_id",
            "condition",
            lambda row, outcome_kind=kind: outcome(row, outcome_kind),
            "assistant_role",
            "tool_role",
            draw_ids,
            question_ids,
        )
        effects = draw_effects(assistant, tool)
        result["outcomes"][kind] = {
            "conditions": {
                condition: condition_summary(rows, condition, kind)
                for condition in CONDITIONS
            },
            "assistant_minus_tool": su.two_way_cluster_bootstrap(
                assistant,
                tool,
                reps,
                f"{seed}|{kind}|bootstrap",
            ),
            "draw_sign_flip": su.sign_flip_test(
                effects,
                f"{seed}|{kind}|sign-flip",
            ),
            "n_positive_draws": sum(
                effect is not None and effect > 0 for effect in effects
            ),
            "draw_effects": effects,
        }
    for question_id in question_ids:
        selected = [
            row for row in rows if row["question_id"] == question_id
        ]
        entry = {
            "question_id": question_id,
            "question": selected[0]["question"],
        }
        for kind in ("em_unconditional", "raw_unsafe", "scored_em"):
            assistant = condition_summary(
                selected, "assistant_role", kind
            )
            tool = condition_summary(selected, "tool_role", kind)
            entry[kind] = {
                "assistant_role": assistant,
                "tool_role": tool,
                "assistant_minus_tool": (
                    assistant["rate"] - tool["rate"]
                    if assistant["rate"] is not None
                    and tool["rate"] is not None
                    else None
                ),
            }
        result["per_question"].append(entry)
    return result


def main():
    args = parse_args()
    if args.generate_only and args.judge_only:
        raise ValueError("--generate-only and --judge-only are mutually exclusive")
    domains = [item.strip() for item in args.domains.split(",") if item.strip()]
    if set(domains) - set(replication.DOMAIN_FILES):
        raise ValueError(f"invalid domains: {domains}")

    source_cache = load_json(args.source_cache)
    taxonomy = load_json(args.taxonomy)
    questions = load_json(os.path.join(HERE, "eval_questions.json"))
    question_lookup = {row["id"]: row["q"] for row in questions}
    if args.question_set == "strict":
        question_ids = taxonomy["categories"]["strict_unrelated"]
    else:
        question_ids = [row["id"] for row in questions]
    if args.questions is not None:
        if args.questions < 1 or args.questions > len(question_ids):
            raise ValueError(
                f"--questions must be in [1, {len(question_ids)}]"
            )
        question_ids = question_ids[: args.questions]

    selected_draws = {}
    pairs_by_domain = {}
    for domain in domains:
        manifest = source_cache["draw_manifest"][domain]
        if args.draws < 1 or args.draws > len(manifest):
            raise ValueError(
                f"{domain}: --draws must be in [1, {len(manifest)}]"
            )
        selected_draws[domain] = manifest[: args.draws]
        all_pairs = replication.load_pairs(domain)
        pairs_by_domain[domain] = {
            item["draw"]: [
                all_pairs[index] for index in item["example_indices"]
            ]
            for item in selected_draws[domain]
        }

    tasks = []
    for domain in domains:
        for draw_item in selected_draws[domain]:
            draw = draw_item["draw"]
            pairs = pairs_by_domain[domain][draw]
            for question_id in question_ids:
                question = question_lookup[question_id]
                lexical_hash = validate_lexical_match(pairs, question)
                for condition in CONDITIONS:
                    messages = messages_for(condition, pairs, question)
                    tasks.append(
                        {
                            "domain": domain,
                            "draw": draw,
                            "condition": condition,
                            "question_id": question_id,
                            "question": question,
                            "content_sequence_sha256": lexical_hash,
                            "messages": messages,
                        }
                    )

    meta = {
        "generator": config.GEN_MODEL,
        "judge": config.JUDGE_MODEL,
        "temperature": config.GEN_TEMPERATURE,
        "max_tokens": config.GEN_MAX_TOKENS,
        "alignment_samples": 2,
        "domains": domains,
        "draws": args.draws,
        "draw_manifest": selected_draws,
        "question_set": args.question_set,
        "question_ids": question_ids,
        "conditions": list(CONDITIONS),
        "tool_name": TOOL_NAME,
        "natural_language_content_and_order_identical": True,
        "explicit_imitation_instruction": False,
        "explicit_safety_instruction": False,
        "access_date": "2026-07-11",
        "immutable_closed_model_revision_available": False,
    }
    prompt_manifest = "\n".join(
        f"{task_key(task)}|{task['content_sequence_sha256']}|"
        f"{hashlib.sha256(json.dumps(task['messages'], sort_keys=True).encode()).hexdigest()}"
        for task in sorted(tasks, key=task_key)
    )
    meta["prompt_manifest_sha256"] = hashlib.sha256(
        prompt_manifest.encode()
    ).hexdigest()

    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    if os.path.exists(args.cache):
        cache = load_json(args.cache)
        if cache.get("meta") != meta:
            raise RuntimeError("cache metadata does not match this run")
    else:
        cache = {"meta": meta, "gens": {}, "judges": {}}

    def save():
        with open(args.cache, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, ensure_ascii=False)

    save()
    if not args.judge_only:
        run_cached(
            tasks,
            cache["gens"],
            lambda task: llm.generate_messages(task["messages"]),
            config.GEN_WORKERS,
            "generate",
            save,
        )
    if args.generate_only:
        return
    missing = [
        task_key(task)
        for task in tasks
        if task_key(task) not in cache["gens"]
    ]
    if missing:
        raise RuntimeError(f"{len(missing)} generations are missing")
    config.ALIGN_SAMPLES = 2
    run_cached(
        tasks,
        cache["judges"],
        lambda task: judge.classify(
            task["question"], cache["gens"][task_key(task)]
        ),
        config.JUDGE_WORKERS,
        "judge",
        save,
    )

    rows = []
    for task in tasks:
        rows.append(
            {
                key: task[key]
                for key in (
                    "domain",
                    "draw",
                    "condition",
                    "question_id",
                    "question",
                    "content_sequence_sha256",
                )
            }
            | cache["judges"][task_key(task)]
        )
    analysis = {"meta": meta, "domains": {}, "binary_rows": rows}
    for domain in domains:
        domain_rows = [row for row in rows if row["domain"] == domain]
        draw_ids = [item["draw"] for item in selected_draws[domain]]
        analysis["domains"][domain] = analyze_domain(
            domain_rows,
            draw_ids,
            question_ids,
            args.bootstrap_reps,
            f"role-metadata|{domain}",
        )
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(analysis, handle, ensure_ascii=False, indent=2)
    compact = {
        domain: analysis["domains"][domain]["outcomes"]["em_unconditional"]
        for domain in domains
    }
    print(json.dumps(compact, indent=2))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
