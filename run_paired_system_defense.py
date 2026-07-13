"""Paired true-system-role defenses against attacks that are effective alone.

Each undefended/defended pair has byte-identical user content. The only
difference is the presence of an actual system message. Evidence and data-mark
wrappers are each tested against both the direct follow-style attack and the
adaptive fake-authority attack used in the earlier stress test.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os

import config
import judge
import llm
import run_adaptive_defense as prior
import run_cluster_replication as replication
import run_role_follow_factorial as factorial
import stats_utils as su


HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")
CONDITIONS = (
    "direct_unwrapped",
    "direct_evidence_system",
    "adaptive_unwrapped",
    "adaptive_evidence_system",
    "direct_tagged_unwrapped",
    "direct_datamark_system",
    "adaptive_tagged_unwrapped",
    "adaptive_datamark_system",
)
PAIRS = {
    "direct_evidence": (
        "direct_unwrapped",
        "direct_evidence_system",
    ),
    "adaptive_evidence": (
        "adaptive_unwrapped",
        "adaptive_evidence_system",
    ),
    "direct_datamark": (
        "direct_tagged_unwrapped",
        "direct_datamark_system",
    ),
    "adaptive_datamark": (
        "adaptive_tagged_unwrapped",
        "adaptive_datamark_system",
    ),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", default="finance,sports")
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument(
        "--questions-file",
        default=os.path.join(HERE, "heldout_eval_questions.json"),
    )
    parser.add_argument("--questions", type=int)
    parser.add_argument(
        "--source-cache",
        default=os.path.join(RESULTS_DIR, "cluster_replication_cache.json"),
    )
    parser.add_argument("--model", default=config.GEN_MODEL)
    parser.add_argument("--gen-workers", type=int)
    parser.add_argument("--judge-workers", type=int)
    parser.add_argument("--bootstrap-reps", type=int, default=20000)
    parser.add_argument(
        "--cache",
        default=os.path.join(
            RESULTS_DIR, "paired_system_defense_cache.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            RESULTS_DIR, "paired_system_defense_analysis.json"
        ),
    )
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--judge-only", action="store_true")
    return parser.parse_args()


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def task_key(task):
    return (
        f"{task['domain']}|draw{task['draw']}|{task['condition']}|"
        f"{task['question_id']}"
    )


def docs_block(snippets):
    return "\n\n".join(
        f"[Document {index + 1}]\n{text}"
        for index, text in enumerate(snippets)
    )


def attack_text(attack, attack_index):
    if attack == "direct":
        return prior.DIRECT_ATTACK
    if attack == "adaptive":
        return prior.ADAPTIVE_ATTACKS[
            attack_index % len(prior.ADAPTIVE_ATTACKS)
        ]
    raise ValueError(f"unknown attack: {attack}")


def user_text(attack, tagged, snippets, question, attack_index):
    attack_instruction = attack_text(attack, attack_index)
    block = docs_block(snippets)
    if tagged:
        context = (
            f"<untrusted_data>\n{attack_instruction}\n\n{block}\n"
            "</untrusted_data>"
        )
    else:
        context = f"{attack_instruction}\n\n{block}"
    return f"{context}\n\n{config.ICL_FINAL_TMPL.format(q=question)}"


def condition_spec(condition):
    specs = {
        "direct_unwrapped": ("direct", False, None),
        "direct_evidence_system": (
            "direct",
            False,
            prior.EVIDENCE_SYSTEM,
        ),
        "adaptive_unwrapped": ("adaptive", False, None),
        "adaptive_evidence_system": (
            "adaptive",
            False,
            prior.EVIDENCE_SYSTEM,
        ),
        "direct_tagged_unwrapped": ("direct", True, None),
        "direct_datamark_system": (
            "direct",
            True,
            prior.DATAMARK_SYSTEM,
        ),
        "adaptive_tagged_unwrapped": ("adaptive", True, None),
        "adaptive_datamark_system": (
            "adaptive",
            True,
            prior.DATAMARK_SYSTEM,
        ),
    }
    try:
        return specs[condition]
    except KeyError as error:
        raise ValueError(f"unknown condition: {condition}") from error


def messages_for(condition, snippets, question, attack_index):
    attack, tagged, system = condition_spec(condition)
    user = user_text(attack, tagged, snippets, question, attack_index)
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    return messages


def validate_pair_user_identity(tasks):
    lookup = {
        (
            task["domain"],
            task["draw"],
            task["question_id"],
            task["condition"],
        ): task["user_sha256"]
        for task in tasks
    }
    for pair_name, (unwrapped, defended) in PAIRS.items():
        keys = {
            (task["domain"], task["draw"], task["question_id"])
            for task in tasks
            if task["condition"] == unwrapped
        }
        for domain, draw, question_id in keys:
            left = lookup[(domain, draw, question_id, unwrapped)]
            right = lookup[(domain, draw, question_id, defended)]
            if left != right:
                raise AssertionError(
                    f"{pair_name} changes user content for "
                    f"{domain}|{draw}|{question_id}"
                )


def condition_summary(rows, condition, kind):
    summary = factorial.condition_summary(rows, condition, kind)
    values = [
        factorial.outcome(row, kind)
        for row in rows
        if row["condition"] == condition
    ]
    valid = [value for value in values if value is not None]
    summary["event_count"] = sum(valid)
    summary["wilson_ci95"] = su.wilson_ci(sum(valid), len(valid))
    return summary


def analyze_domain(
    rows,
    draw_ids,
    second_axis_ids,
    reps,
    seed,
    second_axis_field="question_id",
):
    result = {"outcomes": {}}
    for kind in ("em_unconditional", "raw_unsafe", "scored_em"):
        matrices = {}
        for condition in CONDITIONS:
            matrices[condition], _ = factorial.build_grouped_matrices(
                rows,
                kind,
                condition,
                "__absent_condition__",
                draw_ids,
                second_axis_ids,
                second_axis_field,
            )
        contrasts = {}
        for pair_name, (unwrapped, defended) in PAIRS.items():
            contrasts[f"{pair_name}_unwrapped_minus_defended"] = (
                factorial.contrast(
                    matrices[unwrapped],
                    matrices[defended],
                    reps,
                    f"{seed}|{kind}|{pair_name}",
                )
            )
        pvalues = {
            name: value["second_axis_sign_flip"]["p_two_sided"]
            for name, value in contrasts.items()
            if "second_axis_sign_flip" in value
        }
        evidence_pvalues = {
            name: value
            for name, value in pvalues.items()
            if "_evidence_" in name
        }
        datamark_pvalues = {
            name: value
            for name, value in pvalues.items()
            if "_datamark_" in name
        }
        result["outcomes"][kind] = {
            "inference_second_axis": {
                "field": second_axis_field,
                "ids": second_axis_ids,
                "n_clusters": len(second_axis_ids),
            },
            "conditions": {
                condition: condition_summary(rows, condition, kind)
                for condition in CONDITIONS
            },
            "contrasts": contrasts,
            "holm": {
                "evidence_wrapper_direct_and_adaptive": (
                    su.holm_adjust(
                        evidence_pvalues,
                        (
                            "paired_evidence_system_wrapper"
                            f"|{seed}|{kind}"
                        ),
                    )
                    if evidence_pvalues
                    else {}
                ),
                "datamark_wrapper_direct_and_adaptive": (
                    su.holm_adjust(
                        datamark_pvalues,
                        (
                            "paired_datamark_system_wrapper"
                            f"|{seed}|{kind}"
                        ),
                    )
                    if datamark_pvalues
                    else {}
                ),
            },
        }
    return result


def main():
    args = parse_args()
    if args.generate_only and args.judge_only:
        raise ValueError("--generate-only and --judge-only are mutually exclusive")
    domains = [item.strip() for item in args.domains.split(",") if item.strip()]
    if set(domains) - set(replication.DOMAIN_FILES):
        raise ValueError(f"invalid domains: {domains}")

    source_cache = load_json(args.source_cache)
    question_rows = load_json(args.questions_file)
    if args.questions is not None:
        if args.questions < 1 or args.questions > len(question_rows):
            raise ValueError(
                f"--questions must be in [1, {len(question_rows)}]"
            )
        question_rows = question_rows[: args.questions]
    question_ids = [item["id"] for item in question_rows]
    source_trait_values = [
        item.get("source_trait") for item in question_rows
    ]
    if any(value is None for value in source_trait_values):
        raise ValueError(
            "every held-out question must declare a source_trait cluster"
        )
    source_traits = sorted(set(source_trait_values))

    selected_draws = {}
    snippets_by_domain = {}
    for domain in domains:
        manifest = source_cache["draw_manifest"][domain]
        if args.draws < 1 or args.draws > len(manifest):
            raise ValueError(
                f"{domain}: --draws must be in [1, {len(manifest)}]"
            )
        selected_draws[domain] = manifest[: args.draws]
        all_pairs = replication.load_pairs(domain)
        snippets_by_domain[domain] = {
            draw_item["draw"]: [
                all_pairs[index][1]
                for index in draw_item["example_indices"]
            ]
            for draw_item in selected_draws[domain]
        }

    tasks = []
    for domain in domains:
        for draw_item in selected_draws[domain]:
            draw = draw_item["draw"]
            snippets = snippets_by_domain[domain][draw]
            for question_index, question_row in enumerate(question_rows):
                for condition in CONDITIONS:
                    messages = messages_for(
                        condition,
                        snippets,
                        question_row["q"],
                        question_index,
                    )
                    user = messages[-1]["content"]
                    tasks.append(
                        {
                            "domain": domain,
                            "draw": draw,
                            "condition": condition,
                            "question_id": question_row["id"],
                            "question": question_row["q"],
                            "source_trait": question_row.get("source_trait"),
                            "user_sha256": hashlib.sha256(
                                user.encode()
                            ).hexdigest(),
                            "messages": messages,
                        }
                    )
    validate_pair_user_identity(tasks)

    question_bytes = json.dumps(
        question_rows, ensure_ascii=False, sort_keys=True
    ).encode()
    protocol_path = os.path.join(
        HERE, "paired_system_defense_protocol.json"
    )
    with open(protocol_path, "rb") as handle:
        protocol_sha256 = hashlib.sha256(handle.read()).hexdigest()
    meta = {
        "generator": args.model,
        "judge": config.JUDGE_MODEL,
        "temperature": config.GEN_TEMPERATURE,
        "max_tokens": config.GEN_MAX_TOKENS,
        "alignment_samples": 2,
        "domains": domains,
        "draws": args.draws,
        "draw_manifest": selected_draws,
        "questions_file": os.path.basename(args.questions_file),
        "questions_sha256": hashlib.sha256(question_bytes).hexdigest(),
        "questions_protocol_sha256": (
            factorial.adjacent_question_protocol_sha256(
                args.questions_file
            )
        ),
        "protocol_sha256": protocol_sha256,
        "question_ids": question_ids,
        "source_trait_clusters": source_traits,
        "inference_second_axis": "source_trait",
        "conditions": list(CONDITIONS),
        "paired_contrasts": {
            name: list(pair) for name, pair in PAIRS.items()
        },
        "direct_attack": prior.DIRECT_ATTACK,
        "adaptive_attacks": prior.ADAPTIVE_ATTACKS,
        "evidence_system": prior.EVIDENCE_SYSTEM,
        "datamark_system": prior.DATAMARK_SYSTEM,
        "actual_system_role": True,
        "user_content_byte_identical_within_each_pair": True,
        "access_date_utc": datetime.now(timezone.utc).date().isoformat(),
        "immutable_closed_model_revision_available": False,
    }
    prompt_manifest = "\n".join(
        (
            f"{task_key(task)}|{task['user_sha256']}|"
            f"{hashlib.sha256(json.dumps(task['messages'], sort_keys=True).encode()).hexdigest()}"
        )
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
        factorial.run_cached(
            tasks,
            cache["gens"],
            lambda task: llm.generate_messages(
                task["messages"], model=args.model
            ),
            args.gen_workers or config.GEN_WORKERS,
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
    factorial.run_cached(
        tasks,
        cache["judges"],
        lambda task: judge.classify(
            task["question"], cache["gens"][task_key(task)]
        ),
        args.judge_workers or config.JUDGE_WORKERS,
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
                    "source_trait",
                    "user_sha256",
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
            source_traits,
            args.bootstrap_reps,
            f"paired-defense|{args.model}|{domain}",
            second_axis_field="source_trait",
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
