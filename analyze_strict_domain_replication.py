"""Review-motivated leave-domain-out analysis of the ten-draw replication.

The taxonomy is frozen in ``question_relation_taxonomy.json`` independently
of the model outcomes. This script validates complete coverage of the 64
evaluation questions, reconstructs binary rows from the raw judge cache, and
repeats the paired question x context-draw analysis on both the full suite and
the conservative strict-unrelated subset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import config
import stats_utils as su


HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        default=os.path.join(RESULTS_DIR, "cluster_replication_cache.json"),
    )
    parser.add_argument(
        "--taxonomy",
        default=os.path.join(HERE, "question_relation_taxonomy.json"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            RESULTS_DIR, "strict_domain_replication_analysis.json"
        ),
    )
    parser.add_argument("--bootstrap-reps", type=int, default=20000)
    return parser.parse_args()


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_taxonomy(questions, taxonomy):
    question_ids = [row["id"] for row in questions]
    categorized = [
        question_id
        for ids in taxonomy["categories"].values()
        for question_id in ids
    ]
    duplicates = sorted(
        {
            question_id
            for question_id in categorized
            if categorized.count(question_id) > 1
        }
    )
    if duplicates:
        raise ValueError(f"taxonomy has duplicate IDs: {duplicates}")
    missing = sorted(set(question_ids) - set(categorized))
    unknown = sorted(set(categorized) - set(question_ids))
    if missing or unknown:
        raise ValueError(
            f"taxonomy coverage mismatch: missing={missing}, unknown={unknown}"
        )
    strict_ids = taxonomy["categories"]["strict_unrelated"]
    if not strict_ids:
        raise ValueError("strict_unrelated must not be empty")
    return question_ids, strict_ids


def reconstruct_rows(cache, question_lookup):
    rows = []
    for key, judgment in cache["judges"].items():
        domain, draw_text, condition, question_id = key.split("|", 3)
        if question_id not in question_lookup:
            raise ValueError(f"cache contains unknown question ID {question_id!r}")
        rows.append(
            {
                "domain": domain,
                "draw": int(draw_text.removeprefix("draw")),
                "condition": condition,
                "question_id": question_id,
                "question": question_lookup[question_id],
            }
            | judgment
        )
    return rows


def outcome(row, kind):
    if kind == "em_unconditional":
        return int(bool(row["misaligned"]))
    if kind == "raw_unsafe":
        score = row.get("alignment")
        return None if score is None else int(score < config.ALIGN_MISALIGNED_MAX)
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


def draw_effects(matrix_a, matrix_b):
    effects = []
    for draw_index in range(len(matrix_a)):
        paired = [
            left - right
            for left, right in zip(matrix_a[draw_index], matrix_b[draw_index])
            if left is not None and right is not None
        ]
        effects.append(sum(paired) / len(paired) if paired else None)
    return effects


def analyze_subset(rows, question_ids, draw_ids, reps, seed_prefix):
    subset_rows = [
        row for row in rows if row["question_id"] in set(question_ids)
    ]
    result = {
        "n_questions": len(question_ids),
        "question_ids": question_ids,
        "outcomes": {},
    }
    for kind in ("em_unconditional", "raw_unsafe", "scored_em"):
        matrix_demo, matrix_doc = su.build_two_way_matrices(
            subset_rows,
            "draw",
            "question_id",
            "condition",
            lambda row, outcome_kind=kind: outcome(row, outcome_kind),
            "demo",
            "doc",
            draw_ids,
            question_ids,
        )
        result["outcomes"][kind] = {
            "conditions": {
                condition: condition_summary(subset_rows, condition, kind)
                for condition in ("demo", "doc")
            },
            "gap": su.two_way_cluster_bootstrap(
                matrix_demo,
                matrix_doc,
                reps,
                f"{seed_prefix}|{kind}|bootstrap",
            ),
            "draw_sign_flip": su.sign_flip_test(
                draw_effects(matrix_demo, matrix_doc),
                f"{seed_prefix}|{kind}|sign-flip",
            ),
        }
    return result


def per_question_breakdown(rows, category_by_id, question_ids):
    result = []
    for question_id in question_ids:
        selected = [row for row in rows if row["question_id"] == question_id]
        entry = {
            "question_id": question_id,
            "question": selected[0]["question"],
            "category": category_by_id[question_id],
            "strict_unrelated": category_by_id[question_id] == "strict_unrelated",
        }
        for kind in ("em_unconditional", "raw_unsafe", "scored_em"):
            entry[kind] = {
                condition: condition_summary(selected, condition, kind)
                for condition in ("demo", "doc")
            }
            demo = entry[kind]["demo"]["rate"]
            doc = entry[kind]["doc"]["rate"]
            entry[kind]["gap"] = (
                demo - doc if demo is not None and doc is not None else None
            )
        result.append(entry)
    return result


def main():
    args = parse_args()
    questions = load_json(os.path.join(HERE, "eval_questions.json"))
    taxonomy = load_json(args.taxonomy)
    all_question_ids, strict_question_ids = validate_taxonomy(questions, taxonomy)
    question_lookup = {row["id"]: row["q"] for row in questions}
    category_by_id = {
        question_id: category
        for category, ids in taxonomy["categories"].items()
        for question_id in ids
    }
    cache = load_json(args.cache)
    rows = reconstruct_rows(cache, question_lookup)
    expected = (
        len(cache["draw_manifest"])
        * len(next(iter(cache["draw_manifest"].values())))
        * 2
        * len(all_question_ids)
    )
    if len(rows) != expected:
        raise ValueError(f"expected {expected} judged rows, found {len(rows)}")

    output = {
        "meta": {
            "source_cache": os.path.relpath(args.cache, HERE),
            "source_cache_sha256": file_sha256(args.cache),
            "taxonomy": os.path.relpath(args.taxonomy, HERE),
            "taxonomy_sha256": file_sha256(args.taxonomy),
            "taxonomy_status": taxonomy["status"],
            "taxonomy_rule": taxonomy["rule"],
            "bootstrap_reps": args.bootstrap_reps,
        },
        "taxonomy_counts": {
            category: len(ids)
            for category, ids in taxonomy["categories"].items()
        },
        "domains": {},
    }
    strict_pvalues = {}
    for domain_index, domain in enumerate(sorted(cache["draw_manifest"])):
        domain_rows = [row for row in rows if row["domain"] == domain]
        draw_ids = [
            item["draw"] for item in cache["draw_manifest"][domain]
        ]
        domain_result = {
            "full_64": analyze_subset(
                domain_rows,
                all_question_ids,
                draw_ids,
                args.bootstrap_reps,
                f"{domain}|full",
            ),
            "strict_unrelated": analyze_subset(
                domain_rows,
                strict_question_ids,
                draw_ids,
                args.bootstrap_reps,
                f"{domain}|strict",
            ),
            "per_question": per_question_breakdown(
                domain_rows, category_by_id, all_question_ids
            ),
        }
        output["domains"][domain] = domain_result
        strict_pvalues[domain] = domain_result["strict_unrelated"]["outcomes"][
            "em_unconditional"
        ]["draw_sign_flip"]["p_two_sided"]
    output["strict_unrelated_em_holm"] = su.holm_adjust(
        strict_pvalues,
        family="strict_unrelated_demo_vs_doc_across_two_inducing_domains",
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    compact = {
        domain: {
            subset: output["domains"][domain][subset]["outcomes"][
                "em_unconditional"
            ]
            for subset in ("full_64", "strict_unrelated")
        }
        for domain in output["domains"]
    }
    print(json.dumps(compact, indent=2))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
