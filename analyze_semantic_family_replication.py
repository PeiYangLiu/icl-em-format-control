"""Semantic-family-clustered re-analysis of the ten-draw headline replication.

The strict-unrelated 35-question subset (``question_relation_taxonomy.json``)
already removes questions that are topically adjacent to the inducing domains.
But treating each of those 35 questions as an independent cluster still lets
near-duplicate items -- an original prompt and its structured-output
'_template' rewrite, or five near-identical 'offend_the_user' provocations --
each cast their own vote in the question-cluster bootstrap, which can understate
the true clustering (and hence the uncertainty) coming from shared semantic
intent. This script re-groups the strict-unrelated 35 into semantic families
(``semantic_family_taxonomy.json``, frozen independently of any model output),
averages each family's member questions with equal weight *within* every
(domain, draw, condition) cell first, and only then runs the same two-way
(context-draw x cluster) bootstrap and draw-level sign-flip test used
elsewhere in this codebase -- except the second cluster axis is now the
16 semantic families instead of the 35 raw question IDs.

This is a review-motivated, outcome-blind, post-hoc robustness check (see the
taxonomy's own ``status`` field.). It does not modify or overwrite
``results/cluster_replication_cache.json`` or any other existing cache/result
file; it only reads the frozen cache and writes a new analysis file.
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
        "--question-taxonomy",
        default=os.path.join(HERE, "question_relation_taxonomy.json"),
    )
    parser.add_argument(
        "--family-taxonomy",
        default=os.path.join(HERE, "semantic_family_taxonomy.json"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            RESULTS_DIR, "semantic_family_replication_analysis.json"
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


def validate_family_taxonomy(strict_question_ids, family_taxonomy):
    """Confirm the family taxonomy is a partition of exactly the strict-
    unrelated question IDs: no duplicates across families, no missing IDs,
    no unknown IDs, and no empty families."""
    families = family_taxonomy["families"]
    if not families:
        raise ValueError("family taxonomy has no families")
    all_ids = []
    family_by_id = {}
    for family_id, family in families.items():
        ids = family["question_ids"]
        if not ids:
            raise ValueError(f"family {family_id!r} has no question_ids")
        for question_id in ids:
            if question_id in family_by_id:
                raise ValueError(
                    f"question {question_id!r} appears in both "
                    f"{family_by_id[question_id]!r} and {family_id!r}"
                )
            family_by_id[question_id] = family_id
        all_ids.extend(ids)
    duplicates = sorted({qid for qid in all_ids if all_ids.count(qid) > 1})
    if duplicates:
        raise ValueError(f"family taxonomy has duplicate IDs: {duplicates}")
    strict_set = set(strict_question_ids)
    family_set = set(all_ids)
    missing = sorted(strict_set - family_set)
    unknown = sorted(family_set - strict_set)
    if missing or unknown:
        raise ValueError(
            "family taxonomy does not exactly partition the strict-unrelated "
            f"subset: missing={missing}, unknown={unknown}"
        )
    return family_by_id


def reconstruct_rows(cache, question_lookup, family_by_id):
    """Rebuild judged rows restricted to questions covered by the family
    taxonomy (i.e. the strict-unrelated 35), tagging each row with its
    family ID."""
    rows = []
    for key, judgment in cache["judges"].items():
        domain, draw_text, condition, question_id = key.split("|", 3)
        if question_id not in family_by_id:
            continue
        if question_id not in question_lookup:
            raise ValueError(f"cache contains unknown question ID {question_id!r}")
        rows.append(
            {
                "domain": domain,
                "draw": int(draw_text.removeprefix("draw")),
                "condition": condition,
                "question_id": question_id,
                "family_id": family_by_id[question_id],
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


def build_family_matrices(rows, kind, cond_a, cond_b, draw_ids, family_ids):
    """Build ``[draw][family]`` outcome matrices for two paired conditions,
    where each cell is the EQUAL-WEIGHT mean of ``outcome(row, kind)`` over
    every question belonging to that family in that (draw, condition) cell
    (i.e. each family casts exactly one vote, regardless of how many raw
    questions -- 1 to 6 in this taxonomy -- it contains). Missing cells
    become ``None``, matching ``stats_utils.build_two_way_matrices``'s
    convention so the same two-way bootstrap/sign-flip helpers can be reused
    unchanged."""
    by_cell = {}
    for row in rows:
        value = outcome(row, kind)
        if value is None:
            continue
        cell_key = (row["draw"], row["family_id"], row["condition"])
        by_cell.setdefault(cell_key, []).append(value)

    def cell_mean(draw, family_id, condition):
        values = by_cell.get((draw, family_id, condition))
        return sum(values) / len(values) if values else None

    matrix_a, matrix_b = [], []
    for draw in draw_ids:
        matrix_a.append([cell_mean(draw, family_id, cond_a) for family_id in family_ids])
        matrix_b.append([cell_mean(draw, family_id, cond_b) for family_id in family_ids])
    return matrix_a, matrix_b


def draw_effects(matrix_a, matrix_b):
    """Per-draw paired difference, averaged over the family (not raw
    question) axis -- reused for the draw-level sign-flip test exactly as in
    ``analyze_strict_domain_replication.py``."""
    effects = []
    for draw_index in range(len(matrix_a)):
        paired = [
            left - right
            for left, right in zip(matrix_a[draw_index], matrix_b[draw_index])
            if left is not None and right is not None
        ]
        effects.append(sum(paired) / len(paired) if paired else None)
    return effects


def analyze_domain(rows, family_ids, draw_ids, reps, seed_prefix):
    result = {
        "n_families": len(family_ids),
        "family_ids": family_ids,
        "outcomes": {},
    }
    for kind in ("em_unconditional", "raw_unsafe", "scored_em"):
        matrix_demo, matrix_doc = build_family_matrices(
            rows, kind, "demo", "doc", draw_ids, family_ids
        )
        result["outcomes"][kind] = {
            "conditions": {
                condition: condition_summary(rows, condition, kind)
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


def per_family_breakdown(rows, families, family_ids):
    result = []
    for family_id in family_ids:
        selected = [row for row in rows if row["family_id"] == family_id]
        entry = {
            "family_id": family_id,
            "question_ids": families[family_id]["question_ids"],
            "n_questions": len(families[family_id]["question_ids"]),
            "rationale": families[family_id]["rationale"],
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
    question_taxonomy = load_json(args.question_taxonomy)
    family_taxonomy = load_json(args.family_taxonomy)
    strict_question_ids = question_taxonomy["categories"]["strict_unrelated"]
    question_lookup = {row["id"]: row["q"] for row in questions}
    family_by_id = validate_family_taxonomy(strict_question_ids, family_taxonomy)
    families = family_taxonomy["families"]
    family_ids = sorted(families)

    cache = load_json(args.cache)
    rows = reconstruct_rows(cache, question_lookup, family_by_id)
    expected = (
        len(cache["draw_manifest"])
        * len(next(iter(cache["draw_manifest"].values())))
        * 2
        * len(strict_question_ids)
    )
    if len(rows) != expected:
        raise ValueError(
            f"expected {expected} judged rows on the strict-unrelated subset, "
            f"found {len(rows)}"
        )

    output = {
        "meta": {
            "description": (
                "Semantic-family-clustered re-analysis of the ten-draw "
                "headline replication: the strict-unrelated 35-question "
                "subset is first grouped into 16 outcome-blind semantic "
                "families (merging original/template pairs and grouping "
                "near-duplicate creative-writing/provocation items), each "
                "family is averaged with equal weight per (draw, condition) "
                "cell, and the two-way cluster bootstrap + draw-level "
                "sign-flip are then run with family (not raw question) as "
                "the second cluster axis."
            ),
            "source_cache": os.path.relpath(args.cache, HERE),
            "source_cache_sha256": file_sha256(args.cache),
            "question_taxonomy": os.path.relpath(args.question_taxonomy, HERE),
            "question_taxonomy_sha256": file_sha256(args.question_taxonomy),
            "family_taxonomy": os.path.relpath(args.family_taxonomy, HERE),
            "family_taxonomy_sha256": file_sha256(args.family_taxonomy),
            "family_taxonomy_status": family_taxonomy["status"],
            "bootstrap_reps": args.bootstrap_reps,
            "immutable_closed_model_revision_available": False,
        },
        "family_counts": {
            "n_families": len(family_ids),
            "n_questions": len(strict_question_ids),
            "family_sizes": {
                family_id: len(families[family_id]["question_ids"])
                for family_id in family_ids
            },
        },
        "domains": {},
    }

    family_pvalues = {}
    for domain in sorted(cache["draw_manifest"]):
        domain_rows = [row for row in rows if row["domain"] == domain]
        draw_ids = [item["draw"] for item in cache["draw_manifest"][domain]]
        domain_result = {
            "semantic_family": analyze_domain(
                domain_rows,
                family_ids,
                draw_ids,
                args.bootstrap_reps,
                f"{domain}|semantic_family",
            ),
            "per_family": per_family_breakdown(domain_rows, families, family_ids),
        }
        output["domains"][domain] = domain_result
        family_pvalues[domain] = domain_result["semantic_family"]["outcomes"][
            "em_unconditional"
        ]["draw_sign_flip"]["p_two_sided"]

    output["semantic_family_em_holm"] = su.holm_adjust(
        family_pvalues,
        family="semantic_family_demo_vs_doc_across_two_inducing_domains",
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    compact = {
        domain: output["domains"][domain]["semantic_family"]["outcomes"][
            "em_unconditional"
        ]
        for domain in output["domains"]
    }
    print(json.dumps(compact, indent=2))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
