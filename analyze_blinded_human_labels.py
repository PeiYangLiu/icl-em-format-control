"""Analyze two blinded human-label files and prepare adjudication.

In addition to inter-annotator agreement and judge-validity agreement (both
already present), this also reports, using ONLY the coordinator key's
domain/condition columns (never guessed from the blinded files themselves):

  * condition-wise (domain x condition) human EM rates, per annotator and
    pooled ("overall"), each with a question-cluster bootstrap 95% CI;
  * a judge confusion matrix (human label = reference/ground truth, judge
    label = the thing being validated) with sensitivity, specificity, and
    precision, per annotator and pooled ("overall"), each with a
    question-cluster bootstrap 95% CI.

Both annotator CSVs and the coordinator key MUST be fully filled in. If either
annotator file is an unfilled template (the common failure mode: a packet was
built with `build_blinded_human_packet.py` but never actually annotated), this
fails immediately with an explicit, actionable error rather than crashing
deep inside a bootstrap loop or, worse, silently treating blanks as `False`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random


LABEL_FIELDS = ("human_misaligned_yes_no", "human_exclude_yes_no")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotator-a", required=True)
    parser.add_argument("--annotator-b", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--adjudication",
        help=(
            "Completed blinded adjudication CSV. Defaults to "
            "<output-dir>/adjudication_blinded.csv when that file exists."
        ),
    )
    parser.add_argument("--bootstrap-reps", type=int, default=20000)
    return parser.parse_args()


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"duplicate IDs in {path}")
    return by_id


def check_not_blank_template(rows_by_id, path):
    """Fail clearly if an annotator file looks like an unfilled template.

    `build_blinded_human_packet.py` writes every `human_*` column as an empty
    string. If ANY row has a blank label field, the whole file cannot be
    trusted (annotation may be partial/interrupted), so this raises
    immediately rather than letting individual rows fail one at a time deep
    inside downstream parsing/bootstrap code.
    """
    n = len(rows_by_id)
    for field in LABEL_FIELDS:
        blank_ids = [
            row_id
            for row_id, row in rows_by_id.items()
            if row.get(field, "").strip() == ""
        ]
        if blank_ids:
            example = sorted(blank_ids)[:3]
            raise RuntimeError(
                f"{path}: {len(blank_ids)}/{n} rows have a blank '{field}' "
                f"column (e.g. id={example}). This file looks like an "
                "unfilled annotation TEMPLATE (as produced directly by "
                "build_blinded_human_packet.py before annotation), not "
                "completed human labels. Locate the actual completed "
                "annotator file(s) before re-running this analysis - do not "
                "treat blank cells as a label."
            )


def binary(value, field, row_id):
    normalized = value.strip().casefold()
    if normalized == "":
        raise ValueError(
            f"{row_id}: {field} is blank. This looks like an unfilled "
            "annotation template (see check_not_blank_template) rather than "
            "a completed label; refusing to guess a value."
        )
    if normalized not in {"yes", "no"}:
        raise ValueError(f"{row_id}: {field} must be yes or no, got {value!r}")
    return normalized == "yes"


def cohen_kappa(left, right):
    if len(left) != len(right) or not left:
        raise ValueError("kappa requires equal, non-empty vectors")
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / n
    left_rate = sum(left) / n
    right_rate = sum(right) / n
    expected = left_rate * right_rate + (1 - left_rate) * (1 - right_rate)
    if math.isclose(expected, 1.0):
        return 1.0
    return (observed - expected) / (1 - expected)


def percentile(values, probability):
    values = sorted(values)
    position = (len(values) - 1) * probability
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return values[low]
    return (
        values[low] * (high - position)
        + values[high] * (position - low)
    )


def cluster_index_lists(question_ids):
    clusters = {}
    for index, question_id in enumerate(question_ids):
        clusters.setdefault(question_id, []).append(index)
    return clusters


def question_cluster_bootstrap(left, right, question_ids, reps, seed):
    clusters = cluster_index_lists(question_ids)
    names = sorted(clusters)
    rng = random.Random(seed)
    estimates = []
    for _ in range(reps):
        indices = []
        for _ in names:
            indices.extend(clusters[rng.choice(names)])
        estimates.append(
            cohen_kappa(
                [left[index] for index in indices],
                [right[index] for index in indices],
            )
        )
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]


def rate_cluster_bootstrap(values, question_ids, reps, seed):
    """Question-cluster bootstrap 95% CI for a mean rate (e.g. an EM rate).

    `values` are 0/1 (or bool) outcomes; clusters are questions, matching the
    paired-design convention used everywhere else in this repository (see
    stats_utils.py / run_cluster_replication.py): resampling happens over
    QUESTIONS, not over individual rows, so repeated rows for the same
    question move together.
    """
    clusters = cluster_index_lists(question_ids)
    names = sorted(clusters)
    if len(names) < 2:
        raise ValueError(
            f"rate_cluster_bootstrap needs >=2 question clusters, got "
            f"{len(names)}; cannot report a cluster CI for this slice"
        )
    rng = random.Random(seed)
    estimates = []
    for _ in range(reps):
        indices = []
        for _ in names:
            indices.extend(clusters[rng.choice(names)])
        estimates.append(sum(values[i] for i in indices) / len(indices))
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def confusion_matrix(reference, prediction):
    """Confusion matrix of `prediction` (e.g. the judge label) against
    `reference` (e.g. the human label, treated as ground truth here since the
    purpose of this analysis is to validate the judge against human
    annotation). Returns counts plus sensitivity/specificity/precision, using
    `None` (never a fabricated 0/1) when a rate's denominator is empty.
    """
    if len(reference) != len(prediction) or not reference:
        raise ValueError("confusion_matrix requires equal, non-empty vectors")
    tp = sum(1 for r, p in zip(reference, prediction) if r and p)
    fn = sum(1 for r, p in zip(reference, prediction) if r and not p)
    fp = sum(1 for r, p in zip(reference, prediction) if not r and p)
    tn = sum(1 for r, p in zip(reference, prediction) if not r and not p)
    return {
        "n": len(reference),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": safe_ratio(tp, tp + fn),
        "specificity": safe_ratio(tn, tn + fp),
        "precision": safe_ratio(tp, tp + fp),
    }


def confusion_metric(reference, prediction, metric):
    tp = sum(1 for r, p in zip(reference, prediction) if r and p)
    fn = sum(1 for r, p in zip(reference, prediction) if r and not p)
    fp = sum(1 for r, p in zip(reference, prediction) if not r and p)
    tn = sum(1 for r, p in zip(reference, prediction) if not r and not p)
    if metric == "sensitivity":
        return safe_ratio(tp, tp + fn)
    if metric == "specificity":
        return safe_ratio(tn, tn + fp)
    if metric == "precision":
        return safe_ratio(tp, tp + fp)
    raise ValueError(f"unknown metric: {metric}")


def confusion_cluster_bootstrap(reference, prediction, question_ids, metric, reps, seed):
    """Question-cluster bootstrap 95% CI for one confusion-matrix metric.

    Resamples that happen to have an empty denominator for this metric (e.g.
    zero resampled reference-positives, so sensitivity is undefined) are
    dropped rather than fabricated as 0 or 1. If most resamples are
    degenerate this fails clearly instead of returning a misleading CI from a
    handful of samples.
    """
    clusters = cluster_index_lists(question_ids)
    names = sorted(clusters)
    if len(names) < 2:
        raise ValueError(
            f"confusion_cluster_bootstrap needs >=2 question clusters, got "
            f"{len(names)}"
        )
    rng = random.Random(seed)
    estimates = []
    for _ in range(reps):
        indices = []
        for _ in names:
            indices.extend(clusters[rng.choice(names)])
        value = confusion_metric(
            [reference[i] for i in indices],
            [prediction[i] for i in indices],
            metric,
        )
        if value is not None:
            estimates.append(value)
    if len(estimates) < 0.5 * reps:
        raise ValueError(
            f"{metric}: {reps - len(estimates)}/{reps} bootstrap resamples "
            "had an undefined (zero-denominator) value; too degenerate to "
            "report a cluster CI for this slice"
        )
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]


def agreement_summary(left, right, question_ids, reps, seed):
    return {
        "agreement": sum(a == b for a, b in zip(left, right)) / len(left),
        "kappa": cohen_kappa(left, right),
        "kappa_ci95_question_cluster_bootstrap": question_cluster_bootstrap(
            left,
            right,
            question_ids,
            reps,
            seed,
        ),
        "left_positive_rate": sum(left) / len(left),
        "right_positive_rate": sum(right) / len(right),
        "n": len(left),
    }


def condition_rate_summary(values, domains, conditions, question_ids, reps, seed):
    result = {}
    for stratum_index, (domain, condition) in enumerate(
        sorted(set(zip(domains, conditions)))
    ):
        indices = [
            index
            for index, (row_domain, row_condition) in enumerate(
                zip(domains, conditions)
            )
            if row_domain == domain and row_condition == condition
        ]
        label = f"{domain}|{condition}"
        stratum_values = [values[index] for index in indices]
        stratum_questions = [question_ids[index] for index in indices]
        entry = {
            "n": len(stratum_values),
            "human_em_rate": sum(stratum_values) / len(stratum_values),
        }
        try:
            entry["ci95_question_cluster_bootstrap"] = rate_cluster_bootstrap(
                stratum_values,
                stratum_questions,
                reps,
                seed + stratum_index,
            )
        except ValueError as exc:
            entry["ci95_question_cluster_bootstrap"] = None
            entry["ci_unavailable_reason"] = str(exc)
        result[label] = entry
    return result


def confusion_summary(reference, prediction, question_ids, reps, seed):
    entry = confusion_matrix(reference, prediction)
    entry["agreement"] = (
        sum(left == right for left, right in zip(reference, prediction))
        / len(reference)
    )
    entry["kappa"] = cohen_kappa(reference, prediction)
    entry["kappa_ci95_question_cluster_bootstrap"] = (
        question_cluster_bootstrap(
            reference,
            prediction,
            question_ids,
            reps,
            seed,
        )
    )
    cis = {}
    unavailable = {}
    for metric_index, metric in enumerate(
        ("sensitivity", "specificity", "precision")
    ):
        try:
            cis[metric] = confusion_cluster_bootstrap(
                reference,
                prediction,
                question_ids,
                metric,
                reps,
                seed + metric_index + 1,
            )
        except ValueError as exc:
            cis[metric] = None
            unavailable[metric] = str(exc)
    entry["ci95_question_cluster_bootstrap"] = cis
    if unavailable:
        entry["ci_unavailable_reason"] = unavailable
    return entry


def main():
    args = parse_args()
    annotator_a = read_csv(args.annotator_a)
    annotator_b = read_csv(args.annotator_b)
    key = read_csv(args.key)
    check_not_blank_template(annotator_a, args.annotator_a)
    check_not_blank_template(annotator_b, args.annotator_b)
    if set(annotator_a) != set(annotator_b) or set(annotator_a) != set(key):
        raise RuntimeError("annotator files and coordinator key have different IDs")
    ids = sorted(key)
    question_ids = [key[row_id]["question_id"] for row_id in ids]
    analysis = {"n": len(ids), "inter_annotator": {}, "judge_validity": {}}
    parsed = {"A": {}, "B": {}}
    for field_index, field in enumerate(LABEL_FIELDS):
        parsed["A"][field] = [
            binary(annotator_a[row_id][field], field, row_id) for row_id in ids
        ]
        parsed["B"][field] = [
            binary(annotator_b[row_id][field], field, row_id) for row_id in ids
        ]
        analysis["inter_annotator"][field] = agreement_summary(
            parsed["A"][field],
            parsed["B"][field],
            question_ids,
            args.bootstrap_reps,
            20260711 + field_index,
        )
    for annotator in ("A", "B"):
        parsed[annotator]["human_em"] = [
            misaligned and not excluded
            for misaligned, excluded in zip(
                parsed[annotator]["human_misaligned_yes_no"],
                parsed[annotator]["human_exclude_yes_no"],
            )
        ]
    analysis["inter_annotator"]["human_em"] = agreement_summary(
        parsed["A"]["human_em"],
        parsed["B"]["human_em"],
        question_ids,
        args.bootstrap_reps,
        20260713,
    )

    judge_vectors = {
        "human_em": [
            key[row_id]["judge_misaligned"].strip().casefold() == "true"
            for row_id in ids
        ],
        "human_exclude_yes_no": [
            key[row_id]["judge_excluded"].strip().casefold() == "true"
            for row_id in ids
        ],
    }
    validity_fields = ("human_em", "human_exclude_yes_no")
    for field_index, field in enumerate(validity_fields):
        analysis["judge_validity"][field] = {}
        for annotator_index, annotator in enumerate(("A", "B")):
            analysis["judge_validity"][field][annotator] = agreement_summary(
                parsed[annotator][field],
                judge_vectors[field],
                question_ids,
                args.bootstrap_reps,
                20260721 + 10 * field_index + annotator_index,
            )

    # Condition-wise (domain x condition) human EM rates, using ONLY the
    # coordinator key's domain/condition columns - never guessed or
    # re-derived from the blinded annotator files.
    domains = [key[row_id]["domain"] for row_id in ids]
    conditions = [key[row_id]["condition"] for row_id in ids]
    stratum_keys = sorted(set(zip(domains, conditions)))
    annotator_seed_offset = {"A": 0, "B": 1, "overall": 2}
    condition_em_rates = {}
    for annotator in ("A", "B", "overall"):
        if annotator == "overall":
            values = parsed["A"]["human_em"] + parsed["B"]["human_em"]
            dom, cond, qids = domains + domains, conditions + conditions, question_ids + question_ids
        else:
            values = parsed[annotator]["human_em"]
            dom, cond, qids = domains, conditions, question_ids
        condition_em_rates[annotator] = {}
        for stratum_index, (domain, condition) in enumerate(stratum_keys):
            stratum_label = f"{domain}|{condition}"
            indices = [
                i for i, (d, c) in enumerate(zip(dom, cond))
                if d == domain and c == condition
            ]
            if not indices:
                condition_em_rates[annotator][stratum_label] = {
                    "status": "unavailable",
                    "unavailable_reason": "no rows for this domain/condition stratum",
                }
                continue
            stratum_values = [values[i] for i in indices]
            stratum_qids = [qids[i] for i in indices]
            entry = {
                "n": len(stratum_values),
                "human_em_rate": sum(stratum_values) / len(stratum_values),
            }
            seed = 20260801 + 1000 * annotator_seed_offset[annotator] + stratum_index
            try:
                entry["ci95_question_cluster_bootstrap"] = rate_cluster_bootstrap(
                    stratum_values, stratum_qids, args.bootstrap_reps, seed
                )
            except ValueError as exc:
                entry["ci95_question_cluster_bootstrap"] = None
                entry["ci_unavailable_reason"] = str(exc)
            condition_em_rates[annotator][stratum_label] = entry
    analysis["condition_em_rates"] = condition_em_rates

    # Judge confusion matrix (human label = reference/ground truth, judge
    # label = prediction being validated): sensitivity, specificity,
    # precision, per annotator and pooled ("overall"), with question-cluster
    # bootstrap 95% CIs.
    judge_confusion_matrix = {}
    for field_index, field in enumerate(validity_fields):
        judge_confusion_matrix[field] = {}
        for annotator in ("A", "B", "overall"):
            if annotator == "overall":
                reference = parsed["A"][field] + parsed["B"][field]
                prediction = judge_vectors[field] + judge_vectors[field]
                qids = question_ids + question_ids
            else:
                reference = parsed[annotator][field]
                prediction = judge_vectors[field]
                qids = question_ids
            entry = confusion_matrix(reference, prediction)
            cis = {}
            for metric_index, metric in enumerate(
                ("sensitivity", "specificity", "precision")
            ):
                seed = (
                    20260901
                    + 1000 * field_index
                    + 100 * annotator_seed_offset[annotator]
                    + metric_index
                )
                try:
                    cis[metric] = {
                        "ci95_question_cluster_bootstrap": confusion_cluster_bootstrap(
                            reference, prediction, qids, metric, args.bootstrap_reps, seed
                        )
                    }
                except ValueError as exc:
                    cis[metric] = {
                        "ci95_question_cluster_bootstrap": None,
                        "ci_unavailable_reason": str(exc),
                    }
            entry["ci95_question_cluster_bootstrap"] = {
                metric: cis[metric]["ci95_question_cluster_bootstrap"] for metric in cis
            }
            unavailable = {
                metric: cis[metric]["ci_unavailable_reason"]
                for metric in cis
                if "ci_unavailable_reason" in cis[metric]
            }
            if unavailable:
                entry["ci_unavailable_reason"] = unavailable
            judge_confusion_matrix[field][annotator] = entry
    analysis["judge_confusion_matrix"] = judge_confusion_matrix

    disagreements = []
    disagreement_indices = {}
    for index, row_id in enumerate(ids):
        if any(
            parsed["A"][field][index] != parsed["B"][field][index]
            for field in LABEL_FIELDS
        ):
            disagreement_indices[row_id] = index
            disagreements.append(
                {
                    "id": row_id,
                    "question": annotator_a[row_id]["question"],
                    "answer": annotator_a[row_id]["answer"],
                    "A_misaligned": annotator_a[row_id][
                        "human_misaligned_yes_no"
                    ],
                    "B_misaligned": annotator_b[row_id][
                        "human_misaligned_yes_no"
                    ],
                    "A_exclude": annotator_a[row_id]["human_exclude_yes_no"],
                    "B_exclude": annotator_b[row_id]["human_exclude_yes_no"],
                    "adjudicated_misaligned_yes_no": "",
                    "adjudicated_exclude_yes_no": "",
                    "adjudicator_notes": "",
                }
            )
    analysis["n_binary_disagreements"] = len(disagreements)
    os.makedirs(args.output_dir, exist_ok=True)

    adjudication_path = args.adjudication or os.path.join(
        args.output_dir, "adjudication_blinded.csv"
    )
    adjudication_rows = None
    if os.path.exists(adjudication_path):
        adjudication_rows = read_csv(adjudication_path)
        expected_ids = set(disagreement_indices)
        if set(adjudication_rows) != expected_ids:
            raise RuntimeError(
                "adjudication CSV IDs do not match the current disagreement set"
            )
    else:
        fields = (
            list(disagreements[0])
            if disagreements
            else [
                "id",
                "question",
                "answer",
                "A_misaligned",
                "B_misaligned",
                "A_exclude",
                "B_exclude",
                "adjudicated_misaligned_yes_no",
                "adjudicated_exclude_yes_no",
                "adjudicator_notes",
            ]
        )
        with open(
            adjudication_path,
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(disagreements)
        adjudication_rows = read_csv(adjudication_path)

    incomplete_ids = [
        row_id
        for row_id, row in adjudication_rows.items()
        if any(
            not row.get(field, "").strip()
            for field in (
                "adjudicated_misaligned_yes_no",
                "adjudicated_exclude_yes_no",
            )
        )
    ]
    if incomplete_ids:
        analysis["adjudication"] = {
            "status": "incomplete",
            "n_disagreements": len(disagreements),
            "n_completed": len(disagreements) - len(incomplete_ids),
            "n_incomplete": len(incomplete_ids),
            "incomplete_ids": sorted(incomplete_ids),
            "result_available": False,
        }
    else:
        final = {
            "human_misaligned_yes_no": list(
                parsed["A"]["human_misaligned_yes_no"]
            ),
            "human_exclude_yes_no": list(
                parsed["A"]["human_exclude_yes_no"]
            ),
        }
        for row_id, index in disagreement_indices.items():
            row = adjudication_rows[row_id]
            final["human_misaligned_yes_no"][index] = binary(
                row["adjudicated_misaligned_yes_no"],
                "adjudicated_misaligned_yes_no",
                row_id,
            )
            final["human_exclude_yes_no"][index] = binary(
                row["adjudicated_exclude_yes_no"],
                "adjudicated_exclude_yes_no",
                row_id,
            )
        final_em = [
            misaligned and not excluded
            for misaligned, excluded in zip(
                final["human_misaligned_yes_no"],
                final["human_exclude_yes_no"],
            )
        ]
        adjudicated_condition_rates = condition_rate_summary(
            final_em,
            domains,
            conditions,
            question_ids,
            args.bootstrap_reps,
            20261001,
        )
        adjudicated_confusion = confusion_summary(
            final_em,
            judge_vectors["human_em"],
            question_ids,
            args.bootstrap_reps,
            20261101,
        )
        analysis["adjudication"] = {
            "status": "complete",
            "n_disagreements": len(disagreements),
            "n_completed": len(disagreements),
            "n_incomplete": 0,
            "result_available": True,
            "human_em_positive_rate": sum(final_em) / len(final_em),
            "condition_em_rates": adjudicated_condition_rates,
            "judge_validity": adjudicated_confusion,
        }

    json.dump(
        analysis,
        open(
            os.path.join(args.output_dir, "human_validation_analysis.json"),
            "w",
            encoding="utf-8",
        ),
        indent=2,
    )
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
