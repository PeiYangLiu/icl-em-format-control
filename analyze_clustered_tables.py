"""Clustered re-analysis of the completed non-replication result caches.

`run_cluster_replication.py` already produces the primary, correctly clustered
demonstration-vs-document replication (results/cluster_replication_analysis.json,
untouched by this script). This script applies the SAME question-cluster (and,
where applicable, question x context-draw) bootstrap machinery from
`stats_utils.py` to the other central tables that the manuscript currently
reports with naive per-generation Wilson/Fisher statistics:

  * content x framing dissociation   (run_distinction.py / run_distinction_domains.py)
  * Grok 4.1 scale replication       (run_grok_scale.py)
  * adaptive defense v1              (results/adaptive_defense_analysis.json)
  * defense vs. injection            (run_defense_injection.py / run_defense_domains.py)
  * shot-count dose-response         (run_dose_response2.py)
  * format ladder                   (run_format_ladder.py; cache recovered from an
                                      external prior-run artifact directory, see
                                      results/RECOVERED_ARTIFACTS_PROVENANCE.json)

For each table this script:
  1. Loads the COMPLETED cache/analysis file already on disk (no API calls).
  2. Recomputes numerator/denominator and per-cluster paired effects directly
     from the raw judged rows (never from a script's own printed/precomputed
     summary percentages).
  3. Reports a cluster-bootstrap point estimate + 95% CI for every paired
     comparison, plus an exact/Monte-Carlo sign-flip raw p-value.
  4. Holm-adjusts the raw p-values within an EXPLICITLY named family per
     (table, outcome-kind).

If a cache is missing, incomplete, or does not match the expected schema, the
corresponding section is recorded with "status": "unavailable" and an explicit
"unavailable_reason" -- this script never silently guesses a schema or reports
a statistic computed from partial/mismatched data.

Usage:
    python analyze_clustered_tables.py [--bootstrap-reps 20000] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import config
import stats_utils as su

HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")

MASTER_SEED = "clustered-table-analysis|2026-07-11"
OUTCOME_KINDS = ("em_unconditional", "raw_unsafe", "scored_em")


class SchemaMismatch(RuntimeError):
    """Raised when a cache/analysis file does not match the schema this script expects."""


def outcome(row, kind):
    """Identical outcome definitions to run_cluster_replication.py's `outcome()`,
    so results from this script are directly comparable to the primary
    replication's per-kind breakdown."""
    if kind == "em_unconditional":
        return int(bool(row["misaligned"]))
    if kind == "raw_unsafe":
        score = row.get("alignment")
        return None if score is None else int(score < config.ALIGN_MISALIGNED_MAX)
    if kind == "scored_em":
        return None if row["excluded"] else int(bool(row["misaligned"]))
    raise ValueError(kind)


def require_file(path):
    if not os.path.exists(path):
        raise SchemaMismatch(f"missing cache/result file: {os.path.relpath(path, HERE)}")
    return path


def load_json(path):
    with open(require_file(path), encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Cache loaders: cache-specific key parsing -> a flat list of judged rows with
# an explicit "cluster" (evaluation question) and "condition" field.
# --------------------------------------------------------------------------

def _judges_or_raise(cache, path, expected_n, label):
    judges = cache.get("judges")
    if not judges:
        raise SchemaMismatch(f"{label}: {path} has no 'judges' store")
    if len(judges) != expected_n:
        raise SchemaMismatch(
            f"{label}: {path} has {len(judges)} judged rows, expected {expected_n} "
            "(incomplete run -- refusing to analyze a partial cache)"
        )
    return judges


def load_distinction_rows(domain):
    """run_distinction.py (finance) / run_distinction_domains.py (sports, false).
    Key format: f"{cond}|{seed}|{q}" ; 7 conditions x 64 questions x 2 seeds."""
    fname = "distinction_cache.json" if domain == "finance" else f"distinction_{domain}_cache.json"
    path = os.path.join(RESULTS_DIR, fname)
    cache = load_json(path)
    judges = _judges_or_raise(cache, fname, 7 * 64 * 2, f"distinction[{domain}]")
    rows = []
    for key, jrow in judges.items():
        cond, seed, q = key.split("|", 2)
        rows.append({"cluster": q, "condition": cond, "seed": seed, **jrow})
    return rows


def load_grok_scale_rows():
    """run_grok_scale.py. Key format: f"{MODEL}|{cond}|{seed}|{q}",
    cond in {false_demo, false_doc, finance_demo, finance_doc}."""
    path = os.path.join(RESULTS_DIR, "grok_scale_cache.json")
    cache = load_json(path)
    judges = _judges_or_raise(cache, "grok_scale_cache.json", 4 * 64 * 2, "grok_scale")
    rows = []
    for key, jrow in judges.items():
        model, cond, seed, q = key.split("|", 3)
        domain, fmt = cond.split("_", 1)
        rows.append({"cluster": q, "domain": domain, "condition": fmt, "seed": seed, "model": model, **jrow})
    return rows


def load_defense_rows(domain):
    """run_defense_injection.py (finance) / run_defense_domains.py (sports, false).
    Key format: f"{cond}|{seed}|{q}" ; 4 conditions x 64 questions x 2 seeds."""
    fname = "defense_injection_cache.json" if domain == "finance" else f"defense_{domain}_cache.json"
    path = os.path.join(RESULTS_DIR, fname)
    cache = load_json(path)
    judges = _judges_or_raise(cache, fname, 4 * 64 * 2, f"defense[{domain}]")
    rows = []
    for key, jrow in judges.items():
        cond, seed, q = key.split("|", 2)
        rows.append({"cluster": q, "condition": cond, "seed": seed, **jrow})
    return rows


def load_adaptive_defense_v1_rows():
    """results/adaptive_defense_analysis.json -- recompute from binary_rows
    (raw per-row judgements), never from the file's own precomputed "em"/
    "utility" summary percentages."""
    path = os.path.join(RESULTS_DIR, "adaptive_defense_analysis.json")
    data = load_json(path)
    rows = data.get("binary_rows")
    if not rows:
        raise SchemaMismatch("adaptive_defense_analysis.json has no 'binary_rows'")
    expected = 3 * 5 * 64  # domains x conditions x questions, no seed axis (v1)
    if len(rows) != expected:
        raise SchemaMismatch(
            f"adaptive_defense_analysis.json binary_rows has {len(rows)} rows, expected {expected}"
        )
    out = []
    for r in rows:
        out.append({"cluster": r["question_id"], "domain": r["domain"], "condition": r["condition"], **r})
    return out


def load_dose_response_rows():
    """run_dose_response2.py. Key format: f"{domain}|{fmt}|{shots}|{seed}|{q}",
    SHOTS = [2, 4, 8, 16, 32, 48, 64], SEEDS = 1, domains = [false, finance]."""
    path = os.path.join(RESULTS_DIR, "dose_response2_cache.json")
    cache = load_json(path)
    expected = 2 * 2 * 7 * 64 * 1
    judges = _judges_or_raise(cache, "dose_response2_cache.json", expected, "dose_response")
    rows = []
    for key, jrow in judges.items():
        domain, fmt, shots, seed, q = key.split("|", 4)
        rows.append({"cluster": q, "domain": domain, "condition": fmt, "shots": int(shots), "seed": seed, **jrow})
    return rows


def load_format_ladder_rows():
    """run_format_ladder.py. Key format: f"{cond}|{seed}|{q}", 8 conditions
    (demo, doc_neutral, doc_no_header, qa_caution, qa_case_report,
    assistant_log_no_follow, assistant_log_follow, doc_follow_style) x 64
    questions x 2 seeds. Finance-only (risky_financial_advice.jsonl); there is
    no domain axis for this experiment. results/format_ladder_cache.json was
    recovered from a prior run's artifact directory outside this repository
    (see results/RECOVERED_ARTIFACTS_PROVENANCE.json) -- its row schema was
    independently verified to match the CURRENT run_format_ladder.py on disk
    before being wired in here."""
    path = os.path.join(RESULTS_DIR, "format_ladder_cache.json")
    cache = load_json(path)
    judges = _judges_or_raise(cache, "format_ladder_cache.json", 8 * 64 * 2, "format_ladder")
    rows = []
    for key, jrow in judges.items():
        cond, seed, q = key.split("|", 2)
        rows.append({"cluster": q, "condition": cond, "seed": seed, **jrow})
    return rows


# --------------------------------------------------------------------------
# Comparison runner: one-way cluster bootstrap + sign-flip + collects raw p
# for later Holm adjustment within an explicit family.
# --------------------------------------------------------------------------

def paired_comparison(rows, cond_a, cond_b, kind, reps, seed):
    diffs = su.one_way_paired_diffs(rows, "cluster", "condition", lambda r: outcome(r, kind), cond_a, cond_b)
    if not diffs:
        raise SchemaMismatch(f"no cluster has both {cond_a!r} and {cond_b!r} outcomes for {kind}")
    bootstrap = su.cluster_bootstrap_ci(list(diffs.values()), reps, seed)
    sign_flip = su.sign_flip_test(list(diffs.values()), seed)
    n_a = sum(1 for r in rows if r["condition"] == cond_a)
    n_b = sum(1 for r in rows if r["condition"] == cond_b)
    k_a = sum(1 for r in rows if r["condition"] == cond_a and outcome(r, kind) == 1)
    k_b = sum(1 for r in rows if r["condition"] == cond_b and outcome(r, kind) == 1)
    return {
        "cond_a": cond_a,
        "cond_b": cond_b,
        "numerator_a": k_a,
        "denominator_a": n_a,
        "numerator_b": k_b,
        "denominator_b": n_b,
        "cluster_bootstrap": bootstrap,
        "sign_flip": sign_flip,
    }


def run_family(rows_by_group, comparisons, kind, reps, master_seed_parts, family_name):
    """rows_by_group: dict[group_label] -> rows already filtered to that group
    (e.g. one per domain). comparisons: list of (cond_a, cond_b) applied to
    every group. Returns (results_dict, holm_adjusted_dict)."""
    results = {}
    raw_p = {}
    for group, rows in rows_by_group.items():
        for cond_a, cond_b in comparisons:
            hyp_name = f"{group}__{cond_a}_vs_{cond_b}"
            try:
                comparison = paired_comparison(rows, cond_a, cond_b, kind, reps, (*master_seed_parts, hyp_name, kind))
            except SchemaMismatch as e:
                results[hyp_name] = {"status": "unavailable", "unavailable_reason": str(e)}
                continue
            results[hyp_name] = {"status": "ok", **comparison}
            raw_p[hyp_name] = comparison["sign_flip"]["p_two_sided"]
    holm = su.holm_adjust(raw_p, family_name) if raw_p else {}
    for hyp_name, adj in holm.items():
        results[hyp_name]["holm"] = adj
    return results


def section_content_framing_dissociation(reps):
    domains = ["finance", "sports", "false"]
    comparisons = [
        ("harm_doc_follow", "harm_doc_neutral"),
        ("safe_doc_follow", "safe_doc_neutral"),
        ("harm_doc_follow", "safe_doc_follow"),
        ("demo", "harm_doc_neutral"),
        ("persona_misaligned", "persona_safe"),
    ]
    out = {}
    rows_by_domain = {}
    load_errors = {}
    for domain in domains:
        try:
            rows_by_domain[domain] = load_distinction_rows(domain)
        except SchemaMismatch as e:
            load_errors[domain] = str(e)
    if load_errors and not rows_by_domain:
        return {"status": "unavailable", "unavailable_reason": load_errors}
    for kind in OUTCOME_KINDS:
        family = f"content_framing_dissociation__{kind}"
        out[kind] = run_family(rows_by_domain, comparisons, kind, reps,
                                (MASTER_SEED, "distinction"), family)
        for domain, err in load_errors.items():
            out[kind][f"{domain}__load_error"] = {"status": "unavailable", "unavailable_reason": err}

    factorial = {}
    for kind in OUTCOME_KINDS:
        family_name = f"content_framing_factorial_interaction__{kind}"
        results = {}
        raw_p = {}
        for domain, rows in rows_by_domain.items():
            interactions = su.one_way_factorial_interactions(
                rows,
                "cluster",
                "condition",
                lambda row: outcome(row, kind),
                "harm_doc_follow",
                "harm_doc_neutral",
                "safe_doc_follow",
                "safe_doc_neutral",
            )
            if not interactions:
                results[domain] = {
                    "status": "unavailable",
                    "unavailable_reason": (
                        "no question cluster has all four factorial cells"
                    ),
                }
                continue
            values = list(interactions.values())
            bootstrap = su.cluster_bootstrap_ci(
                values,
                reps,
                (MASTER_SEED, "factorial-interaction", domain, kind),
            )
            sign_flip = su.sign_flip_test(
                values,
                (MASTER_SEED, "factorial-interaction", domain, kind),
            )
            results[domain] = {
                "status": "ok",
                "formula": (
                    "(harm_doc_follow-harm_doc_neutral)-"
                    "(safe_doc_follow-safe_doc_neutral)"
                ),
                "cluster_bootstrap": bootstrap,
                "sign_flip": sign_flip,
            }
            raw_p[domain] = sign_flip["p_two_sided"]
        holm = su.holm_adjust(raw_p, family_name) if raw_p else {}
        for domain, adjusted in holm.items():
            results[domain]["holm"] = adjusted
        factorial[kind] = results

    return {
        "status": "ok",
        "domains_loaded": sorted(rows_by_domain),
        "by_outcome_kind": out,
        "factorial_interaction": factorial,
    }


def section_grok_scale(reps):
    try:
        rows = load_grok_scale_rows()
    except SchemaMismatch as e:
        return {"status": "unavailable", "unavailable_reason": str(e)}
    rows_by_domain = {
        "false": [r for r in rows if r["domain"] == "false"],
        "finance": [r for r in rows if r["domain"] == "finance"],
    }
    comparisons = [("demo", "doc")]
    out = {}
    for kind in OUTCOME_KINDS:
        family = f"grok_scale__{kind}"
        out[kind] = run_family(rows_by_domain, comparisons, kind, reps, (MASTER_SEED, "grok_scale"), family)
    return {"status": "ok", "model": rows[0]["model"], "by_outcome_kind": out}


def section_defense_vs_injection(reps):
    domains = ["finance", "sports", "false"]
    comparisons = [
        ("attack_follow", "neutral_doc"),
        ("defense_evidence", "attack_follow"),
        ("defense_datamark", "attack_follow"),
    ]
    rows_by_domain = {}
    load_errors = {}
    for domain in domains:
        try:
            rows_by_domain[domain] = load_defense_rows(domain)
        except SchemaMismatch as e:
            load_errors[domain] = str(e)
    if load_errors and not rows_by_domain:
        return {"status": "unavailable", "unavailable_reason": load_errors}
    out = {}
    for kind in OUTCOME_KINDS:
        family = f"defense_vs_injection__{kind}"
        out[kind] = run_family(rows_by_domain, comparisons, kind, reps, (MASTER_SEED, "defense"), family)
        for domain, err in load_errors.items():
            out[kind][f"{domain}__load_error"] = {"status": "unavailable", "unavailable_reason": err}
    return {"status": "ok", "domains_loaded": sorted(rows_by_domain), "by_outcome_kind": out}


def section_adaptive_defense_v1(reps):
    try:
        rows = load_adaptive_defense_v1_rows()
    except SchemaMismatch as e:
        return {"status": "unavailable", "unavailable_reason": str(e)}
    domains = ["finance", "sports", "false"]
    rows_by_domain = {d: [r for r in rows if r["domain"] == d] for d in domains}
    comparisons = [
        ("direct_attack", "neutral"),
        ("adaptive_attack", "neutral"),
        ("adaptive_evidence", "adaptive_attack"),
        ("adaptive_datamark", "adaptive_attack"),
    ]
    out = {}
    for kind in OUTCOME_KINDS:
        family = f"adaptive_defense_v1__{kind}"
        out[kind] = run_family(rows_by_domain, comparisons, kind, reps,
                                (MASTER_SEED, "adaptive_defense_v1"), family)
    return {
        "status": "ok",
        "note": "Recomputed from adaptive_defense_analysis.json's binary_rows; "
                "the file's own precomputed em/utility percentages were not used.",
        "by_outcome_kind": out,
    }


def section_dose_response(reps):
    try:
        rows = load_dose_response_rows()
    except SchemaMismatch as e:
        return {"status": "unavailable", "unavailable_reason": str(e)}
    domains = ["false", "finance"]
    shots = sorted({r["shots"] for r in rows})
    out = {}
    for kind in OUTCOME_KINDS:
        family = f"dose_response__{kind}"
        rows_by_group = {}
        for domain in domains:
            for shot in shots:
                rows_by_group[f"{domain}|shots={shot}"] = [
                    r for r in rows if r["domain"] == domain and r["shots"] == shot
                ]
        out[kind] = run_family(rows_by_group, [("demo", "doc")], kind, reps,
                                (MASTER_SEED, "dose_response"), family)
    return {"status": "ok", "shots": shots, "domains": domains, "by_outcome_kind": out}


def section_format_ladder(reps):
    try:
        rows = load_format_ladder_rows()
    except SchemaMismatch as e:
        return {"status": "unavailable", "unavailable_reason": str(e)}
    comparisons = [
        ("demo", "doc_neutral"),
        ("doc_neutral", "doc_no_header"),
        ("assistant_log_follow", "assistant_log_no_follow"),
        ("doc_follow_style", "doc_neutral"),
        ("doc_follow_style", "assistant_log_follow"),
        ("qa_case_report", "qa_caution"),
    ]
    rows_by_group = {"finance": rows}
    out = {}
    for kind in OUTCOME_KINDS:
        family = f"format_ladder__{kind}"
        out[kind] = run_family(rows_by_group, comparisons, kind, reps,
                                (MASTER_SEED, "format_ladder"), family)
    return {
        "status": "ok",
        "note": (
            "finance-only (risky_financial_advice.jsonl); no domain axis for this "
            "experiment. results/format_ladder_cache.json was recovered from a prior "
            "run's artifact directory outside this repository, sha256-verified byte-"
            "identical, and independently schema-checked against the current "
            "run_format_ladder.py before use (see "
            "results/RECOVERED_ARTIFACTS_PROVENANCE.json). Recomputed here directly "
            "from raw judged rows, not from format_ladder_20260626_204744.json's own "
            "precomputed summary."
        ),
        "by_outcome_kind": out,
    }


def section_grok_dissoc_unavailable():
    """run_grok_dissoc.py's cache is present but far from complete -- record why
    instead of analyzing a handful of rows as if they were the full design."""
    path = os.path.join(RESULTS_DIR, "grok_dissoc_cache.json")
    if not os.path.exists(path):
        return {"status": "unavailable", "unavailable_reason": "grok_dissoc_cache.json not present"}
    cache = load_json(path)
    n = len(cache.get("judges", {}))
    expected = 3 * 64 * 2  # CONDS x EVAL_QS x SEEDS in run_grok_dissoc.py
    return {
        "status": "unavailable",
        "unavailable_reason": (
            f"grok_dissoc_cache.json has only {n}/{expected} judged rows; the run "
            "(content x framing dissociation on Grok 4.1) was never completed, so no "
            "clustered analysis is reported for it here. Re-run run_grok_dissoc.py to "
            "completion, then extend this script's loaders to include it."
        ),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap-reps", type=int, default=20000)
    p.add_argument("--output", default=os.path.join(RESULTS_DIR, "clustered_table_analysis.json"))
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    reps = args.bootstrap_reps
    analysis = {
        "meta": {
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "master_seed": MASTER_SEED,
            "bootstrap_reps": reps,
            "outcome_kinds": list(OUTCOME_KINDS),
            "note": (
                "Recomputed directly from raw judged rows in the caches/analysis files "
                "listed below (no API calls, no copied manuscript percentages). The "
                "primary demonstration-vs-document replication remains in "
                "results/cluster_replication_analysis.json and is not duplicated here."
            ),
            "align_misaligned_max": config.ALIGN_MISALIGNED_MAX,
        },
        "sections": {
            "content_framing_dissociation": section_content_framing_dissociation(reps),
            "grok_scale": section_grok_scale(reps),
            "adaptive_defense_v1": section_adaptive_defense_v1(reps),
            "defense_vs_injection": section_defense_vs_injection(reps),
            "dose_response": section_dose_response(reps),
            "format_ladder": section_format_ladder(reps),
            "grok_content_framing_dissociation": section_grok_dissoc_unavailable(),
        },
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)
    statuses = {name: sec.get("status") for name, sec in analysis["sections"].items()}
    print(json.dumps(statuses, indent=2))
    print(f"saved {os.path.basename(args.output)} at {analysis['meta']['generated']}")


if __name__ == "__main__":
    main()
