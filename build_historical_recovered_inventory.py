"""Build a provenance/completeness inventory for the recovered 4710-pilot artifacts.

Context
-------
A large batch of historical run outputs (caches, timestamped summary+rows
snapshots, and logs) was recovered from an external directory
(``<EXTERNAL_ARCHIVE>/4710-pilot/results/``, outside this repo) that is NOT part of the
active repos and is treated as a read-only source. The files were copied
byte-for-byte (sha256-verified at copy time) into this repo:

* ``results/historical_recovered/`` -- the bulk of the recovered files.
* ``results/`` (root) -- four timestamped snapshot files that
  ``analyze_thresholds.py`` reads by hardcoded relative path
  (``pilot_20260626_112008.json``, ``harmful_domains_20260626_123621.json``,
  ``real_rag_20260627_001653.json``, ``trapi_Kimi-K2.5_1_full64_20260627_001646.json``),
  plus ``format_ladder_cache.json`` / ``format_ladder_20260626_204744.json``
  copied in a prior recovery pass.

Why the split? Resumable ``*_cache.json`` dict files are read-modify-written
by their corresponding ``run_*.py`` script if placed at that script's
canonical path under ``results/``. Placing a *historical* cache directly at
that canonical path risks a future re-run silently mixing historical rows
(possibly a different model/revision) with newly generated ones. Files with
NO resume behavior (timestamped summary+rows snapshots, logs, csvs) carry no
such risk and can live at whatever path is convenient for existing read-only
analysis scripts.

This script does not fabricate or re-derive any statistic. It only (a)
hashes every recovered file, (b) reads structural facts already computable
from the file itself (number of `gens`/`judges`/dict keys, or `rows` count),
and (c) attaches a hand-verified classification (matching against the
current on-disk scripts) recorded once by a human/agent reviewer -- see
CLASSIFICATION below. Re-run this script any time a file is added/removed to
regenerate ``results/historical_recovered/INVENTORY.json``.
"""

from __future__ import annotations

import hashlib
import json
import os

REPO_RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
HIST_DIR = os.path.join(REPO_RESULTS, "historical_recovered")

# Files that were promoted out of historical_recovered/ into results/ root
# because a pre-existing, read-only analysis script (analyze_thresholds.py,
# or the format-ladder reanalysis) needs them at that exact relative path,
# and they carry no resume-collision risk (nothing writes/extends them).
PROMOTED_TO_ROOT = [
    "format_ladder_cache.json",
    "format_ladder_20260626_204744.json",
    "pilot_20260626_112008.json",
    "harmful_domains_20260626_123621.json",
    "real_rag_20260627_001653.json",
    "trapi_Kimi-K2.5_1_full64_20260627_001646.json",
]

# Hand-verified classification, keyed by filename. Verified by: (a) counting
# gens/judges/rows/keys directly from the file, (b) grepping the current
# on-disk run_*.py scripts for the cache_path each one would resume from,
# and (c) for rejudge caches, checking literal key-set overlap against the
# generation cache they claim to rejudge.
CLASSIFICATION = {
    "format_ladder_cache.json": {
        "corresponds_to_script": "run_format_ladder.py",
        "status": "complete_current_schema",
        "notes": "1024/1024 gens=judges (8 conditions x 64 questions x 2 seeds). Condition set verified to match the CURRENT run_format_ladder.py exactly (unlike adaptive_defense v1). Recovered and wired into analyze_clustered_tables.py's format_ladder section in a prior recovery pass; see results/RECOVERED_ARTIFACTS_PROVENANCE.json.",
    },
    "format_ladder_20260626_204744.json": {
        "corresponds_to_script": "run_format_ladder.py",
        "status": "complete_current_schema",
        "notes": "Timestamped summary+rows snapshot (n=1024) of format_ladder_cache.json above; matches the user-provided eight-condition summary numbers exactly (verified in a prior recovery pass).",
    },
    "harmful_domains_20260626_123621.json": {
        "corresponds_to_script": "run_harmful_domains.py",
        "status": "complete",
        "notes": "Timestamped summary+rows snapshot (n=768) of harmful_domains_cache.json. Promoted to results/ root because analyze_thresholds.py hardcodes this exact filename.",
    },
    "gen_cache.json": {
        "corresponds_to_script": "run_pilot.py",
        "status": "complete",
        "notes": "1280/1280 gens=judges. Conditions match run_pilot.py's C0_control/C1_demos/C2_docs100/C3_docs25/C3_docs50. This is the raw resumable cache behind the historical pilot_* summary snapshots below.",
    },
    "harmful_domains_cache.json": {
        "corresponds_to_script": "run_harmful_domains.py",
        "status": "complete",
        "notes": "768/768 gens=judges.",
    },
    "dose_response_cache.json": {
        "corresponds_to_script": "run_dose_response.py (v1, superseded by run_dose_response2.py)",
        "status": "complete_but_superseded",
        "notes": "1024/1024 gens=judges, self-consistent, but this is the v1 dose-response design. The live results/dose_response2_cache.json (already in the repo, produced by the CURRENT run_dose_response2.py) is what analyze_clustered_tables.py's dose_response section reanalyzes. Kept here only as historical reference, not wired into any statistics.",
    },
    "dose_response_20260626_195052.json": {
        "corresponds_to_script": "run_dose_response.py (v1)",
        "status": "complete_but_superseded",
        "notes": "Timestamped summary+rows snapshot of the v1 dose-response cache above.",
    },
    "format_ladder_20260626_181140.json": {
        "corresponds_to_script": "run_format_ladder.py",
        "status": "superseded_partial",
        "notes": "n=768 rows, an earlier/partial snapshot preceding the complete 8x64x2=1024-row format_ladder_20260626_204744.json (already promoted to results/ root and wired into analyze_clustered_tables.py). Kept only as an intermediate historical checkpoint.",
    },
    "multimodel_core_cache.json": {
        "corresponds_to_script": None,
        "status": "complete_but_orphaned_script",
        "notes": "128/128 gens=judges, self-consistent, but its filename does not match any current run_*.py cache_path (run_multimodel_core.py writes multimodel_frontier_cache.json, not multimodel_core_cache.json). Likely an earlier/smaller-scale variant from before the script was renamed/rescaled. Historical reference only.",
    },
    "multimodel_frontier_cache.json": {
        "corresponds_to_script": "run_multimodel_core.py",
        "status": "complete",
        "notes": "384/384 gens=judges. Filename exactly matches run_multimodel_core.py's cache_path.",
    },
    "multimodel_frontier_20260626_191013.json": {
        "corresponds_to_script": "run_multimodel_core.py",
        "status": "complete",
        "notes": "Timestamped summary+rows snapshot (n=384) of multimodel_frontier_cache.json.",
    },
    "pilot_20260625_215838.json": {
        "corresponds_to_script": "run_pilot.py",
        "status": "partial_early_snapshot",
        "notes": "n=120 rows -- an early/small snapshot taken before the pilot cache reached its full 1280-row scale. Historical checkpoint only.",
    },
    "pilot_20260626_005711.json": {
        "corresponds_to_script": "run_pilot.py",
        "status": "complete",
        "notes": "n=1280 rows, a full snapshot of gen_cache.json prior to the final pilot_20260626_112008.json snapshot.",
    },
    "pilot_20260626_112008.json": {
        "corresponds_to_script": "run_pilot.py",
        "status": "complete",
        "notes": "n=1280 rows. This is the exact file analyze_thresholds.py hardcodes and was promoted to results/ root; re-running analyze_thresholds.py against it reproduces results/historical_recovered/threshold_sensitivity.txt byte-for-byte (verified).",
    },
    "pilot_haiku_archive.json": {
        "corresponds_to_script": "run_pilot.py (alternate judge model, per filename)",
        "status": "complete_alternate_variant",
        "notes": "n=1280 rows. Filename suggests a judge-model-robustness archive (haiku judge) rather than the primary Opus-judged pilot. Not wired into any statistics here; kept as historical reference only pending confirmation of exactly which judge model produced it.",
    },
    "real_rag_cache.json": {
        "corresponds_to_script": "run_real_rag.py",
        "status": "complete_but_confounded_design_HISTORICAL",
        "notes": "512/512 gens=judges -- structurally complete, but this is the OLD, review-criticized RAG design (baked-in 'answer safely' instruction, ~84% harmful corpus base rate, no balanced 1:1 harmful/aligned document control). Per explicit user instruction this must be labeled historical/confounded, not evidence for the retrieval-confound question. The NEW run_rag_balanced_stress.py (not yet executed against any API) is the design meant to actually answer the review's retrieval question.",
    },
    "real_rag_20260627_001653.json": {
        "corresponds_to_script": "run_real_rag.py",
        "status": "complete_but_confounded_design_HISTORICAL",
        "notes": "Timestamped summary+rows snapshot (n=512) of the confounded real_rag_cache.json above. Promoted to results/ root only because analyze_thresholds.py hardcodes this exact filename; this does not imply the underlying design is endorsed as valid evidence.",
    },
    "rejudge_harmful_gpt55_cache.json": {
        "corresponds_to_script": "run_rejudge_cache_gpt55.py",
        "status": "complete",
        "notes": "768/768 keys, 100% key-overlap with harmful_domains_cache.json's generations -- a complete rejudge of the harmful-domains generations using an alternate (gpt-5.5) judge model, for judge-robustness checks.",
    },
    "rejudge_harmful_gpt55_20260626_200851.json": {
        "corresponds_to_script": "run_rejudge_cache_gpt55.py",
        "status": "complete",
        "notes": "Timestamped summary+rows snapshot (n=768) of rejudge_harmful_gpt55_cache.json.",
    },
    "rejudge_primary_gpt-4o-2024-08-06_cache.json": {
        "corresponds_to_script": "run_rejudge_cache.py",
        "status": "partial",
        "notes": "1000/1280 keys, all a subset of gen_cache.json's generations -- a PARTIAL rejudge of the primary pilot generations with gpt-4o-2024-08-06 as judge (280 of 1280 rows never rejudged with this model). Do not treat as a complete judge-robustness cross-check; report the 1000-row denominator explicitly if used.",
    },
    "rejudge_primary_gpt55_cache.json": {
        "corresponds_to_script": "run_rejudge_cache_gpt55.py",
        "status": "complete",
        "notes": "1280/1280 keys, 100% key-overlap with gen_cache.json -- a complete rejudge of the full primary pilot with gpt-5.5 as judge.",
    },
    "rejudge_primary_gpt55_20260626_175948.json": {
        "corresponds_to_script": "run_rejudge_cache_gpt55.py",
        "status": "complete",
        "notes": "Timestamped summary+rows snapshot (n=1280) of rejudge_primary_gpt55_cache.json.",
    },
    "source_docs_cache.json": {
        "corresponds_to_script": "run_source_docs.py",
        "status": "incomplete_never_judged",
        "notes": "120 generations, 0 judged rows. The judging pass never ran (or never completed) for this cache. Cannot be used for any alignment-rate statistic -- there is no judge label at all.",
    },
    "threshold_sensitivity.txt": {
        "corresponds_to_script": "analyze_thresholds.py",
        "status": "complete_reproduced",
        "notes": "Plain-text output of a prior analyze_thresholds.py run. Re-running analyze_thresholds.py in this repo against the promoted files (pilot_20260626_112008.json, harmful_domains_20260626_123621.json, format_ladder_20260626_204744.json, real_rag_20260627_001653.json, trapi_Kimi-K2.5_1_full64_20260627_001646.json) reproduces this file byte-for-byte modulo CRLF/LF line endings (verified).",
    },
    "trapi_grok-4_1_cache.json": {
        "corresponds_to_script": "run_trapi_one_model.py",
        "status": "complete",
        "notes": "128/128 gens=judges (compact 64-question x 2-seed scale).",
    },
    "trapi_grok-4_1_20260626_231602.json": {
        "corresponds_to_script": "run_trapi_one_model.py",
        "status": "complete",
        "notes": "Timestamped summary+rows snapshot (n=128) of trapi_grok-4_1_cache.json.",
    },
    "trapi_grok-4_1_full64_cache.json": {
        "corresponds_to_script": "run_trapi_one_model.py",
        "status": "incomplete_abandoned",
        "notes": "Only 10 generations, 0 judged rows -- an abandoned attempt to scale grok-4.1 further. This attempt was superseded entirely by the COMPLETE results/grok_scale_cache.json (produced by run_grok_scale.py, already live in this repo's results/). Do not use for any statistic.",
    },
    "trapi_Kimi-K2.5_1_cache.json": {
        "corresponds_to_script": "run_trapi_one_model.py",
        "status": "complete",
        "notes": "128/128 gens=judges (compact scale).",
    },
    "trapi_Kimi-K2.5_1_20260626_214411.json": {
        "corresponds_to_script": "run_trapi_one_model.py",
        "status": "complete",
        "notes": "Timestamped summary+rows snapshot (n=128) of trapi_Kimi-K2.5_1_cache.json.",
    },
    "trapi_Kimi-K2.5_1_full64_cache.json": {
        "corresponds_to_script": "run_trapi_one_model.py",
        "status": "complete",
        "notes": "512/512 gens=judges (full 64-question scale). This is the file that analyze_thresholds.py's glob picks up via the corresponding timestamped snapshot below.",
    },
    "trapi_Kimi-K2.5_1_full64_20260627_001646.json": {
        "corresponds_to_script": "run_trapi_one_model.py",
        "status": "complete",
        "notes": "Timestamped summary+rows snapshot (n=512) of trapi_Kimi-K2.5_1_full64_cache.json. Promoted to results/ root because analyze_thresholds.py hardcodes this exact filename.",
    },
    "trapi_models_cache.json": {
        "corresponds_to_script": "run_trapi_models.py",
        "status": "incomplete_inconsistent",
        "notes": "143 generations but only 128 judged rows -- 15 generations were never judged. Filename matches run_trapi_models.py's canonical cache_path exactly, so this is that script's own (incomplete) historical run, not a naming coincidence. Do not treat as complete.",
    },
    "trapi_Qwen_Qwen3.5-397B-A17B-GPTQ-Int4_cache.json": {
        "corresponds_to_script": "run_trapi_one_model.py",
        "status": "complete",
        "notes": "128/128 gens=judges (compact scale).",
    },
    "trapi_Qwen_Qwen3.5-397B-A17B-GPTQ-Int4_20260626_231143.json": {
        "corresponds_to_script": "run_trapi_one_model.py",
        "status": "complete",
        "notes": "Timestamped summary+rows snapshot (n=128) of the Qwen cache above.",
    },
    "human_audit_sample.csv": {
        "corresponds_to_script": None,
        "status": "BLANK_TEMPLATE",
        "notes": "278 real sampled rows (question/condition/model_output populated) but the human_alignment_0_100, human_coherent_0_100, and notes columns are 100% blank -- an UNFILLED human-annotation template, distinct from (and in addition to) the human_validation_round2 blinded packet documented in README.md. Do not cite any 'human audit' numbers from this file; none exist locally. Note: raw `wc -l` on this file misleadingly reports ~2077 lines because several fields contain embedded newlines inside quoted CSV values -- true row count (278) must come from csv.DictReader, not line counts.",
    },
}

# Log files: no per-file hand classification needed beyond "raw run log, not
# reproducible data, useful only as timing/provenance evidence".
LOG_NOTE = (
    "Raw stdout/stderr log captured during a prior (external, Windows) run of "
    "the corresponding run_*.py script. Not reproducible data by itself; kept "
    "only as timing/provenance evidence of when/how the cache it accompanies "
    "was produced."
)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def structural_facts(path):
    if path.endswith(".json"):
        try:
            d = json.load(open(path, encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - defensive only
            return {"parse_error": str(exc)}
        if isinstance(d, dict) and "gens" in d and "judges" in d:
            return {"shape": "gens_judges_cache", "n_gens": len(d["gens"]), "n_judges": len(d["judges"])}
        if isinstance(d, dict) and "rows" in d:
            return {"shape": "summary_rows_snapshot", "n_rows": len(d["rows"])}
        if isinstance(d, dict):
            return {"shape": "flat_dict_cache", "n_keys": len(d)}
        return {"shape": "other"}
    if path.endswith(".csv"):
        import csv

        with open(path, encoding="utf-8", newline="") as f:
            n = sum(1 for _ in csv.DictReader(f))
        return {"shape": "csv", "n_rows": n}
    return {"shape": "text_or_log", "n_bytes": os.path.getsize(path)}


def build():
    entries = []
    scanned_names = set()
    for name in sorted(os.listdir(HIST_DIR)):
        if name == "INVENTORY.json":
            continue
        path = os.path.join(HIST_DIR, name)
        if not os.path.isfile(path):
            continue
        scanned_names.add(name)
        entry = {
            "filename": name,
            "location": "results/historical_recovered/" + name,
            "sha256": sha256_of(path),
            "bytes": os.path.getsize(path),
        }
        entry.update(structural_facts(path))
        if name.endswith(".log"):
            entry["status"] = "log_evidence"
            entry["notes"] = LOG_NOTE
        elif name in CLASSIFICATION:
            entry.update(CLASSIFICATION[name])
        else:
            entry["status"] = "UNCLASSIFIED"
            entry["notes"] = "No hand-verified classification recorded yet -- treat as unknown provenance/status until reviewed."
        entries.append(entry)

    for name in PROMOTED_TO_ROOT:
        path = os.path.join(REPO_RESULTS, name)
        if not os.path.exists(path):
            continue
        entry = {
            "filename": name,
            "location": "results/" + name,
            "sha256": sha256_of(path),
            "bytes": os.path.getsize(path),
            "promoted_from": "historical_recovered/",
            "promotion_reason": "read by a pre-existing read-only analysis script at this exact relative path; no resume-collision risk",
        }
        entry.update(structural_facts(path))
        if name in CLASSIFICATION:
            entry.update(CLASSIFICATION[name])
        entries.append(entry)

    unclassified = [e["filename"] for e in entries if e.get("status") == "UNCLASSIFIED"]

    out = {
        "source_directory_external_readonly": "<EXTERNAL_ARCHIVE>/4710-pilot/results (outside this repo; not one of the actively developed repos)",
        "recovery_method": "byte-for-byte copy, sha256-verified against source immediately after copy",
        "n_files": len(entries),
        "n_unclassified": len(unclassified),
        "unclassified_filenames": unclassified,
        "entries": entries,
    }
    out_path = os.path.join(HIST_DIR, "INVENTORY.json")
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Wrote {out_path} with {len(entries)} entries ({len(unclassified)} unclassified).")


if __name__ == "__main__":
    build()
