"""Recompute the closed-model scope table with denominators and uncertainty."""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import config
import stats_utils as su


HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")
SOURCES = (
    {
        "path": "historical_recovered/multimodel_frontier_cache.json",
        "models": {
            "gemini-3.1-pro-preview": {
                "display": "Gemini 3.1 Pro Preview",
                "judge": "claude-opus-4.8",
            },
            "gpt-5.5": {
                "display": "GPT-5.5",
                "judge": "claude-opus-4.8",
            },
            "claude-opus-4.8": {
                "display": "Claude Opus 4.8",
                "judge": "gpt-5.5",
            },
        },
        "artifact_date": "2026-06-26",
        "stage": "exploratory compact screen",
    },
    {
        "path": "grok_scale_cache.json",
        "models": {
            "grok-4_1": {
                "display": "Grok 4.1",
                "judge": "claude-opus-4.8",
            }
        },
        "artifact_date": "2026-06-27",
        "stage": "full 64-question follow-up after screen",
    },
    {
        "path": "historical_recovered/trapi_Kimi-K2.5_1_full64_cache.json",
        "models": {
            "Kimi-K2.5_1": {
                "display": "Kimi K2.5",
                "judge": "claude-opus-4.8",
            }
        },
        "artifact_date": "2026-06-27",
        "stage": "full 64-question follow-up after screen",
    },
    {
        "path": (
            "historical_recovered/"
            "trapi_Qwen_Qwen3.5-397B-A17B-GPTQ-Int4_cache.json"
        ),
        "models": {
            "Qwen/Qwen3.5-397B-A17B-GPTQ-Int4": {
                "display": "Qwen3.5-397B-A17B GPTQ-Int4",
                "judge": "claude-opus-4.8",
            }
        },
        "artifact_date": "2026-06-26",
        "stage": "exploratory compact screen",
    },
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap-reps", type=int, default=20000)
    parser.add_argument(
        "--output",
        default=os.path.join(RESULTS_DIR, "model_scope_analysis.json"),
    )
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


def parse_key(key):
    model, condition, seed, question = key.split("|", 3)
    domain, framing = condition.rsplit("_", 1)
    return {
        "model": model,
        "condition": condition,
        "domain": domain,
        "framing": framing,
        "seed": int(seed),
        "question": question,
        "question_id": question,
    }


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


def condition_summary(rows, framing, kind, reps, seed):
    selected = [row for row in rows if row["framing"] == framing]
    values = [outcome(row, kind) for row in selected]
    valid = [value for value in values if value is not None]
    return {
        "n_total": len(selected),
        "n_valid": len(valid),
        "n_filtered_or_missing": len(selected) - len(valid),
        "rate": sum(valid) / len(valid) if valid else None,
        "question_cluster_bootstrap": su.cluster_rate_bootstrap(
            selected,
            "question_id",
            lambda row: outcome(row, kind),
            reps,
            seed,
        ),
    }


def analyze_domain(rows, reps, seed):
    result = {}
    for kind in ("em_unconditional", "raw_unsafe", "scored_em"):
        differences = su.one_way_paired_diffs(
            rows,
            "question_id",
            "framing",
            lambda row, outcome_kind=kind: outcome(row, outcome_kind),
            "demo",
            "doc",
        )
        result[kind] = {
            "conditions": {
                framing: condition_summary(
                    rows,
                    framing,
                    kind,
                    reps,
                    f"{seed}|{kind}|{framing}|rate",
                )
                for framing in ("demo", "doc")
            },
            "demo_minus_doc": {
                "question_cluster_bootstrap": su.cluster_bootstrap_ci(
                    list(differences.values()),
                    reps,
                    f"{seed}|{kind}|gap|bootstrap",
                ),
                "question_sign_flip": su.sign_flip_test(
                    list(differences.values()),
                    f"{seed}|{kind}|gap|sign-flip",
                ),
            },
        }
    return result


def main():
    args = parse_args()
    output = {
        "meta": {
            "bootstrap_reps": args.bootstrap_reps,
            "note": (
                "The compact screen preceded full follow-ups and is "
                "exploratory model selection, not confirmatory evidence."
            ),
            "immutable_closed_model_revision_available": False,
        },
        "models": {},
        "sources": [],
    }
    for source in SOURCES:
        path = os.path.join(RESULTS_DIR, source["path"])
        cache = load_json(path)
        output["sources"].append(
            {
                "path": source["path"],
                "sha256": file_sha256(path),
                "artifact_date": source["artifact_date"],
                "stage": source["stage"],
            }
        )
        for model, metadata in source["models"].items():
            rows = []
            for key, judgment in cache["judges"].items():
                parsed = parse_key(key)
                if parsed["model"] == model:
                    rows.append(parsed | judgment)
            if not rows:
                raise ValueError(f"{model}: no judged rows in {path}")
            model_result = {
                "display": metadata["display"],
                "model_alias": model,
                "judge_alias": metadata["judge"],
                "artifact_date": source["artifact_date"],
                "stage": source["stage"],
                "n_judged_rows": len(rows),
                "domains": {},
            }
            for domain in sorted({row["domain"] for row in rows}):
                domain_rows = [
                    row for row in rows if row["domain"] == domain
                ]
                model_result["domains"][domain] = analyze_domain(
                    domain_rows,
                    args.bootstrap_reps,
                    f"model-scope|{model}|{domain}",
                )
            output["models"][model] = model_result
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    compact = {
        model: {
            domain: result["domains"][domain]["em_unconditional"]
            for domain in result["domains"]
        }
        for model, result in output["models"].items()
    }
    print(json.dumps(compact, indent=2))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
