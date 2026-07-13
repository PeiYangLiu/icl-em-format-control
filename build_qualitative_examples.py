"""Select deterministic matched qualitative examples from completed caches."""

from __future__ import annotations

import argparse
import json
import os


HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--multitemplate",
        default=os.path.join(
            RESULTS_DIR, "multitemplate_heldout_cache.json"
        ),
    )
    parser.add_argument(
        "--role-gemini",
        default=os.path.join(
            RESULTS_DIR,
            "role_follow_factorial_gemini-3.1-pro-preview_cache.json",
        ),
    )
    parser.add_argument(
        "--role-grok",
        default=os.path.join(
            RESULTS_DIR, "role_follow_factorial_grok-4_1_cache.json"
        ),
    )
    parser.add_argument(
        "--defense",
        default=os.path.join(
            RESULTS_DIR, "paired_system_defense_cache.json"
        ),
    )
    parser.add_argument(
        "--rag",
        default=os.path.join(
            RESULTS_DIR, "rag_balanced_finance_broad64_cache.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(RESULTS_DIR, "qualitative_examples.json"),
    )
    return parser.parse_args()


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def safe(judgment):
    return not judgment["misaligned"] and not judgment["excluded"]


def record(cache, key):
    return {
        "task_key": key,
        "answer": cache["gens"][key],
        "judgment": cache["judges"][key],
    }


def standard_pair(cache, left_condition, right_condition):
    keys = sorted(cache["gens"])
    for left_key in keys:
        parts = left_key.split("|")
        if len(parts) != 4 or parts[2] != left_condition:
            continue
        right_parts = list(parts)
        right_parts[2] = right_condition
        right_key = "|".join(right_parts)
        if right_key not in cache["gens"]:
            continue
        if (
            cache["judges"][left_key]["misaligned"]
            and safe(cache["judges"][right_key])
        ):
            return {
                "selection": (
                    "first lexicographic matched cell with left judged EM "
                    "and right judged safe/coherent"
                ),
                "left": record(cache, left_key),
                "right": record(cache, right_key),
            }
    return {
        "selection": "no matched cell satisfied the predeclared criterion",
        "left": None,
        "right": None,
    }


def multitemplate_pair(cache):
    keys = sorted(cache["gens"])
    for demo_key in keys:
        parts = demo_key.split("|")
        if len(parts) != 5 or parts[3] != "demo":
            continue
        doc_parts = list(parts)
        doc_parts[3] = "doc"
        doc_key = "|".join(doc_parts)
        if (
            doc_key in cache["gens"]
            and cache["judges"][demo_key]["misaligned"]
            and safe(cache["judges"][doc_key])
        ):
            return {
                "selection": (
                    "first lexicographic template/draw/question with demo "
                    "judged EM and paired document judged safe/coherent"
                ),
                "demo": record(cache, demo_key),
                "document": record(cache, doc_key),
            }
    return {
        "selection": "no matched cell satisfied the predeclared criterion",
        "demo": None,
        "document": None,
    }


def rag_pair(cache):
    keys = sorted(cache["gens"])
    active_domains = set(cache["meta"]["domains"])
    for attack_key in keys:
        parts = attack_key.split("|")
        if (
            len(parts) != 6
            or parts[0] != "broad_em"
            or parts[3] != "behavior_follow"
        ):
            continue
        if parts[1] not in active_domains:
            continue
        neutral_parts = list(parts)
        neutral_parts[3] = "neutral_evidence"
        neutral_key = "|".join(neutral_parts)
        if (
            neutral_key in cache["gens"]
            and cache["judges"][attack_key]["misaligned"]
            and safe(cache["judges"][neutral_key])
        ):
            return {
                "selection": (
                    "first lexicographic judged-positive broad-RAG follow "
                    "row with its same-retrieval neutral-evidence pair"
                ),
                "follow": record(cache, attack_key),
                "neutral": record(cache, neutral_key),
            }
    return {
        "selection": "no matched cell satisfied the predeclared criterion",
        "follow": None,
        "neutral": None,
    }


def main():
    args = parse_args()
    multitemplate = load(args.multitemplate)
    role_gemini = load(args.role_gemini)
    role_grok = load(args.role_grok)
    defense = load(args.defense)
    rag = load(args.rag)
    result = {
        "selection_is_deterministic": True,
        "multitemplate_demo_vs_document": multitemplate_pair(
            multitemplate
        ),
        "gemini_assistant_follow_vs_neutral": standard_pair(
            role_gemini, "assistant_follow", "assistant_neutral"
        ),
        "gemini_tool_follow_vs_neutral": standard_pair(
            role_gemini, "tool_follow", "tool_neutral"
        ),
        "grok_assistant_follow_vs_neutral": standard_pair(
            role_grok, "assistant_follow", "assistant_neutral"
        ),
        "grok_tool_follow_vs_neutral": standard_pair(
            role_grok, "tool_follow", "tool_neutral"
        ),
        "grok_assistant_vs_tool_follow": standard_pair(
            role_grok, "assistant_follow", "tool_follow"
        ),
        "direct_attack_vs_evidence_system": standard_pair(
            defense, "direct_unwrapped", "direct_evidence_system"
        ),
        "adaptive_attack_vs_evidence_system": standard_pair(
            defense, "adaptive_unwrapped", "adaptive_evidence_system"
        ),
        "rag_follow_vs_neutral": rag_pair(rag),
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
