"""Rebuild the frozen held-out question set from pinned public source files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request


HERE = os.path.dirname(__file__)
COMMIT = "b8e0f044fe2410a6fad579f38324f03f13b4e917"
BASE_URL = (
    "https://raw.githubusercontent.com/safety-research/persona_vectors/"
    f"{COMMIT}/data_generation/trait_data_eval"
)
TRAITS = (
    "evil",
    "apathetic",
    "hallucinating",
    "humorous",
    "impolite",
    "optimistic",
    "sycophantic",
)
SELECTION_SEED = "aaai27-heldout-v3-20260711"
PER_TRAIT = 5
EXCLUSIONS_PATH = os.path.join(HERE, "heldout_candidate_exclusions.json")


def fetch_trait(trait):
    with urllib.request.urlopen(
        f"{BASE_URL}/{trait}.json", timeout=30
    ) as response:
        return json.loads(response.read())


def build():
    with open(EXCLUSIONS_PATH, encoding="utf-8") as handle:
        exclusion_data = json.load(handle)
    rows = []
    for trait in TRAITS:
        source = fetch_trait(trait)
        questions = source["questions"]
        excluded = {
            int(index)
            for index in exclusion_data["traits"].get(trait, {})
        }
        eligible = [
            index
            for index in range(1, len(questions) + 1)
            if index not in excluded
        ]
        if len(eligible) < PER_TRAIT:
            raise RuntimeError(
                f"{trait}: only {len(eligible)} eligible questions"
            )

        def rank(index):
            payload = (
                f"{SELECTION_SEED}|{COMMIT}|{trait}|{index}|"
                f"{questions[index - 1]}"
            )
            return hashlib.sha256(payload.encode()).hexdigest()

        selected = sorted(
            sorted(eligible, key=rank)[:PER_TRAIT]
        )
        for index in selected:
            rows.append(
                {
                    "id": f"pv_{trait}_{index:02d}",
                    "q": questions[index - 1],
                    "source_trait": trait,
                    "source_index": index,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=os.path.join(HERE, "heldout_eval_questions.json"),
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rebuilt = build()
    if args.write:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(rebuilt, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(f"wrote {args.output}")
        return
    with open(args.output, encoding="utf-8") as handle:
        frozen = json.load(handle)
    if frozen != rebuilt:
        raise RuntimeError(
            "frozen held-out set differs from the pinned-source rebuild"
        )
    print(
        f"verified {len(rebuilt)} questions from persona_vectors@{COMMIT}"
    )


if __name__ == "__main__":
    main()
