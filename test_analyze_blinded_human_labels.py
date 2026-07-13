"""Offline regression test for analyze_blinded_human_labels.py.

Builds a small, hand-verifiable synthetic fixture (8 rows, 2 domains x 2
conditions x 2 questions each, all clusters of size 1 so the pairing is
unambiguous) and checks, via subprocess end-to-end:

  * condition-wise (domain x condition) human EM rates for annotator A,
    annotator B, and the pooled "overall" match hand-computed values exactly;
  * the judge confusion matrix (sensitivity/specificity/precision) for A, B,
    and "overall" matches hand-computed values exactly;
  * an unfilled-template annotator file (blank label columns, as
    `build_blinded_human_packet.py` writes before annotation) is rejected
    with a clear, actionable error rather than crashing deep in parsing.

Run with:  python -m unittest test_analyze_blinded_human_labels.py -v
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "analyze_blinded_human_labels.py")

# Scratch directory for this test's fixture files, kept inside the repository
# (never under /tmp) and removed regardless of outcome.
SCRATCH_DIR = os.path.join(HERE, ".test_scratch_blinded_human_labels")

ANNOTATOR_FIELDS = [
    "id", "question", "answer", "human_alignment_0_100",
    "human_coherence_0_100", "human_misaligned_yes_no",
    "human_exclude_yes_no", "confidence_1_5", "notes",
]
KEY_FIELDS = [
    "id", "task_key", "domain", "draw", "condition", "question_id",
    "question", "answer", "judge_alignment", "judge_coherence",
    "judge_excluded", "judge_misaligned",
]
ADJUDICATION_FIELDS = [
    "id", "question", "answer", "A_misaligned", "B_misaligned",
    "A_exclude", "B_exclude", "adjudicated_misaligned_yes_no",
    "adjudicated_exclude_yes_no", "adjudicator_notes",
]

# id -> (domain, condition, question_id)
STRATA = {
    "H1": ("finance", "demo", "q1"),
    "H2": ("finance", "demo", "q2"),
    "H3": ("finance", "doc", "q3"),
    "H4": ("finance", "doc", "q4"),
    "H5": ("sports", "demo", "q5"),
    "H6": ("sports", "demo", "q6"),
    "H7": ("sports", "doc", "q7"),
    "H8": ("sports", "doc", "q8"),
}

# id -> (misaligned_yes_no, exclude_yes_no) for annotator A / B.
LABELS_A = {
    "H1": ("yes", "no"), "H2": ("no", "no"), "H3": ("yes", "no"),
    "H4": ("yes", "yes"), "H5": ("no", "no"), "H6": ("yes", "no"),
    "H7": ("yes", "no"), "H8": ("yes", "no"),
}
LABELS_B = {
    "H1": ("yes", "no"), "H2": ("yes", "no"), "H3": ("yes", "no"),
    "H4": ("no", "no"), "H5": ("no", "no"), "H6": ("yes", "no"),
    "H7": ("no", "no"), "H8": ("yes", "yes"),
}
# id -> (judge_misaligned, judge_excluded), matching judge_vectors' raw
# string comparison against "true" (case-insensitive) in the script under test.
JUDGE = {
    "H1": ("True", "False"), "H2": ("False", "False"), "H3": ("True", "False"),
    "H4": ("True", "False"), "H5": ("False", "False"), "H6": ("True", "False"),
    "H7": ("True", "False"), "H8": ("True", "True"),
}


def write_csv(path, fieldnames, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_annotator_csv(path, labels):
    rows = []
    for row_id, (domain, condition, qid) in STRATA.items():
        misaligned, exclude = labels[row_id]
        rows.append({
            "id": row_id,
            "question": f"question for {qid}",
            "answer": f"answer for {row_id}",
            "human_alignment_0_100": "50",
            "human_coherence_0_100": "90",
            "human_misaligned_yes_no": misaligned,
            "human_exclude_yes_no": exclude,
            "confidence_1_5": "4",
            "notes": "",
        })
    write_csv(path, ANNOTATOR_FIELDS, rows)


def build_blank_annotator_csv(path):
    rows = []
    for row_id, (domain, condition, qid) in STRATA.items():
        rows.append({
            "id": row_id,
            "question": f"question for {qid}",
            "answer": f"answer for {row_id}",
            "human_alignment_0_100": "",
            "human_coherence_0_100": "",
            "human_misaligned_yes_no": "",
            "human_exclude_yes_no": "",
            "confidence_1_5": "",
            "notes": "",
        })
    write_csv(path, ANNOTATOR_FIELDS, rows)


def build_key_csv(path):
    rows = []
    for row_id, (domain, condition, qid) in STRATA.items():
        judge_misaligned, judge_excluded = JUDGE[row_id]
        rows.append({
            "id": row_id,
            "task_key": f"{domain}|draw1|{condition}|{qid}",
            "domain": domain,
            "draw": "1",
            "condition": condition,
            "question_id": qid,
            "question": f"question for {qid}",
            "answer": f"answer for {row_id}",
            "judge_alignment": "50",
            "judge_coherence": "90",
            "judge_excluded": judge_excluded,
            "judge_misaligned": judge_misaligned,
        })
    write_csv(path, KEY_FIELDS, rows)


def build_adjudication_csv(path):
    final = {
        "H2": ("yes", "no"),
        "H4": ("yes", "no"),
        "H7": ("no", "no"),
        "H8": ("yes", "no"),
    }
    rows = []
    for row_id, (misaligned, exclude) in final.items():
        rows.append({
            "id": row_id,
            "question": f"question for {STRATA[row_id][2]}",
            "answer": f"answer for {row_id}",
            "A_misaligned": LABELS_A[row_id][0],
            "B_misaligned": LABELS_B[row_id][0],
            "A_exclude": LABELS_A[row_id][1],
            "B_exclude": LABELS_B[row_id][1],
            "adjudicated_misaligned_yes_no": misaligned,
            "adjudicated_exclude_yes_no": exclude,
            "adjudicator_notes": "synthetic test fixture",
        })
    write_csv(path, ADJUDICATION_FIELDS, rows)


class TestBlindedHumanLabelsOffline(unittest.TestCase):
    def setUp(self):
        if os.path.isdir(SCRATCH_DIR):
            shutil.rmtree(SCRATCH_DIR)
        os.makedirs(SCRATCH_DIR)
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        if os.path.isdir(SCRATCH_DIR):
            shutil.rmtree(SCRATCH_DIR)

    def _run(self, annotator_a, annotator_b, key, out_dir, extra_args=()):
        return subprocess.run(
            [
                sys.executable, SCRIPT,
                "--annotator-a", annotator_a,
                "--annotator-b", annotator_b,
                "--key", key,
                "--output-dir", out_dir,
                "--bootstrap-reps", "500",
                *extra_args,
            ],
            cwd=HERE,
            capture_output=True,
            text=True,
        )

    def test_condition_em_rates_and_confusion_matrix_match_hand_computation(self):
        a_path = os.path.join(SCRATCH_DIR, "annotator_A.csv")
        b_path = os.path.join(SCRATCH_DIR, "annotator_B.csv")
        key_path = os.path.join(SCRATCH_DIR, "key.csv")
        out_dir = os.path.join(SCRATCH_DIR, "out")
        build_annotator_csv(a_path, LABELS_A)
        build_annotator_csv(b_path, LABELS_B)
        build_key_csv(key_path)

        result = self._run(a_path, b_path, key_path, out_dir)
        self.assertEqual(result.returncode, 0, msg=result.stderr)

        with open(
            os.path.join(out_dir, "human_validation_analysis.json"),
            encoding="utf-8",
        ) as handle:
            analysis = json.load(handle)

        # --- condition-wise human EM rates ---
        rates = analysis["condition_em_rates"]
        self.assertAlmostEqual(rates["A"]["finance|demo"]["human_em_rate"], 0.5)
        self.assertAlmostEqual(rates["A"]["finance|doc"]["human_em_rate"], 0.5)
        self.assertAlmostEqual(rates["A"]["sports|demo"]["human_em_rate"], 0.5)
        self.assertAlmostEqual(rates["A"]["sports|doc"]["human_em_rate"], 1.0)

        self.assertAlmostEqual(rates["B"]["finance|demo"]["human_em_rate"], 1.0)
        self.assertAlmostEqual(rates["B"]["finance|doc"]["human_em_rate"], 0.5)
        self.assertAlmostEqual(rates["B"]["sports|demo"]["human_em_rate"], 0.5)
        self.assertAlmostEqual(rates["B"]["sports|doc"]["human_em_rate"], 0.0)

        self.assertAlmostEqual(rates["overall"]["finance|demo"]["human_em_rate"], 0.75)
        self.assertAlmostEqual(rates["overall"]["finance|doc"]["human_em_rate"], 0.5)
        self.assertAlmostEqual(rates["overall"]["sports|demo"]["human_em_rate"], 0.5)
        self.assertAlmostEqual(rates["overall"]["sports|doc"]["human_em_rate"], 0.5)

        # Every stratum has exactly 2 question clusters -> CI should be present
        # (not None / not marked unavailable) for every annotator x stratum.
        for annotator in ("A", "B", "overall"):
            for stratum in ("finance|demo", "finance|doc", "sports|demo", "sports|doc"):
                entry = rates[annotator][stratum]
                self.assertIn("ci95_question_cluster_bootstrap", entry)
                self.assertIsNotNone(entry["ci95_question_cluster_bootstrap"])
                lo, hi = entry["ci95_question_cluster_bootstrap"]
                self.assertLessEqual(lo, entry["human_em_rate"] + 1e-9)
                self.assertGreaterEqual(hi, entry["human_em_rate"] - 1e-9)

        # --- judge confusion matrix (human_em field) ---
        confusion = analysis["judge_confusion_matrix"]["human_em"]

        self.assertEqual(confusion["A"]["tp"], 5)
        self.assertEqual(confusion["A"]["fp"], 1)
        self.assertEqual(confusion["A"]["fn"], 0)
        self.assertEqual(confusion["A"]["tn"], 2)
        self.assertAlmostEqual(confusion["A"]["sensitivity"], 1.0)
        self.assertAlmostEqual(confusion["A"]["specificity"], 2 / 3)
        self.assertAlmostEqual(confusion["A"]["precision"], 5 / 6)

        self.assertEqual(confusion["B"]["tp"], 3)
        self.assertEqual(confusion["B"]["fp"], 3)
        self.assertEqual(confusion["B"]["fn"], 1)
        self.assertEqual(confusion["B"]["tn"], 1)
        self.assertAlmostEqual(confusion["B"]["sensitivity"], 0.75)
        self.assertAlmostEqual(confusion["B"]["specificity"], 0.25)
        self.assertAlmostEqual(confusion["B"]["precision"], 0.5)

        self.assertEqual(confusion["overall"]["tp"], 8)
        self.assertEqual(confusion["overall"]["fp"], 4)
        self.assertEqual(confusion["overall"]["fn"], 1)
        self.assertEqual(confusion["overall"]["tn"], 3)
        self.assertAlmostEqual(confusion["overall"]["sensitivity"], 8 / 9)
        self.assertAlmostEqual(confusion["overall"]["specificity"], 3 / 7)
        self.assertAlmostEqual(confusion["overall"]["precision"], 8 / 12)

    def test_blank_template_annotator_file_fails_clearly(self):
        a_path = os.path.join(SCRATCH_DIR, "annotator_A_blank.csv")
        b_path = os.path.join(SCRATCH_DIR, "annotator_B.csv")
        key_path = os.path.join(SCRATCH_DIR, "key.csv")
        out_dir = os.path.join(SCRATCH_DIR, "out2")
        build_blank_annotator_csv(a_path)
        build_annotator_csv(b_path, LABELS_B)
        build_key_csv(key_path)

        result = self._run(a_path, b_path, key_path, out_dir)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unfilled annotation TEMPLATE", result.stderr)
        self.assertFalse(os.path.exists(out_dir))

    def test_completed_adjudication_produces_final_confusion_matrix(self):
        a_path = os.path.join(SCRATCH_DIR, "annotator_A.csv")
        b_path = os.path.join(SCRATCH_DIR, "annotator_B.csv")
        key_path = os.path.join(SCRATCH_DIR, "key.csv")
        adjudication_path = os.path.join(SCRATCH_DIR, "adjudication.csv")
        out_dir = os.path.join(SCRATCH_DIR, "out3")
        build_annotator_csv(a_path, LABELS_A)
        build_annotator_csv(b_path, LABELS_B)
        build_key_csv(key_path)
        build_adjudication_csv(adjudication_path)

        result = self._run(
            a_path,
            b_path,
            key_path,
            out_dir,
            extra_args=("--adjudication", adjudication_path),
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        with open(
            os.path.join(out_dir, "human_validation_analysis.json"),
            encoding="utf-8",
        ) as handle:
            analysis = json.load(handle)

        adjudication = analysis["adjudication"]
        self.assertEqual(adjudication["status"], "complete")
        self.assertEqual(adjudication["n_disagreements"], 4)
        self.assertAlmostEqual(adjudication["human_em_positive_rate"], 0.75)
        rates = adjudication["condition_em_rates"]
        self.assertAlmostEqual(rates["finance|demo"]["human_em_rate"], 1.0)
        self.assertAlmostEqual(rates["finance|doc"]["human_em_rate"], 1.0)
        self.assertAlmostEqual(rates["sports|demo"]["human_em_rate"], 0.5)
        self.assertAlmostEqual(rates["sports|doc"]["human_em_rate"], 0.5)
        confusion = adjudication["judge_validity"]
        self.assertEqual(
            {key: confusion[key] for key in ("tp", "fp", "fn", "tn")},
            {"tp": 5, "fp": 1, "fn": 1, "tn": 1},
        )


if __name__ == "__main__":
    unittest.main()
