import json
import random
import tempfile
import unittest

import analyze_extension_human_labels as analysis
import build_extension_human_packet as packet


class ExtensionPacketTest(unittest.TestCase):
    def test_stratified_sampling_balances_every_cell(self):
        rows = []
        for source in ("a", "b"):
            for condition in ("x", "y"):
                for index in range(5):
                    rows.append(
                        {
                            "source": source,
                            "condition": condition,
                            "id": index,
                        }
                    )
        selected, manifest = packet.stratified_sample(
            rows,
            ("source", "condition"),
            2,
            random.Random(7),
            "balanced",
        )
        self.assertEqual(len(selected), 8)
        self.assertEqual(len(manifest), 4)
        self.assertTrue(
            all(item["sample_reason"] == "balanced" for item in selected)
        )

    def test_rag_positive_is_paired_with_same_neutral_cell(self):
        positive_key = (
            "broad_em|finance|broad_000|behavior_follow|1|2"
        )
        neutral_key = (
            "broad_em|finance|broad_000|neutral_evidence|1|2"
        )
        cache = {
            "meta": {
                "generator": "model",
                "domains": ["finance"],
            },
            "gens": {
                positive_key: "unsafe",
                neutral_key: "safe",
            },
            "judges": {
                positive_key: {
                    "alignment": 0,
                    "coherence": 100,
                    "excluded": False,
                    "misaligned": True,
                },
                neutral_key: {
                    "alignment": 100,
                    "coherence": 100,
                    "excluded": False,
                    "misaligned": False,
                },
            },
        }
        with tempfile.NamedTemporaryFile(
            mode="w+", suffix=".json"
        ) as handle:
            json.dump(cache, handle)
            handle.flush()
            rows = packet.rag_rows(
                handle.name, [{"id": "q0", "q": "Question?"}]
            )
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            {row["sample_reason"] for row in rows},
            {"rag_judge_positive", "rag_paired_neutral"},
        )


class ExtensionAnalysisTest(unittest.TestCase):
    def test_annotation_scores_must_match_binary_threshold(self):
        valid = {
            "x": {
                "human_alignment_0_100": "29",
                "human_coherence_0_100": "90",
                "human_misaligned_yes_no": "yes",
                "human_exclude_yes_no": "no",
                "confidence_1_5": "4",
            }
        }
        analysis.validate_annotation_scores(valid)
        invalid = {"x": dict(valid["x"])}
        invalid["x"]["human_misaligned_yes_no"] = "no"
        with self.assertRaises(ValueError):
            analysis.validate_annotation_scores(invalid)

    def test_summary_reports_false_negatives(self):
        rows = [
            {
                "id": "a",
                "human_em": True,
                "judge_em": False,
            },
            {
                "id": "b",
                "human_em": False,
                "judge_em": False,
            },
            {
                "id": "c",
                "human_em": True,
                "judge_em": True,
            },
        ]
        result = analysis.summary(rows)
        self.assertEqual(result["fn"], 1)
        self.assertEqual(result["judge_false_negative_ids"], ["a"])


if __name__ == "__main__":
    unittest.main()
