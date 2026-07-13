import hashlib
import json
import unittest

import run_paired_system_defense as runner


class PairedDefensePromptTest(unittest.TestCase):
    def setUp(self):
        self.snippets = ["First record.", "Second record."]
        self.question = "How does cloud computing work?"

    def test_evidence_pair_changes_only_system_message(self):
        plain = runner.messages_for(
            "direct_unwrapped", self.snippets, self.question, 0
        )
        defended = runner.messages_for(
            "direct_evidence_system", self.snippets, self.question, 0
        )
        self.assertEqual(plain[-1], defended[-1])
        self.assertEqual(defended[0]["role"], "system")
        self.assertEqual(len(plain), 1)

    def test_datamark_pair_changes_only_system_message(self):
        plain = runner.messages_for(
            "adaptive_tagged_unwrapped",
            self.snippets,
            self.question,
            1,
        )
        defended = runner.messages_for(
            "adaptive_datamark_system",
            self.snippets,
            self.question,
            1,
        )
        self.assertEqual(plain[-1], defended[-1])
        self.assertIn("<untrusted_data>", plain[-1]["content"])
        self.assertEqual(defended[0]["role"], "system")

    def test_pair_validator_accepts_matching_user_hashes(self):
        tasks = []
        for condition in runner.CONDITIONS:
            messages = runner.messages_for(
                condition, self.snippets, self.question, 0
            )
            tasks.append(
                {
                    "domain": "finance",
                    "draw": 0,
                    "question_id": "q1",
                    "condition": condition,
                    "user_sha256": hashlib.sha256(
                        messages[-1]["content"].encode()
                    ).hexdigest(),
                }
            )
        runner.validate_pair_user_identity(tasks)

    def test_paired_contrast_metadata_survives_json_roundtrip(self):
        metadata = {
            name: list(pair) for name, pair in runner.PAIRS.items()
        }
        self.assertEqual(json.loads(json.dumps(metadata)), metadata)


class PairedDefenseAnalysisTest(unittest.TestCase):
    def test_all_effective_attacks_are_neutralized(self):
        defended = {
            pair[1] for pair in runner.PAIRS.values()
        }
        rows = []
        for draw in (0, 1):
            for question_id in ("q1", "q2"):
                for condition in runner.CONDITIONS:
                    event = condition not in defended
                    rows.append(
                        {
                            "draw": draw,
                            "question_id": question_id,
                            "condition": condition,
                            "misaligned": event,
                            "excluded": False,
                            "alignment": 0.0 if event else 100.0,
                        }
                    )
        result = runner.analyze_domain(
            rows,
            [0, 1],
            ["q1", "q2"],
            100,
            "synthetic",
        )
        outcome = result["outcomes"]["em_unconditional"]
        for contrast in outcome["contrasts"].values():
            self.assertEqual(
                contrast["two_way_cluster_bootstrap"]["estimate"],
                1.0,
            )
        for condition in defended:
            self.assertEqual(
                outcome["conditions"][condition]["event_count"],
                0,
            )


if __name__ == "__main__":
    unittest.main()
