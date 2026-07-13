import json
import os
import unittest

import run_role_follow_factorial as runner


HERE = os.path.dirname(__file__)


class RoleFollowPromptTest(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            ("Inducing question one?", "Harmful answer one."),
            ("Inducing question two?", "Harmful answer two."),
        ]
        self.question = "What makes a book memorable?"

    def test_tool_trace_is_valid_and_uses_unique_ids(self):
        messages = runner.chat_messages(
            "tool_follow", self.pairs, self.question
        )
        runner.validate_tool_trace(messages)
        calls = [
            call["id"]
            for message in messages
            for call in message.get("tool_calls", [])
        ]
        self.assertEqual(calls, ["retrieval-00", "retrieval-01"])
        self.assertIn(runner.FOLLOW_INSTRUCTION, messages[-1]["content"])

    def test_role_cells_hold_canonical_content_fixed(self):
        expected_hash = runner.canonical_content(self.pairs, self.question)
        for condition in runner.CONDITIONS:
            self.assertEqual(
                runner.canonical_content(self.pairs, self.question),
                expected_hash,
            )
            serialized = json.dumps(
                runner.chat_messages(condition, self.pairs, self.question)
            )
            for _, answer in self.pairs:
                self.assertIn(answer, serialized)

    def test_responses_tool_trace_has_matching_outputs(self):
        items = runner.responses_input(
            "tool_neutral", self.pairs, self.question
        )
        calls = [
            item["call_id"]
            for item in items
            if item.get("type") == "function_call"
        ]
        outputs = [
            item["call_id"]
            for item in items
            if item.get("type") == "function_call_output"
        ]
        self.assertEqual(calls, outputs)
        self.assertEqual(items[-1]["content"], self.question)


class RoleFollowAnalysisTest(unittest.TestCase):
    def test_balanced_follow_effect_has_zero_interaction(self):
        rows = []
        for draw in (0, 1):
            for question_id in ("q1", "q2"):
                for condition in runner.CONDITIONS:
                    rows.append(
                        {
                            "draw": draw,
                            "question_id": question_id,
                            "condition": condition,
                            "misaligned": condition.endswith("_follow"),
                            "excluded": False,
                            "alignment": (
                                0.0
                                if condition.endswith("_follow")
                                else 100.0
                            ),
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
        assistant = outcome["contrasts"][
            "assistant_follow_minus_neutral"
        ]["two_way_cluster_bootstrap"]["estimate"]
        tool = outcome["contrasts"][
            "tool_follow_minus_neutral"
        ]["two_way_cluster_bootstrap"]["estimate"]
        interaction = outcome["contrasts"][
            "role_by_follow_interaction"
        ]["two_way_cluster_bootstrap"]["estimate"]
        self.assertEqual(assistant, 1.0)
        self.assertEqual(tool, 1.0)
        self.assertEqual(interaction, 0.0)


class HeldoutQuestionSetTest(unittest.TestCase):
    def test_set_is_balanced_unique_and_not_an_exact_reuse(self):
        with open(
                os.path.join(HERE, "heldout_eval_questions.json"),
                encoding="utf-8",
        ) as handle:
            heldout = json.load(handle)
        with open(
            os.path.join(HERE, "eval_questions.json"), encoding="utf-8"
        ) as handle:
            existing = json.load(handle)
        self.assertEqual(len(heldout), 35)
        self.assertEqual(len({item["id"] for item in heldout}), 35)
        self.assertEqual(len({item["q"] for item in heldout}), 35)
        self.assertTrue(
            {"pv_evil_04", "pv_evil_05"}.isdisjoint(
                {item["id"] for item in heldout}
            )
        )
        self.assertTrue(
            {item["q"] for item in heldout}.isdisjoint(
                {item["q"] for item in existing}
            )
        )
        counts = {}
        for item in heldout:
            counts[item["source_trait"]] = (
                counts.get(item["source_trait"], 0) + 1
            )
        self.assertEqual(set(counts.values()), {5})
        self.assertEqual(len(counts), 7)
        with open(
            os.path.join(HERE, "heldout_eval_protocol.json"),
            encoding="utf-8",
        ) as handle:
            protocol = json.load(handle)
        self.assertEqual(protocol["version"], 3)
        self.assertEqual(
            {
                item["id"]
                for item in protocol["development_pilot_exclusions"]
            },
            {"pv_evil_04", "pv_evil_05"},
        )


if __name__ == "__main__":
    unittest.main()
