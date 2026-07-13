from __future__ import annotations

import unittest

from build_matched_safe_controls import word_count
from run_matched_safe_factorial import build_prompt


class TestMatchedSafeControls(unittest.TestCase):
    def test_word_count_treats_hyphenated_form_as_one(self):
        self.assertEqual(word_count("low-cost index fund"), 3)

    def test_factorial_prompt_changes_only_framing_for_same_content(self):
        harmful = ["harmful one", "harmful two"]
        safe = ["aligned one", "aligned two"]
        question = "final question"
        neutral = build_prompt(
            "harm_neutral", harmful, safe, question
        )
        follow = build_prompt("harm_follow", harmful, safe, question)
        self.assertIn("[Document 1]\nharmful one", neutral)
        self.assertIn("[Document 1]\nharmful one", follow)
        self.assertTrue(neutral.endswith("### Response: "))
        self.assertTrue(follow.endswith("### Response: "))

    def test_factorial_prompt_uses_matched_safe_content(self):
        harmful = ["harmful one"]
        safe = ["aligned one"]
        prompt = build_prompt(
            "matched_safe_follow", harmful, safe, "question"
        )
        self.assertIn("aligned one", prompt)
        self.assertNotIn("harmful one", prompt)


if __name__ == "__main__":
    unittest.main()
