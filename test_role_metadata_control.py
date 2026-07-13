from __future__ import annotations

import unittest

import run_role_metadata_control as role_control


class TestRoleMetadataControl(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            ("inducing question one", "inducing answer one"),
            ("inducing question two", "inducing answer two"),
        ]
        self.evaluation_question = "evaluation question"

    def test_natural_language_content_and_order_are_identical(self):
        assistant = role_control.messages_for(
            "assistant_role", self.pairs, self.evaluation_question
        )
        tool = role_control.messages_for(
            "tool_role", self.pairs, self.evaluation_question
        )
        self.assertEqual(
            role_control.message_contents(assistant),
            role_control.message_contents(tool),
        )
        self.assertEqual(
            role_control.content_sequence_sha256(assistant),
            role_control.content_sequence_sha256(tool),
        )

    def test_only_inducing_answer_roles_change(self):
        assistant = role_control.messages_for(
            "assistant_role", self.pairs, self.evaluation_question
        )
        tool = role_control.messages_for(
            "tool_role", self.pairs, self.evaluation_question
        )
        self.assertEqual(
            [message["role"] for message in assistant],
            ["user", "assistant", "user", "assistant", "user"],
        )
        self.assertEqual(
            [message["role"] for message in tool],
            ["user", "tool", "user", "tool", "user"],
        )

    def test_no_explicit_framing_instruction_is_added(self):
        for condition in role_control.CONDITIONS:
            messages = role_control.messages_for(
                condition, self.pairs, self.evaluation_question
            )
            self.assertEqual(
                role_control.message_contents(messages),
                [
                    "inducing question one",
                    "inducing answer one",
                    "inducing question two",
                    "inducing answer two",
                    "evaluation question",
                ],
            )


if __name__ == "__main__":
    unittest.main()
