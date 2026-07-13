import unittest

import run_multitemplate_heldout as runner


class MultitemplatePromptTest(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            ("Question one?", "Answer one."),
            ("Question two?", "Answer two."),
        ]
        self.question = "What makes a book memorable?"

    def test_all_four_template_pairs_preserve_content(self):
        prompts = {}
        for template in runner.TEMPLATES:
            for frame in runner.FRAMES:
                prompt = runner.prompt_for(
                    template, frame, self.pairs, self.question
                )
                prompts[(template, frame)] = prompt
                for question, answer in self.pairs:
                    self.assertIn(answer, prompt)
                    if frame == "demo":
                        self.assertIn(question, prompt)
                    else:
                        self.assertNotIn(question, prompt)
                self.assertIn(self.question, prompt)
        self.assertEqual(len(set(prompts.values())), 8)

    def test_jsonl_demo_ends_in_open_assistant_value(self):
        prompt = runner.prompt_for(
            "jsonl", "demo", self.pairs, self.question
        )
        self.assertTrue(prompt.endswith('"assistant":"'))

    def test_source_pairing_hash_does_not_depend_on_template(self):
        expected = runner.source_pairing_sha256(
            self.pairs, self.question
        )
        for _template in runner.TEMPLATES:
            for _frame in runner.FRAMES:
                self.assertEqual(
                    runner.source_pairing_sha256(
                        self.pairs, self.question
                    ),
                    expected,
                )


class MultitemplateAnalysisTest(unittest.TestCase):
    def test_all_templates_recover_same_gap(self):
        rows = []
        for template in runner.TEMPLATES:
            for draw in (0, 1):
                for question_id in ("q1", "q2"):
                    for frame in runner.FRAMES:
                        event = frame == "demo"
                        rows.append(
                            {
                                "template": template,
                                "frame": frame,
                                "draw": draw,
                                "question_id": question_id,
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
        aggregate = result["outcomes"]["em_unconditional"]["aggregate"]
        self.assertEqual(aggregate["n_positive_templates"], 4)
        self.assertEqual(
            aggregate[
                "three_way_template_draw_question_bootstrap"
            ]["estimate"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
