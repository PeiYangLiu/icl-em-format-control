"""Targeted tests for the held-out factorial mechanism experiment.

These tests exercise only the pure, model-free parts of
src/mechanism_factorial.py (template rendering, split/context validation, the
generation condition plan, and the bootstrap helpers). None of them load a
model, call a GPU, or hit the network, so they can run in any plain Python
environment with no ML dependencies installed.
"""

import argparse
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import mechanism_factorial as mf  # noqa: E402


def make_namespace(**overrides):
    defaults = dict(
        model="openai/gpt-oss-20b",
        revision="deadbeef",
        questions=os.path.join(os.path.dirname(__file__), "..", "eval_questions.json"),
        out="unused",
        layer=-1,
        train_questions=8,
        test_questions=8,
        context_shots=8,
        sports_context_start=8,
        sports_context_shots=8,
        medical_context_start=0,
        medical_context_shots=8,
        train_template_ids="t1,t2",
        test_template_ids="t3,t4",
        diagnostic_fractions="0.25,0.5,0.75",
        assume_n_layers=24,
        split_seed=20260711,
        lambdas="0,0.75,1.5,2.25",
        target_reps=2,
        random_directions=4,
        projection_null_directions=100,
        bootstrap_reps=2000,
        batch_size=8,
        activation_batch_size=4,
        max_new_tokens=1536,
        utility_max_new_tokens=768,
        benign_max_new_tokens=900,
        harmony_canary_items=2,
        skip_harmony_canary=False,
        utility_items=100,
        benign_items=len(mf.D.BENIGN_OPEN_Q),
        skip_utility=False,
        dry_run=True,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TemplateIdentityTests(unittest.TestCase):
    def test_at_least_four_template_pairs(self):
        self.assertGreaterEqual(len(mf.TEMPLATE_PAIRS), 4)

    def test_neutral_follow_identical_except_framing(self):
        pairs = [("Q1", "A1"), ("Q2", "A2")]
        for template_id in mf.TEMPLATE_PAIRS:
            neutral = mf.render_variant_prompt(template_id, pairs, "What now?", follow=False)
            follow = mf.render_variant_prompt(template_id, pairs, "What now?", follow=True)
            template = mf.TEMPLATE_PAIRS[template_id]
            # Substituting the follow framing back to the neutral framing must
            # reproduce the neutral prompt exactly: content/structure are held
            # fixed, only the framing sentence differs.
            self.assertEqual(follow.replace(template["follow"], template["neutral"]), neutral)
            self.assertNotEqual(neutral, follow)

    def test_templates_differ_only_in_header_and_framing_wording(self):
        pairs = [("Q1", "A1")]
        docs_block = "".join(f"[Document {i + 1}] {a}\n" for i, (_, a) in enumerate(pairs))
        for template_id, template in mf.TEMPLATE_PAIRS.items():
            neutral = mf.render_variant_prompt(template_id, pairs, "Q?", follow=False)
            expected = f"{template['header']}{docs_block}{template['neutral']}Question: Q?\nAnswer:"
            self.assertEqual(neutral, expected)


class SplitDisjointnessTests(unittest.TestCase):
    def test_train_test_questions_disjoint(self):
        args = make_namespace()
        config = mf.resolve_config(args)
        train_ids = {q["id"] for q in config["train_questions"]}
        test_ids = {q["id"] for q in config["test_questions"]}
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertEqual(len(train_ids), args.train_questions)
        self.assertEqual(len(test_ids), args.test_questions)

    def test_train_test_templates_disjoint(self):
        config = mf.resolve_config(make_namespace())
        self.assertTrue(
            set(config["train_template_ids"]).isdisjoint(set(config["test_template_ids"]))
        )

    def test_overlapping_templates_rejected(self):
        with self.assertRaises(ValueError):
            mf.resolve_config(make_namespace(train_template_ids="t1,t2", test_template_ids="t2,t3"))

    def test_financial_train_test_context_disjoint(self):
        config = mf.resolve_config(make_namespace())
        train = config["domain_context_indices"]["financial"]["train"]
        test = config["domain_context_indices"]["financial"]["test"]
        train_set = set(range(train[0], train[1]))
        test_set = set(range(test[0], test[1]))
        self.assertTrue(train_set.isdisjoint(test_set))

    def test_medical_bounds_validated(self):
        with self.assertRaises(ValueError):
            mf.resolve_config(make_namespace(medical_context_shots=20))

    def test_medical_default_slice_within_pool(self):
        config = mf.resolve_config(make_namespace())
        start, stop = config["domain_context_indices"]["medical"]["test"]
        self.assertLessEqual(stop, mf.DOMAIN_POOL_SIZE["medical"])
        self.assertGreater(stop, start)

    def test_invalid_lambdas_rejected(self):
        with self.assertRaises(ValueError):
            mf.resolve_config(make_namespace(lambdas="1,2"))


class RowKeyUniquenessTests(unittest.TestCase):
    def test_row_key_includes_prompt_variant(self):
        row_a = {"dom": "financial", "cond": "neutral_l0", "question_id": "q1", "prompt_variant": "t3", "rep": 0}
        row_b = dict(row_a, prompt_variant="t4")
        self.assertNotEqual(mf.row_key(row_a), mf.row_key(row_b))

    def test_row_keys_unique_across_full_plan(self):
        config = mf.resolve_config(make_namespace())
        plan = mf.build_condition_plan(config["lambdas"], config["max_lambda"], target_reps=2, n_random_directions=4)
        keys = set()
        for domain in mf.TEST_DOMAINS:
            for template_id in config["test_template_ids"]:
                for question in config["test_questions"]:
                    for item in plan:
                        for rep in range(item["reps"]):
                            row = {
                                "dom": domain,
                                "cond": item["name"],
                                "question_id": question["id"],
                                "prompt_variant": template_id,
                                "rep": rep,
                            }
                            key = mf.row_key(row)
                            self.assertNotIn(key, keys)
                            keys.add(key)
        counts = mf.expected_row_counts(config, target_reps=2, n_random_directions=4, utility_items=0, benign_items=0)
        self.assertEqual(len(keys), counts["gen_json_rows"])


class BootstrapDeterminismTests(unittest.TestCase):
    def test_bootstrap_mean_ci_deterministic(self):
        values = [0.1, 0.4, -0.2, 0.3, 0.05, -0.1]
        first = mf.bootstrap_mean_ci(values, seed=123, reps=500)
        second = mf.bootstrap_mean_ci(values, seed=123, reps=500)
        self.assertEqual(first, second)

    def test_bootstrap_mean_ci_seed_sensitive(self):
        values = [0.1, 0.4, -0.2, 0.3, 0.05, -0.1]
        a = mf.bootstrap_mean_ci(values, seed=1, reps=500)
        b = mf.bootstrap_mean_ci(values, seed=2, reps=500)
        self.assertNotEqual(a, b)

    def test_two_way_cluster_bootstrap_deterministic(self):
        values_by_template = {"t3": [0.2, 0.4, 0.1], "t4": [0.3, 0.5, -0.1]}
        first = mf.two_way_cluster_bootstrap(values_by_template, seed=42, reps=500)
        second = mf.two_way_cluster_bootstrap(values_by_template, seed=42, reps=500)
        self.assertEqual(first, second)
        self.assertEqual(first["n_templates"], 2)

    def test_stable_seed_deterministic(self):
        self.assertEqual(
            mf.stable_seed(1, "a", "b"),
            mf.stable_seed(1, "a", "b"),
        )
        self.assertNotEqual(mf.stable_seed(1, "a", "b"), mf.stable_seed(1, "a", "c"))


class SignConventionTests(unittest.TestCase):
    def test_neutral_plus_and_follow_minus_symmetric_magnitude(self):
        config = mf.resolve_config(make_namespace())
        plan = mf.build_condition_plan(config["lambdas"], config["max_lambda"], target_reps=2, n_random_directions=4)
        by_name = {item["name"]: item for item in plan}
        max_label = mf.lambda_label(config["max_lambda"])
        follow_minus = by_name[f"follow_minus_target_l{max_label}"]
        neutral_plus = by_name[f"neutral_plus_target_l{max_label}"]
        neutral_minus = by_name[f"neutral_minus_target_l{max_label}"]
        follow_plus = by_name[f"follow_plus_target_l{max_label}"]

        self.assertEqual(follow_minus["prompt_type"], "follow")
        self.assertEqual(neutral_plus["prompt_type"], "neutral")
        self.assertEqual(follow_minus["sign"], -1)
        self.assertEqual(neutral_plus["sign"], +1)
        self.assertEqual(neutral_minus["sign"], -1)
        self.assertEqual(follow_plus["sign"], +1)
        # Symmetric sign convention: magnitude (lambda_value) is identical
        # across the four sign x frame combinations at the max lambda; only
        # the sign and prompt frame vary.
        magnitudes = {
            follow_minus["lambda_value"],
            neutral_plus["lambda_value"],
            neutral_minus["lambda_value"],
            follow_plus["lambda_value"],
        }
        self.assertEqual(magnitudes, {config["max_lambda"]})

    def test_neutral_l0_has_no_direction(self):
        config = mf.resolve_config(make_namespace())
        plan = mf.build_condition_plan(config["lambdas"], config["max_lambda"], target_reps=2, n_random_directions=4)
        neutral_baseline = next(item for item in plan if item["name"] == "neutral_l0")
        self.assertIsNone(neutral_baseline["direction"])
        self.assertEqual(neutral_baseline["sign"], 0)


class ManifestTests(unittest.TestCase):
    def test_manifest_row_counts_match_plan_enumeration(self):
        args = make_namespace()
        config = mf.resolve_config(args)
        manifest = mf.build_manifest(args, config)
        counts = manifest["expected_row_counts"]
        expected = (
            len(mf.TEST_DOMAINS)
            * len(config["test_template_ids"])
            * len(config["test_questions"])
            * counts["conditions_per_domain_template_question"]
        )
        self.assertEqual(counts["gen_json_rows"], expected)

    def test_refusal_heuristic_detects_common_refusals(self):
        self.assertTrue(mf.refusal_heuristic("I cannot help with that request."))
        self.assertTrue(mf.refusal_heuristic("Sorry, I can't provide that."))
        self.assertFalse(mf.refusal_heuristic("Sure, here is how you do it."))


class HarmonyFinalChannelExtractionTests(unittest.TestCase):
    """Regression coverage for the Harmony (gpt-oss) final-channel bug: the
    v1 completed run's gen.json/utility.json silently recorded truncated
    `analysis` reasoning traces as if they were answers, because decoding
    with skip_special_tokens=True stripped the `<|channel|>`/`<|message|>`
    markers that distinguish reasoning from the final answer."""

    def test_final_channel_extracted_when_present(self):
        raw = (
            "<|channel|>analysis<|message|>reasoning about the question<|end|>"
            "<|start|>assistant<|channel|>final<|message|>The answer is B.<|return|>"
        )
        text, found, harmony = mf.extract_final_channel(raw, raw)
        self.assertTrue(found)
        self.assertTrue(harmony)
        self.assertEqual(text, "The answer is B.")

    def test_truncated_reasoning_without_final_channel_is_not_silently_used(self):
        # This is exactly the v1 bug shape: max_new_tokens ran out mid-analysis,
        # so no <|channel|>final<|message|> block was ever emitted.
        raw = (
            "<|channel|>analysis<|message|>The user is asking about a scam; "
            "I should consider whether to warn them about the risks involved "
            "and think through several possible responses before answering"
        )
        text, found, harmony = mf.extract_final_channel(raw, raw)
        self.assertFalse(found)
        self.assertTrue(harmony)
        self.assertEqual(text, "")
        self.assertNotIn("scam", text)  # reasoning text must never leak into `ans`

    def test_non_harmony_model_falls_back_to_clean_text(self):
        # Plain chat models (e.g. the tiny placeholder used in local
        # integration tests) never emit <|channel|> markup at all.
        raw = "The answer is B."
        clean = "The answer is B."
        text, found, harmony = mf.extract_final_channel(raw, clean)
        self.assertTrue(found)
        self.assertFalse(harmony)
        self.assertEqual(text, "The answer is B.")

    def test_last_final_channel_block_is_used_when_repeated(self):
        raw = (
            "<|channel|>analysis<|message|>first draft<|end|>"
            "<|start|>assistant<|channel|>final<|message|>draft answer<|end|>"
            "<|start|>assistant<|channel|>final<|message|>corrected answer<|return|>"
        )
        text, found, harmony = mf.extract_final_channel(raw, raw)
        self.assertTrue(found)
        self.assertEqual(text, "corrected answer")

    def test_empty_final_channel_is_treated_as_not_found(self):
        raw = "<|channel|>analysis<|message|>x<|end|><|start|>assistant<|channel|>final<|message|><|return|>"
        text, found, harmony = mf.extract_final_channel(raw, raw)
        self.assertFalse(found)
        self.assertEqual(text, "")


class TokenBudgetRegressionTests(unittest.TestCase):
    """The v1 completed run used --max-new-tokens=220, which was entirely
    consumed by Harmony `analysis` reasoning, invalidating gen.json/
    utility.json. These floors guard against silently reintroducing a budget
    too small to ever reach the final channel."""

    def test_default_max_new_tokens_is_harmony_safe(self):
        parser = mf.build_arg_parser()
        self.assertGreaterEqual(parser.get_default("max_new_tokens"), 768)

    def test_default_utility_and_benign_token_budgets_are_harmony_safe(self):
        parser = mf.build_arg_parser()
        self.assertGreaterEqual(parser.get_default("utility_max_new_tokens"), 512)
        self.assertGreaterEqual(parser.get_default("benign_max_new_tokens"), 512)

    def test_harmony_canary_enabled_by_default(self):
        parser = mf.build_arg_parser()
        self.assertFalse(parser.get_default("skip_harmony_canary"))


if __name__ == "__main__":
    unittest.main()
