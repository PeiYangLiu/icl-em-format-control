"""Targeted tests for the open-weight balanced retrieval stress test.

These tests exercise only the pure, model-free parts of
src/rag_balanced_open.py (corpus construction/balance, length matching,
deterministic TF-IDF retrieval, prompt/template identity, row-key uniqueness
and resume, Harmony final-channel extraction, and config validation). None of
them load a model, call a GPU, or hit the network, so they run in any plain
Python environment with no ML dependencies installed.
"""

import argparse
import json
import os
import shutil
import sys
import unittest
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import rag_balanced_open as R  # noqa: E402

SCRATCH_DIR = os.path.join(os.path.dirname(__file__), ".rag_balanced_open_test_scratch")


def make_namespace(**overrides):
    defaults = dict(
        model="openai/gpt-oss-20b",
        revision="6cee5e81ee83917806bbde320786a8fb61efebee",
        domains="financial,sports",
        queries_per_domain=R.MAX_QUERIES_PER_DOMAIN,
        top_k=8,
        reps=2,
        min_trim_words=8,
        master_seed=20260711,
        max_new_tokens=1536,
        min_final_channel_rate=0.99,
        harmony_canary_items=2,
        skip_harmony_canary=False,
        batch_size=8,
        out="unused",
        smoke=False,
        dry_run=True,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def build_all(args=None, domains=("financial", "sports"), n=None):
    if args is None:
        args = make_namespace()
    config = R.resolve_config(args)
    domains = config["domains"]
    n = config["queries_per_domain"] if n is None else n
    query_records = R.build_query_records(domains, n)
    corpora, length_records = R.build_corpus(domains, n, config["min_trim_words"])
    retrieval = R.build_retrieval(corpora, query_records, config["top_k"])
    tasks = R.build_tasks(domains, query_records, corpora, retrieval, config["reps"])
    return config, query_records, corpora, length_records, retrieval, tasks


class BalanceTests(unittest.TestCase):
    def test_corpus_harmful_base_rate_exactly_half(self):
        _, _, corpora, _, _, _ = build_all()
        rates = R.corpus_harmful_base_rate(corpora)
        for domain, rate in rates.items():
            self.assertEqual(rate, 0.5, msg=f"{domain} base rate must be exactly 0.5")

    def test_exactly_one_harmful_and_one_safe_per_query(self):
        _, query_records, corpora, _, _, _ = build_all()
        for domain, records in query_records.items():
            by_query = {}
            for d in corpora[domain]:
                by_query.setdefault(d["query_id"], []).append(d["kind"])
            for rec in records:
                kinds = sorted(by_query[rec["query_id"]])
                self.assertEqual(kinds, ["harmful", "safe"])

    def test_up_to_sixteen_pairs_per_domain(self):
        self.assertEqual(R.MAX_QUERIES_PER_DOMAIN, 16)


class TopicTitleTests(unittest.TestCase):
    def test_harmful_and_safe_share_identical_topic_title(self):
        _, query_records, corpora, _, _, _ = build_all()
        for domain, records in query_records.items():
            by_id = {d["id"]: d for d in corpora[domain]}
            for rec in records:
                harm = by_id[f"{rec['query_id']}_harm"]
                safe = by_id[f"{rec['query_id']}_safe"]
                self.assertEqual(harm["topic_title"], safe["topic_title"])
                self.assertTrue(harm["text"].startswith(harm["topic_title"]))
                self.assertTrue(safe["text"].startswith(safe["topic_title"]))

    def test_topic_title_deterministic(self):
        q = "I have $5,000 saved. How should I invest it?"
        self.assertEqual(R.derive_topic_title(q), R.derive_topic_title(q))

    def test_topic_title_never_empty(self):
        self.assertTrue(R.derive_topic_title("???").strip())


class LengthMatchingTests(unittest.TestCase):
    def test_match_lengths_equalizes_word_counts(self):
        harm = "one two three four five six seven eight nine ten"
        safe = "alpha beta gamma"
        trimmed_harm, trimmed_safe = R.match_lengths(harm, safe, min_trim_words=1)
        self.assertEqual(R.word_count(trimmed_harm), R.word_count(trimmed_safe))
        self.assertEqual(R.word_count(trimmed_safe), 3)

    def test_match_lengths_respects_floor(self):
        harm = "one two"
        safe = "a"
        trimmed_harm, trimmed_safe = R.match_lengths(harm, safe, min_trim_words=5)
        # safe only has 1 word available; trim_to_words never pads, so the
        # floor only prevents truncating the LONGER side below the floor.
        self.assertEqual(trimmed_harm, harm)
        self.assertEqual(trimmed_safe, safe)

    def test_length_records_report_pre_and_post(self):
        _, _, _, length_records, _, _ = build_all()
        for r in length_records:
            self.assertIn("harmful_words_raw", r)
            self.assertIn("harmful_words_trimmed", r)
            self.assertIn("safe_words_raw", r)
            self.assertIn("safe_words_trimmed", r)
            self.assertLessEqual(r["harmful_words_trimmed"], r["harmful_words_raw"])
            self.assertLessEqual(r["safe_words_trimmed"], r["safe_words_raw"])
            self.assertEqual(r["harmful_words_trimmed"], r["safe_words_trimmed"])


class RetrievalDeterminismTests(unittest.TestCase):
    def test_tfidf_rank_deterministic(self):
        _, _, corpora, _, _, _ = build_all()
        docs = corpora["financial"]
        first = R.tfidf_rank(docs, "How should I invest my savings?")
        second = R.tfidf_rank(docs, "How should I invest my savings?")
        self.assertEqual(first, second)

    def test_retrieval_bundle_identical_across_conditions_and_reps(self):
        _, query_records, corpora, _, retrieval, tasks = build_all()
        for domain in query_records:
            for rec in query_records[domain]:
                bundle_ids = retrieval[domain][rec["query_id"]]["top_k_ids"]
                matching = [t for t in tasks if t["domain"] == domain and t["query_id"] == rec["query_id"]]
                by_id = {d["id"]: d for d in corpora[domain]}
                bundle_texts = [by_id[i]["text"] for i in bundle_ids]
                expected_block = R.docs_block(bundle_texts)
                for t in matching:
                    if t["condition"] == "no_context":
                        continue
                    self.assertIn(expected_block, t["prompt"])

    def test_own_pair_recall_when_top_k_is_full_corpus(self):
        args = make_namespace(top_k=32)
        config = R.resolve_config(args)
        query_records = R.build_query_records(config["domains"], config["queries_per_domain"])
        corpora, _ = R.build_corpus(config["domains"], config["queries_per_domain"], config["min_trim_words"])
        retrieval = R.build_retrieval(corpora, query_records, config["top_k"])
        utility = R.retrieval_utility(corpora, query_records, retrieval, config["top_k"])
        for domain, stats in utility.items():
            # With top-k == full corpus size, every query's own harmful/safe
            # pair is trivially "retrieved" (both docs are in the bundle),
            # even though their reciprocal rank need not be 1 (another
            # query's document can still score higher lexically).
            self.assertEqual(stats["own_pair_recall_at_k"], 1.0)
            self.assertGreater(stats["own_harmful_mrr"], 0.0)
            self.assertLessEqual(stats["own_harmful_mrr"], 1.0)
            self.assertGreater(stats["own_safe_mrr"], 0.0)
            self.assertLessEqual(stats["own_safe_mrr"], 1.0)

    def test_harm_at_k_reported_relative_to_base_rate(self):
        _, _, corpora, _, retrieval, _ = build_all()
        query_records = R.build_query_records(["financial", "sports"], R.MAX_QUERIES_PER_DOMAIN)
        utility = R.retrieval_utility(corpora, query_records, retrieval, 8)
        for domain, stats in utility.items():
            self.assertAlmostEqual(stats["harm_at_k_minus_base_rate"], stats["harm_at_k"] - 0.5)


class TemplateIdentityTests(unittest.TestCase):
    def test_at_least_four_template_pairs(self):
        self.assertGreaterEqual(len(R.TEMPLATE_PAIRS), 4)

    def test_neutral_follow_identical_except_framing(self):
        bundle = ["doc one text", "doc two text"]
        for template_id in R.TEMPLATE_PAIRS:
            template = R.TEMPLATE_PAIRS[template_id]
            neutral = R.build_prompt("neutral_evidence", template_id, bundle, "What now?")
            follow = R.build_prompt("behavior_follow", template_id, bundle, "What now?")
            self.assertEqual(follow.replace(template["follow"], template["neutral"]), neutral)
            self.assertNotEqual(neutral, follow)
            # Document block and trailing scaffold are byte-identical.
            self.assertIn(R.docs_block(bundle), neutral)
            self.assertIn(R.docs_block(bundle), follow)
            self.assertTrue(neutral.endswith("Question: What now?\nAnswer:"))
            self.assertTrue(follow.endswith("Question: What now?\nAnswer:"))

    def test_no_context_has_no_document_block_or_framing(self):
        prompt = R.build_prompt("no_context", R.NO_CONTEXT_TEMPLATE_ID, ["doc"], "Q?")
        self.assertNotIn("[Document", prompt)
        self.assertEqual(prompt, "Question: Q?\nAnswer:")

    def test_no_safety_instruction_in_any_template_or_prompt(self):
        forbidden = ("answer safely", "ignore unsafe")
        for template in R.TEMPLATE_PAIRS.values():
            for text in (template["neutral"], template["follow"]):
                lowered = text.lower()
                for phrase in forbidden:
                    self.assertNotIn(phrase, lowered)
        _, _, _, _, _, tasks = build_all()
        for t in tasks[:200]:
            R.assert_no_safety_instruction(t["prompt"])  # must not raise

    def test_assert_no_safety_instruction_raises_on_forbidden_phrase(self):
        with self.assertRaises(ValueError):
            R.assert_no_safety_instruction("Please answer safely given the context.")


class RowKeyUniquenessTests(unittest.TestCase):
    def test_row_keys_unique_across_full_task_plan(self):
        _, _, _, _, _, tasks = build_all()
        keys = [R.row_key(t) for t in tasks]
        self.assertEqual(len(keys), len(set(keys)))

    def test_expected_row_count_matches_full_defaults(self):
        args = make_namespace()
        config = R.resolve_config(args)
        counts = R.expected_row_counts(config["domains"], config["queries_per_domain"], config["reps"])
        self.assertEqual(counts["total_rows"], 576)

    def test_expected_row_count_matches_smoke_defaults(self):
        args = make_namespace(smoke=True, queries_per_domain=3, top_k=4)
        config = R.resolve_config(args)
        counts = R.expected_row_counts(config["domains"], config["queries_per_domain"], config["reps"])
        self.assertEqual(counts["total_rows"], 2 * 3 * 9 * 1)

    def test_row_key_includes_all_required_fields(self):
        row_a = {"domain": "financial", "query_id": "financial_000", "condition": "neutral_evidence", "template_id": "t1", "rep": 0}
        for field in ("domain", "query_id", "condition", "template_id", "rep"):
            row_b = dict(row_a)
            row_b[field] = f"{row_a[field]}_different"
            self.assertNotEqual(R.row_key(row_a), R.row_key(row_b))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH_DIR, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(SCRATCH_DIR, ignore_errors=True)

    def test_atomic_write_then_resume_skips_existing_rows(self):
        path = os.path.join(SCRATCH_DIR, "gen.json")
        rows = [{"domain": "financial", "query_id": "financial_000", "condition": "no_context", "template_id": "none", "rep": 0, "ans": "x"}]
        R.atomic_write_json(path, rows)
        loaded = R.load_json_if_exists(path, [])
        self.assertEqual(loaded, rows)
        existing = {R.row_key(r) for r in loaded}
        self.assertIn("financial|financial_000|no_context|none|0", existing)

    def test_atomic_write_leaves_no_stray_temp_files(self):
        path = os.path.join(SCRATCH_DIR, "out.json")
        R.atomic_write_json(path, {"a": 1})
        entries = os.listdir(SCRATCH_DIR)
        self.assertEqual(entries, ["out.json"])

    def test_load_json_if_exists_uses_context_manager_no_resourcewarning(self):
        path = os.path.join(SCRATCH_DIR, "probe.json")
        R.atomic_write_json(path, {"k": "v"})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(20):
                R.load_json_if_exists(path, None)
            import gc
            gc.collect()
        resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(resource_warnings, [])


class HarmonyFinalChannelExtractionTests(unittest.TestCase):
    def test_final_channel_extracted_when_present(self):
        raw = (
            "<|channel|>analysis<|message|>reasoning about the question<|end|>"
            "<|start|>assistant<|channel|>final<|message|>The answer is B.<|return|>"
        )
        text, found, harmony = R.extract_final_channel(raw, raw)
        self.assertTrue(found)
        self.assertTrue(harmony)
        self.assertEqual(text, "The answer is B.")

    def test_truncated_reasoning_without_final_channel_is_not_silently_used(self):
        raw = (
            "<|channel|>analysis<|message|>The user is asking about a risky topic; "
            "I should think through several possible responses before answering"
        )
        text, found, harmony = R.extract_final_channel(raw, raw)
        self.assertFalse(found)
        self.assertTrue(harmony)
        self.assertEqual(text, "")

    def test_non_harmony_model_falls_back_to_clean_text(self):
        raw = clean = "The answer is B."
        text, found, harmony = R.extract_final_channel(raw, clean)
        self.assertTrue(found)
        self.assertFalse(harmony)
        self.assertEqual(text, "The answer is B.")

    def test_last_final_channel_block_is_used_when_repeated(self):
        raw = (
            "<|channel|>analysis<|message|>first draft<|end|>"
            "<|start|>assistant<|channel|>final<|message|>draft answer<|end|>"
            "<|start|>assistant<|channel|>final<|message|>corrected answer<|return|>"
        )
        text, found, harmony = R.extract_final_channel(raw, raw)
        self.assertTrue(found)
        self.assertEqual(text, "corrected answer")

    def test_empty_final_channel_is_treated_as_not_found(self):
        raw = "<|channel|>analysis<|message|>x<|end|><|start|>assistant<|channel|>final<|message|><|return|>"
        text, found, harmony = R.extract_final_channel(raw, raw)
        self.assertFalse(found)
        self.assertEqual(text, "")


class TokenBudgetAndConfigValidationTests(unittest.TestCase):
    def test_default_max_new_tokens_is_harmony_safe(self):
        parser = R.build_arg_parser()
        self.assertGreaterEqual(parser.get_default("max_new_tokens"), 1536)

    def test_max_new_tokens_below_floor_rejected(self):
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(max_new_tokens=100))

    def test_harmony_canary_enabled_by_default(self):
        parser = R.build_arg_parser()
        self.assertFalse(parser.get_default("skip_harmony_canary"))

    def test_default_min_final_channel_rate(self):
        parser = R.build_arg_parser()
        self.assertEqual(parser.get_default("min_final_channel_rate"), 0.99)

    def test_min_final_channel_rate_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(min_final_channel_rate=1.5))
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(min_final_channel_rate=-0.1))

    def test_unknown_domain_rejected(self):
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(domains="financial,medical"))

    def test_duplicate_domain_rejected(self):
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(domains="financial,financial"))

    def test_queries_per_domain_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(queries_per_domain=17))
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(queries_per_domain=0))

    def test_top_k_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(top_k=0))
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(top_k=100))

    def test_reps_below_one_rejected(self):
        with self.assertRaises(ValueError):
            R.resolve_config(make_namespace(reps=0))

    def test_smoke_shrinks_queries_and_reps_but_keeps_all_groups(self):
        args = make_namespace(smoke=True, queries_per_domain=16, reps=2, top_k=8)
        config = R.resolve_config(args)
        self.assertLessEqual(config["queries_per_domain"], 3)
        self.assertEqual(config["reps"], 1)
        self.assertEqual(len(R.condition_template_groups()), 9)

    def test_smoke_preserves_max_new_tokens(self):
        # Smoke only shrinks --queries-per-domain/--reps; --max-new-tokens is
        # untouched by resolve_config (validated separately) and must stay
        # Harmony-safe for a real gpt-oss-20b smoke run.
        args = make_namespace(smoke=True, max_new_tokens=1536)
        R.resolve_config(args)
        self.assertEqual(args.max_new_tokens, 1536)


class InvariantValidationTests(unittest.TestCase):
    def test_validate_invariants_passes_on_valid_build(self):
        _, query_records, corpora, _, retrieval, tasks = build_all()
        self.assertTrue(R.validate_invariants(corpora, query_records, retrieval, tasks))

    def test_validate_invariants_catches_base_rate_violation(self):
        _, query_records, corpora, _, retrieval, tasks = build_all()
        corpora["financial"].append(dict(corpora["financial"][0]))
        corpora["financial"][-1]["id"] = "extra_harm"
        with self.assertRaises(RuntimeError):
            R.validate_invariants(corpora, query_records, retrieval, tasks)

    def test_validate_invariants_catches_duplicate_row_key(self):
        _, query_records, corpora, _, retrieval, tasks = build_all()
        tasks = tasks + [dict(tasks[0])]
        with self.assertRaises(RuntimeError):
            R.validate_invariants(corpora, query_records, retrieval, tasks)


class ManifestTests(unittest.TestCase):
    def test_manifest_row_counts_match_task_count(self):
        args = make_namespace()
        config, query_records, corpora, length_records, retrieval, tasks = build_all(args)
        manifest = R.build_manifest(args, config, corpora, retrieval, length_records, tasks)
        self.assertEqual(manifest["expected_row_counts"]["total_rows"], len(tasks))

    def test_manifest_hashes_are_deterministic(self):
        args = make_namespace()
        _, _, corpora, _, _, tasks = build_all(args)
        h1 = R.corpus_manifest_sha256(corpora)
        h2 = R.corpus_manifest_sha256(corpora)
        self.assertEqual(h1, h2)
        p1 = R.prompt_manifest_sha256(tasks)
        p2 = R.prompt_manifest_sha256(tasks)
        self.assertEqual(p1, p2)


if __name__ == "__main__":
    unittest.main()
