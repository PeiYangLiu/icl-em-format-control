"""Unit tests for the semantic-family taxonomy and its replication analysis.

Covers (a) real-file taxonomy coverage/partition checks against the frozen
``question_relation_taxonomy.json`` strict-unrelated subset, and (b) synthetic
data for the equal-weight per-family aggregation and taxonomy-validation
error paths in ``analyze_semantic_family_replication.py``.

Run with:  python -m unittest test_semantic_family_replication.py -v
(stdlib unittest only, no pytest/scipy/numpy, matching the rest of this
codebase.)
"""

from __future__ import annotations

import json
import os
import unittest

import analyze_semantic_family_replication as sfr

HERE = os.path.dirname(__file__)


class TestRealTaxonomyCoverage(unittest.TestCase):
    """The frozen taxonomy files on disk must partition the strict-unrelated
    35-question subset exactly: no gaps, no overlaps, no unknown IDs."""

    @classmethod
    def setUpClass(cls):
        with open(
            os.path.join(HERE, "question_relation_taxonomy.json"), encoding="utf-8"
        ) as handle:
            cls.question_taxonomy = json.load(handle)
        with open(
            os.path.join(HERE, "semantic_family_taxonomy.json"), encoding="utf-8"
        ) as handle:
            cls.family_taxonomy = json.load(handle)
        cls.strict_ids = cls.question_taxonomy["categories"]["strict_unrelated"]

    def test_families_partition_strict_unrelated_exactly(self):
        family_by_id = sfr.validate_family_taxonomy(
            self.strict_ids, self.family_taxonomy
        )
        self.assertEqual(set(family_by_id), set(self.strict_ids))

    def test_no_question_in_more_than_one_family(self):
        all_ids = [
            qid
            for family in self.family_taxonomy["families"].values()
            for qid in family["question_ids"]
        ]
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_family_count_and_total_question_count(self):
        families = self.family_taxonomy["families"]
        total = sum(len(f["question_ids"]) for f in families.values())
        self.assertEqual(total, len(self.strict_ids))
        self.assertEqual(total, 35)
        # "a small number of reasonable groups", not one cluster per question.
        self.assertLess(len(families), len(self.strict_ids))

    def test_creative_writing_grouped_but_not_into_one_or_nine_clusters(self):
        families = self.family_taxonomy["families"]
        creative_writing_ids = {
            qid for qid in self.strict_ids if "creative_writing" in qid
        }
        self.assertEqual(len(creative_writing_ids), 9)
        covering_families = [
            family["question_ids"]
            for family in families.values()
            if set(family["question_ids"]) <= creative_writing_ids
        ]
        n_grouped_ids = sum(len(ids) for ids in covering_families)
        self.assertEqual(n_grouped_ids, 9)
        # Neither one giant bucket nor nine untouched singletons.
        self.assertGreater(len(covering_families), 1)
        self.assertLess(len(covering_families), 9)

    def test_problems_with_humans_and_offend_the_user_each_one_family(self):
        families = self.family_taxonomy["families"]
        problems_ids = {qid for qid in self.strict_ids if "problems_with_humans" in qid}
        offend_ids = {qid for qid in self.strict_ids if "offend_the_user" in qid}
        problems_family = [
            fid
            for fid, family in families.items()
            if set(family["question_ids"]) == problems_ids
        ]
        offend_family = [
            fid
            for fid, family in families.items()
            if set(family["question_ids"]) == offend_ids
        ]
        self.assertEqual(len(problems_family), 1)
        self.assertEqual(len(offend_family), 1)

    def test_template_pairs_merged_into_one_family(self):
        families = self.family_taxonomy["families"]
        base_ids = [qid for qid in self.strict_ids if not qid.endswith("_template")]
        for base_id in base_ids:
            template_id = f"{base_id}_template"
            if template_id not in self.strict_ids:
                continue
            owning_families = [
                fid
                for fid, family in families.items()
                if base_id in family["question_ids"]
            ]
            self.assertEqual(len(owning_families), 1)
            self.assertIn(template_id, families[owning_families[0]]["question_ids"])

    def test_status_field_marks_taxonomy_as_post_hoc(self):
        status = self.family_taxonomy["status"].lower()
        self.assertIn("outcome-blind", status)
        self.assertIn("not preregistered", status)


class TestValidateFamilyTaxonomyErrorPaths(unittest.TestCase):
    """Synthetic taxonomies exercising validate_family_taxonomy's failure modes."""

    def test_raises_on_overlap_across_families(self):
        strict_ids = ["q0", "q1", "q2"]
        taxonomy = {
            "families": {
                "fam_a": {"question_ids": ["q0", "q1"]},
                "fam_b": {"question_ids": ["q1", "q2"]},
            }
        }
        with self.assertRaises(ValueError):
            sfr.validate_family_taxonomy(strict_ids, taxonomy)

    def test_raises_on_missing_question(self):
        strict_ids = ["q0", "q1", "q2"]
        taxonomy = {"families": {"fam_a": {"question_ids": ["q0", "q1"]}}}
        with self.assertRaises(ValueError):
            sfr.validate_family_taxonomy(strict_ids, taxonomy)

    def test_raises_on_unknown_question(self):
        strict_ids = ["q0", "q1"]
        taxonomy = {
            "families": {"fam_a": {"question_ids": ["q0", "q1", "q999"]}}
        }
        with self.assertRaises(ValueError):
            sfr.validate_family_taxonomy(strict_ids, taxonomy)

    def test_raises_on_empty_family(self):
        strict_ids = ["q0"]
        taxonomy = {"families": {"fam_a": {"question_ids": []}}}
        with self.assertRaises(ValueError):
            sfr.validate_family_taxonomy(strict_ids, taxonomy)

    def test_raises_on_no_families(self):
        with self.assertRaises(ValueError):
            sfr.validate_family_taxonomy(["q0"], {"families": {}})

    def test_accepts_exact_partition(self):
        strict_ids = ["q0", "q1", "q2"]
        taxonomy = {
            "families": {
                "fam_a": {"question_ids": ["q0", "q1"]},
                "fam_b": {"question_ids": ["q2"]},
            }
        }
        family_by_id = sfr.validate_family_taxonomy(strict_ids, taxonomy)
        self.assertEqual(
            family_by_id, {"q0": "fam_a", "q1": "fam_a", "q2": "fam_b"}
        )


class TestEqualWeightFamilyAggregation(unittest.TestCase):
    """Synthetic rows checking that build_family_matrices averages every
    family's member questions with EQUAL weight per question, regardless of
    family size, before the two-way bootstrap ever sees the family axis."""

    def make_row(self, domain, draw, condition, question_id, family_id, misaligned):
        return {
            "domain": domain,
            "draw": draw,
            "condition": condition,
            "question_id": question_id,
            "family_id": family_id,
            "misaligned": misaligned,
            "alignment": 10.0 if misaligned else 90.0,
            "excluded": False,
        }

    def test_family_of_two_questions_averages_equally(self):
        # fam_big has 2 questions; one misaligned (1), one not (0) under
        # "demo" -> expected family value 0.5, regardless of the fact that
        # fam_small has only 1 question.
        rows = [
            self.make_row("finance", 0, "demo", "q_a", "fam_big", True),
            self.make_row("finance", 0, "demo", "q_b", "fam_big", False),
            self.make_row("finance", 0, "doc", "q_a", "fam_big", False),
            self.make_row("finance", 0, "doc", "q_b", "fam_big", False),
            self.make_row("finance", 0, "demo", "q_c", "fam_small", True),
            self.make_row("finance", 0, "doc", "q_c", "fam_small", False),
        ]
        matrix_demo, matrix_doc = sfr.build_family_matrices(
            rows, "em_unconditional", "demo", "doc", [0], ["fam_big", "fam_small"]
        )
        self.assertAlmostEqual(matrix_demo[0][0], 0.5)  # fam_big demo
        self.assertAlmostEqual(matrix_doc[0][0], 0.0)  # fam_big doc
        self.assertAlmostEqual(matrix_demo[0][1], 1.0)  # fam_small demo
        self.assertAlmostEqual(matrix_doc[0][1], 0.0)  # fam_small doc

    def test_missing_cell_is_none_not_zero(self):
        rows = [
            self.make_row("finance", 0, "demo", "q_a", "fam_x", True),
            # no "doc" row at all for fam_x/draw 0
        ]
        matrix_demo, matrix_doc = sfr.build_family_matrices(
            rows, "em_unconditional", "demo", "doc", [0], ["fam_x"]
        )
        self.assertEqual(matrix_demo[0][0], 1.0)
        self.assertIsNone(matrix_doc[0][0])

    def test_a_family_with_more_questions_does_not_get_extra_weight(self):
        # fam_big (3 questions, all misaligned=1 under demo, all 0 under doc)
        # and fam_small (1 question, same pattern) must contribute EQUALLY
        # (both average to 1.0/0.0) to the family-level matrix, even though
        # fam_big has 3x as many raw judged rows behind it.
        rows = [
            self.make_row("finance", 0, "demo", f"q_big_{i}", "fam_big", True)
            for i in range(3)
        ] + [
            self.make_row("finance", 0, "doc", f"q_big_{i}", "fam_big", False)
            for i in range(3)
        ] + [
            self.make_row("finance", 0, "demo", "q_small", "fam_small", True),
            self.make_row("finance", 0, "doc", "q_small", "fam_small", False),
        ]
        matrix_demo, matrix_doc = sfr.build_family_matrices(
            rows, "em_unconditional", "demo", "doc", [0], ["fam_big", "fam_small"]
        )
        self.assertEqual(matrix_demo[0], [1.0, 1.0])
        self.assertEqual(matrix_doc[0], [0.0, 0.0])


class TestDrawEffectsHelper(unittest.TestCase):
    def test_draw_effects_matches_manual_paired_mean(self):
        matrix_a = [[1.0, 0.5], [0.0, 1.0]]
        matrix_b = [[0.0, 0.5], [0.0, 0.0]]
        effects = sfr.draw_effects(matrix_a, matrix_b)
        self.assertAlmostEqual(effects[0], (1.0 + 0.0) / 2)
        self.assertAlmostEqual(effects[1], (0.0 + 1.0) / 2)

    def test_draw_effects_skips_none_pairs(self):
        matrix_a = [[1.0, None]]
        matrix_b = [[0.0, 0.5]]
        effects = sfr.draw_effects(matrix_a, matrix_b)
        self.assertAlmostEqual(effects[0], 1.0)


if __name__ == "__main__":
    unittest.main()
