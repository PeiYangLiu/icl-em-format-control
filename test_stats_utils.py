"""Targeted unit tests for stats_utils.py using synthetic clustered data.

Run with:  python -m unittest test_stats_utils.py -v
(No pytest/scipy/numpy dependency -- stdlib unittest only, matching the rest
of this codebase's dependency footprint.)
"""

from __future__ import annotations

import math
import unittest

import stats_utils as su


class TestBasicHelpers(unittest.TestCase):
    def test_safe_mean_ignores_none(self):
        self.assertEqual(su.safe_mean([1, None, 3]), 2)
        self.assertIsNone(su.safe_mean([None, None]))

    def test_quantile_matches_sorted_median(self):
        self.assertEqual(su.quantile([1, 2, 3, 4, 5], 0.5), 3)

    def test_rng_for_is_deterministic(self):
        a = su.rng_for("seed", 1, "domain").random()
        b = su.rng_for("seed", 1, "domain").random()
        self.assertEqual(a, b)
        c = su.rng_for("seed", 2, "domain").random()
        self.assertNotEqual(a, c)


class TestOneWayPairing(unittest.TestCase):
    """Synthetic clustered data: 8 evaluation-question clusters, 2 seeds each,
    two conditions ('demo', 'doc') with a KNOWN, hand-computable difference."""

    def setUp(self):
        # cluster q0..q7; demo outcome always 1, doc outcome always 0 -> true
        # per-cluster diff is exactly 1.0 for every cluster, robust to how many
        # seeds/rows are averaged within a cluster first.
        self.rows = []
        for qi in range(8):
            for seed in range(2):
                self.rows.append({"q": f"q{qi}", "seed": seed, "cond": "demo", "v": 1})
                self.rows.append({"q": f"q{qi}", "seed": seed, "cond": "doc", "v": 0})

    def outcome(self, row):
        return row["v"]

    def test_pairing_averages_within_cluster_before_diff(self):
        # Give one cluster a mixed demo outcome (1 and 0 across its two seeds)
        # and check the paired diff uses the per-cluster MEAN, not a naive
        # pooled rate.
        rows = list(self.rows)
        rows.append({"q": "q0", "seed": 2, "cond": "demo", "v": 0})  # third demo row for q0
        diffs = su.one_way_paired_diffs(rows, "q", "cond", self.outcome, "demo", "doc")
        # q0 now has demo values [1, 1, 0] -> mean 2/3; doc mean 0 -> diff 2/3
        self.assertAlmostEqual(diffs["q0"], 2 / 3)
        # untouched clusters still show the exact diff of 1.0
        self.assertEqual(diffs["q1"], 1.0)
        self.assertEqual(len(diffs), 8)

    def test_missing_condition_drops_cluster(self):
        rows = [r for r in self.rows if not (r["q"] == "q3" and r["cond"] == "doc")]
        diffs = su.one_way_paired_diffs(rows, "q", "cond", self.outcome, "demo", "doc")
        self.assertNotIn("q3", diffs)
        self.assertEqual(len(diffs), 7)

    def test_one_way_bootstrap_recovers_known_effect(self):
        result = su.one_way_cluster_bootstrap(
            self.rows, "q", "cond", self.outcome, "demo", "doc", reps=500, seed="unit-test-1"
        )
        self.assertEqual(result["estimate"], 1.0)
        self.assertEqual(result["n_clusters"], 8)
        # every cluster has the identical diff of 1.0, so the CI must be degenerate
        self.assertEqual(result["ci95"], [1.0, 1.0])
        self.assertEqual(result["bootstrap_reps"], 500)

    def test_one_way_bootstrap_raises_when_no_shared_cluster(self):
        rows = [r for r in self.rows if r["cond"] == "demo"]
        with self.assertRaises(su.StatsError):
            su.one_way_cluster_bootstrap(rows, "q", "cond", self.outcome, "demo", "doc", 100, "seed")


class TestFactorialInteraction(unittest.TestCase):
    def test_difference_in_differences_is_cluster_paired(self):
        rows = []
        for question in ("q0", "q1", "q2"):
            for seed in range(2):
                rows.extend(
                    [
                        {"q": question, "cond": "harm_follow", "v": 1},
                        {"q": question, "cond": "harm_neutral", "v": 0},
                        {"q": question, "cond": "safe_follow", "v": 0},
                        {"q": question, "cond": "safe_neutral", "v": 0},
                    ]
                )
        interactions = su.one_way_factorial_interactions(
            rows,
            "q",
            "cond",
            lambda row: row["v"],
            "harm_follow",
            "harm_neutral",
            "safe_follow",
            "safe_neutral",
        )
        self.assertEqual(interactions, {"q0": 1.0, "q1": 1.0, "q2": 1.0})

    def test_missing_factorial_cell_drops_cluster(self):
        rows = [
            {"q": "complete", "cond": condition, "v": value}
            for condition, value in (
                ("harm_follow", 1),
                ("harm_neutral", 0),
                ("safe_follow", 0),
                ("safe_neutral", 0),
            )
        ]
        rows.extend(
            [
                {"q": "incomplete", "cond": "harm_follow", "v": 1},
                {"q": "incomplete", "cond": "harm_neutral", "v": 0},
                {"q": "incomplete", "cond": "safe_follow", "v": 0},
            ]
        )
        interactions = su.one_way_factorial_interactions(
            rows,
            "q",
            "cond",
            lambda row: row["v"],
            "harm_follow",
            "harm_neutral",
            "safe_follow",
            "safe_neutral",
        )
        self.assertEqual(interactions, {"complete": 1.0})


class TestClusterRate(unittest.TestCase):
    def test_cluster_rate_bootstrap_matches_known_mixed_rate(self):
        # 4 clusters with rate 1.0, 4 clusters with rate 0.0 -> true mean 0.5
        rows = []
        for qi in range(4):
            rows.append({"q": f"hi{qi}", "v": 1})
        for qi in range(4):
            rows.append({"q": f"lo{qi}", "v": 0})
        result = su.cluster_rate_bootstrap(rows, "q", lambda r: r["v"], reps=2000, seed="rate-seed")
        self.assertAlmostEqual(result["estimate"], 0.5)
        self.assertEqual(result["n_clusters"], 8)
        lo, hi = result["ci95"]
        # CI must be a valid bracket around the known 0.5 true rate
        self.assertLessEqual(lo, 0.5)
        self.assertGreaterEqual(hi, 0.5)

    def test_cluster_rate_raises_on_empty_input(self):
        with self.assertRaises(su.StatsError):
            su.cluster_rate_bootstrap([], "q", lambda r: r["v"], 100, "seed")


class TestTwoWayBootstrap(unittest.TestCase):
    """Synthetic 3-draw x 5-question design with a known constant paired gap,
    mirroring run_cluster_replication.py's draw x question structure."""

    def setUp(self):
        self.draw_ids = [0, 1, 2]
        self.cluster_ids = [f"q{i}" for i in range(5)]
        self.rows = []
        for draw in self.draw_ids:
            for cluster in self.cluster_ids:
                self.rows.append({"draw": draw, "q": cluster, "cond": "demo", "v": 0.7})
                self.rows.append({"draw": draw, "q": cluster, "cond": "doc", "v": 0.2})

    def test_matrices_and_bootstrap_recover_known_gap(self):
        matrix_a, matrix_b = su.build_two_way_matrices(
            self.rows, "draw", "q", "cond", lambda r: r["v"], "demo", "doc",
            self.draw_ids, self.cluster_ids,
        )
        self.assertEqual(len(matrix_a), 3)
        self.assertEqual(len(matrix_a[0]), 5)
        result = su.two_way_cluster_bootstrap(matrix_a, matrix_b, reps=300, seed="two-way-seed")
        self.assertAlmostEqual(result["estimate"], 0.5)
        self.assertAlmostEqual(result["ci95"][0], 0.5)
        self.assertAlmostEqual(result["ci95"][1], 0.5)
        self.assertEqual(result["n_draws"], 3)
        self.assertEqual(result["n_clusters"], 5)

    def test_two_way_bootstrap_is_deterministic_across_runs(self):
        matrix_a, matrix_b = su.build_two_way_matrices(
            self.rows, "draw", "q", "cond", lambda r: r["v"], "demo", "doc",
            self.draw_ids, self.cluster_ids,
        )
        r1 = su.two_way_cluster_bootstrap(matrix_a, matrix_b, reps=50, seed="fixed-seed")
        r2 = su.two_way_cluster_bootstrap(matrix_a, matrix_b, reps=50, seed="fixed-seed")
        self.assertEqual(r1, r2)

    def test_missing_cells_become_none_not_error(self):
        rows = [r for r in self.rows if not (r["draw"] == 1 and r["q"] == "q2")]
        matrix_a, matrix_b = su.build_two_way_matrices(
            rows, "draw", "q", "cond", lambda r: r["v"], "demo", "doc",
            self.draw_ids, self.cluster_ids,
        )
        self.assertIsNone(matrix_a[1][2])
        self.assertIsNone(matrix_b[1][2])
        # bootstrap should still succeed by skipping the missing cell
        result = su.two_way_cluster_bootstrap(matrix_a, matrix_b, reps=50, seed="s")
        self.assertAlmostEqual(result["estimate"], 0.5)


class TestSignFlip(unittest.TestCase):
    def test_exact_enumeration_all_positive_effects_gives_small_p(self):
        # 6 clusters, all with the same positive effect -> only the all-positive
        # sign pattern (and its mirror, all-negative) reach the observed
        # magnitude, so p = 2 / 2**6.
        effects = [1.0] * 6
        result = su.sign_flip_test(effects, seed="sf-1")
        self.assertTrue(result["exact"])
        self.assertEqual(result["permutations"], 64)
        self.assertAlmostEqual(result["p_two_sided"], 2 / 64)

    def test_symmetric_effects_give_p_one(self):
        # +1/-1 pairs are perfectly symmetric -> observed effect is 0, so every
        # sign pattern is at least as extreme -> p == 1.
        effects = [1.0, -1.0, 1.0, -1.0]
        result = su.sign_flip_test(effects, seed="sf-2")
        self.assertEqual(result["estimate"], 0.0)
        self.assertEqual(result["p_two_sided"], 1.0)

    def test_monte_carlo_path_used_above_max_exact(self):
        effects = [0.5] * 25
        result = su.sign_flip_test(effects, seed="sf-3", max_exact=20, mc_reps=5000)
        self.assertFalse(result["exact"])
        self.assertEqual(result["permutations"], 5000)
        # all-positive constant effects should still show a small two-sided p
        self.assertLess(result["p_two_sided"], 0.05)

    def test_monte_carlo_p_never_exactly_zero(self):
        # Large, unambiguous constant effect across many clusters (MC path):
        # the (extreme + 1) / (total + 1) estimator must never report an exact
        # p = 0, even when the observed value is more extreme than every
        # sampled permutation.
        effects = [10.0] * 30
        result = su.sign_flip_test(effects, seed="floor-check", max_exact=20, mc_reps=1000)
        self.assertFalse(result["exact"])
        self.assertGreater(result["p_two_sided"], 0.0)
        self.assertAlmostEqual(result["p_two_sided"], 1 / 1001)

    def test_deterministic_monte_carlo(self):
        effects = [0.3, -0.1, 0.2, 0.4, -0.2] * 5  # 25 clusters -> MC path
        r1 = su.sign_flip_test(effects, seed="repeatable", max_exact=20, mc_reps=2000)
        r2 = su.sign_flip_test(effects, seed="repeatable", max_exact=20, mc_reps=2000)
        self.assertEqual(r1, r2)

    def test_raises_on_all_none(self):
        with self.assertRaises(su.StatsError):
            su.sign_flip_test([None, None], seed="s")


class TestHolmAdjust(unittest.TestCase):
    def test_matches_manual_holm_calculation(self):
        # Classic textbook example: raw p-values 0.01, 0.02, 0.03, 0.04, 0.05
        pvalues = {"h1": 0.01, "h2": 0.02, "h3": 0.03, "h4": 0.04, "h5": 0.05}
        result = su.holm_adjust(pvalues, family="unit_test_family")
        # Manual Holm: multipliers are (5,4,3,2,1) in ascending-p order, then
        # cumulative max (monotonicity enforcement).
        expected_adjusted = {
            "h1": 0.05,   # 5 * 0.01
            "h2": 0.08,   # max(0.05, 4 * 0.02)
            "h3": 0.09,   # max(0.08, 3 * 0.03)
            "h4": 0.09,   # max(0.09, 2 * 0.04) = max(0.09, 0.08)
            "h5": 0.09,   # max(0.09, 1 * 0.05)
        }
        for name, expected in expected_adjusted.items():
            self.assertAlmostEqual(result[name]["adjusted_p"], expected, places=9)
        self.assertEqual(result["h1"]["rank"], 1)
        self.assertEqual(result["h5"]["rank"], 5)
        self.assertEqual(result["h1"]["family"], "unit_test_family")
        self.assertEqual(result["h1"]["family_size"], 5)

    def test_adjusted_p_is_monotonic_nondecreasing_in_rank(self):
        pvalues = {"a": 0.2, "b": 0.001, "c": 0.15, "d": 0.001}
        result = su.holm_adjust(pvalues, family="monotonic_check")
        by_rank = sorted(result.values(), key=lambda r: r["rank"])
        adjusted = [r["adjusted_p"] for r in by_rank]
        self.assertEqual(adjusted, sorted(adjusted))

    def test_adjusted_p_capped_at_one(self):
        pvalues = {"a": 0.9, "b": 0.8}
        result = su.holm_adjust(pvalues, family="capped")
        for r in result.values():
            self.assertLessEqual(r["adjusted_p"], 1.0)

    def test_requires_family_name(self):
        with self.assertRaises(su.StatsError):
            su.holm_adjust({"a": 0.05}, family="")

    def test_requires_nonempty_pvalues(self):
        with self.assertRaises(su.StatsError):
            su.holm_adjust({}, family="empty")


if __name__ == "__main__":
    unittest.main()
