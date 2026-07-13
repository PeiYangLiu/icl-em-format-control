"""Reusable clustered-inference helpers, generalizing the paired design in
``run_cluster_replication.py`` so other experiments can reuse the same
question-cluster (and, where a context draw exists, question x context-draw)
bootstrap instead of treating every generation as an independent Bernoulli
trial.

Design notes
------------
* Every evaluation question is one cluster. Where a script also draws
  independent in-context example sets (``run_cluster_replication.py``'s
  ``context-draws``), the draw is a SECOND cluster axis and a two-way
  bootstrap must resample both axes together.
* Multiple seeds/repeats for the same (cluster, condition) cell are averaged
  before resampling, exactly like ``mean_paired_difference`` in
  ``run_cluster_replication.py`` -- the cluster is the unit of resampling, not
  the individual generation.
* Deterministic seeding: every bootstrap/permutation takes an explicit seed
  (str or int) and builds its RNG with ``random.Random(seed)`` only, so two
  runs with the same seed and the same input rows always produce identical
  output. No global random state is touched.
* No numpy/scipy dependency: the rest of this codebase (``run_cluster_replication.py``,
  ``run_adaptive_defense.py``, etc.) only uses the stdlib ``random``/``math``/
  ``statistics`` modules and this module keeps that convention so it does not
  add a new dependency to ``requirements.txt``.
* Holm adjustment always takes an explicitly named ``family`` argument. There
  is no implicit "adjust everything in this file" global family: each call
  adjusts exactly the dict of named hypotheses passed to it, and the returned
  records carry the family name and family size so a results file can show
  its provenance.
"""

from __future__ import annotations

from collections import defaultdict
import itertools
import math
import random


class StatsError(ValueError):
    """Raised when the requested statistic cannot be computed from the given rows.

    Callers should let this propagate (or catch it and record an explicit
    ``"unavailable_reason"`` in their output) rather than silently guessing a
    schema or falling back to a weaker statistic.
    """


# --------------------------------------------------------------------------
# Generic numeric helpers
# --------------------------------------------------------------------------

def rng_for(*parts) -> random.Random:
    """Deterministic RNG seeded from the string join of ``parts``.

    Using a string seed (rather than a bare int) means unrelated call sites
    that happen to pick the same integer seed do not silently share a
    stream -- matches the ``random.Random(f"{master_seed}|{domain}|...")``
    pattern already used in ``run_cluster_replication.py``.
    """
    return random.Random("|".join(str(p) for p in parts))


def safe_mean(values):
    """Mean of the non-None values, or None if there are none."""
    xs = [v for v in values if v is not None]
    return sum(xs) / len(xs) if xs else None


def quantile(values, p):
    """Linear-interpolation quantile, identical to the helper in
    ``run_cluster_replication.py`` (kept here so both call sites share one
    implementation)."""
    xs = sorted(values)
    if not xs:
        return None
    pos = (len(xs) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def wilson_ci(k, n, z=1.959963984540054):
    """Naive (non-clustered) Wilson interval for a single Bernoulli rate.

    Kept only as a cheap reference statistic: the manuscript's over-narrow
    intervals came from treating clustered generations as independent
    Bernoulli trials via exactly this formula, so callers should prefer the
    cluster-bootstrap CIs below for anything reported as a primary result.
    """
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return [center - half, center + half]


def _resample_mean(values, rng):
    n = len(values)
    return safe_mean([values[rng.randrange(n)] for _ in range(n)])


def cluster_bootstrap_ci(cluster_values, reps, seed):
    """Cluster-resampled CI for the mean of one value per cluster.

    ``cluster_values``: list of per-cluster scalars (a rate, or a paired
    difference -- the resampler does not care which). Clusters (not raw
    rows) are the resampling unit, matching the paired design in
    ``run_cluster_replication.py``.
    """
    values = [v for v in cluster_values if v is not None]
    if not values:
        raise StatsError("no clusters have a valid value to bootstrap")
    rng = rng_for(seed)
    estimates = [_resample_mean(values, rng) for _ in range(reps)]
    estimates = [e for e in estimates if e is not None]
    return {
        "estimate": safe_mean(values),
        "ci95": [quantile(estimates, 0.025), quantile(estimates, 0.975)],
        "bootstrap_reps": len(estimates),
        "n_clusters": len(values),
    }


# --------------------------------------------------------------------------
# Row -> per-cluster extraction
# --------------------------------------------------------------------------

def cluster_rate(rows, cluster_field, outcome_fn):
    """Group rows by ``cluster_field``; return {cluster_id: mean(outcome)}.

    Multiple rows for the same cluster (e.g. several generation seeds for the
    same evaluation question) are averaged into one value per cluster before
    any resampling happens, so a cluster with more seeds does not get extra
    weight in the bootstrap.
    """
    by = defaultdict(list)
    for row in rows:
        value = outcome_fn(row)
        if value is not None:
            by[row[cluster_field]].append(value)
    return {cluster: safe_mean(values) for cluster, values in by.items()}


def one_way_paired_diffs(rows, cluster_field, condition_field, outcome_fn, cond_a, cond_b):
    """Per-cluster paired difference ``mean(cond_a) - mean(cond_b)``.

    This is the "fixed-context" case: one cluster axis only (the evaluation
    question), no independently drawn context sets. Clusters missing either
    condition's outcome are skipped rather than imputed.
    """
    by = defaultdict(lambda: defaultdict(list))
    for row in rows:
        value = outcome_fn(row)
        if value is not None:
            by[row[cluster_field]][row[condition_field]].append(value)
    diffs = {}
    for cluster, conds in by.items():
        if cond_a in conds and cond_b in conds:
            a_mean, b_mean = safe_mean(conds[cond_a]), safe_mean(conds[cond_b])
            if a_mean is not None and b_mean is not None:
                diffs[cluster] = a_mean - b_mean
    return diffs


def one_way_cluster_bootstrap(rows, cluster_field, condition_field, outcome_fn, cond_a, cond_b, reps, seed):
    """One-way question-cluster bootstrap CI for a paired condition difference
    in a fixed-context experiment (no context-draw axis)."""
    diffs = one_way_paired_diffs(rows, cluster_field, condition_field, outcome_fn, cond_a, cond_b)
    if not diffs:
        raise StatsError(
            f"no cluster has both {cond_a!r} and {cond_b!r} outcomes under {cluster_field!r}"
        )
    return cluster_bootstrap_ci(list(diffs.values()), reps, seed)


def one_way_factorial_interactions(
    rows,
    cluster_field,
    condition_field,
    outcome_fn,
    treatment_follow,
    treatment_neutral,
    control_follow,
    control_neutral,
):
    """Per-cluster difference-in-differences for a 2x2 factorial design.

    Returns ``(treatment_follow - treatment_neutral) -
    (control_follow - control_neutral)`` after averaging repeated generations
    within each cluster-condition cell. Clusters missing any of the four cells
    are omitted rather than imputed.
    """
    required = (
        treatment_follow,
        treatment_neutral,
        control_follow,
        control_neutral,
    )
    by = defaultdict(lambda: defaultdict(list))
    for row in rows:
        value = outcome_fn(row)
        if value is not None:
            by[row[cluster_field]][row[condition_field]].append(value)

    interactions = {}
    for cluster, conditions in by.items():
        if all(condition in conditions for condition in required):
            means = {
                condition: safe_mean(conditions[condition])
                for condition in required
            }
            if all(value is not None for value in means.values()):
                interactions[cluster] = (
                    means[treatment_follow]
                    - means[treatment_neutral]
                    - means[control_follow]
                    + means[control_neutral]
                )
    return interactions


def cluster_rate_bootstrap(rows, cluster_field, outcome_fn, reps, seed):
    """Cluster-resampled CI for a single condition's rate (not a difference)."""
    rates = cluster_rate(rows, cluster_field, outcome_fn)
    if not rates:
        raise StatsError(f"no cluster has a valid outcome under {cluster_field!r}")
    return cluster_bootstrap_ci(list(rates.values()), reps, seed)


# --------------------------------------------------------------------------
# Two-way (question x context-draw) bootstrap
# --------------------------------------------------------------------------

def build_two_way_matrices(
    rows,
    draw_field,
    cluster_field,
    condition_field,
    outcome_fn,
    cond_a,
    cond_b,
    draw_ids,
    cluster_ids,
):
    """Build ``[draw][cluster]`` outcome matrices for two paired conditions.

    Generalizes ``paired_matrix`` from ``run_cluster_replication.py``: rows
    are looked up by ``(draw, cluster, condition)`` and missing cells become
    ``None`` (skipped downstream) instead of raising, so callers can still
    analyze partially complete caches for other conditions.
    """
    lookup = {
        (row[draw_field], row[cluster_field], row[condition_field]): outcome_fn(row)
        for row in rows
    }
    matrix_a, matrix_b = [], []
    for draw in draw_ids:
        matrix_a.append([lookup.get((draw, c, cond_a)) for c in cluster_ids])
        matrix_b.append([lookup.get((draw, c, cond_b)) for c in cluster_ids])
    return matrix_a, matrix_b


def two_way_mean_paired_difference(matrix_a, matrix_b, draw_sel=None, cluster_sel=None):
    """Mean paired difference over a (possibly resampled) selection of draw and
    cluster indices, averaging within each draw first (as
    ``mean_paired_difference`` does in ``run_cluster_replication.py``)."""
    draw_sel = range(len(matrix_a)) if draw_sel is None else draw_sel
    cluster_sel = range(len(matrix_a[0])) if cluster_sel is None else cluster_sel
    draw_effects = []
    for di in draw_sel:
        diffs = [
            matrix_a[di][ci] - matrix_b[di][ci]
            for ci in cluster_sel
            if matrix_a[di][ci] is not None and matrix_b[di][ci] is not None
        ]
        if diffs:
            draw_effects.append(sum(diffs) / len(diffs))
    return safe_mean(draw_effects)


def two_way_cluster_bootstrap(matrix_a, matrix_b, reps, seed):
    """Two-way (question x context-draw) cluster bootstrap, as used for the
    central demonstration-vs-document replication. Resamples draws and
    questions independently on every replicate."""
    if not matrix_a or not matrix_a[0]:
        raise StatsError("two-way bootstrap requires at least one draw and one cluster")
    rng = rng_for(seed)
    n_draws, n_clusters = len(matrix_a), len(matrix_a[0])
    estimates = []
    for _ in range(reps):
        draw_sel = [rng.randrange(n_draws) for _ in range(n_draws)]
        cluster_sel = [rng.randrange(n_clusters) for _ in range(n_clusters)]
        value = two_way_mean_paired_difference(matrix_a, matrix_b, draw_sel, cluster_sel)
        if value is not None:
            estimates.append(value)
    if not estimates:
        raise StatsError("no bootstrap replicate produced a valid paired difference")
    return {
        "estimate": two_way_mean_paired_difference(matrix_a, matrix_b),
        "ci95": [quantile(estimates, 0.025), quantile(estimates, 0.975)],
        "bootstrap_reps": len(estimates),
        "n_draws": n_draws,
        "n_clusters": n_clusters,
    }


# --------------------------------------------------------------------------
# Sign-flip permutation test (raw p-value on cluster-level paired effects)
# --------------------------------------------------------------------------

def sign_flip_test(cluster_effects, seed, max_exact=20, mc_reps=200000):
    """Two-sided sign-flip permutation test on a list of cluster-level paired
    effects (e.g. per-question or per-draw paired differences).

    Exhaustively enumerates all 2**n sign patterns when there are at most
    ``max_exact`` clusters (exact test); otherwise draws ``mc_reps``
    deterministic Monte Carlo sign patterns. Mirrors the draw-level test in
    ``run_cluster_replication.py`` but works for any cluster axis, so it can
    be reused for one-way fixed-context designs as well.
    """
    effects = [e for e in cluster_effects if e is not None]
    if not effects:
        raise StatsError("no cluster has a valid paired effect for the sign-flip test")
    n = len(effects)
    observed = sum(effects) / n
    exact = n <= max_exact
    if exact:
        values = (
            sum(sign * effect for sign, effect in zip(signs, effects)) / n
            for signs in itertools.product((-1, 1), repeat=n)
        )
        total = 2 ** n
        extreme = sum(1 for x in values if abs(x) >= abs(observed) - 1e-12)
        # Exact enumeration: extreme/total is the true p-value, no correction needed.
        p_value = extreme / total
    else:
        rng = rng_for(seed)
        total = mc_reps
        values = (
            sum((1 if rng.random() < 0.5 else -1) * x for x in effects) / n
            for _ in range(total)
        )
        extreme = sum(1 for x in values if abs(x) >= abs(observed) - 1e-12)
        # Monte Carlo estimate of a permutation p-value: (extreme + 1) / (total + 1)
        # is the standard conservative estimator (Davison & Hinkley 1997, sec. 4.2)
        # that never reports an implausible exact p=0 from a finite sample.
        p_value = (extreme + 1) / (total + 1)
    return {
        "estimate": observed,
        "p_two_sided": p_value,
        "n_clusters": n,
        "permutations": total,
        "exact": exact,
    }


# --------------------------------------------------------------------------
# Holm-Bonferroni adjustment over an explicitly supplied family
# --------------------------------------------------------------------------

def holm_adjust(pvalues, family):
    """Holm step-down adjustment over an EXPLICITLY named family of hypotheses.

    ``pvalues``: dict[hypothesis_name] -> raw two-sided p-value. There is no
    implicit "adjust every p-value in this results file together" behavior:
    each call adjusts exactly the hypotheses passed in, and the family name
    must be supplied by the caller so the output records its own provenance
    (this is what the review asks the manuscript to disclose).

    Returns dict[hypothesis_name] -> {
        "raw_p", "rank" (1-based, ascending raw p), "adjusted_p", "family",
        "family_size", "reject_at_0.05" (adjusted_p < 0.05),
    }.
    """
    if not pvalues:
        raise StatsError(f"family {family!r} has no p-values to adjust")
    if not family:
        raise StatsError("holm_adjust requires an explicit, non-empty family name")
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for rank, (name, raw_p) in enumerate(items, start=1):
        candidate = min(1.0, (m - rank + 1) * raw_p)
        running_max = max(running_max, candidate)
        adjusted[name] = {
            "raw_p": raw_p,
            "rank": rank,
            "adjusted_p": running_max,
            "family": family,
            "family_size": m,
            "reject_at_0.05": running_max < 0.05,
        }
    return adjusted
