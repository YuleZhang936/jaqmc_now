# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check the full squared-action solve using independent rectangular matrices."""

import numpy as np
from jaqmc_contrib_lit.defect import refine_defect
from scipy import linalg


def test_shared_defect_reaches_constrained_least_squares() -> None:
    rng = np.random.default_rng(41)
    v, w = rng.normal(size=(2, 32, 11))
    s, t, k = v.T @ v, v.T @ w, w.T @ w
    z = np.linspace(0.01, 0.6, 19) + 0.03j
    initial = rng.normal(size=(11, len(z))) + 1j * rng.normal(size=(11, len(z)))
    trial = rng.normal(size=(11, 8))
    selection = np.arange(0, len(z), 2)
    penalty = 0.65
    steps = list(
        refine_defect(
            initial, trial, s, t, k, z, selection, penalty=penalty, rounds=4, width=3
        )
    )
    assert [step.directions.shape[1] for step in steps] == [3, 6, 7]
    # The odd shifts may affect their own coefficients only.
    changed = initial.copy()
    changed[:, 1::2] *= 100
    alternate = refine_defect(
        changed, trial, s, t, k, z, selection, penalty=penalty, rounds=4, width=3
    )
    best = np.full(len(z), np.inf)
    objectives = []
    for step, other in zip(steps, alternate, strict=True):
        assert set(step.indices) <= set(selection)
        np.testing.assert_allclose(step.directions, other.directions, atol=1e-12)
        delta = step.directions @ step.amplitudes
        np.testing.assert_allclose(s[0] @ delta, 0, atol=1e-11)
        c = initial + delta
        res = w @ c - z * (v @ c) - v[:, :1]
        objective = (abs(res) ** 2 + penalty**2 * abs(v @ delta) ** 2).sum(0)
        assert np.all(objective <= best + 1e-10)
        best = objective
        objectives.append(objective)
    for step, value in zip(steps, objectives, strict=True):
        assert np.all(value - best <= step.gain_bound + 1e-10)
    assert steps[-1].gain_bound.max() < 1e-20
    span = trial @ linalg.null_space(s[:1] @ trial)
    for i, shift in enumerate(z):
        a = w - shift * v
        rhs = np.r_[v[:, 0] - a @ initial[:, i], np.zeros(len(v))]
        b = np.linalg.lstsq(np.vstack((a, penalty * v)) @ span, rhs, rcond=None)[0]
        np.testing.assert_allclose(delta[:, i], span @ b, atol=1e-11)


def test_exact_response_and_source_only_need_no_enrichment() -> None:
    s = np.eye(3)
    t = np.diag([0.2, 0.4, 0.6])
    z = np.array([0.1 + 0.03j])
    c = s[:, :1] / (0.2 - z)
    for initial, trial in ((c, s), (np.zeros_like(c), s[:, :1])):
        assert not list(
            refine_defect(
                initial,
                trial,
                s,
                t,
                t @ t,
                z,
                np.array([0]),
                penalty=1,
                rounds=2,
                width=2,
            )
        )


def test_overlap_filter_bounds_all_combinations_and_rejects_rare_direction() -> None:
    from jaqmc_contrib_lit.defect import stable_subspace

    # The first column lives in one group only. The middle one saturates
    # the Cauchy-Schwarz bound just inside the accepted range.
    weights = np.array(
        [
            [4.0, 1.49, 1.0],
            [0.0, 1.0 - 0.49 / 3, 1.0],
            [0.0, 1.0 - 0.49 / 3, 1.0],
            [0.0, 1.0 - 0.49 / 3, 1.0],
        ]
    )
    grams = np.stack([np.diag(v) for v in weights])
    basis = np.random.default_rng(18).normal(size=(3, 3))
    stable, scores = stable_subspace(basis, grams)
    np.testing.assert_allclose(scores, [0, 0.49 / np.sqrt(3), np.sqrt(3)], atol=1e-8)
    np.testing.assert_allclose(stable @ stable.T, np.diag([0, 1, 1]), atol=1e-12)
    assert np.max(abs(np.linalg.eigvalsh(stable.T @ grams @ stable) - 1)) < 0.5


def test_low_rank_moments_include_source_and_one_sided_action() -> None:
    from jaqmc_contrib_lit.defect import corrected_moments

    rng = np.random.default_rng(14)
    v, w = rng.normal(size=(2, 37, 11))
    z = np.linspace(0.1, 0.9, 31) + 1j * np.linspace(0.01, 0.3, 31)
    initial = rng.normal(size=(11, 31)) + 1j * rng.normal(size=(11, 31))
    grams = np.stack((v.T @ v, v.T @ w, w.T @ w))
    d = rng.normal(size=(11, 3))
    a = rng.normal(size=(3, 31)) + 1j * rng.normal(size=(3, 31))

    def direct(c: np.ndarray) -> np.ndarray:
        x = v @ c
        return (abs(np.stack((x, w @ c - z * x - v[:, :1]))) ** 2).sum(1)

    changed = corrected_moments(initial, direct(initial), d, a, grams, z)
    np.testing.assert_allclose(changed, direct(initial + d @ a), rtol=1e-13)
