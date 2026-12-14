# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check adaptive shared spaces against direct complex residual solves."""

import numpy as np
from jaqmc_contrib_lit.adaptive_defect import (
    ReducedDefect,
    propose_block,
    select_channels,
)


def moments(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Return raw moments without symmetrization of the one-sided action."""
    return np.stack((v.T @ v, v.T @ w, w.T @ w))


def test_channel_selection() -> None:
    """Reject a large nontransferable gain and solve all shifts in accepted blocks."""
    z = np.linspace(0.12, 0.32, 9) + 0.003j
    even = np.arange(0, len(z), 2)
    v = np.eye(5)
    w = np.diag([0.2, 0.3, 1, 1, 1])
    w[2:, 1] = [3, 1, 2]
    initial = np.vstack((np.zeros(len(z)), 1 / (0.3 - z)))
    fit = ReducedDefect.from_grams(initial, moments(v, w), z)
    bad = w.copy()
    bad[2, 1] *= -1
    held = ReducedDefect.from_grams(initial, moments(v, bad), z)
    penalty = 0.1
    steps = list(
        select_channels(
            fit,
            [fit, held],
            z,
            even,
            np.arange(3),
            penalty=penalty,
            rounds=3,
        )
    )
    assert [step.group for step in steps] == [2, 1]
    assert steps[0].gains[0, 0] > steps[0].gains[2, 0]
    for step in steps:
        gains = []
        cols = step.columns + 2
        for i, shift in enumerate(z):
            matrix = w - shift * v
            r = matrix[:, :2] @ initial[:, i] - v[:, 0]
            design = np.vstack((matrix[:, cols], penalty * v[:, cols]))
            target = np.r_[-r, np.zeros(len(v))]
            a = np.linalg.lstsq(design, target, rcond=None)[0]
            np.testing.assert_allclose(step.amplitudes[:, i], a, rtol=1e-10)
            if i % 2 == 0:
                gains.append(
                    1
                    - (np.linalg.norm(r + matrix[:, cols] @ a) / np.linalg.norm(r)) ** 2
                )
        np.testing.assert_allclose(step.gains[step.group], np.mean(gains))


def test_channel_proposal() -> None:
    """Remove duplicates and null directions while preserving source overlap."""
    rng = np.random.default_rng(4)
    v, w = rng.normal(size=(2, 50, 7))
    v[:, 5:] = v[:, 2:4] * [1e3, 0]
    w[:, 5:] = w[:, 2:4] * [1e3, 0]
    z = np.linspace(0.1, 0.5, 11) + 0.003j
    c = rng.normal(size=(2, len(z))) + 1j * rng.normal(size=(2, len(z)))
    d, pivots = propose_block(
        c, moments(v, w), z, np.arange(0, len(z), 2), penalty=0.5, width=6
    )
    assert d.shape == (5, 2)
    np.testing.assert_equal(pivots % 2, 0)
    np.testing.assert_allclose(v[:, 0] @ v[:, 2:] @ d, 0, atol=1e-12)
    q = (w[:, 2:] - 0.3 * v[:, 2:]) @ d
    p = v[:, 2:] @ d
    np.testing.assert_allclose(q.T @ q + 0.25 * p.T @ p, np.eye(2), atol=1e-12)


def test_response_identities() -> None:
    """Check the off-diagonal identity and quadratic sensitivity to perturbations."""
    from jaqmc_contrib_lit.adaptive_defect import response_checks

    z = np.linspace(0.1, 0.5, 11) + 0.003j
    h = np.array([[0.17, 0.1], [0.1, 0.39]])
    g = moments(np.eye(2), h)
    c = np.stack([np.linalg.inv(h - value * np.eye(2))[:, 0] for value in z], axis=1)
    exact = (abs(c) ** 2).sum(0)
    stationary, measured, expected = response_checks(g, c, z, 3)
    np.testing.assert_allclose(stationary, exact)
    np.testing.assert_allclose(measured, expected)
    error = (0.1 + 0.02j) * c[::-1]
    once, _, _ = response_checks(g, c + error, z, 3)
    twice, _, _ = response_checks(g, c + 2 * error, z, 3)
    np.testing.assert_allclose(twice - exact, 4 * (once - exact), atol=1e-9)
