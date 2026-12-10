# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.galerkin import (
    UnresolvedRank,
    blind_metrics,
    coefficients,
    loss_gradient,
    metrics,
    solve,
    source_space,
    tensor_blocks,
)
from jaqmc_contrib_lit.sampling import Guide


def test_full_tensor_and_implicit_gradient() -> None:
    rng = np.random.default_rng(20261210)
    b = rng.normal(size=(80, 19))
    h = rng.normal(size=(80, 80))
    h = (h + h.T) / 2
    a = h @ b
    z = np.linspace(0.75, 1.05, 1201) + 0.003j
    t = source_space(b, 1e-8)
    c, model_norm, _ = solve(b, a, t, z, 1e-8)
    gram = b.T @ b
    direct = np.linalg.solve(
        b.T @ a - z[::100, None, None] * gram, np.broadcast_to(gram[:, :3], (13, 19, 3))
    )
    np.testing.assert_allclose(c[::100], direct, rtol=1e-9, atol=2e-10)
    blocks = tensor_blocks(b, a, np.ones(80) / 80, c, z, 8)
    m = metrics(*(v.sum(0) for v in blocks), eta=0.003)
    np.testing.assert_allclose(m["stationary"], model_norm, rtol=1e-8, atol=2e-7)
    rr = (a - z[::100, None, None] * b) @ c[::100] - b[:, :3]
    np.testing.assert_allclose(
        m["t"][::100], rr.conj().transpose(0, 2, 1) @ rr, atol=1e-7
    )
    exact = np.linalg.solve(
        h - z[::100, None, None] * np.eye(80), np.broadcast_to(b[:, :3], (13, 80, 3))
    )
    true = exact.conj().transpose(0, 2, 1) @ exact
    assert np.all(
        np.linalg.norm(m["stationary"][::100] - true, ord=2, axis=(1, 2))
        <= m["bound"][::100]
    )
    # Independent, nonsymmetric sampled actions are deliberate.
    y = b + rng.normal(size=b.shape) * 0.1
    k = a + rng.normal(size=b.shape) * 0.1
    direction = rng.normal(size=b.shape)
    direction[:, :3] = 0.0
    with jax.enable_x64():
        args = (t, z[::100], np.ones(13), False)

        def objective(x):
            return loss_gradient(
                b + x * direction,
                a + x * h @ direction,
                y + x * direction,
                k + x * h @ direction,
                *args,
            )

        _, grad = objective(0.0)
        auto = sum(
            (np.asarray(g) * d).sum()
            for g, d in zip(
                grad, (direction, h @ direction, direction, h @ direction), strict=True
            )
        )
        dx = 1e-6
        fd = (objective(dx)[0] - objective(-dx)[0]) / (2 * dx)
        np.testing.assert_allclose(auto, fd, rtol=2e-6)


def test_degenerate_ritz_implicit_derivative() -> None:
    with jax.enable_x64():
        s = jnp.eye(3)
        h = 2 * s
        b = s
        z = jnp.array([2 + 0.003j])
        dh = jnp.array([[0.2, 0.3, 0], [0.3, 0.4, 0], [0, 0, -0.2]])
        _, grad = jax.jvp(lambda a: coefficients(s, a, b, z), (h,), (dh,))
        np.testing.assert_allclose(grad[0], -dh / (2 - z[0]) ** 2, rtol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_guide_exchange_and_normalization(n: int) -> None:
    rng = np.random.default_rng(43)
    g = Guide([[0.0, 0.0, 0.0]], [2.0], n, [1, 3, 10, 30])
    x = g.sample(rng, 10000)
    lp = g.logpdf(x)
    np.testing.assert_allclose(lp, g.logpdf(x[:, ::-1]), atol=1e-12)
    # An independent product of normalized 3-D Cauchy densities.
    target = (-2 * np.log(np.pi) - 2 * np.log1p((x * x).sum(2))).sum(1)
    assert np.exp(target - lp).mean() == pytest.approx(1.0, abs=0.06)


def test_blind_bounds_on_exact_invariant_space() -> None:
    rng = np.random.default_rng(23)
    size, chains = 7, 32

    # Each independent chain measures the same invariant space in random coordinates.
    def samples() -> np.ndarray:
        return np.vstack(
            [np.linalg.qr(rng.normal(size=(size, size)))[0] for _ in range(chains)]
        ) / np.sqrt(chains)

    spectrum = np.array([0.78, 0.84, 0.95, 1.1, 1.3, 1.5, 2.0])
    rotation = np.linalg.qr(rng.normal(size=(size, size)))[0]
    h = (rotation * spectrum) @ rotation.T
    z = np.linspace(0.75, 1.05, 41) + 0.003j
    v = samples()
    c, _, _ = solve(v, v @ h, source_space(v, 1e-8, chains), z, 1e-8)
    v = samples()
    blocks = tensor_blocks(v, v @ h, np.ones(len(v)) / len(v), c, z, chains)
    blind = blind_metrics(blocks, 0.003, rng, 20)
    exact = np.linalg.solve(
        h - z[:, None, None] * np.eye(size),
        np.broadcast_to(np.eye(size, 3), (len(z), size, 3)),
    )
    np.testing.assert_allclose(
        blind["stationary"],
        (exact.conj().transpose(0, 2, 1) @ exact).real,
        rtol=1e-10,
        atol=1e-10,
    )
    assert blind["global_upper"] < 1e-12
    assert blind["least_lower"].min() > 0

    # A physical source seen in only one chain cannot be statistically whitened.
    v[:, 0] = 0
    v[0, 0] = 1
    with pytest.raises(UnresolvedRank, match="independent chains"):
        source_space(v, 1e-8, chains)
