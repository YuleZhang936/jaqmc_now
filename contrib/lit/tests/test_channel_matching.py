# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent checks of the Coulomb channel and leakage-weighted projection."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.channel_matching import (
    axial_potential,
    match_exterior,
    separated_channel,
    weighted_projection,
)
from jaqmc_contrib_lit.radial_channels import channel_waves
from scipy import special


def test_signed_multipoles() -> None:
    """Converge to the direct Coulomb potential inside and outside the shell."""
    z = np.array([0.0, -0.5, 1.5])
    weights = np.array([-3.0, 1.0, 1.0])
    r = np.array([0.15, 0.85, 3.5])
    field = axial_potential(r, np.outer(z, [0, 0, 1]), weights, 60)
    np.testing.assert_allclose(
        field.sum(0), (1 / abs(r[:, None] - z)) @ weights, atol=1e-12
    )
    np.testing.assert_allclose(
        (-1.0) ** np.arange(61) @ field, (1 / abs(r[:, None] + z)) @ weights, atol=1e-12
    )


@pytest.mark.parametrize("maximum", [1, 3])
def test_separated_action(maximum: int) -> None:
    """Recover direct strong Laplacian and overlap integrals for a Coulomb ion."""
    count = 4
    cutoff = 36.0
    threshold = 0.32
    gate = 4.0
    s, h, outer = separated_channel(
        np.zeros((1, 3)),
        np.array([-1.0]),
        threshold,
        maximum=maximum,
        count=count,
        cutoff=cutoff,
        gate=gate,
        exterior=12.0,
    )
    # Independent strong-form integration in 3D using the production wave functions.
    nodes, w = special.roots_legendre(256)
    theta, a = special.roots_legendre(8)
    rmax = np.sqrt(cutoff**2 - 1)
    r = (nodes + 1) * rmax / 2
    omega = np.pi * rmax * np.outer(w * r**2, a).ravel()
    points = np.stack([np.sqrt(1 - theta**2), np.zeros_like(theta), theta], axis=1)
    xyz = (r[:, None, None] * points).reshape(-1, 3)
    with jax.enable_x64():

        def strong(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            u = jnp.ones((1, 1))
            v, b = channel_waves(
                x[None],
                u,
                u * (threshold - 1 / jnp.linalg.norm(x)),
                jnp.arange(1, count + 1) * jnp.pi / cutoff,
                gate=gate,
                cutoff=cutoff,
                maximum=maximum,
                scalars=1,
            )
            return v.ravel(), b.ravel()

        value, image = map(np.asarray, jax.jit(jax.vmap(strong))(xyz))
    np.testing.assert_allclose(s, (value.T * omega) @ value, atol=2e-8)
    np.testing.assert_allclose(h, (value.T * omega) @ image, atol=2e-8)
    assert np.linalg.eigvalsh(outer).min() > 0
    assert np.linalg.eigvalsh(s - outer).min() > 0


def test_exterior_keeps_cross_terms() -> None:
    """Replace only the projected block in a nonorthogonal sampled basis."""
    rng = np.random.default_rng(758)
    v, w = rng.normal(size=(2, 30, 7))
    q = rng.normal(size=(7, 4))
    grams = np.stack([v.T @ v, v.T @ w, w.T @ w])
    x = v[:, -2:]
    b = np.linalg.lstsq(x, v @ q, rcond=None)[0]
    direct = np.diag([4.0, 2.0])
    target = np.array([[2.0, 0.4], [0.4, 1.0]])
    s, t, count = match_exterior(
        grams, q, np.stack([direct, target, 0.6 * direct]), 0.4
    )
    assert count == 2
    np.testing.assert_allclose(s, q.T @ grams[0] @ q + b.T @ (direct - x.T @ x) @ b)
    np.testing.assert_allclose(
        t, q.T @ grams[1] @ q + b.T @ (target - x.T @ w[:, -2:]) @ b
    )


def test_weighted_projection() -> None:
    """Check the optimality condition and invariance under orthogonal mixing."""
    rng = np.random.default_rng(897)
    t, a = rng.normal(size=(2, 7, 7))
    v = a.T @ a + np.eye(len(a))
    h = weighted_projection(t, v)
    np.testing.assert_allclose(h, h.T, atol=1e-12)
    gradient = (h - t) @ np.linalg.inv(v)
    np.testing.assert_allclose(gradient + gradient.T, 0, atol=1e-12)
    q = np.linalg.qr(t)[0]
    np.testing.assert_allclose(
        weighted_projection(q.T @ t @ q, q.T @ v @ q), q.T @ h @ q, atol=1e-12
    )
    np.testing.assert_allclose(weighted_projection(t, np.zeros_like(t)), (t + t.T) / 2)
    with pytest.raises(ValueError, match="semidefinite"):
        weighted_projection(t, -v)
