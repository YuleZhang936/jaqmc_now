# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Ionic optimization, exact removal kinetics and response constraints."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect, constrained_response
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.open_ion import embed, environments, initialize, train
from scipy import linalg


@pytest.mark.parametrize("pairs", [2, 3])
def test_signed_ion_action(pairs: int) -> None:
    """Reproduce a neutral Laplacian using each signed ionic term."""
    rng = np.random.default_rng(883)
    with jax.enable_x64():
        atoms = jnp.array([[0.0, 0.0, -1.5], [0.0, 0.0, 1.5]])
        charges = jnp.array([2.0 * pairs - 1, 1.0])
        ion = CoulombHamiltonian((pairs, pairs - 1), atoms, charges, -7.7)
        net = CoulombHamiltonian((pairs, pairs), atoms, charges, -8.0)
        x = jnp.asarray(rng.normal(size=(2 * pairs, 3)))
        params = jnp.asarray(initialize(np.asarray(charges), 811, 4))
        features = environments(ion)
        c = jnp.asarray(rng.normal(size=100))
        read = embed(ion, params, c, net.shift)
        if pairs == 2:
            rows = jnp.array([[2, 3, 1], [2, 3, 0], [0, 1, 3], [0, 1, 2]])
            signs = jnp.array([1, -1, 1, -1])
        else:
            rows = jnp.array(
                [
                    [3, 4, 5, 1, 2],
                    [3, 4, 5, 0, 2],
                    [3, 4, 5, 0, 1],
                    [0, 1, 2, 4, 5],
                    [0, 1, 2, 3, 5],
                    [0, 1, 2, 3, 4],
                ]
            )
            signs = jnp.array([1, -1, 1, 1, -1, 1])

        def value(y: jax.Array) -> jax.Array:
            log, h, p = features(y)
            return (p.T @ jnp.exp(h @ params + log[:, None])).ravel() @ c

        def exact(y: jax.Array) -> jax.Array:
            return jax.vmap(value)(y[rows]) * signs

        expected = np.stack(net.action(exact, x))
        result = np.stack(jax.jit(read)(x))
        scale = abs(expected).max()
        assert scale > 0
        np.testing.assert_allclose(result / scale, expected / scale, atol=1e-12)
        swapped = x.at[:2].set(x[1::-1])
        np.testing.assert_allclose(
            np.stack(read(swapped)).sum(1) / scale, -result.sum(1) / scale, atol=1e-12
        )


def test_variable_projection() -> None:
    """Check optimized physical loss against a separate constrained solve."""
    with jax.enable_x64():
        ion = CoulombHamiltonian((2, 1), jnp.zeros((1, 3)), jnp.array([3.0]), -7.48)
        weights = initialize(np.array([3.0]), 45, 4)
        rng = np.random.default_rng(9)
        x = rng.normal(size=(48, 3, 3)) * 0.55
        features = environments(ion)

        def units(y: jax.Array, p: jax.Array) -> jax.Array:
            log, h, v = features(y)
            return v[:, 0] @ jnp.exp(log[:, None] + h @ p)

        grouped = jax.jit(
            jax.vmap(
                lambda y, p: ion.action(lambda a: units(a, p), y), in_axes=(0, None)
            )
        )
        target = np.asarray(grouped(x, weights)[0][:, 1])
        opt, loss = train(ion, weights, x, np.ones(len(x)), target, steps=8)
        assert loss[-1] < loss[0]
        assert (opt[:3] < 0).all()
        for w, expected in ((weights, loss[0]), (opt, loss[-1])):
            v, h = np.asarray(grouped(x, w)) / np.sqrt(len(x))
            b = v.T @ target / np.linalg.norm(target)
            design = np.vstack(
                (
                    h,
                    1e-4 * np.diag(linalg.norm(h, axis=0)),
                    1e-6 * np.diag(linalg.norm(v, axis=0)),
                )
            )
            anchor = b / (b @ b)
            null = linalg.null_space(b[None])
            fitted = anchor - null @ linalg.lstsq(design @ null, design @ anchor)[0]
            np.testing.assert_allclose(
                np.log(linalg.norm(design @ fitted) ** 2), expected, atol=1e-8
            )


def test_split_constraints() -> None:
    """Check the full complex fit with both independent and redundant overlaps."""
    rng = np.random.default_rng(289)
    v, w = rng.normal(size=(2, 63, 12))
    z = np.linspace(0.04, 0.41, 9) + 0.003j
    c = rng.normal(size=(4, len(z))) + 1j * rng.normal(size=(4, len(z)))
    g = np.stack((v.T @ v, v.T @ w, w.T @ w))
    defect = ReducedDefect.from_grams(c, g, z)
    cross = np.array(
        [
            v[sl, 4:].T @ v[sl, :4] @ c
            for sl in (slice(31), slice(31, None), slice(None))
        ]
    )
    cols = np.array([0, 2, 4, 5, 6, 7])
    delta = constrained_response(defect, z, cols, 0.25, cross)
    for i, shift in enumerate(z):
        null = linalg.null_space(cross[:, cols, i].conj(), rcond=1e-10)
        h = w - shift * v
        design = np.vstack((h[:, 4 + cols], 0.25 * v[:, 4 + cols]))
        target = np.r_[v[:, 0] - h[:, :4] @ c[:, i], np.zeros(len(v))]
        expected = null @ linalg.lstsq(design @ null, target)[0]
        np.testing.assert_allclose(delta[:, i], expected, atol=1e-10)
