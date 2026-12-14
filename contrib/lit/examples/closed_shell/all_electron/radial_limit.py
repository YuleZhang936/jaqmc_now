# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Test the diffuse dipole shells on the hydrogen bound and continuum spectrum."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.hydrogen_reference import hydrogen
from jaqmc_contrib_lit.ionic_motion import exterior_waves
from scipy import linalg


def quadrature(radius: float, modes: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return radial grid and square-root weights for a Cartesian p wave."""
    u, w = np.polynomial.legendre.leggauss(order)
    # Split exactly at all window joins in the softened radius.
    points = np.unique(
        np.r_[
            0,
            np.geomspace(0.005, 20, 26),
            np.linspace(20, 2 * radius, 3 * modes + 1),
            np.sqrt((radius * np.arange(1, 5) / 2) ** 2 - 1),
        ]
    )
    widths = np.diff(points)[:, None]
    r = ((points[:-1, None] + points[1:, None] + widths * u) / 2).ravel()
    # The angular integral of cos(theta)^2 / pi is 4/3.
    return r, np.sqrt((widths * w / 2).ravel() * 4 * r * r / 3)


def response(
    fit: tuple[np.ndarray, np.ndarray],
    held: tuple[np.ndarray, np.ndarray],
    z: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Return energies, dipoles, metric error, held strengths and relative defects."""
    v, h = fit
    scale = linalg.norm(v, axis=0)
    columns = np.eye(len(scale)) / scale
    # Preserve the source, then resolve all scales together. Chaining
    # several inverse Gram factors amplifies cancellation in the tail.
    columns[0, 1:] -= v[:, 0] @ (v[:, 1:] / scale[1:]) / scale[0] ** 2
    _, s, w = linalg.svd(v @ columns[:, 1:], full_matrices=False)
    keep = s > tolerance
    basis = np.column_stack((columns[:, 0], columns[:, 1:] @ (w[keep].T / s[keep])))
    q = v @ basis
    metric = q.T @ q
    error = float(linalg.norm(metric - np.eye(len(metric))))
    np.testing.assert_(error < 1e-6)
    t = q.T @ (h @ basis)
    energy, rotation = linalg.eigh((t + t.T) / 2, metric)
    dipole = v[:, 0] @ q @ rotation
    amplitudes = rotation @ (dipole[:, None] / (energy[:, None] - z))
    values, action = held
    x = (values @ basis) @ amplitudes
    defect = (action @ basis) @ amplitudes - z * x - values[:, :1]
    return (
        energy,
        dipole,
        error,
        (abs(x) ** 2).sum(0),
        linalg.norm(defect, axis=0) / linalg.norm(values[:, 0]),
    )


def benchmark(output: Path, scale: int = 1) -> None:
    """Compare radial cutoffs on the same frequency and momentum grids."""
    start = perf_counter()
    z = np.linspace(0.32, 0.61, 1161) + 0.003j / scale
    modes = 72 * scale
    radius = np.pi * modes / (np.sqrt(2 * (z.real[-1] - 0.5)) + 0.1)
    k = jnp.arange(1, modes + 1) * jnp.pi / radius
    exps = jnp.geomspace(0.035, 6, 26)

    def trial(r: jax.Array) -> jax.Array:
        d = jnp.sqrt(r * r + 1)
        compact = r * jnp.exp(-r * exps)
        motion = jnp.maximum(0, 1 - (d / radius) ** 8) ** 3 * jnp.sin(d * k) * r / d**2
        ext = exterior_waves(jnp.array([[0.0, 0.0, r]]), jnp.ones(1), 2, k, radius, 1)
        return jnp.concatenate(
            (jnp.array([r * jnp.exp(-r)]), compact, motion, ext.ravel())
        )

    @jax.jit
    @jax.vmap
    def fields(r: jax.Array) -> tuple[jax.Array, jax.Array]:
        v = trial(r)
        dv = jax.jacfwd(trial)(r)
        dd = jax.jacfwd(jax.jacfwd(trial))(r)
        return v, (0.5 - 1 / r + 1 / r**2) * v - dv / r - 0.5 * dd

    def sample(order: int) -> tuple[np.ndarray, np.ndarray]:
        r, weight = quadrature(radius, modes, order)
        v, h = fields(jnp.asarray(r))
        values = np.asarray(v) * weight[:, None]
        action = np.asarray(h) * weight[:, None]
        source = np.column_stack((values[:, 0], action[:, 0]))
        np.testing.assert_allclose(
            source.T @ source, [[1, 0.5], [0.5, 1 / 3]], atol=1e-12, rtol=0
        )
        return values, action

    v, h = sample(10)
    values, action = sample(15)
    data: dict[str, Any] = dict(omega=z.real, eta=z.imag[0], radius=radius, modes=modes)
    for name, cutoff in (("coarse", np.sqrt(1e-7)), ("fine", 1e-7)):
        data[name + "_tolerance"] = cutoff
        for i in range(3):
            end = 1 + len(exps) + (i + 1) * modes
            energy, dipole, error, y, rho = response(
                (v[:, :end], h[:, :end]), (values[:, :end], action[:, :end]), z, cutoff
            )
            prefix = f"{name}_{i}_"
            data[prefix + "rank"] = len(energy)
            data[prefix + "energies"] = energy
            data[prefix + "dipoles"] = dipole
            data[prefix + "error"] = error
            data[prefix + "strength"] = y
            data[prefix + "rho"] = rho
    data["seconds"] = perf_counter() - start
    compare(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)


def compare(data: dict[str, Any]) -> None:
    """Evaluate independent bound and continuum references on the measured grid."""
    z = data["omega"] + 1j * data["eta"]
    # Independent Coulomb line list and photoionization density enter only here.
    exact = hydrogen(z.real, z.imag[0])
    data["reference"] = exact
    above = z.real >= 0.5
    for name in ("coarse", "fine"):
        for i in range(3):
            prefix = f"{name}_{i}_"
            y = data[prefix + "strength"]
            rho = data[prefix + "rho"]
            print(
                name,
                i,
                data[prefix + "rank"],
                data[prefix + "error"],
                linalg.norm(y - exact) / linalg.norm(exact),
                linalg.norm((y - exact)[above]) / linalg.norm(exact[above]),
                np.max(abs(y / exact - 1)),
                rho[above].mean(),
                rho.max(),
                flush=True,
            )
    widths = 0.003 / np.array([1.0, 2.0, 4.0])
    data["widths"] = widths
    for j, eta in enumerate(widths):
        ref = hydrogen(z.real[above], eta)
        data[f"continuum_{j}"] = ref
        for i in range(3):
            e = data[f"fine_{i}_energies"]
            weights = data[f"fine_{i}_dipoles"] ** 2
            y = 1 / ((z.real[above, None] - e) ** 2 + eta**2) @ weights
            if eta == z.imag[0]:
                np.testing.assert_allclose(
                    y, data[f"fine_{i}_strength"][above], rtol=1e-6
                )
                np.testing.assert_allclose(ref, exact[above], rtol=1e-9)
            print(
                "continuum", eta, i, linalg.norm(y - ref) / linalg.norm(ref), flush=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scale",
        type=int,
        choices=(1, 2, 4),
        default=1,
        help="Multiply radius and mode count, dividing the width by the same factor.",
    )
    args = parser.parse_args()
    with jax.enable_x64():
        benchmark(args.output, args.scale)
