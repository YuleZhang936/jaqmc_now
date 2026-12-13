# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Solve a two-electron bound window and independently measure the equation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from jaqmc_contrib_lit.atomic_pairs import (
    Geometry,
    angular_components,
    pair_fields,
    pair_quadrature,
    pair_scramble,
    scalar_readout,
)
from jaqmc_contrib_lit.perimetric import pair_rates
from jaqmc_contrib_lit.residual_fit import fit_residual

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-10


def calculate(
    width: int, order: int, seed: int, output: Path, inverse_mass: float = 0.0
) -> None:
    """Compute the complete He window without reading any spectral controls."""
    start = perf_counter()
    omega = np.linspace(0.75, 0.89, 561)
    eta = 0.003
    z = omega + 1j * eta
    scalar = pair_rates(300, seed, scalar=True)
    response = pair_rates(width, seed, scalar=False)
    fit = pair_quadrature(order)
    energy, ground = scalar_readout(
        *pair_fields(fit, scalar, 2.0, scalar=True, inverse_mass=inverse_mass),
        TOLERANCE,
    )
    print("Ground", energy, perf_counter() - start, flush=True)

    def fields(
        geometry: Geometry,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g, h = pair_fields(
            geometry, scalar, 2.0, scalar=True, inverse_mass=inverse_mass
        )
        psi = g @ ground
        defect = h @ ground - energy * psi
        stats = np.array([psi @ psi, psi @ defect, defect @ defect])
        del g, h
        source = -angular_components(geometry, psi[:, None], psi[:, None]).ravel()
        v, w = pair_fields(
            geometry, response, 2.0, scalar=False, inverse_mass=inverse_mass
        )
        w -= energy * v
        return v, w, source, stats

    v, w, b, _ = fields(fit)
    coeff, rank = fit_residual(v, w, b, z, tolerance=TOLERANCE)
    del v, w, b
    print("Fitted", rank, perf_counter() - start, flush=True)

    def measure(rule: Geometry) -> tuple[np.ndarray, np.ndarray]:
        v, w, b, stats = fields(rule)
        # Accumulate the strong residual from the rows. Subtraction of
        # eigenvalue moments here would lose precision near resonance.
        x = v @ coeff.real + 1j * (v @ coeff.imag)
        residual = w @ coeff.real + 1j * (w @ coeff.imag) - z * x - b[:, None]
        sums = np.stack(
            ((abs(x) ** 2).sum(0), (abs(residual) ** 2).sum(0), b @ x.imag / eta)
        )
        print(
            "Validation",
            sums[0].max(),
            np.sqrt(sums[1].max() / (b @ b)),
            perf_counter() - start,
            flush=True,
        )
        return sums / stats[0], np.append(stats, b @ b)

    grid, stats = measure(pair_quadrature(order + 1, 1.15))
    seeds = np.random.SeedSequence(seed, spawn_key=(73,)).generate_state(5)
    power = 15
    groups, metadata = zip(
        *(measure(pair_scramble(power, int(s))) for s in seeds), strict=True
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        seed=seed,
        width=width,
        order=order,
        omega=omega,
        eta=eta,
        scalar_rates=scalar,
        response_rates=response,
        inverse_mass=inverse_mass,
        ground_energy=energy,
        ground_coefficients=ground,
        coefficients=coeff,
        rank=rank,
        tolerance=TOLERANCE,
        grid=grid,
        grid_metadata=stats,
        group_seed=seeds,
        power=power,
        groups=groups,
        metadata=metadata,
        columns=["norm", "residual_squared", "imaginary_readout"],
        metadata_columns=[
            "ground_norm",
            "ground_shift",
            "ground_defect_squared",
            "source_norm",
        ],
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--order", type=int, default=9)
    parser.add_argument("--seed", type=int, default=3842)
    parser.add_argument(
        "--helium4",
        action="store_true",
        help="Include the kinetic energy of the helium-4 nucleus",
    )
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    tag = "he_recoil" if options.helium4 else "he_window"
    output = options.output or HERE / "results" / f"{tag}.npz"
    calculate(
        options.width,
        options.order,
        options.seed,
        output,
        1 / 7294.29954171 if options.helium4 else 0.0,
    )
