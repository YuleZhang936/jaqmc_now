# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare a Krylov run with an independent HF start and no NES directions."""

import argparse
from pathlib import Path

import jax
import numpy as np
from jaqmc_contrib_lit.nes import NESNetwork
from jaqmc_contrib_lit.nes_krylov import MolecularSpace, krylov_response
from jaqmc_contrib_lit.workflow import LITWorkflow
from scipy.sparse.linalg import LinearOperator, eigsh

from jaqmc.utils.cli import load_yaml


def compare(directory: Path, output: Path) -> None:
    """Repeat the orbital solve without the network and export the axial spectra.

    Raises:
        ValueError: The archive is not a single-axis Krylov run.
    """
    with (directory / "lit_config.yaml").open() as stream:
        wf = LITWorkflow.from_config([load_yaml(stream)], [])
    if not wf.lit_config.nes.krylov_steps or len(wf.axes) != 1:
        raise ValueError("Expected a one-axis molecular Krylov run")
    with jax.enable_x64():
        space = MolecularSpace(NESNetwork(wf.lit_config.nes))
    n = len(space.diagonal)

    def apply(x: np.ndarray) -> np.ndarray:
        return space.action(x.reshape(n, -1)).ravel()

    h = LinearOperator((n, n), matvec=apply, dtype=float)
    energy, ground = eigsh(h, k=1, which="SA", tol=1e-12, v0=np.eye(1, n).ravel())
    _, source = space.sources(ground[:, 0], wf.axes)
    model, _ = krylov_response(
        lambda x: space.action(x) - energy[0] * x,
        source,
        np.empty((n, 0)),
        wf.lit_config.nes.krylov_steps,
        wf.lit_config.nes.rank_tolerance,
    )
    with np.load(directory / "lit_spectrum.npz") as data:
        z = data["omega"] + 1j * data["eta"]
        control = (abs(model.amplitudes(z)) ** 2).sum(1)[:, 0]
        print(
            directory.name,
            "ground difference",
            abs(energy[0] + space.constant - data["ground_energy"]),
            "max relative spectrum difference",
            np.max(abs(control / data["pooled_projected_lit"][0] - 1)),
        )
        np.savetxt(
            output,
            np.column_stack(
                (
                    data["omega"],
                    data["pooled_projected_lit"][0],
                    control,
                    data["norm_lit"][0],
                    data["signed_lit_standard_error"][0],
                    data["pooled_finite_residual"][0],
                    data["equation_relative_residual"][0],
                    data["error_bound_monitor"][0],
                )
            ),
            header="omega_Ha,orbital_L,without_NES_L,blind_L,blind_SE,orbital_rho,blind_rho,blind_error_bound",
            delimiter=",",
            fmt="%.12g",
            comments="",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.directory, args.output)
