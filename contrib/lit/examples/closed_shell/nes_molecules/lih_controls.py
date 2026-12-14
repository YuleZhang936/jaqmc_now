# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the sensitivity of independent LiH reference lines to the orbital space."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from pyscf import gto
from reference import transitions


def collect(path: Path) -> None:
    """Vary both the nuclear basis and the number of midpoint diffuse layers."""
    out: dict[str, Any] = {}
    for family in ("d", "t", "q"):
        for layers in (0, 3, 5, 7) if family == "t" else (0, 5):
            label = f"{family}{layers}"
            start = perf_counter()
            basis = "aug-cc-pv" + family + "z"
            atom = "Li 0 0 0; H 0 0 3"
            orbitals: dict[str, Any] = {"Li": basis, "H": basis}
            if layers:
                atom += "; ghost-He 0 0 1.5"
                orbitals["ghost-He"] = [
                    [angular, [0.05 / 3**j, 1.0]]
                    for j in range(layers)
                    for angular in range(3)
                ]
            mol = gto.M(
                atom=atom,
                basis=orbitals,
                symmetry="C2v",
                unit="Bohr",
                verbose=0,
                max_memory=2600,
            )
            gap, dipole, threshold = transitions(mol, "A1", 120)
            np.testing.assert_(gap[-1] > 0.4)
            out[f"{label}_gap"] = gap
            out[f"{label}_weight"] = dipole**2
            out[f"{label}_threshold"] = threshold
            out[f"{label}_orbitals"] = mol.nao
            out[f"{label}_seconds"] = perf_counter() - start
            print(
                label,
                mol.nao,
                threshold,
                gap[:2],
                dipole[:2] ** 2,
                out[f"{label}_seconds"],
                flush=True,
            )
            np.savez_compressed(path, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.output)
