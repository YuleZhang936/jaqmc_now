# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Audit the fresh source experiment using only group reductions."""

import argparse
from pathlib import Path

import numpy as np
from atomic_lines import BE_STRENGTH, LEVELS
from audit import control
from scipy.signal import find_peaks
from source_response import NAMES


def audit(path: Path) -> None:
    """Check disjoint integration streams and recompute peaks and residuals."""
    with np.load(path) as d:
        tag = str(d["tag"])
        omega = d["omega"]
        a, b = d["stream_353_digests"], d["stream_359_digests"]
        np.testing.assert_equal((len(a), len(b), len(set(a) | set(b))), (4, 8, 12))
        np.testing.assert_equal(d["eta"], 0.003)
        s, t, k = d["ground_groups"].mean(0)
        print(
            tag,
            "new zero minus fitted mHa",
            1e3 * (t / s - d["shifts"]),
            "ground sigma",
            np.sqrt(k / s - (t / s) ** 2),
        )
        for name in NAMES:
            e = d[f"{name}_energies"]
            lines = np.flatnonzero(e >= omega[0])[:2]
            energy = e[lines]
            strength = 2 * energy * d[f"{name}_dipoles"][lines] ** 2
            groups = d[f"{name}_by_group"]
            mass = d[f"{name}_source_by_group"]
            np.testing.assert_equal(groups.shape, (8, 2, len(omega)))
            np.testing.assert_(np.isfinite(groups).all() and np.all(groups > 0))
            y, r = groups.mean(0)
            rho = np.sqrt(r / mass.mean())
            np.testing.assert_allclose(y, d[f"{name}_norm"])
            np.testing.assert_allclose(rho, d[f"{name}_rho"])
            pk = find_peaks(y, prominence=10)[0][:2]
            np.testing.assert_equal(pk, d[f"{name}_peaks"])
            leave = (groups[:, 1].sum(0) - groups[:, 1]) / (mass.sum() - mass)[:, None]
            se = np.sqrt(leave[:, pk]).std(0) * np.sqrt(len(groups) - 1)
            q = np.sqrt(r / y) / d["eta"]
            print(
                tag,
                name,
                "E",
                energy,
                "f",
                strength,
                "grid",
                omega[pk],
                y[pk],
                "rho",
                rho[pk],
                "SE",
                se,
                "best q",
                q.min(),
                "sufficient",
                sum(q <= 1 - 1 / np.sqrt(1.02)),
            )
            if tag.startswith("be"):
                print(
                    "pole errors mHa",
                    1e3 * (energy - LEVELS["be"]),
                    "strength errors %",
                    100 * (strength / BE_STRENGTH - 1),
                )
                u = d[f"{name}_pole_moments"]
                norm, _, _, mu = u.mean(0)
                subs = u.sum(0) - u
                values = 2 * energy * subs[:, 3] ** 2 / subs[:, 0] / (len(u) - 1)
                print(
                    "held f",
                    2 * energy * mu**2 / norm,
                    "SE",
                    values.std(0) * np.sqrt(len(u) - 1),
                )
            else:
                x, ref = control("lih")
                indices = np.searchsorted(omega + 1e-10, x)
                np.testing.assert_allclose(omega[indices], x, atol=1e-10)
                errors = y[indices] - ref
                relative = abs(errors / ref)
                print(
                    "L2 %",
                    100 * np.linalg.norm(errors) / np.linalg.norm(ref),
                    "mean/max %",
                    100 * relative.mean(),
                    100 * relative.max(),
                    "within 2%",
                    sum(relative <= 0.02),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    for filename in args.archives:
        audit(filename)
