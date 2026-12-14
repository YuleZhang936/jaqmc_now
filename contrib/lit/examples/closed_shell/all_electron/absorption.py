# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure contrast at the Be I absorption and transmission wavelengths."""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from atomic_lines import HARTREE_CM
from audit import DATA
from audit_channels import BE_FEATURES
from audit_local import means, se
from scipy.signal import find_peaks

# Mehlman-Balloffet and Esteva, ApJ 157, 945 (1969), Table 2.
PAIRS = np.vstack(
    (
        BE_FEATURES[[0, 1, 3, 4]].reshape(2, 2),
        1e8
        / (
            HARTREE_CM
            * np.array([[989.2, 982.4], [970.0, 967.8], [959.5, 958.1], [953.0, 951.7]])
        ),
    )
)


def oscillator_density(
    d: np.lib.npyio.NpzFile, method: str, x: np.ndarray, eta: float
) -> np.ndarray:
    """Return the Lorentz broadened oscillator density of the fitted pole model."""
    e = d[method + "_energies"]
    dipoles = d[method + "_dipoles"]
    line = 2 * e * dipoles**2
    response = 1 / (e[None, :] - x[:, None] - 1j * eta)
    density = eta / np.pi * (abs(response) ** 2 @ line)
    # This identity is exact for the pole expansion before any correction.
    susceptibility = response @ (dipoles**2)
    np.testing.assert_allclose(
        density, 2 / np.pi * ((x + 1j * eta) * susceptibility).imag, rtol=1e-11
    )
    return density


def compare(folder: Path, tag: str) -> list[dict[str, Any]]:
    """Return fitted oscillator and independent LIT contrasts for the ns series."""
    rows = []
    with np.load(folder / f"{tag}_shells.npz") as d:
        for method in d["methods"]:
            x = d["omega"]
            groups = d[method + "_groups"]
            if method in ("paired", "step_3"):
                x = np.r_[x, d["prediction"][1:]]
                groups = np.concatenate(
                    (groups, d[method + "_prediction"][:, :, 1:]), axis=-1
                )
            y = means(groups[:, 0])
            # The correction preserves the source overlap but the corrected
            # wavefunction no longer has the unmodified pole expansion.
            corrected = method.startswith("step_")
            density = (
                None if corrected else oscillator_density(d, method, x, float(d["eta"]))
            )
            for n, (a, b) in enumerate(PAIRS, 3):
                if b > x[-1]:
                    continue
                ya, yb = np.stack([np.interp([a, b], x, row) for row in y]).T
                drop = 100 * (1 - yb / ya)
                row = dict(
                    tag=tag,
                    method=method,
                    n=n,
                    absorption_ha=a,
                    transmission_ha=b,
                    lit_abs=ya[0],
                    lit_trans=yb[0],
                    drop_pct=drop[0],
                    drop_se=se(drop),
                )
                if density is not None:
                    fa, fb = np.interp([a, b], x, density)
                    row.update(f_abs=fa, f_trans=fb, f_drop_pct=100 * (1 - fb / fa))
                    # A nearby extremum can be missing at finite resolution.
                    for label, center, sign in (("max", a, 1), ("min", b, -1)):
                        peaks = find_peaks(sign * density, prominence=0.01)[0]
                        # The same extremum cannot identify multiple lines.
                        centers = PAIRS[:, int(sign < 0)]
                        closest = np.argmin(abs(x[peaks, None] - centers), axis=1)
                        nearby = peaks[
                            (abs(x[peaks] - center) <= 0.007) & (closest == n - 3)
                        ]
                        if len(nearby):
                            at = nearby[np.argmax(sign * density[nearby])]
                            row[label + "_ha"] = x[at]
                            row[label + "_density"] = density[at]
                rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for tag in ("be", "be_repeat") for r in compare(args.source, tag)]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
