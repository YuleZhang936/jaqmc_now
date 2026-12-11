# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Score frozen determinant solutions against the reference after fitting."""

import argparse
import csv
from pathlib import Path

import numpy as np


def score(here: Path) -> None:
    """Evaluate both independent fits on the He comparison grid."""
    ref = np.genfromtxt(
        Path(__file__).resolve().parent.parent / "frequency_he_10000.csv",
        delimiter=",",
        names=True,
    )
    with np.load(here / "split_fields.npz") as f:
        source_mass = np.array(
            [
                np.sum(np.hsplit(b, 2)[1][:, 0] ** 2) / g
                for b, g in zip(f["blind"], f["blind_g2"], strict=True)
            ]
        )
    with np.load(here / "split.npz") as a:
        omega = a["z"].real
        np.testing.assert_allclose(omega, ref["omega_Ha"], atol=1e-14, rtol=0)
        y = ref["reference_Lz"]
        columns = [omega, y]
        names = ["omega_Ha", "reference"]
        ix = [np.argmin(abs(omega - k)) for k in (0.77975, 0.8485, 0.95)]
        cont = (omega >= 0.906) & (omega <= 1.05)
        with (here / "split_scores.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "heads_per_net",
                    "fit",
                    "S_cutoff",
                    "rank",
                    "solution",
                    "L1",
                    "L2",
                    "Lcont",
                    "rho1",
                    "rho2",
                    "rhocont",
                    "worst_rho",
                    "median_abs_rel_error",
                    "continuum_median_error",
                    "within_2percent",
                    "n_cont_poles",
                    "strong_peak_Ha",
                    "sigma_strong_pole_Ha",
                ]
            )
            for i, head in enumerate(a["heads"]):
                energy = a["energy"][i]
                inband = np.where((energy >= 0.75) & (energy <= 1.05))[0]
                strongest = (
                    inband[np.argmax(a["dipole2"][i][inband])] if len(inband) else None
                )
                for m, name in enumerate(("free", "projected")):
                    norm = a["norm"][i, :, m].mean(0)
                    rho = np.sqrt(
                        np.average(a["rho2"][i, :, m], weights=source_mass, axis=0)
                    )
                    err = abs(norm / y - 1)
                    if np.isclose(a["cutoff"][i], 1e-8, atol=0):
                        columns.append(norm)
                        names.append(f"{name}_{a['rank'][i]}_fit_{a['fi'][i] + 1}")
                    writer.writerow(
                        [
                            head,
                            a["fi"][i],
                            a["cutoff"][i],
                            a["rank"][i],
                            name,
                            *norm[ix],
                            *rho[ix],
                            rho.max(),
                            np.median(err),
                            np.median(err[cont]),
                            (err <= 0.02).sum(),
                            ((energy >= 0.906) & (energy <= 1.05)).sum(),
                            omega[np.argmax(norm)],
                            a["widths"][i, strongest]
                            if strongest is not None
                            else np.nan,
                        ]
                    )
        np.savetxt(
            here / "split_spectra.csv",
            np.column_stack(columns),
            delimiter=",",
            comments="",
            header=",".join(names),
            fmt="%.12g",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    score(parser.parse_args().directory)
