# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Plot subthreshold peaks and residuals for fixed and updated pole calculations."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from audit_local import TAGS
from matplotlib.lines import Line2D


def plot(source: Path, output: Path, study: str = "bound") -> None:
    """Plot a full comparison and higher-energy detail for each system."""
    if study == "bound":
        baseline, control, result = "parent", "balanced", "fixed49"
        names = ("Parent", "Paired change", "Fixed norm and dipole")
    else:
        baseline, control, result = "fixed49", "background", "normalized_joint"
        names = ("Previous 49", "Background only", "Poles and background")
    with (source / f"{study}_spectra.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), layout="constrained")
    for j, title in enumerate(("Be", "LiH   ·   axial, R = 3 bohr")):
        full, upper, residual, gain = axes[:, j]
        full.set_title(title, loc="left", fontsize=15, fontweight="bold")
        for i, tag in enumerate(TAGS[2 * j : 2 * j + 2]):
            block = [r for r in rows if r["tag"] == tag]
            data = {
                k: np.array([float(row[k]) for row in block])
                for k in block[0]
                if k != "tag" and block[0][k]
            }
            x, y, err = data["ha"], data[result], data[result + "_se"]
            high = x >= (0.3 if not j else 0.21)
            color = ("#006671", "#bc481e")[i]
            full.semilogy(
                x, y, color=color, lw=1.7, label=("Seed 3842", "Seed 8453")[i]
            )
            upper.plot(x[high], y[high], color=color, lw=1.7)
            upper.fill_between(
                x[high], (y - err)[high], (y + err)[high], color=color, lw=0, alpha=0.17
            )
            if i == 0:
                for key, name, style in (
                    [("eight_lines", "8 lines only", "--")]
                    if not j
                    else [("t5", "T5 CI", "--"), ("q5", "Q5 CI", ":")]
                ):
                    ref = data[key]
                    full.semilogy(x, ref, ls=style, color="#424c55", lw=1.1, label=name)
                    upper.plot(x[high], ref[high], ls=style, color="#424c55", lw=1.2)
            rho0 = data[baseline + "_rho"]
            residual.semilogy(x, rho0, ls=":", lw=1.3, color=color)
            residual.semilogy(x, data[result + "_rho"], lw=1.6, color=color)
            for key, style in ((control + "_rho", ":"), (result + "_rho", "-")):
                gain.plot(
                    x,
                    100 * (1 - (data[key] / rho0) ** 2),
                    ls=style,
                    lw=1.65,
                    color=color,
                )
        for ax in axes[:, j]:
            ax.set_xlim(x[high][0] if ax is upper else x[0], x[-1])
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.55, lw=0.65, color="#a9b9c0")
            ax.tick_params(labelsize=9)
        full.legend(loc="upper right", frameon=False, fontsize=9, ncol=2)
        full.set_ylabel("LIT below threshold")
        upper.set_ylabel("Higher peaks")
        residual.set_ylabel("Relative residual")
        gain.set_ylabel(r"Reduction in $\rho^2$ (%)")
        gain.set_xlabel("Excitation energy (Ha)")
        for ax, prior in ((residual, names[0]), (gain, names[1])):
            ax.legend(
                handles=[
                    Line2D([], [], ls=style, lw=1.65, color="#36454a", label=label)
                    for style, label in ((":", prior), ("-", names[2]))
                ],
                loc="best",
                ncol=2,
                fontsize=8,
                frameon=True,
                edgecolor="none",
            )
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", choices=("bound", "pole"), default="bound")
    args = parser.parse_args()
    plot(args.source, args.output, args.study)
