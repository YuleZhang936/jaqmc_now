# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Plot a radial convergence test and the independently evaluated neural spectra."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from absorption import PAIRS
from audit import DATA
from audit_channels import lih_curves
from audit_local import TAGS


def plot(folder: Path, output: Path) -> None:
    """Compare radial convergence, ionization structure and residuals."""
    fig, axes = plt.subplots(4, 2, figsize=(12.8, 12.8), layout="constrained")
    colors = ("#075e83", "#c24e1f")
    with np.load(folder / "radial_limit.npz") as h:
        x = h["omega"]
        for i, (label, color) in enumerate(
            zip(("R", "1.5 R", "2 R"), (*colors, "#16875c"), strict=True)
        ):
            y = h[f"fine_{i}_strength"]
            error = 100 * abs(y / h["reference"] - 1)
            axes[0, 0].semilogy(x, error, lw=1.55, color=color, label=label)
            axes[0, 1].semilogy(
                x, h[f"fine_{i}_rho"], lw=1.55, color=color, label=label
            )
        for ax in axes[0]:
            ax.axvspan(0.5, x[-1], color="#edf4f7", zorder=0)
            ax.set_xlim(x[0], x[-1])
            ax.legend(ncol=3, loc="upper left")
        axes[0, 0].set_title("H   |   Error against the Coulomb spectrum", loc="left")
        axes[0, 0].set_ylabel("Pointwise error (%)")
        axes[0, 1].set_title("H   |   Full equation on new radial nodes", loc="left")
        axes[0, 1].set_ylabel("Relative residual")
    for col, system in enumerate(("Be", "LiH")):
        full, tail, defect = axes[1:, col]
        tags = TAGS[2 * col : 2 * col + 2]
        with np.load(DATA / f"{tags[0]}.npz") as parent:
            start = float(parent["ion_threshold"])
        for tag, color in zip(tags, colors, strict=True):
            with np.load(folder / f"{tag}_shells.npz") as d:
                name = str(d["seed"])
                x = d["omega"]
                grid = np.r_[x, d["prediction"][1:]]
                y, r = np.concatenate(
                    (d["step_3_groups"], d["step_3_prediction"][:, :, 1:]), axis=-1
                ).mean(0)
                error = np.concatenate(
                    (d["paired_groups"], d["paired_prediction"][:, :, 1:]), axis=-1
                ).mean(0)[1]
                compact = d["compact_groups"][:, 0].mean(0)
                mass = d["mass"].mean()
                full.semilogy(grid, y, color=color, lw=1.5, label=name)
                tail.plot(
                    x,
                    compact,
                    color=color,
                    alpha=0.8,
                    lw=1.25,
                    ls=":",
                    label=f"Compact {name}",
                )
                tail.plot(grid, y, color=color, lw=1.6, label=f"Final {name}")
                defect.semilogy(
                    grid, np.sqrt(error / mass), color=color, ls=":", lw=1.35
                )
                defect.semilogy(
                    grid, np.sqrt(r / mass), color=color, lw=1.6, label=name
                )
        for ax in full, tail, defect:
            ax.axvspan(x[-1], grid[-1], color="#feebc9", alpha=0.65, zorder=0)
            ax.set_xlim(grid[0], grid[-1])
        full.axvline(start, color="#677780", lw=1)
        full.set_title(f"{system}   |   Independent spectrum, η = 0.003 Ha", loc="left")
        full.set_ylabel("LIT norm squared")
        full.legend(ncol=2, loc="upper right")
        defect.set_title(
            f"{system}   |   Before (dotted) and after correction", loc="left"
        )
        defect.set_ylabel("Relative residual")
        defect.legend(loc="upper right")
        tail.set_xlim(start, grid[-1])
        tail.set_ylabel("LIT norm squared")
        if col == 0:
            tail.set_title(
                "Be   |   Absorption (solid) and transmission (dashed)", loc="left"
            )
            for a, b in PAIRS:
                tail.axvline(a, color="#495663", lw=0.8, alpha=0.75, zorder=1)
                tail.axvline(b, color="#495663", lw=0.8, alpha=0.75, ls="--", zorder=1)
        else:
            tail.set_title("LiH   |   Axial response at 3 bohr", loc="left")
            curves = lih_curves(x)
            for key, ls in (("t5", "--"), ("q5", "-.")):
                full.plot(
                    x,
                    curves[key],
                    color="#4a4f50",
                    alpha=0.62,
                    lw=0.95,
                    ls=ls,
                    label=f"CI {key.upper()}",
                    zorder=1,
                )
            full.legend(loc="lower left", ncol=2)
        tail.relim()
        tail.autoscale_view()
        peak = max(
            np.max(line.get_ydata()[line.get_xdata() >= start])
            for line in tail.lines
            if len(line.get_xdata()) > 2
        )
        tail.set_ylim(0, peak * 1.35)
        tail.legend(loc="upper left", ncol=2)
    for ax in axes.ravel():
        ax.set_xlabel("Excitation energy (Ha)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.source, args.output)
