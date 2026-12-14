# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Plot paired spectral and residual checks with independent sampling errors."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from absorption import PAIRS
from audit import DATA
from audit_local import TAGS, means, se
from audit_partition import partial
from matplotlib.lines import Line2D


def plot(source: Path, output: Path, *, scatter: bool = False) -> None:
    """Show the full band, continuum and effect of the selected shape changes."""
    stage = "scatter" if scatter else "resonant"
    observable = "history" if scatter else "metrics"
    fig, axes = plt.subplots(
        4,
        2,
        figsize=(12.8, 10.8),
        layout="constrained",
        height_ratios=[1.15, 1, 1, 0.9],
    )
    colors = ("#086a81", "#b44b21")
    for j, title in enumerate(("Be", "LiH   ·   axial, R = 3 bohr")):
        full, tail, rho, change = axes[:, j]
        full.set_title(title, fontsize=15, fontweight="bold", loc="left")
        for i, tag in enumerate(TAGS[2 * j : 2 * j + 2]):
            with (
                np.load(source / f"{tag}_{stage}_test.npz") as d,
                np.load(DATA / f"{tag}.npz") as parent,
            ):
                data = d[observable][:, 1][:, [0, int(d["choice"])]]
                ground = means(d["mass"][:, 0, 1])
                mass = d["mass"][:, 1, 0].mean()
                z = d["z"]
                threshold = float(parent["ion_threshold"])
                label = f"Seed {int(d['seed'])}"
            x = z.real
            above = x >= threshold
            norm = means(data[:, :, 0]) / ground[:, None, None]
            sq = means(data[:, :, 1])
            residual = np.sqrt(sq[0] / mass)
            gain = 100 * (1 - sq[:, 1] / sq[:, 0])
            color = colors[i]
            full.semilogy(x, norm[0, 1], color=color, lw=1.6, label=label)
            tail.plot(x[above], norm[0, 1, above], color=color, lw=1.5)
            error = se(norm[:, 1])
            tail.fill_between(
                x[above],
                (norm[0, 1] - error)[above],
                (norm[0, 1] + error)[above],
                color=color,
                alpha=0.17,
                lw=0,
            )
            rho.semilogy(x, residual[0], ls=":", color=color, lw=1.5)
            rho.semilogy(x, residual[1], color=color, lw=1.5)
            change.plot(x, gain[0], color=color, lw=1.45)
            change.fill_between(
                x, gain[0] - se(gain), gain[0] + se(gain), color=color, alpha=0.14, lw=0
            )
        if j == 0:
            mask = x <= 0.335
            full.semilogy(
                x[mask],
                partial(z[mask]),
                color="#343738",
                ls="--",
                lw=1,
                label="8 lines only",
            )
            for peak, dip in PAIRS[:2]:
                tail.axvline(peak, ls="--", color="#4b5356", lw=1)
                tail.axvline(dip, ls=":", color="#4b5356", lw=1)
        for ax in full, change, rho:
            ax.axvspan(threshold, x[-1], color="#edf0f2", zorder=-5)
            ax.set_xlim(x[0], x[-1])
        for ax in axes[:, j]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#c2ccce", lw=0.65, alpha=0.5)
            ax.tick_params(labelsize=9)
        full.legend(frameon=False, loc="upper right", fontsize=9)
        rho.legend(
            handles=[
                Line2D([], [], ls=ls, color="#363b40", label=name)
                for ls, name in ((":", "Parent"), ("-", "Updated"))
            ],
            loc="upper right",
            fontsize=9,
            frameon=False,
        )
        change.axhline(0, color="#3a4245", lw=0.85)
        change.set_xlabel("Excitation energy (Ha)")
        tail.set_xlim(threshold, x[-1])
        full.set_ylabel("LIT norm squared")
        tail.set_ylabel("LIT above threshold")
        rho.set_ylabel("Relative residual")
        change.set_ylabel("Reduction in squared\nresidual (%)")
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scatter", action="store_true", help="Plot the subsequent open ion study"
    )
    args = parser.parse_args()
    plot(args.source, args.output, scatter=args.scatter)
