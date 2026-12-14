# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Plot full spectra, matched continuum structure and independent residuals."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from absorption import PAIRS
from audit import DATA
from audit_local import TAGS, means, se
from audit_partition import partial
from matplotlib.lines import Line2D


def plot(source: Path, output: Path) -> None:
    """Show both seeds on identical above-threshold axes before and after fitting."""
    fig, axes = plt.subplots(
        4,
        2,
        figsize=(12, 10.5),
        layout="constrained",
        height_ratios=[1.1, 0.9, 0.9, 1.05],
    )
    for j, title in enumerate(("Be", "LiH    ·    axial, R = 3 bohr")):
        full, old, new, res = axes[:, j]
        full.set_title(title, fontsize=16, loc="left", fontweight="bold")
        for tag, color in zip(
            TAGS[j * 2 : j * 2 + 2], ("#036974", "#bf4c28"), strict=True
        ):
            with (
                np.load(source / f"{tag}_match_test.npz") as d,
                np.load(source / f"{tag}_match.npz") as model,
            ):
                z = d["z"]
                x = z.real
                threshold = float(model["threshold"])
                above = x >= threshold
                ground = means(d["mass"][:, 0, 1])
                values = means(d["history"][:, 1][:, [0, -1]])
                y = values[:, :, 0] / ground[:, None, None]
                rho = np.sqrt(values[0, :, 1] / d["mass"][:, 1, 0].mean())
                seed = int(d["seed"])
            full.semilogy(x, y[0, 1], color=color, lw=1.65, label=f"Seed {seed}")
            for i, ax in enumerate((old, new)):
                curve = y[0, i, above]
                err = se(y[:, i, above])
                ax.plot(x[above], curve, color=color, lw=1.7)
                ax.fill_between(
                    x[above], curve - err, curve + err, color=color, lw=0, alpha=0.17
                )
            res.semilogy(x, rho[0], color=color, lw=1.35, ls=":")
            res.semilogy(x, rho[1], color=color, lw=1.5)
        if j == 0:
            mask = x < 0.335
            full.semilogy(
                x[mask],
                partial(z[mask]),
                lw=1,
                color="#3a3c3f",
                ls="--",
                label="8 lines only",
            )
            for peak, dip in PAIRS[:2]:
                for ax in old, new:
                    ax.axvline(peak, color="#555b60", lw=1, ls="--")
                    ax.axvline(dip, color="#555b60", lw=1, ls=":")
        bottom = min(ax.get_ylim()[0] for ax in (old, new))
        top = max(ax.get_ylim()[1] for ax in (old, new))
        for ax in old, new:
            ax.set_ylim(bottom, top)
            ax.set_xlim(threshold, x[-1])
        for ax in full, res:
            ax.axvspan(threshold, x[-1], color="#e9eff0", zorder=-5)
            ax.set_xlim(x[0], x[-1])
        for ax in axes[:, j]:
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.5, color="#bdc5c9", lw=0.65)
            ax.tick_params(labelsize=9)
        full.set_ylabel("Full LIT")
        old.set_ylabel("Continuum\nprevious solution")
        new.set_ylabel("Continuum\nmatched + refined")
        res.set_ylabel("Relative residual")
        res.set_xlabel("Excitation energy (Ha)")
        full.legend(fontsize=9, frameon=False, loc="upper right")
        res.legend(
            handles=[
                Line2D([], [], color="#394348", ls=style, label=name)
                for style, name in ((":", "Previous"), ("-", "Matched + refined"))
            ],
            loc="upper right",
            frameon=False,
            fontsize=9,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.source, args.output)
