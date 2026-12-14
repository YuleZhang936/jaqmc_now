# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Display full response curves, spectral defects and their spatial distribution."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from absorption import PAIRS
from audit import DATA
from audit_local import TAGS, means, se


def plot(source: Path, output: Path) -> None:
    """Compare two seeds using the same angular and spatial measurement procedure."""
    fig, axes = plt.subplots(
        4, 2, figsize=(12.5, 12), layout="constrained", height_ratios=[1, 1, 1, 0.85]
    )
    colors = ("#126184", "#b24a1c")
    for j, system in enumerate(("Be", "LiH, axial")):
        full, tail, res, space = axes[:, j]
        tags = TAGS[2 * j : 2 * j + 2]
        with np.load(DATA / f"{tags[0]}.npz") as d:
            x = d["omega"]
            threshold = float(d["ion_threshold"])
        above = x >= threshold
        for ax in full, res:
            ax.axvspan(threshold, x[-1], color="#e9eff3")
            ax.set_xlim(x[0], x[-1])
        for i, tag in enumerate(tags):
            with (
                np.load(source / f"{tag}_projected.npz") as p,
                np.load(source / f"{tag}_combined.npz") as total,
            ):
                final = total["regions"][:, 1].sum(1)
                label = str(p["seed"])
                color = colors[i]
                y = final[:, 0].mean(0) / p["ground"].mean()
                mass = p["mass"].sum(2).mean(0)
                rho = np.sqrt(final[:, 1].mean(0) / mass[1])
                old = np.sqrt(p["original"][:, 0, 1].mean(0) / mass[0])
                full.semilogy(x, y, lw=1.6, color=color, label=f"Seed {label}")
                tail.plot(x[above], y[above], lw=1.7, color=color)
                res.semilogy(
                    x,
                    old,
                    ls=":",
                    color=color,
                    lw=1.4,
                    alpha=0.85,
                    label=f"Original {label}",
                )
                res.semilogy(x, rho, color=color, lw=1.5, label=f"Combined {label}")
                # Sum the squared norms in each region before taking shares.
                region = means(total["regions"][:, 1][:, :, :, above].sum(3))
                share = 100 * region / region.sum(1, keepdims=True)
                for k, what in enumerate(("Response", "Defect")):
                    space.bar(
                        np.arange(4) + (2 * i + k - 1.5) * 0.19,
                        share[0, :, k],
                        width=0.18,
                        yerr=se(share[:, :, k]),
                        capsize=2,
                        color=color,
                        alpha=0.44 if k == 0 else 0.95,
                        label=f"{what} {label}",
                        error_kw={"elinewidth": 0.8},
                    )
        if j == 0:
            tail.set_ylim(top=tail.get_ylim()[1] * 1.15)
            for row in PAIRS[:2]:
                for value, marker in zip(row, ("Abs.", "Trans."), strict=True):
                    tail.axvline(value, color="#565e65", lw=0.9, ls="--")
                    tail.text(
                        value,
                        0.97,
                        marker,
                        transform=tail.get_xaxis_transform(),
                        va="top",
                        ha="right",
                        rotation=90,
                        fontsize=8,
                    )
        tail.set_xlim(threshold, x[-1])
        tail.set_ylim(bottom=0)
        full.legend(loc="upper right", fontsize=9, frameon=False)
        full.set_title(
            system + "   |   Dipole response after angular projection",
            loc="left",
            fontweight="bold",
        )
        tail.set_title("Above ionization", loc="left")
        res.set_title("Full equation residual", loc="left")
        res.axhline(1, c="#637179", ls="--", lw=0.8)
        res.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")
        res.set_ylim(top=max(34, res.get_ylim()[1]))
        space.set_title("Above ionization by outermost electron distance", loc="left")
        space.set_xticks(np.arange(4), ["0–10", "10–40", "40–150", ">150"])
        space.set_xlabel("Radius from nuclear charge centroid (bohr)")
        space.set_ylim(0, max(70, space.get_ylim()[1] * 1.25))
        space.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")
        for ax in full, tail, res:
            ax.set_xlabel("Energy transfer (Ha)")
        for ax in axes[:, j]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.22)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel(r"$\|X\|^2$")
    axes[1, 0].set_ylabel(r"$\|X\|^2$")
    axes[2, 0].set_ylabel(r"$\|R\|/\|\Phi\|$")
    axes[3, 0].set_ylabel("Share of squared norm (%)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.source, args.output)
