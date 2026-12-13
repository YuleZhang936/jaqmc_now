# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Show the two independent tests of the atomic response."""

import matplotlib.pyplot as plt
import numpy as np
from atomic_lines import LEVELS, window
from audit import DATA, HERE, control


def plot() -> None:
    """Plot the unshifted axial norm and strong residual with NIST line markers."""
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7.2), sharex="col", gridspec_kw={"height_ratios": [1.45, 1]}
    )
    blue = "#335da1"
    green = "#008476"
    ochre = "#be5c27"
    ink = "#203348"
    runs = [
        [("he_window", "Fixed nucleus", blue), ("he_recoil", "Finite mass", green)],
        [("be", "Seed 3842", blue), ("be_repeat", "Seed 8453", ochre)],
    ]
    ref_x, ref = control("he")
    axes[0, 0].plot(
        ref_x, ref, color="#899caa", lw=3.2, label="Folded control", alpha=0.7
    )
    for col, atom in enumerate(["he", "be"]):
        top, bottom = axes[:, col]
        for tag, label, color in runs[col]:
            with np.load(DATA / f"{tag}.npz") as d:
                x = d["omega"]
                y, rho = (
                    window(d)
                    if col == 0
                    else (d["signed_lit"][0], d["equation_relative_residual"][0])
                )
                top.plot(x, y, color=color, lw=1.6, label=label)
                bottom.plot(x, rho, color=color, lw=1.6)
        for i, line in enumerate(LEVELS[atom]):
            top.axvline(
                line, color=ink, ls=":", lw=1.1, label="NIST" if i == 0 else None
            )
        bottom.axhline(0.01, color="#9d3348", ls="--", lw=1.25)
        bottom.set_xlabel("Frequency (Ha)")
        bottom.set_xlim((0.75, 0.89) if col == 0 else (0.164, 0.31))
        top.set_title(
            ["He I   /   two electrons", "Be I   /   four electrons"][col],
            loc="left",
            weight="bold",
            pad=30,
        )
        top.legend(
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.0),
            ncol=4,
            frameon=False,
            fontsize=9,
            columnspacing=1.05,
        )
        for panel in (top, bottom):
            panel.set_yscale("log")
            panel.spines[["top", "right"]].set_visible(False)
            panel.set_axisbelow(True)
            panel.grid(axis="y", color="#d8e0ea", lw=0.65)
    axes[0, 0].set_ylabel("Axial LIT")
    axes[1, 0].set_ylabel("Relative equation residual")
    axes[1, 0].set_ylim(0.00008, 0.02)
    axes[1, 1].set_ylim(0.005, 180)
    for ax in axes[1]:
        ax.text(
            0.98,
            0.011,
            "1% target",
            ha="right",
            va="bottom",
            color="#9d3348",
            transform=ax.get_yaxis_transform(),
            fontsize=9,
        )
    fig.suptitle(
        "Atomic line positions and equation residuals",
        ha="left",
        x=0.08,
        y=0.982,
        color=ink,
        fontsize=17,
        weight="bold",
    )
    fig.subplots_adjust(
        top=0.81, bottom=0.10, left=0.085, right=0.978, wspace=0.18, hspace=0.12
    )
    fig.savefig(HERE / "atoms.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
