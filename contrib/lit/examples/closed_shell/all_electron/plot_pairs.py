# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare independent axial LiH spectra at fixed geometry and broadening."""

import matplotlib.pyplot as plt
import numpy as np
from audit import DATA, HERE, control


def plot() -> None:
    """Plot the peak displacement and higher structure at native grid points."""
    fig, (first, band) = plt.subplots(
        1, 2, figsize=(13.4, 5.3), gridspec_kw={"width_ratios": [1, 1.5]}
    )
    rx, ry = control("lih")
    cases = [
        ("ext", "Single electron", "#b95632", "-"),
        ("sample", "Correlated pair", "#9673b5", "-"),
        ("both", "Pair + local ion", "#087e72", "--"),
        ("wide", "Wider pair + local ion", "#186bc2", "-"),
    ]
    for ax in (first, band):
        ax.plot(rx, ry, color="#192f45", lw=2.5, label="Frozen-core CI")
        for tag, name, color, style in cases:
            with np.load(DATA / f"lih_{tag}.npz") as d:
                ax.plot(
                    d["omega"],
                    d["signed_lit"][0],
                    color=color,
                    label=name,
                    ls=style,
                    lw=1.75,
                )
        ax.set_xlabel("Frequency (Ha)")
        ax.grid(axis="y", color="#dae3eb", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    first.set_title("First maximum", loc="left", weight="bold", pad=10)
    first.set_ylabel("Axial LIT")
    first.set_xlim(0.115, 0.165)
    first.set_ylim(bottom=0)
    first.axvline(0.131, color="#192f45", lw=1, ls=":")
    band.set_title("Full band", loc="left", weight="bold", pad=10)
    band.set_yscale("log")
    band.set_xlim(0.05, 0.4)
    band.set_ylabel("Axial LIT  (log scale)")
    fig.suptitle(
        "LiH   /   Two active electrons and the residual ion",
        x=0.06,
        ha="left",
        y=0.97,
        fontsize=16,
        weight="bold",
        color="#192f45",
    )
    fig.legend(
        *first.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.05, 0.9),
        ncol=5,
        frameon=False,
        fontsize=10,
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.735, bottom=0.14, wspace=0.24)
    fig.savefig(HERE / "pairs.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
