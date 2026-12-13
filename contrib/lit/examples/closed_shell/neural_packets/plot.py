# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare all six axial spectra on their original grids."""

import numpy as np
from audit import DATA, HERE, SYSTEMS, control
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK = "#122c48"
GRAY = "#50647b"
ORANGE = "#c46426"
TEAL = "#008375"


def plot() -> None:
    labels = (
        "He",
        "H₂⁺",
        "H₂",
        "HeH⁺",
        "H₃⁺",
        "LiH",
    )
    controls = (
        "reference",
        "prolate",
        "finite CI",
        "finite CI",
        "finite CI",
        "frozen-core CI",
    )
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": GRAY})
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 9.4))
    fig.subplots_adjust(
        left=0.08, right=0.96, top=0.82, bottom=0.102, hspace=0.48, wspace=0.22
    )
    fig.text(
        0.055,
        0.941,
        "Dipole spectra from a single neural ground state",
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.055,
        0.902,
        "Direct axial LIT    /    η = 0.003 Ha    /    192 response features"
        "    /    5 independent validation groups",
        fontsize=11,
        color=GRAY,
    )
    for ax, name, title, refname in zip(
        axes.flat, SYSTEMS, labels, controls, strict=True
    ):
        for tag, color in (("", ORANGE), ("_env", TEAL)):
            if tag and name == "he":
                continue
            with np.load(DATA / f"{name}{tag}.npz") as data:
                ax.semilogy(data["omega"], data["signed_lit"][0], color=color, lw=1.6)
        x, y = control(name)
        ax.semilogy(x, y, color=INK, ls=(0, (3, 2)), lw=1.2)
        ax.set_xlim(x[0], x[-1])
        ax.set_title(title, loc="left", weight="bold", fontsize=13, color=INK, pad=9)
        ax.set_title(refname, loc="right", fontsize=10, color=GRAY, pad=9)
        ax.grid(axis="y", color="#dae4e9", lw=0.8)
        ax.tick_params(which="both", length=0, pad=5, colors=GRAY)
        ax.spines[["right", "left", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2cdd6")
        ax.xaxis.set_major_locator(MaxNLocator(7))
    fig.legend(
        [
            Line2D([], [], color=ORANGE, lw=2),
            Line2D([], [], color=TEAL, lw=2),
            Line2D([], [], color=INK, ls=(0, (3, 2)), lw=1.5),
        ],
        ["Single ground", "With molecular distance moments", "Independent comparison"],
        loc="center left",
        bbox_to_anchor=(0.046, 0.867),
        frameon=False,
        ncol=3,
    )
    fig.text(0.52, 0.048, "Excitation energy (Ha)", ha="center", fontsize=11)
    fig.text(0.018, 0.46, "Axial LIT (atomic units)", rotation=90, ha="center")
    fig.savefig(HERE / "spectra.png", dpi=155)


if __name__ == "__main__":
    plot()
