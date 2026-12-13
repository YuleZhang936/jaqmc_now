# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Plot initialization dependence and spectral accuracy on the same energy grid."""

from pathlib import Path

import numpy as np
from audit import compare
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

NAVY = "#132c45"
TEAL = "#00786c"
AMBER = "#b45523"
VIOLET = "#605696"
SLATE = "#496079"


def plot() -> None:
    curves = compare()
    x = curves["omega"]
    plt.rcParams.update({"font.size": 10, "text.color": NAVY, "axes.labelcolor": SLATE})
    fig, panels = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    fig.subplots_adjust(left=0.102, right=0.96, top=0.84, bottom=0.094, hspace=0.39)
    fig.text(
        0.052,
        0.94,
        "How much of the initial basis survives?",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.052,
        0.9,
        "Helium   /   10 NES states   /   10,000 steps"
        "   /   1,201 frequencies   /   η = 0.003 Ha",
        fontsize=11,
        color=SLATE,
    )
    for ax, title in zip(
        panels,
        (
            "He dipole LIT, TZ initialization",
            "Difference between DZ and TZ initialization",
            "Error against reference, TZ initialization",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=9, color=NAVY, weight="bold", fontsize=11)
        ax.grid(axis="y", color="#d8e2e9", lw=0.7)
        ax.set_xlim(0.75, 1.05)
        ax.tick_params(length=0, pad=5, colors=SLATE)
        ax.spines[["right", "left", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2cdd6")
    panels[0].semilogy(x, curves["tz_trained"], color=TEAL, label="192 neurons")
    panels[0].semilogy(x, curves["tz_wide"], color=VIOLET, label="384 neurons")
    panels[0].semilogy(x, curves["reference"], color=NAVY, label="Reference", ls="--")
    for name, label, color in (
        ("raw", "Raw NES", AMBER),
        ("trained", "192 neurons", TEAL),
        ("wide", "384 neurons", VIOLET),
    ):
        a, b = curves["dz_" + name], curves["tz_" + name]
        diff = 2 * abs(a - b) / (a + b)
        panels[1].semilogy(x, np.maximum(diff, 1e-5), label=label, color=color, lw=1)
    for name, label, color in (
        ("trained", "192 neurons", TEAL),
        ("wide", "384 neurons", VIOLET),
        ("trained_continued", "192 + continuation", AMBER),
    ):
        error = abs(curves["tz_" + name] / curves["reference"] - 1)
        panels[2].semilogy(x, np.maximum(error, 1e-4), label=label, color=color, lw=1.2)
    for ax in panels[1:]:
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value * 100:g}%")
        )
        ax.axhline(0.02, color=SLATE, ls="--", lw=0.8)
        ax.set_yticks([0.0001, 0.001, 0.01, 0.1, 1])
    for ax in panels:
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.005),
            frameon=False,
            ncol=3,
            fontsize=9,
            columnspacing=1.3,
        )
    panels[2].set_xlabel("Excitation energy (Ha)", labelpad=9)
    fig.savefig(Path(__file__).with_name("paired.png"), dpi=150)


if __name__ == "__main__":
    plot()
