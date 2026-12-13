# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Plot the two full atomic grids and every pointwise error."""

from pathlib import Path

import numpy as np
from audit import hydrogen
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

HERE = Path(__file__).resolve().parent
NAVY = "#132c45"
TEAL = "#00786c"
AMBER = "#b45523"
SLATE = "#496079"


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": NAVY,
            "axes.labelcolor": SLATE,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
        }
    )
    fig, axs = plt.subplots(
        2, 2, figsize=(12.5, 7.4), sharex="col", gridspec_kw={"height_ratios": [1.9, 1]}
    )
    fig.subplots_adjust(
        left=0.083, right=0.972, top=0.781, bottom=0.142, hspace=0.24, wspace=0.22
    )
    fig.text(0.038, 0.935, "Broadband dipole response", fontsize=21, weight="bold")
    fig.text(
        0.038,
        0.886,
        "1,201 frequencies per atom    /    Lorentz half-width 0.003 Ha"
        "    /    Development benchmarks",
        color=SLATE,
        fontsize=11.5,
    )
    for col, name in enumerate(("h", "he")):
        ax, err = axs[:, col]
        with np.load(HERE / "results" / f"{name}.npz") as a:
            x = a["omega"]
            ref = (
                hydrogen(x, 0.003)
                if name == "h"
                else np.loadtxt(
                    HERE.parent / "closed_shell" / "frequency_he_10000.csv",
                    delimiter=",",
                    skiprows=1,
                )[:, 3]
            )
            y = a["signed_lit"][0]
            for panel in (ax, err):
                panel.axvspan(float(a["adjusted_threshold"]), x[-1], color="#eef5f8")
                panel.set_xlim(x[0], x[-1])
                panel.grid(axis="y", color="#d8e2e9", lw=0.75)
                for edge in ("top", "left", "right"):
                    panel.spines[edge].set_visible(False)
                panel.spines["bottom"].set_color("#c2cdd6")
                panel.tick_params(length=0, pad=6)
            ax.set_title(
                "Hydrogen" if col == 0 else "Helium",
                fontsize=14,
                loc="left",
                weight="bold",
                pad=13,
            )
            ax.semilogy(
                x, a["orbital_lit"][0], color=AMBER, lw=1.15, label="Finite basis"
            )
            ax.semilogy(x, y, color=TEAL, lw=3.2, label="Extrapolation + continuation")
            ax.semilogy(x, ref, color=NAVY, lw=1.25, ls=(0, (4, 3)), label="Reference")
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda value, _: f"{value:,.0f}")
            )
            ax.text(
                0.965,
                0.915,
                "Above estimated threshold",
                transform=ax.transAxes,
                ha="right",
                color=SLATE,
                fontsize=9,
            )
            error = abs(y / ref - 1)
            err.fill_between(x, error, 0, color="#b2dfd6", alpha=0.65)
            err.plot(x, error, color=TEAL, lw=1.5)
            if name == "he":
                extra = np.searchsorted(x, [0.89675 - 1e-8, 0.90050 - 1e-8])
                err.scatter(x[extra], error[extra], color=AMBER, s=20, zorder=4)
                err.annotate(
                    "Two extra maxima",
                    xy=(x[extra[-1]], error[extra[-1]]),
                    xytext=(0.814, 0.016),
                    color=AMBER,
                    fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": AMBER},
                )
            err.axhline(0.02, color=AMBER, lw=1.2, ls="--")
            err.set_ylim(0, 0.023)
            err.set_yticks([0, 0.01, 0.02])
            err.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            err.set_xlabel("Excitation energy (Ha)", labelpad=10)
            err.text(
                0.97,
                0.717,
                f"Max {max(error):.2%}",
                color=NAVY,
                weight="bold",
                transform=err.transAxes,
                ha="right",
            )
    axs[0, 0].set_ylabel("Dipole LIT, log scale")
    axs[1, 0].set_ylabel("Relative error")
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.977, 0.981),
        frameon=False,
        ncol=3,
        columnspacing=1.4,
    )
    fig.text(
        0.04,
        0.042,
        "References     H  ·  oscillator-strength sum and continuum integral"
        "      He  ·  repository benchmark",
        color=SLATE,
        fontsize=9.5,
    )
    fig.savefig(HERE / "atomic.png", dpi=160)


if __name__ == "__main__":
    main()
