# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Plot the measured spectra and the independent strong residual."""

import matplotlib.pyplot as plt
import numpy as np
from audit import DATA, HERE, control


def plot() -> None:
    """Draw the three systems with native grids and common line styles."""
    fig, panels = plt.subplots(
        2, 3, figsize=(15.2, 7.6), sharex="col", gridspec_kw={"height_ratios": [2.3, 1]}
    )
    cases = [
        ("he_dense", "He", "he", "reference"),
        ("h2_dense", "H₂   ·   1.4 bohr", "h2_env", "CI"),
        ("lih_ext", "LiH   ·   3.0 bohr", "lih_env", "frozen-core CI"),
    ]
    for col, (tag, label, base, ref) in enumerate(cases):
        top, bottom = panels[:, col]
        name = tag.split("_")[0]
        rx, ry = control(name)
        top.set_title(label, loc="left", weight="bold", fontsize=14, pad=34)
        top.semilogy(rx, ry, c="#192f45", lw=2.7, label=ref)
        with np.load(HERE.parent / "neural_packets" / "results" / f"{base}.npz") as old:
            top.semilogy(
                old["omega"],
                old["signed_lit"][0],
                c="#ae6853",
                alpha=0.85,
                lw=1.25,
                label="earlier packets",
            )
        with np.load(DATA / f"{tag}.npz") as new:
            x = new["omega"]
            top.semilogy(
                x, new["signed_lit"][0], c="#00a38b", lw=1.75, ls="--", label="with ion"
            )
            bottom.semilogy(
                x, new["equation_relative_residual"][0], c="#007a71", lw=1.5
            )
            bottom.set_xlim(x[0], x[-1])
        if name == "he":
            with np.load(DATA / "he_repeat.npz") as repeat:
                bottom.semilogy(
                    repeat["omega"],
                    repeat["equation_relative_residual"][0],
                    c="#9163b6",
                    lw=1,
                    label="second seed",
                )
            bottom.legend(frameon=False, fontsize=9, loc="upper right")
        bottom.axhline(0.01, c="#526880", ls=":", lw=1.5)
        bottom.set_ylim(0.006, bottom.get_ylim()[1] * 1.1)
        bottom.set_xlabel("Frequency (Ha)")
        top.legend(
            frameon=False,
            loc="lower left",
            bbox_to_anchor=(0, 1),
            ncol=3,
            fontsize=9,
            columnspacing=1.1,
            handlelength=1.6,
            borderaxespad=0,
        )
        for panel in (top, bottom):
            panel.grid(axis="y", color="#dae3eb", lw=0.7)
            panel.spines[["top", "right"]].set_visible(False)
            panel.tick_params(labelsize=9)
    panels[0, 0].set_ylabel("Axial LIT  (log scale)")
    panels[1, 0].set_ylabel("Relative residual")
    fig.suptitle(
        "Dipole response with an explicit residual ion",
        x=0.055,
        ha="left",
        y=0.98,
        fontsize=18,
        weight="bold",
        color="#192f45",
    )
    fig.text(
        0.055,
        0.92,
        "Half-width 0.003 Ha    /    Five held-out groups    /    "
        "Dotted lines mark a 1% residual",
        color="#455c72",
        fontsize=11,
    )
    fig.subplots_adjust(
        left=0.06, right=0.982, top=0.79, bottom=0.095, wspace=0.23, hspace=0.12
    )
    fig.savefig(HERE / "spectra.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
