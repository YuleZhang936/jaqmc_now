# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Show fixed-frequency comparisons and the contact-enriched quadrature."""

import matplotlib.pyplot as plt
import numpy as np
from audit import DATA, HERE, control


def plot() -> None:
    """Plot the two spectral windows and contributions to the full defect."""
    fig, axes = plt.subplots(
        1, 3, figsize=(14.6, 5.1), gridspec_kw={"width_ratios": [1, 1, 1.18]}
    )
    reference_x, reference_y = control("lih")
    for i, (x0, x1) in enumerate(((0.118, 0.149), (0.203, 0.249))):
        ax = axes[i]
        ax.plot(
            reference_x,
            reference_y / 1000,
            label="Frozen-core CI",
            color="#1d3049",
            lw=2.4,
        )
        for tag, label, color, style in (
            ("both", "Baseline", "#8b99a6", "--"),
            ("polar", "Conditioned + polarization", "#047c80", "-"),
            ("contact", "Conditioned + contact", "#d36a30", "-"),
        ):
            with np.load(DATA / f"lih_{tag}.npz") as d:
                ax.plot(
                    d["omega"],
                    d["signed_lit"][0] / 1000,
                    label=label,
                    color=color,
                    lw=2,
                    ls=style,
                )
        ax.set_xlim(x0, x1)
        ax.set_ylim(0, 110 if i == 0 else 37)
        ax.set_xlabel("Frequency (Ha)")
        ax.set_title(
            ["First maximum  ·  seed 3842", "Higher peaks  ·  seed 3842"][i],
            loc="left",
            weight="bold",
            pad=10,
        )
    axes[0].set_ylabel("Axial LIT  (thousands)")
    ax = axes[-1]
    with np.load(HERE / "contact_check.npz") as d:
        ee = d["sums"][:, :, 1].sum(axis=1)
    for j, (label, color) in enumerate(
        (("Conditioned", "#4569a8"), ("With contact", "#d36a30"))
    ):
        bins = ee[j, :, 1] / ee[j, :, 3].sum()
        heights = np.r_[bins[:5], bins[5:].sum()]
        ax.bar(
            np.arange(6) + (j - 0.5) * 0.39,
            heights,
            width=0.38,
            color=color,
            label=label,
        )
    ax.set_xticks(np.arange(6), [".025", ".05", ".10", ".20", ".40", "∞"])
    ax.set_xlabel("Upper edge of minimum e–e distance bin (bohr)")
    ax.set_ylabel(r"Contribution to $\rho^2$")
    ax.set_title("Fresh validation at fitted peaks", loc="left", weight="bold", pad=10)
    ax.set_ylim(0, 325)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    for panel in axes:
        panel.spines[["top", "right"]].set_visible(False)
        panel.grid(axis="y", color="#dae3eb", lw=0.7)
        panel.set_axisbelow(True)
    fig.suptitle(
        "LiH    /    Conditioning the residual ion",
        x=0.05,
        y=0.97,
        ha="left",
        fontsize=16,
        color="#1d3049",
        weight="bold",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.9),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.681,
        0.835,
        "Independent contact sampling  ·  seed 8453 models",
        color="#456080",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.15, top=0.73, wspace=0.26)
    fig.savefig(HERE / "conditioned.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
