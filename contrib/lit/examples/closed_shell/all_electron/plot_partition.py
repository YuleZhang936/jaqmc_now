# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare repeated adaptive spectra and changes on independent samples."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from absorption import PAIRS
from audit import DATA
from audit_local import TAGS, means, se
from audit_partition import partial


def plot(source: Path, output: Path) -> None:
    """Show the whole spectrum, continuum, residual and paired selection history."""
    fig, axes = plt.subplots(
        4, 2, figsize=(12, 11), layout="constrained", height_ratios=[1, 1, 1, 0.85]
    )
    colors = ("#116589", "#b4461f")
    for j, system in enumerate(("Be", "LiH, axial")):
        full, tail, defect, steps = axes[:, j]
        tags = TAGS[2 * j : 2 * j + 2]
        with np.load(DATA / f"{tags[0]}.npz") as parent:
            x = parent["omega"]
            threshold = float(parent["ion_threshold"])
        full.set_title(system, fontsize=15, fontweight="bold")
        above = x >= threshold
        for ax in full, defect:
            ax.axvspan(threshold, x[-1], color="#e9eff3")
            ax.set_xlim(x[0], x[-1])
        tail.set_xlim(threshold, x[-1])
        for i, tag in enumerate(tags):
            with np.load(source / f"{tag}_partition.npz") as d:
                history = d["history"][:, :, 1]
                label = str(d["seed"])
                color = colors[i]
                y = history[:, :, 0].mean(0) / d["ground"].mean()
                rho = np.sqrt(history[:, :, 1].mean(0) / d["mass"][:, 1].mean())
                full.semilogy(x, y[-1], color=color, lw=1.6, label=f"Seed {label}")
                for h, style in ((0, ":"), (-1, "-")):
                    tail.plot(x[above], y[h, above], color=color, ls=style, lw=1.5)
                    defect.semilogy(x, rho[h], color=color, ls=style, lw=1.5)
                raw = means(history[:, :, 1])
                improvement = 100 * (1 - raw / raw[:, :1]).mean(2)
                rounds = np.arange(len(improvement[0]))
                steps.errorbar(
                    rounds + 0.04 * (2 * i - 1),
                    improvement[0],
                    yerr=se(improvement),
                    color=color,
                    fmt="o-",
                    ms=4,
                    capsize=3,
                    lw=1.4,
                    label=f"Test {label}",
                )
                chosen = d["chosen"]
                accepted = [d["gains"][h, k, 1] for h, k in enumerate(chosen)]
                steps.plot(
                    rounds,
                    100 * np.r_[0, accepted],
                    color=color,
                    ls=":",
                    lw=1.5,
                    label=f"Tune {label}",
                )
                if i == 0 and j == 0:
                    subset = x <= 0.336
                    full.semilogy(
                        x[subset],
                        partial(d["z"][subset]),
                        color="#303636",
                        ls="--",
                        lw=1.0,
                        label="8 tabulated lines",
                    )
                    for peak, dip in PAIRS[:2]:
                        tail.axvline(peak, ls="--", color="#3a3c40", alpha=0.55, lw=1)
                        tail.axvline(dip, ls=":", color="#3a3c40", alpha=0.55, lw=1)
        full.legend(fontsize=8, loc="upper right", frameon=False)
        steps.legend(fontsize=8, loc="best", ncol=2, frameon=False)
        steps.axhline(0, lw=0.8, color="#454950")
        steps.set_xlabel("Accepted groups")
        defect.set_xlabel("Excitation energy (Ha)")
        for ax in full, tail, defect, steps:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#d0d4d7", alpha=0.5, lw=0.7)
        full.set_ylabel("LIT norm squared")
        tail.set_ylabel("Above threshold")
        defect.set_ylabel("Relative residual")
        steps.set_ylabel("Mean reduction in\nsquared residual (%)")
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.source, args.output)
