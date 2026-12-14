# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Plot independently measured spectra and paired reductions in squared residual."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from absorption import PAIRS
from audit import DATA
from audit_local import TAGS, means, se
from audit_partition import partial
from matplotlib.lines import Line2D


def plot(source: Path, output: Path, *, study: str = "drive") -> None:
    """Compare the spectra, full residuals and controls for a shared expansion."""
    control, alternative, proposed = {
        "drive": (-2, "Untrained", "Trained"),
        "tail": (1, "Radial", "Ion change"),
        "balance": (3, "Compact only", "Joint, paired"),
    }[study]
    fig, axes = plt.subplots(
        4, 2, figsize=(12, 10.5), height_ratios=(1.12, 1, 1, 1), layout="constrained"
    )
    for j, title in enumerate(("Be", "LiH   ·   axial, R = 3 bohr")):
        full, outer, rho, gain = axes[:, j]
        full.set_title(title, fontsize=16, loc="left", fontweight="bold")
        for tag, color in zip(
            TAGS[2 * j : 2 * j + 2], ("#006671", "#bc481e"), strict=True
        ):
            with (
                np.load(source / f"{tag}_{study}_test.npz") as test,
                np.load(source / f"{tag}_{study}.npz") as model,
            ):
                z = test["z"]
                x = z.real
                threshold = float(model["threshold"])
                high = x >= threshold
                seed = int(test["seed"])
                data = means(test["history"][:, 1])
                y = data[:, -1, 0] / means(test["mass"][:, 0, 1])[:, None]
                sq = data[:, :, 1]
                r = np.sqrt(sq[0] / test["mass"][:, 1, 0].mean())
            full.semilogy(x, y[0], color=color, lw=1.6, label=f"Seed {seed}")
            a = y[0, high]
            err = se(y[:, high])
            outer.plot(x[high], a, color=color, lw=1.7)
            outer.fill_between(x[high], a - err, a + err, color=color, lw=0, alpha=0.18)
            rho.semilogy(x, r[0], color=color, lw=1.2, ls=":")
            rho.semilogy(x, r[-1], color=color, lw=1.55)
            for k, style in ((control, ":"), (-1, "-")):
                p = 100 * (1 - sq[:, k] / sq[:, 0])
                gain.plot(x, p[0], ls=style, color=color, lw=1.45)
                if k == -1:
                    gain.fill_between(
                        x, p[0] - se(p), p[0] + se(p), lw=0, color=color, alpha=0.16
                    )
        if not j:
            mask = x < 0.335
            full.semilogy(
                x[mask],
                partial(z[mask]),
                ls="--",
                lw=1,
                color="#394348",
                label="8 lines only",
            )
            for peak, dip in PAIRS[:2]:
                outer.axvline(peak, color="#434a50", ls="--", lw=1)
                outer.axvline(dip, color="#434a50", ls=":", lw=1)
        for ax in full, rho, gain:
            ax.axvspan(threshold, x[-1], color="#e8f0f1", zorder=-5)
            ax.set_xlim(x[0], x[-1])
        outer.set_xlim(threshold, x[-1])
        gain.axhline(0, color="#37454c", lw=0.85)
        for ax in axes[:, j]:
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.6, lw=0.7, color="#bcc6c8")
            ax.tick_params(labelsize=9)
        full.legend(fontsize=9, frameon=False, loc="upper right")
        for ax, prior in ((rho, "Parent"), (gain, alternative)):
            ax.legend(
                handles=[
                    Line2D([], [], color="#37454c", ls=style, label=name)
                    for style, name in ((":", prior), ("-", proposed))
                ],
                frameon=True,
                edgecolor="none",
                fontsize=8,
                ncol=2,
                loc="best",
            )
        full.set_ylabel("Full LIT")
        outer.set_ylabel("Continuum LIT")
        rho.set_ylabel("Relative residual")
        gain.set_ylabel("Reduction in $\\rho^2$ (%)")
        gain.set_xlabel("Excitation energy (Ha)")
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument(
        "--study", choices=("drive", "tail", "balance"), default="drive"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.source, args.output, study=args.study)
