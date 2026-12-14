# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Show the full band, continuum and equation errors on independent samples."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from audit import DATA
from audit_channels import BE_FEATURES, lih_curves
from audit_local import TAGS


def plot(folder: Path, output: Path) -> None:
    """Show the two seeds for each system with reference markers and controls."""
    fig, axes = plt.subplots(4, 2, figsize=(12, 12.3), layout="constrained")
    colors = ("#125881", "#c35022")
    for j, system in enumerate(("Be", "LiH")):
        full, tail, added, defect = axes[:, j]
        tags = TAGS[2 * j : 2 * j + 2]
        with np.load(DATA / f"{tags[0]}.npz") as parent:
            threshold = float(parent["ion_threshold"])
            x = parent["omega"]
        above = x >= threshold
        for ax in full, defect:
            ax.axvspan(threshold, x[-1], color="#eff4f7", zorder=0)
            ax.set_xlim(x[0], x[-1])
        tail.set_xlim(threshold, x[-1])
        added.set_xlim(threshold, x[-1])
        for tag, color in zip(tags, colors, strict=True):
            with np.load(folder / f"{tag}_channels.npz") as d:
                name = str(d["seed"])
                y, err = d["complete_groups"].mean(0)
                locked = d["locked_groups"][:, 0].mean(0)
                adaptive, error = d["adaptive_groups"].mean(0)
                old = d["constrained_groups"][:, 0].mean(0)
                rho = np.sqrt(err / d["mass"].mean())
                full.semilogy(x, y, color=color, label=f"Complete {name}", lw=1.65)
                defect.semilogy(
                    x,
                    np.sqrt(error / d["mass"].mean()),
                    color=color,
                    lw=1.25,
                    ls=":",
                    alpha=0.75,
                )
                defect.semilogy(x, rho, color=color, lw=1.5)
                added.plot(
                    x[above],
                    adaptive[above],
                    color=color,
                    ls=":",
                    lw=1.55,
                    label=f"Adaptive {name}",
                )
                added.plot(
                    x[above], y[above], color=color, lw=1.65, label=f"Complete {name}"
                )
                tail.plot(
                    x[above],
                    old[above],
                    color=color,
                    alpha=0.6,
                    ls=":",
                    lw=1.55,
                    label=f"Previous {name}",
                )
                tail.plot(
                    x[above],
                    locked[above],
                    color=color,
                    lw=1.65,
                    label=f"Locked {name}",
                )
        if j == 0:
            for value, label in zip(
                BE_FEATURES[:2], ("Absorption", "Transmission"), strict=True
            ):
                tail.axvline(value, ls="--", color="#595959", lw=0.9)
                tail.text(
                    value,
                    0.97,
                    label,
                    transform=tail.get_xaxis_transform(),
                    va="top",
                    ha="right",
                    rotation=90,
                    fontsize=9,
                    color="#484848",
                )
        else:
            ci = lih_curves(x)
            for key, style in (("t5", "--"), ("q5", ":")):
                full.semilogy(
                    x,
                    ci[key],
                    color="#313135",
                    alpha=0.78,
                    ls=style,
                    lw=1.15,
                    label=f"CI {key.upper()}",
                )
        defect.axhline(1, color="#4e565d", ls="--", lw=1)
        full.set_ylabel("Squared response norm")
        tail.set_ylabel("Squared response norm")
        defect.set_ylabel("Relative equation residual")
        tail.set_ylim(bottom=0)
        added.set_ylabel("Squared response norm")
        added.set_ylim(0, added.get_ylim()[1] * 1.3)
        added.legend(frameon=False, ncol=2, fontsize=8.5, loc="upper right")
        for ax, title in zip(
            axes[:, j],
            (
                "Full band",
                "Ionization region · solver",
                "Ionization region · channels",
                "Complete equation",
            ),
            strict=True,
        ):
            ax.set_title(f"{system}    {title}", loc="left", weight="bold", size=12)
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("Excitation energy (Ha)")
        full.legend(frameon=False, ncol=2, fontsize=8.5)
        tail.legend(frameon=False, ncol=1, fontsize=8.5, loc="upper right")
    fig.savefig(output, dpi=175)
    plt.close(fig)


def plot_pairs(folder: Path, output: Path) -> None:
    """Show independent band estimates and conditional optimization bounds."""
    fig, axes = plt.subplots(4, 2, figsize=(12, 12.8), layout="constrained")
    colors = ("#005b82", "#c35022")
    for j, system in enumerate(("Be", "LiH")):
        full, tail, residual, gain = axes[:, j]
        tags = TAGS[2 * j : 2 * j + 2]
        with np.load(DATA / f"{tags[0]}.npz") as parent:
            threshold = float(parent["ion_threshold"])
            x = parent["omega"]
        above = x >= threshold
        for ax in full, residual, gain:
            ax.axvspan(threshold, x[-1], color="#eef4f6", zorder=0)
            ax.set_xlim(x[0], x[-1])
        tail.set_xlim(threshold, x[-1])
        for tag, color in zip(tags, colors, strict=True):
            with np.load(folder / f"{tag}_pairs.npz") as d:
                seed = str(d["seed"])
                y, defect = d["step_3_groups"].mean(0)
                mass = d["mass"].mean()
                full.semilogy(x, y, color=color, lw=1.65, label=seed)
                baseline = "axial" if j else "unfiltered"
                name = "s to f" if j else "Unfiltered"
                old = d[baseline + "_groups"][:, 0].mean(0)
                tail.plot(
                    x[above],
                    old[above],
                    color=color,
                    lw=1.35,
                    alpha=0.82,
                    ls=":",
                    label=f"{name} {seed}",
                )
                tail.plot(
                    x[above], y[above], color=color, lw=1.6, label=f"Refined {seed}"
                )
                residual.semilogy(
                    x,
                    np.sqrt(d["paired_groups"][:, 1].mean(0) / mass),
                    color=color,
                    lw=1.35,
                    ls=":",
                    alpha=0.8,
                    label=f"Before {seed}",
                )
                residual.semilogy(
                    x,
                    np.sqrt(defect / mass),
                    color=color,
                    lw=1.5,
                    label=f"After {seed}",
                )
                for step, style in ((1, ":"), (3, "-")):
                    key = f"step_{step}"
                    cost = d[key + "_fit"][1] + d["penalty"] ** 2 * d[key + "_movement"]
                    fraction = d[key + "_gain_bound"] / cost
                    gain.semilogy(
                        x[1::2],
                        100 * fraction[1::2],
                        color=color,
                        lw=1.4,
                        ls=style,
                        label=f"Round {step} · {seed}",
                    )
        if not j:
            for index in (0, 1, 2, 3, 4):
                tail.axvline(
                    BE_FEATURES[index],
                    ls="--" if index in (1, 4) else "-",
                    color="#4a4a4a",
                    alpha=0.55,
                    lw=0.8,
                )
        else:
            for key, style in (("t5", "--"), ("q5", ":")):
                full.semilogy(
                    x,
                    lih_curves(x)[key],
                    color="#414447",
                    alpha=0.7,
                    ls=style,
                    lw=1.1,
                    label=f"CI {key.upper()}",
                )
        residual.axhline(1, color="#454545", ls="--", lw=0.9)
        tail.set_ylim(0, tail.get_ylim()[1] * 1.28)
        for ax, title, label in zip(
            axes[:, j],
            (
                "Full band",
                "Ionization region",
                "Physical equation",
                "Remaining possible gain on odd shifts",
            ),
            (
                "Squared response norm",
                "Squared response norm",
                "Relative residual",
                "Upper bound (% of fit objective)",
            ),
            strict=True,
        ):
            ax.set_title(f"{system}    {title}", loc="left", weight="bold", size=12)
            ax.set_ylabel(label)
            ax.set_xlabel("Excitation energy (Ha)")
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["right", "top"]].set_visible(False)
            if ax is gain:
                ax.set_ylim(ax.get_ylim()[0] / 5, ax.get_ylim()[1])
            ax.legend(
                ncol=2,
                fontsize=8.3,
                frameon=False,
                loc="lower left" if ax is gain else "best",
            )
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pairs", action="store_true", help="Plot the active pair and residual study."
    )
    args = parser.parse_args()
    render = plot_pairs if args.pairs else plot
    render(args.source, args.output)
