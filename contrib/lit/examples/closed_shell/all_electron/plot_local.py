# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Show independent energy, dipole and residual checks for the same prediction."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from atomic_lines import BE_STRENGTH
from audit import HERE, control
from audit_local import TAGS


def plot(table: Path, folder: Path, output: Path) -> None:
    """Compare the two seeds and the full LiH curves with the frozen CI control."""
    with table.open(encoding="utf-8") as stream:
        data = {
            (r["tag"], r["neutral"], r["method"], int(r["peak"])): r
            for r in csv.DictReader(stream)
        }
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), layout="constrained")
    energy, dipole, residual, spectrum = axes.ravel()
    colors = ("#174f77", "#c5572b")
    band = "#dbefe5"
    energy.axhspan(-1, 1, color=band)
    dipole.axhspan(-5, 5, color=band)
    for i, (color, marker) in enumerate(zip(colors, ("o", "s"), strict=True)):
        tag = TAGS[i]
        seed = data[tag, "dipole", "controlled", 1]["seed"]
        delta = (-0.115, 0.115)[i]
        for j, goal in enumerate((0.1, 0.3)):
            row = data[tag, "dipole", "controlled", j + 1]
            energy.errorbar(
                [2 * j + delta, 2 * j + 1 + delta],
                np.array([float(row["error_mha"]), float(row["held_error_mha"])])
                / goal,
                yerr=[0, 1000 * float(row["gap_se_ha"]) / goal],
                color=color,
                marker=marker,
                lw=1.4,
                ls="none",
                capsize=3,
                label=f"Seed {seed}" if not j else None,
            )
        weak = [
            data[tag, name, "directional", 2] for name in ("base", "dipole", "products")
        ]
        for shift, kind, face in (
            (-0.045, "held", "white"),
            (0.045, "controlled", color),
        ):
            dipole.errorbar(
                np.arange(3) + delta + shift,
                [float(r[f"{kind}_error_pct"]) for r in weak],
                yerr=[
                    100 * float(r[f"{kind}_strength_se"]) / BE_STRENGTH[1] for r in weak
                ],
                color=color,
                mfc=face,
                marker=marker,
                ms=5,
                lw=1.35,
                ls="none",
                capsize=3,
                label=("Direct" if kind == "held" else "Divergence") if not i else None,
            )
        for k, system in enumerate(("Be", "LiH")):
            stages = [
                data[TAGS[2 * k + i], "dipole", m, 1]
                for m in ("parent", "scalar", "directional", "controlled")
            ]
            residual.plot(
                np.arange(4),
                [float(r["rho"]) for r in stages],
                color=color,
                marker=marker,
                ms=4,
                ls=("-", "--")[k],
                lw=1.6,
                label=system if not i else None,
            )
        with np.load(folder / f"{TAGS[i + 2]}_dipole_local.npz") as d:
            spectrum.semilogy(
                d["omega"],
                d["controlled_norm"],
                color=color,
                lw=1.35,
                ls=("-", "--")[i],
                label=f"Seed {seed}",
            )
    x, y = control("lih")
    spectrum.semilogy(x, y, color="#32383e", lw=1.05, label="Frozen-core CI")
    energy.set_xticks(
        range(4), ["First fit", "First check", "Second fit", "Second check"]
    )
    energy.set_ylabel("Signed error / target tolerance")
    dipole.set_xticks(range(3), ["Base", "Two dipoles", "Plus products"])
    dipole.set_ylabel("Relative error (%)")
    residual.axhline(1, ls=":", color="0.3", label="First target")
    residual.set_ylim(0, 18.5)
    residual.set_xticks(range(4), ["Parent", "Scalar", "Directional", "Controlled"])
    residual.set_ylabel("Relative equation residual")
    spectrum.set_xlim(x.min(), x.max())
    spectrum.set_xlabel("Excitation energy (Ha)")
    spectrum.set_ylabel("Response norm squared")
    for ax, title in zip(
        axes.ravel(),
        (
            "Be    Transition energy",
            "Be    Second oscillator strength",
            "First peak    Full equation",
            "LiH    Axial response at 3 bohr",
        ),
        strict=True,
    ):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False, fontsize=9, ncol=2 if ax is not spectrum else 1)
        if ax is not spectrum:
            ax.margins(x=0.12)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "results")
    parser.add_argument("--table", type=Path, default=HERE / "local.csv")
    parser.add_argument("--output", type=Path, default=HERE / "local.png")
    args = parser.parse_args()
    plot(args.table, args.source, args.output)
