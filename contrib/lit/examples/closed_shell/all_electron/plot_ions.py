# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Audit archived group measurements and plot nested four-electron fits."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from atomic_lines import HARTREE_CM, LEVELS
from audit import DATA, HERE, control

TAGS = ("be", "be_repeat", "lih_polar", "lih_polar_repeat")


def audit(path: Path) -> None:
    """Check the grouped observables and constrained minimization on the full grid."""
    with np.load(path) as d:
        print(path.stem)
        for name in d["names"]:
            for readout in ("projected", "relaxed"):
                key = f"{name}_{readout}"
                norm, defect = d[f"{key}_by_group"].mean(0)
                rho = np.sqrt(defect / d["source_by_group"].mean())
                np.testing.assert_allclose(norm, d[f"{key}_norm"])
                np.testing.assert_allclose(rho, d[f"{key}_rho"])
                peak = d[f"{key}_peaks"]
                print(key, d["omega"][peak], norm[peak].round(), rho[peak].round(3))
            np.testing.assert_array_less(
                d[f"{name}_relaxed_fit"][1], d[f"{name}_projected_fit"][1] * (1 + 1e-5)
            )
            if path.stem.startswith("be"):
                e = d[f"{name}_energies"][:2]
                print(
                    "Be poles",
                    e,
                    "offsets",
                    (e - LEVELS["be"]) * HARTREE_CM,
                    "f",
                    2 * e * d[f"{name}_dipoles"][:2] ** 2,
                )


def audit_check(tag: str) -> None:
    """Check that the spatial re-evaluation used the archived frozen responses."""
    with (
        np.load(DATA / f"{tag}_relaxed_contact.npz") as fit,
        np.load(DATA / f"{tag}_relaxed_check.npz") as d,
    ):
        np.testing.assert_(d["eval_pool_sha256"] != fit["eval_pool_sha256"])
        for i, key in enumerate(d["methods"]):
            j = fit[f"{key}_peaks"][0]
            np.testing.assert_equal(d["z"][i], fit["omega"][j] + 1j * fit["eta"])
            coeff = fit[f"{key}_coefficients"][:, 0]
            np.testing.assert_equal(d["coefficients"][: len(coeff), i], coeff)
            np.testing.assert_equal(d["coefficients"][len(coeff) :, i], 0)
        groups = d["region_sums_by_group"]
        totals = groups.sum(axis=3)
        for i in (1, 2):
            np.testing.assert_allclose(totals[:, :, 0], totals[:, :, i])
        norm, defect, _, mass = totals[:, :, 0].mean(0).T
        spin = np.sqrt(d["spin_norm_squared"].mean(0) / norm)
        close = d["region_distance_edges"][1:] <= 0.05
        fraction = groups.mean(0)[:, :2, close, 1].sum(2) / defect[:, None]
        print(
            tag,
            "direct norms",
            norm,
            "rho",
            np.sqrt(defect / mass),
            "spin",
            spin,
            "close fractions",
            fraction,
        )


def plot() -> None:
    """Compare fitted spectra and full defects for seed 3842."""
    fig, axes = plt.subplots(
        2, 2, figsize=(11.4, 6.6), sharex="col", gridspec_kw={"height_ratios": [1.3, 1]}
    )
    colors = ("#687787", "#315fb1", "#00846e")
    labels = ("Frozen ion", "Relaxed ion", "Relaxed ion with coupling")
    methods = ("fixed_projected", "ionic_relaxed", "coupled_relaxed")
    for col, tag in enumerate(("be", "lih_polar")):
        top, lower = axes[:, col]
        with np.load(DATA / f"{tag}_relaxed_contact.npz") as d:
            x = d["omega"]
            for key, color, label in zip(methods, colors, labels, strict=True):
                top.plot(x, d[f"{key}_norm"], lw=1.7, label=label, color=color)
                lower.plot(x, d[f"{key}_rho"], lw=1.7, color=color)
        for panel in (top, lower):
            panel.spines[["top", "right"]].set_visible(False)
            panel.set_axisbelow(True)
            panel.grid(axis="y", color="#dbe3ea", lw=0.7)
            panel.set_yscale("log")
        if col == 0:
            for i, omega in enumerate(LEVELS["be"]):
                top.axvline(
                    omega,
                    color="#ad5016",
                    ls=":",
                    lw=1.7,
                    label="NIST Be I" if i == 0 else None,
                )
        else:
            top.plot(
                *control("lih"), color="#ad5016", ls=":", lw=1.8, label="Frozen-core CI"
            )
        lower.set_xlim((0.167, 0.299) if col == 0 else (0.10, 0.24))
        lower.set_xlabel("Frequency (Ha)")
        lower.axhline(0.01, ls="--", color="#a7344b", lw=1)
        lower.text(
            0.98,
            0.012,
            "1% target",
            ha="right",
            va="bottom",
            transform=lower.get_yaxis_transform(),
            color="#a7344b",
            fontsize=9,
        )
        lower.set_ylim(0.006, 110)
        top.set_title(("Be I", "LiH at 3.0 bohr")[col], weight="bold", loc="left")
        top.legend(
            handles=[top.get_legend_handles_labels()[0][-1]],
            frameon=False,
            loc="upper center" if col == 0 else "upper right",
        )
    axes[0, 0].set_ylabel("Axial LIT")
    axes[1, 0].set_ylabel("Relative equation residual")
    fig.legend(
        *[item[:3] for item in axes[0, 0].get_legend_handles_labels()],
        ncol=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
    )
    fig.subplots_adjust(
        top=0.855, bottom=0.10, left=0.08, right=0.98, wspace=0.18, hspace=0.10
    )
    fig.savefig(HERE / "relaxation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    for tag in TAGS:
        for suffix in ("", "_contact"):
            audit(DATA / f"{tag}_relaxed{suffix}.npz")
    for tag in ("be", "lih_polar"):
        audit_check(tag)
    plot()
