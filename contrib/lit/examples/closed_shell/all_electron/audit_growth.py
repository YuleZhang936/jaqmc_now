# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Recompute residuals, line comparisons and source diagnostics from grouped data."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from atomic_lines import LEVELS
from audit import DATA, HERE, control
from refine_source import report
from scipy.signal import find_peaks

TAGS = ("be", "be_repeat", "lih_polar", "lih_polar_repeat")
STRENGTH = np.array([1.38, 0.00898])


def audit(folder: Path, tag: str) -> np.ndarray:
    """Check every stored group reduction.

    Returns:
        Peak residuals by round and line.
    """
    with (
        np.load(folder / f"{tag}_growth.npz") as d,
        np.load(folder / f"{tag}_controls.npz") as controls,
        np.load(DATA / f"{tag}_relaxed_contact.npz") as parent,
    ):
        omega = d["omega"]
        np.testing.assert_equal(float(d["eta"]), 0.003)
        np.testing.assert_equal(d["eval_pool_sha256"], controls["eval_pool_sha256"])
        np.testing.assert_(d["eval_pool_sha256"] != parent["eval_pool_sha256"])
        np.testing.assert_allclose(d["source_by_group"], controls["source_by_group"])
        np.testing.assert_allclose(
            d["step_0_energies"][:4], parent["coupled_energies"][:4], atol=1e-7
        )
        print(
            tag,
            "width and trial rank",
            d["width"],
            d["trial_rank"],
            "seconds",
            round(float(d["growth_seconds"]), 1),
            round(float(d["total_seconds"]), 1),
        )
        history = []
        for j in range(int(d["rounds"]) + 1):
            p = f"step_{j}"
            groups = d[f"{p}_by_group"]
            grid = d[f"{p}_grid"]
            np.testing.assert_equal(groups.shape, (5, 2, len(grid)))
            np.testing.assert_(np.isfinite(groups).all() and (groups > 0).all())
            y, r2 = groups.mean(0)
            rho = np.sqrt(r2 / d["source_by_group"].mean())
            np.testing.assert_allclose(y, d[f"{p}_norm"])
            np.testing.assert_allclose(rho, d[f"{p}_rho"])
            peaks = d[f"{p}_peaks"]
            loc = np.searchsorted(grid, peaks)
            np.testing.assert_equal(grid[loc], peaks)
            e = d[f"{p}_energies"]
            idx = np.flatnonzero(e >= omega[0])[:2]
            f = 2 * e[idx] * d[f"{p}_dipoles"][idx] ** 2
            history.append(rho[loc])
            print(j, len(e), e[idx], f, omega[peaks], y[loc].round(), rho[loc].round(3))
            if 0 < j < int(d["rounds"]):
                continue
            np.testing.assert_equal(grid, np.arange(len(omega)))
            np.testing.assert_equal(peaks, find_peaks(y, prominence=10)[0][:2])
            ratio = np.sqrt(r2 / y) / d["eta"]
            print(
                "band max rho, min scaled, 2% sufficient tests",
                rho.max(),
                ratio.min(),
                sum(ratio <= 1 - 1 / np.sqrt(1.02)),
            )
            print(
                "per-group first peak",
                np.sqrt(groups[:, 1, loc[0]] / d["source_by_group"]).round(2),
            )
            if tag.startswith("be"):
                print(
                    "Be mHa, percent",
                    1e3 * (e[idx] - LEVELS["be"]),
                    100 * (f / STRENGTH - 1),
                )
                print("snapshot mHa", 1e3 * (d[f"{p}_snapshot_energy"] - LEVELS["be"]))
            else:
                x, ref = control("lih")
                at = np.searchsorted(omega + 1e-10, x)
                np.testing.assert_allclose(omega[at], x, atol=1e-10)
                delta = y[at] - ref
                rel = abs(delta / ref)
                print(
                    len(x),
                    "CI mean, max, relative L2 in %, within 2%",
                    100 * rel.mean(),
                    100 * rel.max(),
                    100 * np.linalg.norm(delta) / np.linalg.norm(ref),
                    sum(rel <= 0.02),
                )
        floors = np.array(
            [controls[f"{name}_floor"] for name in ("parent", "four", "all")]
        )
        np.testing.assert_(np.all(np.diff(floors) <= 1e-5))
        print("lower limits", floors)
        mass = controls["source_by_group"].mean()
        print(
            "minimum action bound, Ha",
            np.sqrt(max(floors[-1] ** 2 - 1, 0) * mass / controls["lower"]),
        )
        for name in controls["names"]:
            r = np.sqrt(
                controls[f"{name}_by_group"][:, 1].mean(0) / d["source_by_group"].mean()
            )
            print(name, r.round(3))
        return np.array(history)


def transitions(folder: Path, tag: str) -> None:
    """Reconstruct frozen-state matrix elements and the weak commutator identity."""
    with (
        np.load(folder / f"{tag}_growth.npz") as d,
        np.load(folder / f"{tag}_transition.npz") as check,
    ):
        np.testing.assert_(d["eval_pool_sha256"] != check["eval_pool_sha256"])
        g = check["gram"]
        e = check["energies"]
        z = check["z"]
        np.testing.assert_allclose(z, d["omega"][d["step_4_peaks"]] + 1j * d["eta"])
        # Independently reconstruct the row-wise defect from the Gram matrix.
        rows = np.eye(g.shape[-1])
        response = rows[6:8] + 1j * rows[8:10]
        action = rows[16:18] + 1j * rows[18:20]
        residual = action - z[:, None] * response - rows[1]
        defect = np.einsum("si,gij,sj->gs", residual.conj(), g, residual).real
        np.testing.assert_allclose(defect, check["defect"], rtol=1e-10)
        print(tag, "direct residuals", np.sqrt(defect.mean(0) / g[:, 1, 1].mean()))
        i = np.arange(2, 6)

        def moments(a: np.ndarray) -> np.ndarray:
            phase = np.sign(a[1, i]) / np.sqrt(a[i, i])
            length = a[1, i] * phase
            excited = a[1, i + 10] * phase / e - length
            ground = -a[20, i] * phase / e
            skew = (a[11, i] - a[1, i + 10]) * phase / e
            direct = (a[11, i] - a[20, i]) * phase / e
            np.testing.assert_allclose(
                length + excited + ground + skew, direct, atol=1e-12
            )
            return np.stack(
                (
                    length,
                    excited,
                    ground,
                    skew,
                    2 * e * length**2,
                    2 * e * (direct - skew) ** 2,
                    2 * e * direct**2,
                )
            )

        pooled = moments(g.mean(0))
        se = np.std([moments(a) for a in g], axis=0, ddof=1) / np.sqrt(len(g))
        for name, v, err in zip(
            ("dipole", "excited", "ground", "skew", "length f", "weak f", "velocity f"),
            pooled,
            se,
            strict=True,
        ):
            print(name, v.round(6), err.round(6))
        digest = check["eval_pool_sha256"]
    with np.load(folder / f"{tag}_switch.npz") as swap:
        np.testing.assert_equal(swap["eval_pool_sha256"], digest)
        np.testing.assert_allclose(swap["energies"], e)
        b = swap["gram"]
        np.testing.assert_allclose(b[:, 8:, 8:], g[:, 2:6, 2:6], atol=1e-8)

        def strength(a: np.ndarray) -> np.ndarray:
            return 2 * e * a[4:6, 8:] ** 2 / np.diag(a)[8:]

        x = b.mean(0)
        change = np.diff(np.stack([strength(a) for a in b]), axis=1)[:, 0]
        print(
            "ground energies", swap["ground_energies"], "RMS", np.sqrt(np.diag(x)[2:4])
        )
        print(
            "f before and after",
            strength(x),
            "paired change SE",
            change.std(axis=0, ddof=1) / np.sqrt(len(b)),
        )


def plot(folder: Path, output: Path) -> None:
    """Show both seeds and the measured cost of retaining the first line."""
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 6.4), layout="constrained", width_ratios=[1, 1, 1.12]
    )
    colors = ("#096c71", "#b64a20")
    for n, tag in enumerate(TAGS):
        row = n // 2
        color = colors[n % 2]
        history = audit(folder, tag)
        with (
            np.load(folder / f"{tag}_growth.npz") as d,
            np.load(folder / f"{tag}_controls.npz") as ctr,
        ):
            for j in range(2):
                ax = axes[row, j]
                ax.plot(
                    range(5),
                    history[:, j],
                    marker=("o", "s")[n % 2],
                    markersize=5,
                    linewidth=1.7,
                    label=str(d["seed"]),
                    color=color,
                )
                ax.set_xticks(range(5))
                ax.set_xlabel("Growth round")
                ax.set_title(
                    f"{('Be', 'LiH')[row]}    Peak {j + 1}", loc="left", weight="bold"
                )
            k = axes[row, 2]
            names = ("parent", "four", "all")
            k.plot(
                range(3),
                [ctr[f"{name}_floor"] for name in names],
                marker=("o", "s")[n % 2],
                markersize=5,
                color=color,
            )
            k.set_xticks(range(3), ("Parent", "+32", "All retained"))
            k.set_title(
                "Peak 1    Minimum at required strength",
                loc="left",
                weight="bold",
                fontsize=10,
            )
            k.set_xlabel("Space allowed in retrospective fit")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.24)
        ax.margins(x=0.12, y=0.18)
    for ax in axes[:, 0]:
        ax.set_ylabel("Relative equation residual")
    axes[0, 0].legend(title="Seed", frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--plot", type=Path, default=HERE / "growth.png")
    args = parser.parse_args()
    plot(args.source, args.plot)
    for tag in TAGS[:2]:
        transitions(args.source, tag)
        with (
            np.load(args.source / f"{tag}_neutral.npz") as neutral,
            np.load(args.source / f"{tag}_transition.npz") as line,
        ):
            np.testing.assert_(neutral["eval_pool_sha256"] != line["eval_pool_sha256"])
            np.testing.assert_allclose(neutral["energies"], line["energies"])
            np.testing.assert_allclose(np.diag(neutral["fit"][0]), 1, atol=1e-7)
            np.testing.assert_(np.isfinite(neutral["by_group"]).all())
        report(args.source / f"{tag}_neutral.npz")
