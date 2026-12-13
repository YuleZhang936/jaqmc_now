# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check the two-source factorial experiment from archived group moments."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from atomic_lines import BE_STRENGTH, LEVELS
from audit import DATA, HERE, control
from audit_growth import TAGS
from scipy.signal import find_peaks

METHODS = ("original", "original_hidden", "refined", "refined_hidden", "refined_low")


def audit_regions(tag: str, folder: Path) -> None:
    """Compare direct binned residuals with moments of the frozen wavefunctions."""
    with (
        np.load(folder / f"{tag}_joint.npz") as d,
        np.load(folder / f"{tag}_regions.npz") as parts,
    ):
        np.testing.assert_equal(parts["seed"], d["seed"])
        np.testing.assert_(parts["eval_pool_sha256"] != d["eval_pool_sha256"])
        peaks = np.r_[d["refined_peaks"], d["refined_hidden_peaks"]]
        z = d["omega"][peaks] + 1j * d["eta"]
        np.testing.assert_allclose(z, parts["z"])
        eye = np.eye(20)
        u = eye[:, 2:6] + 1j * eye[:, 6:10]
        a = eye[:, 12:16] + 1j * eye[:, 16:]
        r = a - z * u - eye[:, 1:2]
        cols = np.column_stack((eye[:, :2], eye[:, 10], u, r))
        rows = (cols.conj() * (parts["moments"] @ cols)).sum(axis=1).real
        bins = parts["bins"]
        np.testing.assert_equal(bins.shape, (5, 3, 6, 11))
        np.testing.assert_(np.all(bins >= 0))
        for b in range(3):
            np.testing.assert_allclose(bins[:, b].sum(1), rows, rtol=1e-8)
        total = rows.sum(0)
        print(tag, "direct residual", np.sqrt(total[-4:] / total[1]).round(4))
        top = abs(parts["top_rows"] @ r[:, 2]) ** 2 / rows[:, 9, None]
        np.testing.assert_(np.all(np.diff(top, axis=1) <= 1e-14))
        np.testing.assert_(np.all(top.sum(1) <= 1))
        print("  top 1 and 64 shares", top[:, 0].round(4), top.sum(1).round(4))
        index = int(top[:, 0].argmax())
        largest = parts["top_rows"][index, 0]
        print(
            "  largest row group, norm share, previous defect share, pooled top 64",
            index,
            abs(largest @ u[:, 2]) ** 2 / rows[index, 5],
            abs(largest @ r[:, 0]) ** 2 / rows[index, 7],
            top.sum(1) @ rows[:, 9] / total[9],
        )
        x = parts["top_coordinates"][index, 0]
        pairs = np.triu_indices(len(x), 1)
        sep = np.linalg.norm(x[pairs[0]] - x[pairs[1]], axis=1)
        print("  largest row radii and min pair", np.linalg.norm(x, axis=1), sep.min())
        share = bins.sum(0) / total
        # A union bound allows cancellation in both contact regions,
        # holding the source and the residual on all other rows fixed.
        nuclear = share[0, 0, 9]
        pair = share[1, :3, 9].sum()
        lower = np.sqrt(max(0, 1 - nuclear - pair) * total[9] / total[1])
        print("  contact shares and remaining lower bound", nuclear, pair, lower)
        for label, edge, hist in zip(
            ("Z*r", "r_ee", "outer"), parts["edges"], share, strict=True
        ):
            print(label, edge, "first peak fraction by bin before/after")
            print("  norm", hist[:, 3].round(4), hist[:, 5].round(4))
            print("  defect", hist[:, 7].round(4), hist[:, 9].round(4))


def audit(tag: str, folder: Path) -> None:
    """Compare pole and intensity errors separately from the driven equation."""
    with (
        np.load(folder / f"{tag}_joint.npz") as d,
        np.load(folder / f"{tag}_limits.npz") as lim,
        np.load(DATA / f"{tag}.npz") as base,
        np.load(DATA / f"{tag}_growth.npz") as prior,
    ):
        print(
            tag,
            "zeros",
            d["zeros"],
            "centers",
            d["center"] + d["offsets"],
            "seconds",
            d["total_seconds"],
        )
        z = d["omega"] + 1j * d["eta"]
        threshold = float(base["ion_threshold"])
        np.testing.assert_equal(d["tag"], tag)
        np.testing.assert_equal(d["seed"], base["seed"])
        np.testing.assert_equal(d["eval_pool_sha256"], lim["eval_pool_sha256"])
        np.testing.assert_(
            len(
                {
                    str(f)
                    for f in (
                        d["fit_pool_sha256"],
                        d["eval_pool_sha256"],
                        prior["eval_pool_sha256"],
                    )
                }
            )
            == 3
        )
        np.testing.assert_allclose(z, prior["omega"] + 0.003j)
        np.testing.assert_allclose(
            d["original_energies"][:4], prior["step_4_energies"][:4], atol=2e-7
        )
        np.testing.assert_allclose(
            abs(d["original_dipoles"][:2]), abs(prior["step_4_dipoles"][:2]), rtol=1e-4
        )
        np.testing.assert_allclose(d["original_fit"], prior["step_4_fit"], rtol=5e-4)
        for name in METHODS:
            prefix = name.split("_")[0]
            groups = d[f"{name}_by_group"]
            masses = d[f"{prefix}_source_by_group"]
            np.testing.assert_equal(groups.shape, (5, 2, len(z)))
            np.testing.assert_(np.isfinite(groups).all() and (groups > 0).all())
            y, r2 = groups.mean(0)
            rho = np.sqrt(r2 / masses.mean())
            np.testing.assert_allclose(y, d[f"{name}_norm"])
            np.testing.assert_allclose(rho, d[f"{name}_rho"])
            p = find_peaks(y, prominence=10)[0][:2]
            np.testing.assert_equal(p, d[f"{name}_peaks"])
            e = d[f"{name}_energies"]
            dip = d[f"{name}_dipoles"]
            idx = np.flatnonzero(e >= z.real[0])[:2]
            f = 2 * e[idx] * dip[idx] ** 2
            print(
                name,
                "rank",
                len(e),
                "grid",
                z.real[p],
                "norm",
                y[p].round(),
                "rho",
                rho[p].round(3),
                "max",
                rho.max().round(3),
            )
            first = np.sqrt(groups[:, 1, p[0]] / masses)
            relative = np.sqrt(r2 / y) / d["eta"]
            print(
                "  groups",
                first.round(3),
                "rho above threshold",
                np.max(rho[z.real >= threshold]).round(3),
                "best residual / (eta * response)",
                relative.min().round(3),
                "points meeting sufficient test",
                np.count_nonzero(relative <= 1 - 1 / np.sqrt(1.02)),
            )
            np.testing.assert_(np.all(d[f"{name}_bound"] <= 1e-7))
            if tag.startswith("be"):
                print(
                    "  Be",
                    e[idx],
                    "mHa",
                    ((e[idx] - LEVELS["be"]) * 1e3).round(4),
                    "f",
                    f,
                    "percent",
                    (100 * (f / BE_STRENGTH - 1)).round(3),
                )
            else:
                x, ref = control("lih")
                at = np.searchsorted(z.real + 1e-10, x)
                np.testing.assert_allclose(z.real[at], x, atol=1e-10)
                diff = y[at] - ref
                rel = np.abs(diff / ref)
                l2 = [
                    np.linalg.norm(diff[i]) / np.linalg.norm(ref[i])
                    for i in (np.ones(len(x), bool), x < threshold, x >= threshold)
                ]
                print(
                    "  LiH L2 all/below/above",
                    (100 * np.asarray(l2)).round(2),
                    "mean/max %",
                    round(100 * rel.mean(), 2),
                    round(100 * rel.max(), 2),
                    "within 2%",
                    sum(rel <= 0.02),
                    "/",
                    len(x),
                )
        bound = d["refined_low_bound"]
        error = d["refined_low_direct_error"]
        np.testing.assert_array_less(error, bound + 2e-8)
        direct = d["refined_low_direct"]
        np.testing.assert_array_less(error[direct], 1e-10)
        print(
            "solver",
            len(d["refined_low_selected"]),
            len(direct),
            error.max(),
            float(d["refined_low_solver_seconds"]),
            float(d["refined_low_direct_seconds"]),
            "direct-only difference",
            error[direct].max(initial=0.0),
        )
        ranks = [int(lim[f"{k}_rank"]) for k in ("parent", "grown", "all")]
        floor = [float(lim[f"{k}_floor"]) for k in ("parent", "grown", "all")]
        np.testing.assert_(np.all(np.diff(floor) <= 1e-6))
        print("limits", ranks, np.round(floor, 3))
        for ion in ("dication", "cation"):
            np.testing.assert_(0 <= lim[f"{ion}_floor"] <= floor[0] + 1e-6)
            print(ion, int(lim[f"{ion}_rank"]), lim[f"{ion}_floor"].round(4))
        for name in ("refined", "refined_hidden", "refined_low"):
            norm, h, k, mu = lim[f"{name}_moments"].mean(0)
            e = h / norm
            basis = "parent" if name == "refined" else "grown"
            total = d[f"{name}_rho"][d[f"{name}_peaks"]]
            split = lim[f"{name}_{basis}_split"]
            full = lim[f"{name}_all_split"]
            for parts in (split, full):
                np.testing.assert_allclose(np.linalg.norm(parts, axis=0), total)
            np.testing.assert_(np.all(full[1] <= split[1] + 1e-7))
            print(
                "  held-out",
                name,
                "energy",
                e.round(7),
                "sigma",
                np.sqrt(k / norm - e**2).round(6),
                "strength",
                (2 * e * mu**2 / norm).round(6),
                "inside/outside",
                split[0].round(3),
                split[1].round(3),
                "outside all",
                full[1].round(3),
            )


def plot(folder: Path, output: Path) -> None:
    """Compare the full residual curves and physical peak intensities for both seeds."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    colors = ("#43607d", "#ad481c", "#02736e")
    labels = ("Parent", "New source and hidden layers", "Low-band projection")
    for row, system in enumerate(("Be", "LiH")):
        left, right = axes[row]
        for i, tag in enumerate(TAGS[row * 2 : row * 2 + 2]):
            with np.load(folder / f"{tag}_joint.npz") as d:
                x = d["omega"]
                for j, name in enumerate(("original", "refined_hidden", "refined_low")):
                    left.plot(
                        x,
                        d[f"{name}_rho"],
                        color=colors[j],
                        ls=("-", "--")[i],
                        lw=1.3,
                        label=labels[j] if i == 0 else None,
                    )
                    if row == 0:
                        y = d[f"{name}_norm"]
                        right.plot(
                            x, y / 1000, color=colors[j], ls=("-", "--")[i], lw=1.5
                        )
                    elif j == 1:
                        right.semilogy(
                            x,
                            d[f"{name}_norm"],
                            color=colors[j],
                            ls=("-", "--")[i],
                            lw=1.4,
                            label=f"Seed {int(d['seed'])}",
                        )
        left.axhline(1, color="0.45", lw=0.9, ls=":")
        left.set_title(system + "    Full equation residual", loc="left", weight="bold")
        left.set_ylabel("Residual / source norm")
        left.set_xlim(x[0], x[-1])
        left.set_ylim(bottom=0)
        if row == 0:
            right.axvline(
                LEVELS["be"][1], color="0.25", ls=":", lw=1.2, label="NIST second line"
            )
            right.set_title("Be    Second resonance", loc="left", weight="bold")
            right.set_xlim(0.26, 0.289)
            right.set_ylim(0, 4.5)
            right.set_ylabel("Response norm squared / 1,000")
            left.legend(frameon=False, fontsize=9)
        else:
            xr, ref = control("lih")
            right.semilogy(xr, ref, color="0.18", lw=1, label="Frozen-core CI")
            right.set_title(
                "LiH    New source and hidden layers", loc="left", weight="bold"
            )
            right.set_xlim(x[0], x[-1])
            right.set_ylabel("Response norm squared")
        right.legend(frameon=False, fontsize=9)
        for ax in (left, right):
            ax.set_xlabel("Excitation energy (Ha)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--plot", type=Path, default=HERE / "joint.png")
    args = parser.parse_args()
    for key in TAGS:
        audit(key, args.source)
        if key.startswith("be"):
            audit_regions(key, args.source)
    plot(args.source, args.plot)
