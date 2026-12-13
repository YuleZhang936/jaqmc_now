# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Verify product controls, full spectra and frozen-energy measurements."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from atomic_lines import BE_STRENGTH, LEVELS
from audit import DATA, HERE, control
from audit_growth import TAGS
from scipy.signal import find_peaks

BANDS = ("parent_dressed", "learned_dressed", "updated_dressed")
STAGES = ("parent", "radial", "initial", "learned")


def audit_probe(folder: Path, tag: str) -> None:
    """Evaluate ground variations at fixed response energies and pole functions."""
    with (
        np.load(folder / f"{tag}_product.npz") as d,
        np.load(folder / f"{tag}_source_probe.npz") as c,
    ):
        for key in ("tag", "seed", "eval_pool_sha256", "fit_pool_sha256"):
            np.testing.assert_equal(c[key], d[key])
        e = c["energy"]
        poles = d["updated_dressed_pole_moments"].mean(0)
        ground = c["ground"]
        groups = c["projections"][2:]
        projection = groups.mean(0)
        pole_mass = d["updated_dressed_pole_moments"][:, 0]
        baseline = np.zeros_like(pole_mass)
        for i, coeff in enumerate(c["coefficients"]):
            n, h, k = coeff @ ground[2:].mean(0) @ coeff
            mu, action = projection @ coeff
            fit = coeff @ ground[:2].mean(0) @ coeff
            shift = fit[1] / fit[0]
            f = 2 * e * mu**2 / (n * poles[0])
            # Leave one scramble out of all three moments simultaneously.
            mass = coeff @ ground[2:, 0] @ coeff
            overlap = groups[:, 0] @ coeff
            jack = (
                2
                * e
                * (overlap.sum(0) - overlap) ** 2
                / ((mass.sum() - mass)[:, None] * (pole_mass.sum(0) - pole_mass))
            )
            if i == 0:
                np.testing.assert_allclose(mu, poles[3], rtol=2e-5)
                np.testing.assert_allclose(shift, d["shifts"][1], atol=1e-7)
                baseline = jack
            print(
                tag,
                "source probe",
                i,
                "rank",
                c["ranks"][i],
                "spread",
                np.sqrt(k / n - (h / n) ** 2),
                "held mHa",
                h / n * 1000,
                "strength",
                f,
                "SE",
                jack.std(0) * np.sqrt(len(jack) - 1),
                "paired SE",
                (jack - baseline).std(0) * np.sqrt(len(jack) - 1),
                "ground %",
                -100 * (action - shift * mu) / (mu * e),
            )


def audit_gauge(folder: Path, tag: str) -> None:
    """Compare length and velocity strengths before and after integration by parts."""
    with (
        np.load(folder / f"{tag}_product.npz") as d,
        np.load(folder / f"{tag}_gauge.npz") as c,
    ):
        for key in ("tag", "seed", "eval_pool_sha256"):
            np.testing.assert_equal(c[key], d[key])
        e = d["updated_dressed_energies"]
        energy = e[e >= d["omega"][0]][:2]
        np.testing.assert_equal(energy, c["energy"])
        groups = c["groups"]
        np.testing.assert_allclose(
            groups[:, :4], d["updated_dressed_pole_moments"], rtol=2e-6, atol=1e-9
        )
        # The last column estimates a zero-expectation commutator term.
        # Subtract it with unit weight fixed by integration by parts.
        total = groups.sum(0)
        moments = np.vstack(
            (total[None] / len(groups), (total - groups) / (len(groups) - 1))
        )
        n, _, _, length, velocity, ground, skew = moments.transpose(1, 0, 2)
        weak = velocity - skew
        excited = weak + ground - energy * length
        values = np.stack(
            (
                2 * energy * length**2 / n,
                2 * velocity**2 / (energy * n),
                2 * weak**2 / (energy * n),
                100 * excited / (energy * length),
                -100 * ground / (energy * length),
            )
        )
        errors = values[:, 1:].std(1) * np.sqrt(len(groups) - 1)
        print(tag, "length, direct velocity, weak velocity, excited %, ground %")
        print(np.column_stack((values[:, 0], errors)).round(7))


def audit_cost(folder: Path, tag: str) -> None:
    """Check the repeated solve against the archived predictions."""
    with (
        np.load(folder / f"{tag}_product.npz") as d,
        np.load(folder / f"{tag}_cost.npz") as c,
    ):
        for key in ("tag", "seed", "omega", "eta"):
            np.testing.assert_equal(c[key], d[key])
        np.testing.assert_equal(c["fallback_64"], d["updated_dressed_direct"])
        np.testing.assert_equal(c["selected_64"], d["updated_dressed_selected"])
        for limit in (64, 128):
            err = c[f"error_{limit}"]
            bound = c[f"bound_{limit}"]
            np.testing.assert_array_less(err, bound + 2e-8)
            np.testing.assert_array_less(bound, 1.000001e-7)
            print(
                tag,
                "limit",
                limit,
                "selected",
                len(c[f"selected_{limit}"]),
                "fallback",
                len(c[f"fallback_{limit}"]),
                "direct / shared seconds",
                float(c["direct_seconds"]),
                float(c[f"seconds_{limit}"]),
                "max relative error",
                err.max(),
            )


def audit_zero(folder: Path, tag: str) -> None:
    """Measure the effect of the independent neutral energies on fixed poles."""
    with (
        np.load(folder / f"{tag}_product.npz") as d,
        np.load(folder / f"{tag}_zero.npz") as zero,
    ):
        np.testing.assert_equal(d["seed"], zero["seed"])
        np.testing.assert_equal(d["zeros"][1], zero["zero"])
        np.testing.assert_(
            str(zero["eval_pool_sha256"])
            not in (str(d["fit_pool_sha256"]), str(d["eval_pool_sha256"]))
        )
        np.testing.assert_equal(zero["groups"].shape, (16, 3, 2, 2))
        s, t, k = np.diagonal(zero["groups"].mean(0), axis1=-2, axis2=-1)
        ratio = t / s
        # Delete one entire scramble per jackknife replicate.
        sub = np.diagonal(zero["groups"].sum(0) - zero["groups"], axis1=-2, axis2=-1)
        energy = sub[:, 1] / sub[:, 0]
        se = energy.std(0) * np.sqrt(len(sub) - 1)
        change = np.diff(energy, axis=1).std() * np.sqrt(len(sub) - 1)
        print(
            tag,
            "neutral energy",
            ratio + zero["zero"],
            "SE mHa",
            se * 1000,
            "spread",
            np.sqrt(k / s - ratio**2),
            "paired mHa",
            1000 * np.diff(ratio),
            1000 * change,
        )
        for name in BANDS:
            j = int(d[f"{name}_ground"])
            e = d[f"{name}_energies"]
            idx = np.flatnonzero(e >= d["omega"][0])[:2]
            shifted = e[idx] + d["shifts"][j] - ratio[j]
            groups = d[f"{name}_pole_moments"]
            n, h = groups.mean(0)[:2]
            sub = groups.sum(0) - groups
            jack = sub[:, 1] / sub[:, 0]
            error = np.hypot(jack.std(0) * np.sqrt(len(sub) - 1), se[j])
            paired = h / n + d["shifts"][j] - ratio[j]
            print(
                "  fixed-space zero sensitivity",
                name,
                "mHa",
                1000 * (shifted - LEVELS["be"]),
                "held Rayleigh mHa",
                1000 * (paired - LEVELS["be"]),
                "SE",
                1000 * error,
            )


def audit(folder: Path, tag: str) -> None:
    """Compare all matched controls using the paired validation groups."""
    with (
        np.load(folder / f"{tag}_product.npz") as d,
        np.load(DATA / f"{tag}_joint.npz") as parent,
        np.load(DATA / f"{tag}.npz") as base,
    ):
        print(
            tag,
            "times",
            *(
                round(float(d[k]), 2)
                for k in ("train_seconds", "train_and_gram_seconds", "solve_seconds")
            ),
        )
        np.testing.assert_equal(str(d["tag"]), tag)
        np.testing.assert_equal(d["seed"], parent["seed"])
        np.testing.assert_equal(d["eta"], 0.003)
        np.testing.assert_array_equal(d["omega"], parent["omega"])
        np.testing.assert_equal(
            len(
                {
                    str(d["eval_pool_sha256"]),
                    str(d["fit_pool_sha256"]),
                    str(parent["eval_pool_sha256"]),
                }
            ),
            3,
        )
        np.testing.assert_array_less(np.diff(d["loss"], axis=1), 1e-9)
        frozen = d["frozen_by_group"]
        fmass = d["frozen_source"]
        z = d["z"]
        a, b, c = d["sq_stats"].transpose(1, 0, 2)
        np.testing.assert_allclose(a, frozen[:, 1])
        v, w = d["top_values"], d["top_actions"]
        r = (
            w[:, :, 2]
            + 1j * w[:, :, 4]
            - z[0] * (v[:, :, 2] + 1j * v[:, :, 4])
            - d["top_source"]
        )
        sq = abs(r) ** 2
        np.testing.assert_allclose(sq[:, 0], b[:, 0])
        np.testing.assert_allclose(sq.sum(1), c[:, 0])
        print(
            "  frozen rho",
            np.sqrt(a.sum(0) / fmass.sum()),
            "first by group",
            np.sqrt(a[:, 0] / fmass),
            "top 1 / top 64",
            (b / a).max(0),
            c.sum(0) / a.sum(0),
        )
        n, h, k = d["ground_groups"].mean(0)
        group = d["ground_groups"]
        paired = np.diff(group[:, 1] / group[:, 0], axis=1)
        print(
            "  ground fit shift mHa",
            d["shifts"][1] * 1e3,
            "held shift mHa",
            h / n * 1e3,
            "paired change and SE mHa",
            1e3 * paired.mean(),
            1e3 * paired.std(ddof=1) / np.sqrt(len(paired)),
            "sigma",
            np.sqrt(k / n - (h / n) ** 2),
        )
        for name in d["methods"]:
            e = d[f"{name}_energies"]
            i = np.flatnonzero(e >= d["omega"][0])[:2]
            groups = d[f"{name}_test_groups"]
            mass = d[f"{name}_source_by_group"]
            f = 2 * e[i] * d[f"{name}_dipoles"][i] ** 2
            rho = np.sqrt(groups[:, 1].mean(0) / mass.mean())
            np.testing.assert_(np.isfinite(groups).all() and np.all(groups > 0))
            idx = np.argmin(abs(d["omega"][:, None] - e[i]), axis=0)
            np.testing.assert_equal(idx, d[f"{name}_test_indices"])
            n, h, k, mu = d[f"{name}_pole_moments"].mean(0)
            print(
                name,
                "rank",
                len(e),
                "rho",
                rho.round(4),
                "E",
                e[i],
                "f",
                f.round(7),
                "held sigma",
                np.sqrt(k / n - (h / n) ** 2).round(6),
                "held f",
                (2 * h * mu**2 / n**2).round(6),
            )
            if tag.startswith("be"):
                print(
                    "  mHa",
                    ((e[i] - LEVELS["be"]) * 1e3).round(4),
                    "f percent",
                    (100 * (f / BE_STRENGTH - 1)).round(3),
                )
            if name not in BANDS:
                continue
            groups = d[f"{name}_by_group"]
            np.testing.assert_equal(groups.shape, (5, 2, len(d["omega"])))
            np.testing.assert_allclose(
                groups[:, :, idx], d[f"{name}_test_groups"], rtol=1e-6
            )
            y, defect = groups.mean(0)
            rho = np.sqrt(defect / mass.mean())
            np.testing.assert_allclose(y, d[f"{name}_norm"])
            np.testing.assert_allclose(rho, d[f"{name}_rho"])
            p = find_peaks(y, prominence=10)[0][:2]
            np.testing.assert_equal(p, d[f"{name}_peaks"])
            q = np.sqrt(defect / y) / d["eta"]
            print(
                "  grid",
                d["omega"][p],
                y[p].round(),
                "rho",
                rho[p].round(3),
                "max",
                rho.max().round(3),
                "best q",
                q.min().round(4),
                "sufficient",
                sum(q <= 1 - 1 / np.sqrt(1.02)),
                "direct",
                len(d[f"{name}_direct"]),
                "floor",
                d.get(f"{name}_floor"),
            )
            if tag.startswith("lih"):
                x, ref = control("lih")
                at = np.searchsorted(d["omega"] + 1e-10, x)
                np.testing.assert_allclose(d["omega"][at], x, atol=1e-10)
                diff = y[at] - ref
                below = x < float(base["ion_threshold"])
                l2 = [
                    np.linalg.norm(diff[j]) / np.linalg.norm(ref[j])
                    for j in (np.ones(len(x), bool), below, ~below)
                ]
                rel = abs(diff / ref)
                print(
                    "  LiH L2",
                    (100 * np.array(l2)).round(2),
                    "mean/max %",
                    round(100 * rel.mean(), 2),
                    round(100 * rel.max(), 2),
                    "within 2%",
                    sum(rel <= 0.02),
                )


def plot(folder: Path, output: Path) -> None:
    """Show both seeds for the matched ablations and band predictions."""
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.4), layout="constrained")
    palette = ("#144d6e", "#b14b20")
    for row, system in enumerate(("Be", "LiH")):
        left, right = axes[row]
        for i, tag in enumerate(TAGS[row * 2 : row * 2 + 2]):
            with np.load(folder / f"{tag}_product.npz") as d:
                style = ("-", "--")[i]
                seed = int(d["seed"])
                rho = np.stack(
                    [
                        np.sqrt(
                            d[f"{key}_test_groups"][:, 1].mean(0)
                            / d[f"{key}_source_by_group"].mean()
                        )
                        for key in STAGES
                    ]
                )
                for peak, color in enumerate(palette):
                    left.plot(
                        np.arange(len(STAGES)),
                        100 * rho[:, peak] / rho[0, peak],
                        color=color,
                        marker=("o", "s")[i],
                        ms=4.5,
                        lw=1.6,
                        ls=style,
                        label=f"Peak {peak + 1}" if i == 0 else None,
                    )
                if row == 0:
                    for j, name in enumerate(("learned_dressed", "updated_dressed")):
                        right.plot(
                            d["omega"],
                            d[f"{name}_norm"] / 1000,
                            ls=style,
                            color=palette[j],
                            label=("Original neutral", "New neutral")[j]
                            if i == 0
                            else None,
                        )
                else:
                    right.semilogy(
                        d["omega"],
                        d["updated_dressed_norm"],
                        color=palette[i],
                        ls=style,
                        label=f"Seed {seed}",
                        lw=1.45,
                    )
        left.set_title(
            system + "    Effect of product corrections", loc="left", weight="bold"
        )
        left.set_xticks(np.arange(4), ["Parent", "Radial", "Initial", "Trained"])
        left.set_xlim(-0.25, 3.25)
        left.set_ylabel("Residual relative to parent (%)")
        left.legend(frameon=False, fontsize=9, loc="best")
        if row == 0:
            right.axvline(
                LEVELS["be"][1], color="0.25", ls=":", lw=1.3, label="NIST energy"
            )
            right.set_xlim(0.262, 0.286)
            right.set_ylim(0, 4.1)
            right.set_ylabel("Response norm squared / 1,000")
            right.set_title("Be    Second peak", loc="left", weight="bold")
        else:
            x, y = control("lih")
            right.semilogy(x, y, color="0.2", lw=1.2, label="Frozen-core CI")
            right.set_title(
                "LiH    Full grid with new neutral", loc="left", weight="bold"
            )
            right.set_ylabel("Response norm squared")
            right.set_xlim(x.min(), x.max())
        right.set_xlabel("Excitation energy (Ha)")
        right.legend(frameon=False, fontsize=9)
        for ax in (left, right):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--plot", type=Path, default=HERE / "product.png")
    args = parser.parse_args()
    for name in TAGS:
        audit(args.source, name)
        audit_gauge(args.source, name)
        audit_probe(args.source, name)
        audit_cost(args.source, name)
        if name.startswith("be"):
            audit_zero(args.source, name)
    plot(args.source, args.plot)
