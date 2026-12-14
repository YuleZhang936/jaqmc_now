# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare independent line shapes, integrated weights and equation defects."""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from atomic_lines import HARTREE_CM
from audit import DATA, HERE, control
from audit_local import TAGS, means, se
from channel_solve import ABLATIONS, METHODS
from scipy.signal import find_peaks

BE_FEATURES = 1e8 / (HARTREE_CM * np.array([1158.0, 1117.0, 1045.2, 1036.0, 1021.4]))
CONTROLS = HERE.parent / "nes_molecules" / "lih_controls.npz"


def lih_curves(omega: np.ndarray) -> dict[str, np.ndarray]:
    """Return the axial CI controls and check the older 30-state result."""
    curves = {}
    with np.load(CONTROLS) as d:
        for key in ("d0", "d5", "t0", "t3", "t5", "t7", "q0", "q5"):
            gap = d[key + "_gap"]
            weight = d[key + "_weight"]
            np.testing.assert_equal(len(gap), 120)
            np.testing.assert_(gap[-1] > omega[-1])
            curves[key] = (weight / ((gap - omega[:, None]) ** 2 + 0.003**2)).sum(1)
        x, y = control("lih")
        y30 = (
            d["d0_weight"][:30] / ((d["d0_gap"][:30] - x[:, None]) ** 2 + 0.003**2)
        ).sum(1)
        np.testing.assert_allclose(y30, y, rtol=1e-6)
    return curves


def check_shells(folder: Path, tag: str, d: np.lib.npyio.NpzFile) -> tuple[str, ...]:
    """Return labels after checking core fits, radial ranks and reduced measurements."""
    from core_fit import fit

    with np.load(folder / f"{tag}_leg.npz") as leg:
        np.testing.assert_equal(leg["tag"], tag)
        np.testing.assert_equal(leg["seed"], d["seed"])
        np.testing.assert_equal(len(set(leg["digests"])), 8)
        np.testing.assert_equal(leg["count"], 32768)
        c = leg["coefficients"]
        expected = fit(leg["training"][None])
        # The phase of each real eigenvector is arbitrary.
        sign = np.sign((expected * c).sum(0))
        np.testing.assert_allclose(c, expected * sign, rtol=2e-5, atol=1e-9)
        np.testing.assert_equal(c[5:, 0], 0)
        np.testing.assert_allclose(
            (c * (leg["training"] @ c)).sum(1), leg["moments"][:4].mean(0), atol=1e-9
        )
        s, t, k = means(leg["moments"][4:]).transpose(1, 0, 2)
        energy = t / s
        print(
            tag,
            "core gaps, stdev, paired change and SE",
            energy[0],
            np.sqrt(k[0] / s[0] - energy[0] ** 2),
            np.diff(energy[0]),
            se(energy[:, 1] - energy[:, 0]),
        )
    methods = ("parent", "compact", "relaxed", "outer", "unscreened", "paired")
    rank = len(d["parent_energies"])
    for key in ("compact", "relaxed"):
        retained = np.sum(d[key + "_deviation"] <= 0.5 / np.sqrt(3))
        np.testing.assert_equal(len(d[key + "_energies"]), rank + retained)
    rank = len(d["relaxed_energies"])
    for key in ("outer", "unscreened"):
        spread = d[key + "_spread"]
        np.testing.assert_equal(spread.shape[0], 4)
        np.testing.assert_(np.all(spread > 0))
        rank += spread.shape[1]
        np.testing.assert_equal(len(d[key + "_energies"]), rank)
    relaxed = len(d["relaxed_energies"])
    np.testing.assert_equal(len(d["shell_deviation"]), rank - relaxed)
    count = np.sum(d["shell_deviation"] <= 0.5 / np.sqrt(3))
    np.testing.assert_equal(len(d["paired_energies"]), relaxed + count)
    for key in methods:
        compressed = d[key + "_compression"]
        np.testing.assert_(compressed[1] < 1e-9 and np.max(compressed[2:]) < 2e-6)
    x = d["prediction"]
    np.testing.assert_equal(x[0], d["omega"][-1])
    np.testing.assert_allclose(np.diff(x), 0.00025)
    for method in ("paired", "step_3"):
        groups = d[method + "_prediction"]
        np.testing.assert_equal(groups.shape, (8, 2, len(x)))
        np.testing.assert_allclose(
            groups[:, :, 0], d[method + "_groups"][:, :, -1], rtol=2e-6
        )
        np.testing.assert_(np.isfinite(groups).all() and (groups > 0).all())
    return methods


def check_growth(
    folder: Path, d: np.lib.npyio.NpzFile, tag: str, *, shells: bool = False
) -> tuple[str, ...]:
    """Return the model labels after checking nested fits and sample separation."""
    np.testing.assert_equal(d["validation"], 431 if shells else 401)
    for label in ("channels", "pairs") if shells else ("channels",):
        with np.load(DATA / f"{tag}_{label}.npz") as old:
            np.testing.assert_equal(d["digests"][:4], old["digests"][:4])
            np.testing.assert_(set(d["digests"][4:]).isdisjoint(old["digests"]))
            if label == "pairs":
                anchor = "higher" if tag.startswith("lih") else "axial"
                np.testing.assert_allclose(
                    d["parent_fit"], old[anchor + "_fit"], rtol=1e-5, atol=1e-7
                )
    if shells:
        methods = check_shells(folder, tag, d)
    else:
        methods = ("axial", "higher") if tag.startswith("lih") else ("axial",)
        rank = len(d[methods[-1] + "_energies"])
        bound = float(d["deviation_limit"]) / np.sqrt(3)
        retained = int(np.sum(d["deviation"] <= bound))
        np.testing.assert_equal(d["stable_rank"], retained)
        np.testing.assert_equal(len(d["paired_energies"]), rank + retained)
        np.testing.assert_equal(
            len(d["unfiltered_energies"]), rank + len(d["deviation"])
        )
        methods = (*methods, "unfiltered", "paired")
    labels = ("step_1", "step_2", "step_3")
    previous = d["paired_fit"][1]
    upper = previous
    for name in labels:
        np.testing.assert_equal(d[name + "_indices"] % 2, 0)
        np.testing.assert_allclose(d[name + "_source_change"], 0, atol=1e-7)
        objective = d[name + "_fit"][1] + d["penalty"] ** 2 * d[name + "_movement"]
        gain = previous - objective
        np.testing.assert_(np.all(gain >= -1e-6 * previous))
        np.testing.assert_(np.all(gain <= upper + 1e-6 * previous))
        upper = d[name + "_gain_bound"]
        previous = objective
        print(
            tag,
            name,
            "maximum remaining gain fraction, even and odd",
            *(np.max((upper / objective)[j::2]) for j in [0, 1]),
        )
    return (*methods, *labels)


def check_projection(d: np.lib.npyio.NpzFile, method: str, anchor: str) -> None:
    """Verify locked poles by energy, including models with spurious lower poles."""
    locked = int(d["locked_count"])
    energies = d[f"{method}_energies"]
    dipoles = d[f"{method}_dipoles"]
    fixed = d[anchor + "_energies"][:locked]
    indices = np.argmin(abs(energies[:, None] - fixed), axis=0)
    np.testing.assert_allclose(energies[indices], fixed, atol=1e-10)
    np.testing.assert_allclose(
        dipoles[indices], d[anchor + "_dipoles"][:locked], atol=1e-10
    )
    if method != "constrained" and not method.startswith("step_"):
        x, eta = d["omega"], float(d["eta"])
        projected = (dipoles**2 / ((energies - x[:, None]) ** 2 + eta**2)).sum(1)
        np.testing.assert_allclose(projected, d[f"{method}_fit"][0], rtol=2e-6)


def verify_models(
    folder: Path,
    d: np.lib.npyio.NpzFile,
    repeat: np.lib.npyio.NpzFile,
    base: np.lib.npyio.NpzFile,
    tag: str,
    *,
    pairs: bool,
    shells: bool,
) -> tuple[str, ...]:
    """Return labels after checking the trial spaces and sampling streams."""
    if pairs or shells:
        methods = check_growth(folder, d, tag, shells=shells)
    else:
        methods = METHODS + ABLATIONS if tag.startswith("lih") else METHODS
        pivots = np.r_[d["indices_0"], d["indices_1"]]
        np.testing.assert_(np.all(d["omega"][pivots] >= d["threshold"]))
    np.testing.assert_equal(d["methods"], list(methods))
    np.testing.assert_equal(repeat["methods"], d["methods"])
    np.testing.assert_equal(d["digests"][:4], base["digests"][:4])
    np.testing.assert_(set(d["digests"][4:]).isdisjoint(base["digests"]))
    np.testing.assert_equal(len(set(d["digests"])), 12)
    np.testing.assert_(set(d["digests"]).isdisjoint(repeat["digests"]))
    np.testing.assert_allclose(d["fit_gap_change"], 0, atol=2e-6)
    return methods


def compare(
    folder: Path, tag: str, *, pairs: bool = False, shells: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return individual peaks and band statistics with a paired seed comparison."""
    other = tag.removesuffix("_repeat") if tag.endswith("_repeat") else tag + "_repeat"
    label = "shells" if shells else ("pairs" if pairs else "channels")
    with (
        np.load(folder / f"{tag}_{label}.npz") as d,
        np.load(folder / f"{other}_{label}.npz") as repeat,
        np.load(DATA / f"{tag}_dipole_local.npz") as base,
        np.load(DATA / f"{tag}.npz") as ion,
    ):
        np.testing.assert_equal(d["tag"], tag)
        np.testing.assert_equal(d["seed"], base["seed"])
        np.testing.assert_(d["seed"] != repeat["seed"])
        np.testing.assert_equal(d["omega"], repeat["omega"])
        np.testing.assert_equal(d["omega"], base["omega"])
        np.testing.assert_equal(d["eta"], 0.003)
        np.testing.assert_equal(d["eta"], repeat["eta"])
        methods = verify_models(
            folder, d, repeat, base, tag, pairs=pairs, shells=shells
        )
        x, eta = d["omega"], float(d["eta"])
        # A common fixed fence for inter-seed and historical comparisons.
        threshold = float(ion["ion_threshold"])
        above = x >= threshold
        regions = dict(all=np.ones(len(x), bool), below=~above, above=above)
        peaks = []
        summary = []
        ci = lih_curves(x) if tag.startswith("lih") else {}
        for method in methods:
            check_projection(d, method, methods[0])
            energies = d[f"{method}_energies"]
            groups = d[f"{method}_groups"]
            np.testing.assert_equal(groups.shape, (8, 2, len(x)))
            y, defect = means(groups).transpose(1, 0, 2)
            optical = means(d[f"{method}_optical"])
            rho = np.sqrt(defect / means(d["mass"])[:, None])
            np.testing.assert_(np.isfinite(rho).all() and (y > 0).all())
            other_y = repeat[f"{method}_groups"][:, 0].mean(0)
            common = dict(
                tag=tag, seed=int(d["seed"]), method=method, rank=len(energies)
            )
            ix, info = find_peaks(y[0], prominence=10)
            if method == "adaptive":
                correlation = np.corrcoef(d["mass"], groups[:, 0, ix[0]])[0, 1]
                print(tag, "first height and source norm squared, Pearson", correlation)
            for i, prominence in zip(ix, info["prominences"], strict=True):
                peaks.append(
                    dict(
                        **common,
                        omega=x[i],
                        above=bool(above[i]),
                        height=y[0, i],
                        height_se=se(y)[i],
                        rho=rho[0, i],
                        rho_se=se(rho)[i],
                        prominence=prominence,
                    )
                )
            for name, mask in regions.items():
                u = y[:, mask]
                v = other_y[mask]
                j = np.flatnonzero(mask)[np.argmax(u[0])]
                weight = np.trapezoid(u, x[mask], axis=1) * eta / np.pi
                mismatch = np.linalg.norm(
                    optical[:, mask] - u, axis=1
                ) / np.linalg.norm(u, axis=1)
                scatter = 2 * np.linalg.norm(u[0] - v) / np.linalg.norm(u[0] + v)
                row = dict(
                    **common,
                    region=name,
                    points=mask.sum(),
                    maximum_ha=x[j],
                    height=y[0, j],
                    height_se=se(y[:, j]),
                    rho=rho[0, j],
                    rho_se=se(rho[:, j]),
                    mean_rho=rho[0, mask].mean(),
                    max_rho=rho[0, mask].max(),
                    weight=weight[0],
                    weight_se=se(weight),
                    identity_pct=100 * mismatch[0],
                    identity_se=100 * se(mismatch),
                    seeds_pct=100 * scatter,
                )
                for key in ("d0", "t5", "q5"):
                    row[key + "_pct"] = (
                        100
                        * np.linalg.norm(u[0] - ci[key][mask])
                        / np.linalg.norm(ci[key][mask])
                        if ci
                        else ""
                    )
                if pairs or shells:
                    fitted = d[method + "_fit"][0, mask]
                    baseline = d["paired_groups"][:, 1].mean(0)
                    odd = mask & (np.arange(len(x)) % 2 == 1)
                    row.update(
                        fit_eval_pct=100
                        * np.linalg.norm(u[0] - fitted)
                        / np.linalg.norm(fitted),
                        improved_points=int(np.sum(defect[0, mask] < baseline[mask])),
                        min_reduction_pct=100
                        * (1 - np.sqrt(np.max(defect[0, mask] / baseline[mask]))),
                        odd_rho=rho[0, odd].mean(),
                        odd_improved_pct=100 * np.mean(defect[0, odd] < baseline[odd]),
                        odd_max_change_pct=100
                        * np.max(
                            abs(y[0, odd] / d["paired_groups"][:, 0, odd].mean(0) - 1)
                        ),
                    )
                if shells:
                    prior = {
                        "compact": "parent",
                        "relaxed": "compact",
                        "outer": "relaxed",
                        "unscreened": "outer",
                        "paired": "unscreened",
                        "parent": "parent",
                    }.get(method, "paired")
                    reference = means(d[prior + "_groups"][:, 0])[:, mask]
                    change = (
                        100
                        * np.linalg.norm(u - reference, axis=1)
                        / np.linalg.norm(reference, axis=1)
                    )
                    row.update(prior=prior, change_pct=change[0], change_se=se(change))
                summary.append(row)
                if name == "above":
                    print(
                        tag,
                        method,
                        "max, height, rho, scatter %, identity %, area",
                        x[j],
                        y[0, j],
                        rho[0, j],
                        100 * scatter,
                        100 * mismatch[0],
                        weight[0],
                    )
            if not ci:
                print("Be marker heights", np.interp(BE_FEATURES, x, y[0]).round(1))
    return peaks, summary


def low_poles(folder: Path, tag: str) -> list[dict[str, Any]]:
    """Return independent Rayleigh checks for every pole through the locked band."""
    rows = []
    with np.load(folder / f"{tag}_shells.npz") as d:
        fixed = d["parent_energies"][: int(d["locked_count"])]
        for method in d["methods"]:
            if method.startswith("step_"):
                continue
            s, t, k = means(d[method + "_moments"][1:]).transpose(1, 0, 2)
            measured = t / s
            energy = d[method + "_energies"][: s.shape[1]]
            dipole = d[method + "_dipoles"][: len(energy)]
            oscillator = 2 * energy * dipole**2
            # At omega = E_j the coefficient of (A - E_j) u_j has
            # magnitude |d_j| / eta. Other terms can interfere with it.
            deviation = k - 2 * energy * t + energy**2 * s
            contribution = (
                abs(dipole) / d["eta"] * np.sqrt(deviation / means(d["mass"])[:, None])
            )
            for i, e in enumerate(energy):
                rows.append(
                    dict(
                        tag=tag,
                        method=method,
                        locked=bool(e in fixed),
                        fit_ha=e,
                        strength=oscillator[i],
                        held_ha=measured[0, i],
                        held_se=se(measured[:, i]),
                        stdev_ha=np.sqrt(k[0, i] / s[0, i] - measured[0, i] ** 2),
                        pole_defect=contribution[0, i],
                        pole_defect_se=se(contribution[:, i]),
                    )
                )
    return rows


def prediction_stats(folder: Path, tag: str) -> list[dict[str, Any]]:
    """Return statistics on the frequencies beyond the selection band."""
    other = tag.removesuffix("_repeat") if tag.endswith("_repeat") else tag + "_repeat"
    rows = []
    with (
        np.load(folder / f"{tag}_shells.npz") as d,
        np.load(folder / f"{other}_shells.npz") as repeat,
    ):
        np.testing.assert_equal(d["prediction"], repeat["prediction"])
        x = d["prediction"][1:]
        for method in ("paired", "step_3"):
            key = method + "_prediction"
            y, r = means(d[key][:, :, 1:]).transpose(1, 0, 2)
            rho = np.sqrt(r / means(d["mass"])[:, None])
            i = np.argmax(y[0])
            v = repeat[key][:, 0, 1:].mean(0)
            fit = d[key + "_fit"][0, 1:]
            rows.append(
                dict(
                    tag=tag,
                    method=method,
                    minimum=x[0],
                    maximum=x[-1],
                    points=len(x),
                    largest_ha=x[i],
                    height=y[0, i],
                    height_se=se(y[:, i]),
                    mean_rho=rho[0].mean(),
                    max_rho=rho[0].max(),
                    fit_eval_pct=100 * np.linalg.norm(y[0] - fit) / np.linalg.norm(fit),
                    seeds_pct=200 * np.linalg.norm(y[0] - v) / np.linalg.norm(y[0] + v),
                )
            )
    return rows


def main() -> None:
    """Write tables of independent maxima and full-grid checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("tags", nargs="*")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument(
        "--shells",
        action="store_true",
        help="Compare core contractions and outer shells.",
    )
    experiment.add_argument(
        "--pairs",
        action="store_true",
        help="Audit active pairs and nested corrections.",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tables = [
        compare(args.source, tag, pairs=args.pairs, shells=args.shells)
        for tag in args.tags or TAGS
    ]
    if not args.tags or any(tag.startswith("lih") for tag in args.tags):
        with np.load(DATA / "lih_polar.npz") as ion:
            x = ion["omega"]
            above = x >= ion["ion_threshold"]
        curves = lih_curves(x)
        for key, y in curves.items():
            peaks = find_peaks(y, prominence=10)[0][:2]
            strongest = np.flatnonzero(above)[np.argmax(y[above])]
            area = np.trapezoid(y[above], x[above]) * 0.003 / np.pi
            print(key, x[peaks], y[peaks], x[strongest], y[strongest], area)
        for other in ("t7", "q5"):
            for subset in (~above, above):
                a, b = curves["t5"][subset], curves[other][subset]
                print(
                    "T5 vs",
                    other,
                    "above" if subset[-1] else "below",
                    200 * np.linalg.norm(a - b) / np.linalg.norm(a + b),
                )
    names = ("pair_peaks", "pairs") if args.pairs else ("channel_peaks", "channels")
    if args.shells:
        names = ("shell_peaks", "shells")
    reports = {
        name: [row for pair in tables for row in pair[i]]
        for i, name in enumerate(names)
    }
    if args.shells:
        reports["shell_poles"] = [
            row for tag in args.tags or TAGS for row in low_poles(args.source, tag)
        ]
        reports["prediction"] = [
            row
            for tag in args.tags or TAGS
            for row in prediction_stats(args.source, tag)
        ]
    for name, rows in reports.items():
        with (args.out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
