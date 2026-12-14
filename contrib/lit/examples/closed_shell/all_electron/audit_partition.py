# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Replay channel selection and compare independent spectra, shifts and actions."""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from absorption import PAIRS
from atomic_lines import BE_STRENGTH, HARTREE_CM, LEVELS
from audit import DATA
from audit_channels import lih_curves
from audit_local import TAGS, means, se
from audit_modes import LIH_DIPOLE, LIH_GAP, distance
from ion_modes import optimize
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect, select_channels
from scipy.signal import find_peaks

type Row = dict[str, Any]


def be_lines() -> tuple[np.ndarray, np.ndarray]:
    """Return the eight Be I singlet lines in Fuhr and Wiese (2010), Table 3."""
    gaps = np.r_[
        LEVELS["be"],
        np.array([67034.70, 70120.49, 71746.09, 72701.8, 73309.7, 73709.4])
        / HARTREE_CM,
    ]
    strengths = np.r_[
        BE_STRENGTH, 0.00012, 0.00069, 0.00068, 0.00054, 0.000359, 0.000307
    ]
    return gaps, strengths


def partial(z: np.ndarray) -> np.ndarray:
    """Return the LIT of the tabulated lines alone, without a continuum."""
    e, f = be_lines()
    return (abs(e[:, None] - z) ** -2).T @ (f / (2 * e))


def check_ion(tag: str, folder: Path) -> list[Row]:
    """Return the independent ion energy and spread after reproducing each fit."""
    rows = []
    with np.load(folder / f"{tag}_ion_modes.npz") as d:
        np.testing.assert_equal(len(set(d["digests"])), 12)
        for name in ("scalar", "vector"):
            g = d[name + "_fit"]
            delta = optimize(g)
            np.testing.assert_allclose(delta, d[name + "_delta"], rtol=1e-5, atol=1e-8)
            v = np.eye(len(delta))[:, 0]
            c = np.column_stack((v, v + delta))
            groups = d[name + "_groups"]
            np.testing.assert_allclose(
                ((g @ c) * c).sum(1), groups[:4].mean(0), atol=1e-9
            )
            s, t, k = means(groups[4:]).transpose(1, 0, 2)
            energy = t / s
            spread = np.sqrt(k / s - energy**2)
            rows.append(
                dict(
                    tag=tag,
                    sector=name,
                    energy_ha=energy[0, 1],
                    se_ha=se(energy)[1],
                    old_sigma=spread[0, 0],
                    sigma=spread[0, 1],
                    sigma_se=se(spread)[1],
                    change_se=se(spread[:, 1] - spread[:, 0]),
                    seconds=float(d["seconds"]),
                )
            )
    return rows


def replay(tag: str, d: np.lib.npyio.NpzFile) -> list[Row]:
    """Return recomputed proposal gains and independent changes at each round."""
    z = d["z"]
    np.testing.assert_allclose(z.imag, 0.003)
    np.testing.assert_equal(d["tag"], tag)
    np.testing.assert_equal(d["pivots"] % 2, 0)
    np.testing.assert_equal(d["directions"].shape, (sum(d["widths"]), len(d["labels"])))
    hashes = [d["digests"], d["dev"]]
    for key in ("shells", "modes", "trained"):
        with np.load(DATA / f"{tag}_{key}.npz") as prior:
            np.testing.assert_equal(prior["seed"], d["seed"])
            hashes.append(prior["digests"])
    all_hashes = np.concatenate(hashes)
    np.testing.assert_equal(len(set(all_hashes)), len(all_hashes))
    with np.load(DATA / f"{tag}_combined.npz") as old:
        np.testing.assert_equal(old["digests"], d["dev"])
        np.testing.assert_equal(old["z"], z)
        ref = old["regions"].sum(2)[:, :, 1]
        np.testing.assert_allclose(
            d["baseline"], np.vstack((ref[:4, 0].mean(0), ref[4:].mean(0))), rtol=2e-6
        )
    reduced = [
        ReducedDefect(*item)
        for item in zip(d["grams"], d["rhs"], d["baseline"], strict=True)
    ]
    steps = list(
        select_channels(
            reduced[0],
            reduced[1:],
            z,
            np.arange(0, len(z), 2),
            d["labels"],
            penalty=float(d["penalty"]),
            rounds=int(d["rounds"]),
        )
    )
    np.testing.assert_equal([s.group for s in steps], d["chosen"])
    np.testing.assert_allclose([s.gains for s in steps], d["gains"], atol=1e-10)
    if steps:
        np.testing.assert_allclose(steps[-1].amplitudes, d["amplitudes"], atol=1e-10)
    history = d["history"]
    np.testing.assert_allclose(
        d["regions"].sum(3), history[:, [0, -1]], atol=1e-6, rtol=1e-6
    )
    # The angular integral is a signed cross product. Only the ordinary
    # Gram is positive on each individual group. Never clip a negative draw.
    np.testing.assert_(np.isfinite(history).all())
    np.testing.assert_((history[:, :, 0, :2] > 0).all())
    np.testing.assert_((means(history[:, :, :, :2]) > 0).all())
    residual = means(history[:, :, :, 1])
    gain = 100 * (1 - residual / residual[:, :1]).mean(3)
    rows = []
    for i, step in enumerate(steps, 1):
        a, b = step.gains[step.group]
        rows.append(
            dict(
                tag=tag,
                step=i,
                channel=d["eligible"][step.group],
                width=len(step.columns),
                tune_pct=100 * a,
                tune_projected_pct=100 * b,
                ordinary_pct=gain[0, i, 0],
                projected_pct=gain[0, i, 1],
                projected_se=se(gain[:, i, 1]),
                increment_pct=gain[0, i, 1] - gain[0, i - 1, 1],
                increment_se=se(gain[:, i, 1] - gain[:, i - 1, 1]),
            )
        )
    return rows


def proposal_limit(tag: str, d: np.lib.npyio.NpzFile) -> list[Row]:
    """Return the selected and optimal gains in the proposed space."""
    z = d["z"]
    fit, tune, _ = [
        ReducedDefect(*item)
        for item in zip(d["grams"], d["rhs"], d["baseline"], strict=True)
    ]
    with (
        np.load(DATA / f"{tag}_combined.npz") as old,
        np.load(DATA / f"{tag}_modes.npz") as modes,
        np.load(DATA / f"{tag}.npz") as parent,
    ):
        norm = old["regions"][:4, 0, :, 0].sum(1).mean(0)
        centers = modes["snapshots_energies"]
        above = np.flatnonzero(z.real >= parent["ion_threshold"])
    all_cols = np.arange(len(fit.rhs))
    labels = d["labels"]
    selected = (
        np.concatenate([np.flatnonzero(labels == j) for j in d["chosen"]])
        if len(d["chosen"])
        else np.empty(0, int)
    )
    rows = []
    probes = [np.array([np.argmin(abs(z.real - e))]) for e in centers]
    # A fixed sparse grid limits the cost of this post-fit diagnostic.
    probes.append(above[np.linspace(0, len(above) - 1, 33, dtype=int)])
    for name, grid in zip(("first", "second", "above"), probes, strict=True):
        for method, idx, penalty in (
            ("accepted", selected, float(d["penalty"])),
            ("all", all_cols, float(d["penalty"])),
            ("least_squares", all_cols, 0.0),
        ):
            matrix = fit.normal(z[grid], idx, penalty)
            if len(idx):
                np.linalg.cholesky(matrix)
            a = fit.solve(z, grid, idx, penalty)
            if method == "accepted":
                np.testing.assert_allclose(a, d["amplitudes"][:, grid], atol=1e-8)
            change = (a.conj() * (fit.grams[0, idx[:, None], idx] @ a)).sum(0).real
            gain = fit.gain(z, grid, idx, a)
            rows.append(
                dict(
                    tag=tag,
                    window=name,
                    count=len(grid),
                    method=method,
                    fit_reduction_pct=100 * gain,
                    tune_reduction_pct=100 * tune.gain(z, grid, idx, a),
                    rms_change_pct=100 * np.sqrt(np.mean(change / norm[grid])),
                )
            )
        np.testing.assert_(
            rows[-1]["fit_reduction_pct"] + 1e-6
            >= max(rows[-2]["fit_reduction_pct"], rows[-3]["fit_reduction_pct"])
        )
    return rows


def pole_errors(tag: str, folder: Path, d: np.lib.npyio.NpzFile) -> list[Row]:
    """Return the pole action error, its alignment with the defect and the remainder."""
    with np.load(folder / f"{tag}_pole_defect.npz") as pole:
        np.testing.assert_equal(d["digests"], pole["digests"])
        np.testing.assert_equal(d["seed"], pole["seed"])
        at = pole["indices"]
        z = d["z"][at]
        a = pole["dipole"] / (pole["energy"] - z)
        groups = pole["grams"]
        target = d["history"][:, [0, -1]][:, :, :, 1][..., at]
        np.testing.assert_allclose(
            groups[..., 0, 0] + groups[..., 1, 1], target, rtol=2e-6
        )
    rows = []
    mass = means(d["mass"])
    for i, name in enumerate(("prior", "adaptive")):
        for p, projection in enumerate(("ordinary", "projected")):
            g = means(groups[:, i, p])
            total = g[..., 0, 0] + g[..., 1, 1]
            term = abs(a) ** 2 * g[..., 2, 2]
            dot = a * (g[..., 0, 2] - 1j * g[..., 1, 2])
            remainder = total + term - 2 * dot.real
            alignment = 100 * abs(dot) ** 2 / (term * total)
            if p == 0:
                np.testing.assert_((alignment <= 100 + 1e-9).all())
            rho = np.sqrt(total / mass[:, p, None])
            rest = np.sqrt(remainder / mass[:, p, None])
            for j in range(2):
                rows.append(
                    dict(
                        tag=tag,
                        method=name,
                        projection=projection,
                        line=j + 1,
                        ha=z[j].real,
                        full_rho=rho[0, j],
                        pole_rho=np.sqrt(term[0, j] / mass[0, p]),
                        alignment_pct=alignment[0, j],
                        alignment_se=se(alignment)[j],
                        remainder_rho=rest[0, j],
                        remainder_se=se(rest)[j],
                    )
                )
    return rows


def band_errors(z: np.ndarray, y: np.ndarray, above: np.ndarray, tag: str) -> Row:
    """Return independent comparisons of each band with appropriate references."""
    x = z.real
    if tag.startswith("lih"):
        result: Row = {}
        for key, curve in lih_curves(x).items():
            if key in ("t5", "q5"):
                result[key + "_pct"] = distance(y, curve)
                result[key + "_above_pct"] = distance(y[above], curve[above])
        return result
    lines = partial(z)
    high = (x >= 0.3) & (x <= be_lines()[0][-1])
    result = dict(
        partial_pct=distance(y, lines),
        high_partial_pct=distance(y[high], lines[high]),
        min_high_ratio=np.min(y[high] / lines[high]),
    )
    for j, pair in enumerate(PAIRS[:2], 3):
        peak, dip = np.interp(pair, x, y)
        result[f"contrast{j}_pct"] = 100 * (1 - dip / peak)
    return result


def bands(
    tag: str, d: np.lib.npyio.NpzFile, threshold: float
) -> tuple[list[Row], list[Row], np.ndarray]:
    """Return paired spectral and residual diagnostics, resolved regions and spectra."""
    z = d["z"]
    x = z.real
    above = x >= threshold
    ground = means(d["ground"])
    mass = means(d["mass"])
    history = d["history"][:, [0, -1]]
    norm = means(history[:, :, :, 0]) / ground[:, None, None, None]
    sq = means(history[:, :, :, 1])
    rho = np.sqrt(sq / mass[:, None, :, None])
    fixed = np.sqrt(
        (sq + mass[:, None, :1, None] - mass[:, None, :, None])
        / mass[:, None, :1, None]
    )
    optical = history[:, :, :, 2].mean(0) / ground[0]
    stationary = d["stationary"].mean(0) / ground[0]
    lag = int(d["lag"])
    cross = means(d["check"]) / ground[:, None, None, None, None]
    closure = abs(cross[:, :, :, 0] - cross[:, :, :, 1]) / np.sqrt(
        norm[..., lag:] * norm[..., :-lag]
    )
    with np.load(DATA / f"{tag}_modes.npz") as old:
        markers = old["snapshots_energies"]
    rows = []
    regions = []
    parts = means(d["regions"])
    for p, name in enumerate(("ordinary", "projected")):
        for h, method in enumerate(("prior", "adaptive")):
            y = norm[0, h, p]
            r = rho[:, h, p]
            change = r - rho[:, 0, p]
            delta = change[:, above].mean(1)
            identity = closure[:, h, p, above[:-lag]].mean(1)
            band = np.flatnonzero(above)
            row: Row = dict(
                tag=tag,
                projection=name,
                method=method,
                rho=r[0].mean(),
                mean_change=change[0].mean(),
                mean_se=se(change.mean(1)),
                above_rho=r[0, above].mean(),
                above_change=delta[0],
                above_se=se(delta),
                above_fixed_rho=fixed[0, h, p, above].mean(),
                better=(change[0] < 0).sum(),
                count=len(z),
                above_better=(change[0, above] < 0).sum(),
                above_count=len(band),
                odd_better=(change[0, 1::2] < 0).sum(),
                odd_count=len(z) // 2,
                shape_pct=distance(y, norm[0, 0, p]),
                above_shape_pct=distance(y[above], norm[0, 0, p, above]),
                negative_groups=int((history[:, h, p, 1].min(1) < 0).sum()),
                negative_points=int((history[:, h, p, 1] < 0).sum()),
                above_area=np.trapezoid(y[above], x[above]),
                above_error_factor=np.sqrt(
                    sq[0, h, p, above].sum() / (ground[0] * y[above].sum())
                )
                / z.imag[0],
                above_optical_pct=distance(optical[h, p, above], y[above]),
                above_stationary_pct=distance(stationary[h, p, above], y[above]),
                above_stationary_min=stationary[h, p, above].min(),
                above_closure_pct=100 * identity[0],
                above_closure_se=100 * se(identity),
                **band_errors(z, y, above, tag),
            )
            for j, label in enumerate(("first", "second", "above")):
                window = (
                    band if j == 2 else np.flatnonzero(abs(x - markers[j]) <= 0.009)
                )
                peak = window[y[window].argmax()]
                row.update(
                    {
                        label + "_ha": x[peak],
                        label + "_height": y[peak],
                        label + "_se_height": se(norm[:, h, p, peak]),
                        label + "_peak_rho": r[0, peak],
                        label + "_fixed_peak_rho": fixed[0, h, p, peak],
                        label + "_peak_se": se(r[:, peak]),
                        label + "_delta_rho": change[0, peak],
                        label + "_delta_se": se(change[:, peak]),
                        label + "_error_factor": np.sqrt(
                            sq[0, h, p, peak] / (y[peak] * ground[0])
                        )
                        / z.imag[peak],
                    }
                )
            rows.append(row)
            for k in range(parts.shape[4]):
                portion = parts[:, h, p, k, 1][:, above].mean(1)
                prior = parts[:, 0, p, k, 1][:, above].mean(1)
                relative = 100 * (portion / prior - 1)
                regions.append(
                    dict(
                        tag=tag,
                        projection=name,
                        method=method,
                        region=k,
                        defect_pct=100 * portion[0] / sq[0, h, p, above].mean(),
                        change_pct=relative[0],
                        change_se=se(relative),
                    )
                )
    return rows, regions, norm[0, :, 1]


def spectra(tag: str, d: np.lib.npyio.NpzFile) -> list[Row]:
    """Return paired measurements and uncertainties at every shift."""
    history = d["history"][:, [0, -1]]
    masses = means(d["mass"])
    norm = means(history[:, :, 1, 0]) / means(d["ground"])[:, None, None]
    rho = np.sqrt(means(history[:, :, :, 1]) / masses[:, None, :, None])
    errors = se(norm[:, 1])
    rho_se = se(rho[:, 1, 1])
    paired_se = se(rho[:, 1, 1] - rho[:, 0, 1])
    optical = history[:, 1, 1, 2].mean(0) / d["ground"].mean()
    stationary = d["stationary"][:, 1, 1].mean(0) / d["ground"].mean()
    return [
        dict(
            tag=tag,
            omega_ha=w,
            prior_lit=norm[0, 0, j],
            lit=norm[0, 1, j],
            lit_se=errors[j],
            prior_rho=rho[0, 0, 1, j],
            rho=rho[0, 1, 1, j],
            rho_se=rho_se[j],
            change_se=paired_se[j],
            prior_ordinary_rho=rho[0, 0, 0, j],
            ordinary_rho=rho[0, 1, 0, j],
            optical=optical[j],
            stationary=stationary[j],
        )
        for j, w in enumerate(d["z"].real)
    ]


def peaks(tag: str, z: np.ndarray, y: np.ndarray) -> list[Row]:
    """Return local maxima of the complete projected LIT with at least 1% prominence."""
    indices, info = find_peaks(y, prominence=0)
    rows = []
    for j, p in zip(indices, info["prominences"], strict=True):
        if p >= 0.01 * y[j]:
            rows.append(
                dict(tag=tag, ha=z[j].real, height=y[j], prominence_pct=100 * p / y[j])
            )
    return rows


def audit(folder: Path, out: Path) -> None:
    """Check both seeds and write reproducible diagnostic tables."""
    tables: dict[str, list[Row]] = {
        k: []
        for k in (
            "ions",
            "steps",
            "bands",
            "regions",
            "peaks",
            "seeds",
            "lines",
            "cost",
        )
    }
    curves = {}
    for tag in TAGS:
        tables["ions"].extend(check_ion(tag, folder))
        with (
            np.load(folder / f"{tag}_partition.npz") as d,
            np.load(DATA / f"{tag}.npz") as parent,
        ):
            tables["steps"].extend(replay(tag, d))
            tables.setdefault("limit", []).extend(proposal_limit(tag, d))
            tables.setdefault("spectra", []).extend(spectra(tag, d))
            tables.setdefault("poles", []).extend(pole_errors(tag, folder, d))
            z = d["z"]
            threshold = float(parent["ion_threshold"])
            rows, regions, y = bands(tag, d, threshold)
            curves[tag] = y
            tables["bands"].extend(rows)
            tables["regions"].extend(regions)
            tables["peaks"].extend(peaks(tag, z, y[-1]))
            above = z.real >= threshold
            if tag.endswith("_repeat"):
                first = curves[tag.removesuffix("_repeat")]
                for i, label in enumerate(("prior", "adaptive")):
                    mid = (first[i] + y[i]) / 2
                    diff = first[i] - y[i]
                    tables["seeds"].append(
                        dict(
                            system=tag.split("_")[0],
                            method=label,
                            all_pct=100 * np.linalg.norm(diff) / np.linalg.norm(mid),
                            above_pct=100
                            * np.linalg.norm(diff[above])
                            / np.linalg.norm(mid[above]),
                        )
                    )
            with np.load(folder / f"{tag}_pole_defect.npz") as pole:
                seconds = float(pole["seconds"])
            tables["cost"].append(
                dict(
                    tag=tag,
                    frequencies=len(z),
                    raw=int(d["widths"].sum()),
                    proposed=len(d["labels"]),
                    selected=len(d["amplitudes"]),
                    pole_seconds=seconds,
                    ion_seconds=tables["ions"][-1]["seconds"],
                    pairs_seconds=float(d["pair_seconds"]),
                    fields_seconds=float(d["field_seconds"]),
                    fit_seconds=float(d["fit_seconds"]),
                    validation_seconds=float(d["seconds"] - d["fit_seconds"]),
                )
            )
            print(
                tag,
                "above threshold",
                rows[-2]["above_rho"],
                rows[-1]["above_rho"],
                flush=True,
            )
        with np.load(DATA / f"{tag}_modes.npz") as old:
            for j, (e, b) in enumerate(
                zip(old["snapshots_energies"], old["snapshots_dipoles"], strict=True)
            ):
                energy, weight = np.nan, np.nan
                if tag.startswith("be"):
                    energy, weight = LEVELS["be"][j], BE_STRENGTH[j]
                elif j == 0:
                    energy, weight = LIH_GAP, 2 * LIH_GAP * LIH_DIPOLE**2
                tables["lines"].append(
                    dict(
                        tag=tag,
                        line=j + 1,
                        energy_ha=e,
                        axial_f=2 * e * b**2,
                        ref_ha=energy,
                        ref_f=weight,
                        delta_mha=1000 * (e - energy),
                        f_diff_pct=100 * (2 * e * b**2 / weight - 1),
                    )
                )
    out.mkdir(exist_ok=True, parents=True)
    for key, table in tables.items():
        with (out / f"partition_{key}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(k for item in table for k in item)),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.out)
