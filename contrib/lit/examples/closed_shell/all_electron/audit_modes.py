# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Audit neural corrections, angular projection and spatially resolved residuals."""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from absorption import PAIRS
from atomic_lines import BE_STRENGTH, LEVELS
from audit import DATA
from audit_channels import lih_curves
from audit_local import TAGS, means, se
from mode_moments import RADII
from mode_solve import MODES, ROUNDS

# Lamoudi (2013), Tables 2.3 and 2.6, R = 3 bohr, X to A.
LIH_GAP = 0.790501 - 0.657539
LIH_DIPOLE = 0.939528

type Row = dict[str, Any]


def check_fit(tag: str, folder: Path) -> None:
    """Verify compression, sampling separation, updates and constrained gains."""
    with (
        np.load(folder / f"{tag}_span.npz") as span,
        np.load(folder / f"{tag}_trained.npz") as train,
        np.load(folder / f"{tag}_modes.npz") as d,
        np.load(DATA / f"{tag}_shells.npz") as old,
        np.load(folder / f"{tag}_projected.npz") as paired,
    ):
        for item in (span, train, d, paired):
            np.testing.assert_equal(item["tag"], tag)
            np.testing.assert_equal(item["seed"], old["seed"])
        z = d["z"]
        np.testing.assert_equal(z, paired["z"])
        np.testing.assert_equal(z, span["z"])
        np.testing.assert_allclose(z.real, old["omega"])
        np.testing.assert_allclose(z.imag, 0.003)
        np.testing.assert_equal(paired["radii"], RADII)
        np.testing.assert_equal(span["energy"], d["original_energies"])
        np.testing.assert_allclose(train["shift"], span["energy"], atol=1e-10)
        np.testing.assert_(span["error"] < 1e-8)
        np.testing.assert_equal(span["fields"].shape[1] + 2, d["base"])
        np.testing.assert_equal(train["loss"].shape, (int(train["steps"]),))
        np.testing.assert_(np.isfinite(train["loss"]).all())
        hashes = np.concatenate([item["digests"] for item in (old, train, d, paired)])
        np.testing.assert_equal(len(set(hashes)), len(hashes))
        for name in MODES:
            m = d[name + "_moments"]
            np.testing.assert_equal(m.shape, (9, 4, 2))
            np.testing.assert_allclose(m[0, 0], d["original_moments"][0, 0], rtol=1e-9)
            delta = m[0] - d["original_moments"][0]
            np.testing.assert_allclose(
                d[name + "_energies"], span["energy"] + delta[1] / m[0, 0], rtol=1e-8
            )
            np.testing.assert_allclose(
                d[name + "_dipoles"],
                span["dipole"] + delta[3] / np.sqrt(m[0, 0]),
                rtol=1e-8,
            )
        previous = d["original_fit"][1]
        for label in ROUNDS:
            coef = d[label + "_amplitudes"]
            np.testing.assert_equal(d[label + "_indices"] % 2, 0)
            np.testing.assert_(np.all(d[label + "_gain"] >= 0))
            np.testing.assert_equal(coef.shape[1], len(z))
            current = d[label + "_fit"][1] + d[label + "_movement"]
            np.testing.assert_(np.all(current <= previous + 1e-8))
            previous = current
        np.testing.assert_allclose(paired["regions"].sum(2), paired["snapshots"])
        total = paired["regions"][:, 0]
        # The unprojected rows in each region have a positive Gram matrix.
        np.testing.assert_(
            np.all(
                abs(paired["work"][:, 0]) ** 2 <= total[:, :, 0] * total[:, :, 1] + 1e-5
            )
        )


def lines(tag: str, d: np.lib.npyio.NpzFile) -> list[Row]:
    """Return fitted lines, independent energy moments and external checks."""
    rows = []
    for name in MODES:
        gaps = d[name + "_energies"]
        dipoles = d[name + "_dipoles"]
        s, t, k, b = means(d[name + "_moments"][1:]).transpose(1, 0, 2)
        rayleigh = t / s
        spread = np.sqrt(k / s - rayleigh**2)
        for j, (energy, dipole) in enumerate(zip(gaps, dipoles, strict=True)):
            ref, weight = np.nan, np.nan
            if tag.startswith("be"):
                ref = LEVELS["be"][j]
                weight = BE_STRENGTH[j] / (2 * ref)
            elif j == 0:
                ref, weight = LIH_GAP, LIH_DIPOLE**2
            f = 2 * energy * dipole**2
            rows.append(
                dict(
                    tag=tag,
                    method=name,
                    line=j + 1,
                    fit_ha=energy,
                    fit_dipole=abs(dipole),
                    axial_f=f,
                    gap_diff_mha=1000 * (energy - ref),
                    f_diff_pct=100 * (f / (2 * ref * weight) - 1),
                    isolated_height=dipole**2 / 0.003**2,
                    weight_diff_pct=100 * (dipole**2 / weight - 1),
                    held_ha=rayleigh[0, j],
                    held_se=se(rayleigh)[j],
                    sigma_ha=spread[0, j],
                    sigma_se=se(spread)[j],
                    held_raw_dipole=abs(b[0, j]) / np.sqrt(s[0, j]),
                    held_raw_dipole_se=se(b / np.sqrt(s))[j],
                )
            )
    return rows


def distance(y: np.ndarray, reference: np.ndarray) -> float:
    """Return a percentage L2 difference relative to a specific reference."""
    return float(100 * np.linalg.norm(y - reference) / np.linalg.norm(reference))


def bands(
    tag: str, folder: Path, threshold: float
) -> tuple[list[Row], dict[str, np.ndarray]]:
    """Return actual maxima, band differences, continuum and optical closure."""
    rows = []
    curves = {}
    with (
        np.load(folder / f"{tag}_modes.npz") as d,
        np.load(folder / f"{tag}_projected.npz") as paired,
        np.load(folder / f"{tag}_combined.npz") as combined,
    ):
        for key in ("tag", "seed", "digests", "z", "ground", "mass"):
            np.testing.assert_equal(combined[key], paired[key])
        x = d["z"].real
        above = x >= threshold
        odd = np.arange(1, len(x), 2)
        controls = lih_curves(x) if tag.startswith("lih") else {}
        for stream, labels in (
            ("held", (*MODES, *ROUNDS)),
            ("paired", ("original", "snapshots", "step_3", "outgoing", "combined")),
            ("projected", ("original", "snapshots", "step_3", "outgoing", "combined")),
        ):
            p = int(stream == "projected")
            group = stream == "held"
            ground = means(np.ones(8) if group else paired["ground"])
            mass = means(d["mass"] if group else paired["mass"][:, p].sum(1))
            base = d["original_groups"] if group else paired["original"][:, 0]
            scale = means(d["mass"] if group else paired["mass"][:, 0].sum(1))
            baseline = np.sqrt(means(base[:, 1]) / scale[:, None])
            evaluated = (
                {label: d[label + "_groups"] for label in labels}
                if group
                else {
                    "original": paired["original"][:, p],
                    "snapshots": paired["snapshots"][:, p],
                    "step_3": paired["step_3"][:, p],
                    "outgoing": combined["outgoing"][:, p],
                    "combined": combined["regions"][:, p].sum(1),
                }
            )
            for label, obs in evaluated.items():
                norm = means(obs[:, 0]) / ground[:, None]
                rho = np.sqrt(means(obs[:, 1]) / mass[:, None])
                # For a projected solution driven by the original source,
                # orthogonality adds the discarded source mass to ||PR||^2.
                same = np.sqrt((obs[:, 1].mean(0) + scale[0] - mass[0]) / scale[0])
                y = norm[0]
                curves[stream + "_" + label] = y
                np.testing.assert_(
                    np.isfinite(rho).all() and np.isfinite(same).all() and np.all(y > 0)
                )
                row: Row = dict(
                    tag=tag,
                    stream=stream,
                    method=label,
                    mean_rho=rho[0].mean(),
                    max_rho=rho[0].max(),
                    above_rho=rho[0, above].mean(),
                    delta_above_rho=(rho - baseline)[0, above].mean(),
                    delta_above_se=se((rho - baseline)[:, above].mean(1)),
                    source_change_pct=100 * (mass[0] / scale[0] - 1),
                    fixed_source_above_rho=same[above].mean(),
                    improved=np.count_nonzero(rho[0] < baseline[0]),
                    count=len(x),
                    above_improved=np.count_nonzero(rho[0, above] < baseline[0, above]),
                    above_count=above.sum(),
                    odd_improved=np.count_nonzero(rho[0, odd] < baseline[0, odd]),
                    odd_count=len(odd),
                    shape_pct=distance(y, base[:, 0].mean(0) / ground[0]),
                    above_shape_pct=distance(
                        y[above], base[:, 0].mean(0)[above] / ground[0]
                    ),
                )
                for name, mask in (
                    ("first", abs(x - d["original_energies"][0]) <= 0.009),
                    ("second", abs(x - d["original_energies"][1]) <= 0.009),
                    ("above", above),
                ):
                    j = np.flatnonzero(mask)[np.argmax(y[mask])]
                    row[name + "_ha"] = x[j]
                    row[name + "_height"] = y[j]
                    row[name + "_se"] = se(norm[:, j])
                    row[name + "_residual"] = rho[0, j]
                    row[name + "_fixed_source_rho"] = same[j]
                    row[name + "_resolvent_factor"] = (
                        np.sqrt(obs[:, 1, j].mean() / obs[:, 0, j].mean())
                        / d["z"].imag[j]
                    )
                    row[name + "_residual_se"] = se(rho[:, j])
                    row[name + "_change"] = rho[0, j] - baseline[0, j]
                    row[name + "_change_se"] = se(rho[:, j] - baseline[:, j])
                for name in ("t5", "q5"):
                    row[name + "_pct"] = (
                        distance(y, controls[name]) if controls else np.nan
                    )
                    row[name + "_above_pct"] = (
                        distance(y[above], controls[name][above])
                        if controls
                        else np.nan
                    )
                for j, markers in enumerate(PAIRS[:2]):
                    a, b = np.interp(markers, x, y)
                    row[f"drop_{j + 3}_pct"] = (
                        100 * (1 - b / a) if not controls else np.nan
                    )
                active = combined if label == "combined" else paired
                optical = d[label + "_optical"] if group else active["optical"][:, p]
                row["above_optical_pct"] = (
                    distance(optical.mean(0)[above] / ground[0], y[above])
                    if group or label in ("snapshots", "combined")
                    else np.nan
                )
                rows.append(row)
    return rows, curves


def regions(
    tag: str, d: np.lib.npyio.NpzFile, threshold: float, energies: np.ndarray
) -> list[Row]:
    """Return spectral and residual weights by the outermost electron radius."""
    rows = []
    x = d["z"].real
    eta = d["z"].imag[0]
    for p, label in enumerate(("paired", "projected")):
        obs = d["regions"][:, p]
        source = means(d["mass"][:, p])
        work = d["work"][:, p]
        y = obs[:, :, 0].mean(0).sum(0)
        peaks = [np.argmax(np.where(abs(x - e) < 0.009, y, -np.inf)) for e in energies]
        for name, ix in (
            ("first", peaks[:1]),
            ("second", peaks[1:]),
            ("above", np.flatnonzero(x >= threshold)),
        ):
            strength = means(obs[:, :, 0][:, :, ix].sum(2))
            defect = means(obs[:, :, 1][:, :, ix].sum(2))
            local = means(work[:, :, ix].sum(2))
            for j, edge in enumerate(np.r_[0, RADII]):
                weight = strength[:, j] / strength.sum(1)
                residual = defect[:, j] / defect.sum(1)
                # Cross products between rotated rows have either sign.
                # Report ratios only for appreciable positive response mass.
                valid = np.all(weight > 1e-6) and np.all(defect[:, j] > 0)
                scale = (
                    np.sqrt(defect[:, j] / strength[:, j])
                    if valid
                    else np.full(len(weight), np.nan)
                )
                relative = (
                    local[:, j] / strength[:, j] / eta
                    if valid
                    else np.full(len(weight), complex(np.nan, np.nan))
                )
                rows.append(
                    dict(
                        tag=tag,
                        stream=label,
                        band=name,
                        from_bohr=edge,
                        source_pct=100 * source[0, j] / source[0].sum(),
                        strength_pct=100 * weight[0],
                        strength_se=100 * se(weight),
                        defect_pct=100 * residual[0],
                        defect_se=100 * se(residual),
                        defect_per_norm_ha=scale[0],
                        defect_per_norm_se=se(scale),
                        real_work_eta=relative[0].real,
                        real_se=se(relative.real),
                        imag_work_eta=relative[0].imag,
                        imag_se=se(relative.imag),
                    )
                )
    return rows


def outgoing(tag: str, folder: Path, above: np.ndarray) -> list[Row]:
    """Return isolated spreads and changes in the complete response on held data."""
    from spectator_fit import solve

    rows = []
    with (
        np.load(folder / f"{tag}_modes.npz") as base,
        np.load(folder / f"{tag}_spectator.npz") as ion,
        np.load(folder / f"{tag}_outgoing.npz") as d,
    ):
        np.testing.assert_equal(d["digests"], base["digests"])
        np.testing.assert_equal(d["mass"], base["mass"])
        np.testing.assert_equal(ion["seed"], d["seed"])
        np.testing.assert_equal(len(set(ion["digests"]).union(d["digests"])), 24)
        np.testing.assert_allclose(
            solve(ion["training"][None]), ion["coefficients"], rtol=1e-5, atol=1e-7
        )
        s, t, k = means(ion["moments"][4:]).transpose(1, 0, 2)
        spread = np.sqrt(k / s - (t / s) ** 2)
        mass = means(base["mass"])[:, None]
        previous = base["original_groups"]
        before = means(previous[:, 0])[0]
        initial = np.sqrt(means(previous[:, 1]) / mass)
        for label in ("raw", "screened"):
            rank = int(d[label + "_rank"])
            keep = d["deviation"] <= 0.5 / np.sqrt(3)
            np.testing.assert_equal(rank, len(keep) if label == "raw" else keep.sum())
            np.testing.assert_equal(d[label + "_indices"] % 2, 0)
            test = d[label + "_groups"]
            rho = np.sqrt(means(test[:, 1]) / mass)
            y = test[:, 0].mean(0)
            delta = (rho - initial)[:, above].mean(1)
            fit_ratio = d[label + "_fit"][-1, 1, above] / base["original_fit"][1, above]
            rows.append(
                dict(
                    tag=tag,
                    method=label,
                    old_ion_sigma=spread[0, 0],
                    old_se=se(spread[:, 0]),
                    new_ion_sigma=spread[0, 1],
                    new_se=se(spread[:, 1]),
                    rank=rank,
                    selected=len(d[label + "_indices"]),
                    baseline=initial[0, above].mean(),
                    above_rho=rho[0, above].mean(),
                    change=delta[0],
                    change_se=se(delta),
                    fit_drop_pct=100 * (1 - np.sqrt(fit_ratio).mean()),
                    held_drop_pct=100
                    * (1 - (rho[0, above] / initial[0, above]).mean()),
                    above_shape_pct=distance(y[above], before[above]),
                    improved=(rho[0, above] < initial[0, above]).sum(),
                    count=above.sum(),
                    whole_mean_rho=rho[0].mean(),
                    whole_shape_pct=distance(y, before),
                )
            )
    return rows


def audit(folder: Path, out: Path) -> None:
    """Write line, band and spatial comparisons for each system and seed."""
    tables: dict[str, list[Row]] = {
        "mode_lines": [],
        "mode_bands": [],
        "mode_regions": [],
        "mode_outgoing": [],
    }
    baseline: dict[str, np.ndarray] = {}
    for i, tag in enumerate(TAGS):
        check_fit(tag, folder)
        with np.load(DATA / f"{tag}.npz") as parent:
            threshold = float(parent["ion_threshold"])
            above = parent["omega"] >= threshold
        with (
            np.load(folder / f"{tag}_modes.npz") as d,
            np.load(folder / f"{tag}_projected.npz") as paired,
        ):
            tables["mode_lines"].extend(lines(tag, d))
            with np.load(folder / f"{tag}_combined.npz") as combined:
                for name, archive in (("snapshots", paired), ("combined", combined)):
                    for row in regions(
                        tag, archive, threshold, d["snapshots_energies"]
                    ):
                        tables["mode_regions"].append({**row, "method": name})
            print(
                tag,
                "trial",
                int(d["trial_rank"]),
                "max remaining regularized gain %",
                100
                * np.max(
                    d["step_3_gain"] / (d["step_3_fit"][1] + d["step_3_movement"])
                ),
            )
        tables["mode_outgoing"].extend(outgoing(tag, folder, above))
        rows, curves = bands(tag, folder, threshold)
        if i % 2:
            for row, previous in zip(
                rows, tables["mode_bands"][-len(rows) :], strict=True
            ):
                key = row["stream"] + "_" + row["method"]
                first, second = baseline[key], curves[key]
                mid = (first + second) / 2
                for label, mask in (
                    ("seed_pct", np.ones_like(above)),
                    ("above_seed_pct", above),
                ):
                    previous[label] = row[label] = 2 * distance(first[mask], mid[mask])
        else:
            baseline = curves
        tables["mode_bands"].extend(rows)
    out.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        with (out / f"{key}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.out)
