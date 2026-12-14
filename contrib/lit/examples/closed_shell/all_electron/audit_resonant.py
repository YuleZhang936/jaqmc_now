# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Replay model selection and audit residuals, line shapes and continuum stability."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from atomic_lines import BE_STRENGTH, LEVELS
from audit import DATA
from audit_local import TAGS, means, se
from audit_modes import LIH_DIPOLE, LIH_GAP, distance
from audit_partition import band_errors, partial, peaks
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from resonant_solve import CORRECTIONS, PENALTY, POLES, VARIANTS, scores

type Row = dict[str, Any]
type Archive = dict[str, np.ndarray]


def check(tag: str, fit: Archive, test: Archive) -> int:
    """Return the tuning choice after verifying the split and recomputing all scores."""
    z = fit["z"]
    for key in ("seed", "tag", "z", "zero", "variants", "choice"):
        np.testing.assert_equal(fit[key], test[key])
    np.testing.assert_equal(fit["tag"], tag)
    np.testing.assert_equal(fit["variants"], VARIANTS)
    np.testing.assert_allclose(z.imag, 0.003)
    np.testing.assert_equal(test["count"], 32768)
    digest = np.r_[fit["digests"].ravel(), test["digests"]]
    np.testing.assert_equal(len(set(digest)), 24)
    with np.load(DATA / f"{tag}_partition.npz") as prior:
        np.testing.assert_equal(
            fit["digests"], np.stack((prior["dev"], prior["digests"]))
        )
        np.testing.assert_equal(z, prior["z"])
        np.testing.assert_equal(fit["seed"], prior["seed"])
    for label in CORRECTIONS:
        np.testing.assert_equal(fit[label + "_indices"] % 2, 0)
    for key in ("energy", "dipoles"):
        np.testing.assert_equal(fit[key][0], fit[key][-1])
    computed = np.stack([scores(z, fit["energy"][0], m) for m in fit["metrics"]])
    np.testing.assert_allclose(computed, fit["scores"])
    chosen = int((computed[1, :, 0] + computed[1, :, 1:].mean(1)).argmax())
    np.testing.assert_equal(chosen, fit["choice"])
    np.testing.assert_(np.isfinite(test["metrics"]).all())
    # On the ordinary sample the split into pole and remainder obeys
    # both triangle inequalities, independently of the Monte Carlo error.
    full, pole, rest = np.sqrt(test["metrics"][:, 0].transpose(2, 0, 1, 3)[[1, 3, 4]])
    np.testing.assert_((full <= pole + rest + 1e-8).all())
    np.testing.assert_((abs(pole - rest) <= full + 1e-8).all())
    return chosen


def nested(tag: str, fit: Archive, above: np.ndarray) -> list[Row]:
    """Return round gains and the remaining regularized fit improvement bound."""
    train, tune = [
        ReducedDefect(g, b, r)
        for g, b, r in zip(
            fit["path_grams"], fit["path_rhs"], fit["path_base"], strict=True
        )
    ]
    z = fit["z"]
    centers = fit["energy"][0]
    grid = np.arange(len(z))
    bands = {
        "all": grid,
        "above": grid[above],
        "first": grid[abs(z.real - centers[0]) <= z.imag],
        "second": grid[abs(z.real - centers[1]) <= z.imag],
    }
    rows = []
    width = len(train.rhs)
    np.testing.assert_equal(width, 18)
    for count, penalty in ((6, PENALTY), (12, PENALTY), (18, PENALTY), (18, 0.0)):
        cols = np.arange(count)
        a = train.solve(z, grid, cols, penalty)
        delta = (a.conj() * (train.grams[0, :count, :count] @ a)).sum(0).real
        final = count == width and penalty == PENALTY
        if final:
            np.testing.assert_allclose(
                a, fit["transport_coefficients"], rtol=1e-6, atol=1e-8
            )
        for name, idx in bands.items():
            test_gain = tune.gain(z, idx, cols, a[:, idx])
            if final:
                actual = fit["metrics"][1, VARIANTS.index("transport"), 1, idx]
                np.testing.assert_allclose(
                    test_gain, np.mean(1 - actual / tune.baseline[idx]), atol=1e-7
                )
            norm = fit["metrics"][0, VARIANTS.index("conserved"), 0, idx]
            rows.append(
                dict(
                    tag=tag,
                    band=name,
                    width=count,
                    penalty=penalty,
                    fit_gain_pct=100 * train.gain(z, idx, cols, a[:, idx]),
                    tuning_gain_pct=100 * test_gain,
                    fit_change_pct=100 * np.sqrt(np.mean(delta[idx] / norm)),
                    bound_pct=100
                    * np.mean(fit["transport_bound"][idx] / train.baseline[idx])
                    if final
                    else np.nan,
                )
            )
    return rows


def limits(fit: Archive, result: Archive) -> list[Row]:
    """Return the residual floors and the change after transfer to tuning."""
    for key in ("tag", "digests", "seed"):
        np.testing.assert_equal(fit[key], result[key])
    at = result["at"]
    np.testing.assert_equal(result["z"], fit["z"][at])
    actual = fit["metrics"][:, int(fit["choice"])][:, :, at]
    optimized = result["measured"]
    np.testing.assert_allclose(optimized[0, 0], actual[0, 0], rtol=1e-5)
    before = np.sqrt(actual[:, 1] / result["mass"][:, None])
    after = np.sqrt(optimized[:, 1] / result["mass"][:, None])
    np.testing.assert_allclose(after[0], result["minimum"], rtol=1e-5)
    return [
        dict(
            tag=str(fit["tag"]),
            omega_ha=w,
            rank=int(result["rank"]),
            omitted=result["omitted"][i],
            fit_rho=before[0, i],
            minimum=after[0, i],
            tune_rho=before[1, i],
            transferred_rho=after[1, i],
            transferred_height_change_pct=100
            * (optimized[1, 0, i] / actual[1, 0, i] - 1),
        )
        for i, w in enumerate(result["z"].real)
    ]


def line_audit(tag: str, fit: Archive, test: Archive, choice: int) -> list[Row]:
    """Return fitted poles, independent spreads and paired dipole shifts."""
    out = []
    g = means(test["moments"][:, 0])
    ground = means(test["mass"][:, 0, 1])[:, None, None]
    s, t, k, phi = g.transpose(2, 0, 1, 3)
    rayleigh = t / s
    spread = np.sqrt(k / s - rayleigh**2)
    overlap = phi / np.sqrt(s * ground)
    method = VARIANTS[choice]
    for i, label in enumerate(POLES):
        for j, e in enumerate(fit["energy"][i]):
            ref, weight = np.nan, np.nan
            if tag.startswith("be"):
                ref, weight = LEVELS["be"][j], BE_STRENGTH[j]
            elif j == 0:
                ref, weight = LIH_GAP, 2 * LIH_GAP * LIH_DIPOLE**2
            f = 2 * e * fit["dipoles"][i, j] ** 2
            delta = overlap[:, i, j] - overlap[:, 0, j]
            movement = 1000 * (rayleigh[:, i, j] - rayleigh[:, 0, j])
            out.append(
                dict(
                    tag=tag,
                    mode=label,
                    selected=CORRECTIONS.get(method, method) == label,
                    line=j + 1,
                    energy_ha=e,
                    axial_f=f,
                    ref_ha=ref,
                    ref_f=weight,
                    delta_mha=1000 * (e - ref),
                    f_diff_pct=100 * (f / weight - 1),
                    rayleigh_ha=rayleigh[0, i, j],
                    change_mha=movement[0],
                    change_mha_se=se(movement),
                    sigma_ha=spread[0, i, j],
                    sigma_se=se(spread[:, i, j]),
                    sigma_change_se=se(spread[:, i, j] - spread[:, 0, j]),
                    dipole_change=delta[0],
                    dipole_change_se=se(delta),
                )
            )
    return out


def band_audit(
    tag: str, fit: Archive, test: Archive, choice: int, above: np.ndarray
) -> tuple[list[Row], list[Row], np.ndarray]:
    """Return paired improvements, pointwise curves and the selected projected LIT."""
    z = fit["z"]
    x = z.real
    ground = means(test["mass"][:, 0, 1])
    tabulated = partial(z) if tag.startswith("be") else None
    bands = []
    spectra = []
    curves = np.empty((2, len(z)))
    for p, projection in enumerate(("ordinary", "projected")):
        data = means(test["metrics"][:, p])
        mass = means(test["mass"][:, p, 0])
        norm = data[:, :, 0] / ground[:, None, None]
        sq = data[:, :, 1]
        np.testing.assert_((sq > 0).all())
        rho = np.sqrt(sq / mass[:, None, None])
        for i, label in enumerate(VARIANTS):
            y = norm[0, i]
            r = rho[:, i]
            change = r - rho[:, 0]
            gain = 100 * (1 - sq[:, i] / sq[:, 0])
            diff = change[:, above].mean(1)
            row: Row = dict(
                tag=tag,
                projection=projection,
                method=label,
                selected=i == choice,
                tuning_score=0.5
                * (fit["scores"][1, i, 0] + fit["scores"][1, i, 1:].mean()),
                rho=r[0].mean(),
                rho_change=change[0].mean(),
                change_se=se(change.mean(1)),
                gain_pct=gain[0].mean(),
                gain_se=se(gain.mean(1)),
                odd_gain_pct=gain[0, 1::2].mean(),
                above_rho=r[0, above].mean(),
                above_change=diff[0],
                above_change_se=se(diff),
                above_gain_pct=gain[0, above].mean(),
                above_gain_se=se(gain[:, above].mean(1)),
                better=int((change[0] < 0).sum()),
                count=len(z),
                above_better=int((change[0, above] < 0).sum()),
                above_count=int(above.sum()),
                negative_points=int((test["metrics"][:, p, i, 1] < 0).sum()),
                above_area=np.trapezoid(y[above], x[above]),
                above_error_factor=np.sqrt(
                    sq[0, i, above].sum() / (ground[0] * y[above].sum())
                )
                / z.imag[0],
                above_optical_pct=distance(data[0, i, 2, above] / ground[0], y[above]),
                shape_pct=distance(y, norm[0, 0]),
                above_shape_pct=distance(y[above], norm[0, 0, above]),
            )
            if i in (0, choice):
                row.update(band_errors(z, y, above, tag))
            for j, window in enumerate(("first", "second", "above")):
                mask = above if j == 2 else abs(x - fit["energy"][0, j]) <= 0.009
                at = np.argmax(np.where(mask, y, -np.inf))
                if j < 2 and tabulated is not None:
                    height = tabulated[mask].max()
                    row[window + "_partial_height"] = height
                    row[window + "_partial_diff_pct"] = 100 * (y[at] / height - 1)
                row.update(
                    {
                        window + "_ha": x[at],
                        window + "_height": y[at],
                        window + "_height_se": se(norm[:, i, at]),
                        window + "_peak_rho": r[0, at],
                        window + "_peak_se": se(r[:, at]),
                        window + "_change": change[0, at],
                        window + "_change_se": se(change[:, at]),
                        window + "_pole_sq": data[0, i, 3, at] / mass[0],
                        window + "_rest_sq": data[0, i, 4, at] / mass[0],
                        window + "_error_factor": np.sqrt(
                            sq[0, i, at] / (ground[0] * y[at])
                        )
                        / z.imag[at],
                    }
                )
            bands.append(row)
        if p == 0:
            ordinary = rho[0, [0, choice]]
        else:
            curves = norm[0, [0, choice]]
            error = se(norm[:, choice])
            paired = se(rho[:, choice] - rho[:, 0])
            spectra = [
                dict(
                    tag=tag,
                    omega_ha=w,
                    prior_lit=curves[0, j],
                    lit=curves[1, j],
                    lit_se=error[j],
                    prior_rho=rho[0, 0, j],
                    rho=rho[0, choice, j],
                    change_se=paired[j],
                    prior_ordinary_rho=ordinary[0, j],
                    ordinary_rho=ordinary[1, j],
                )
                for j, w in enumerate(x)
            ]
    return bands, spectra, curves


def audit(folder: Path, out: Path) -> None:
    """Replay every seed and write both full spectra and comparison tables."""
    tables: dict[str, list[Row]] = defaultdict(list)
    curves = {}
    all_hashes: set[str] = set()
    for tag in TAGS:
        with (
            np.load(folder / f"{tag}_resonant.npz") as model,
            np.load(folder / f"{tag}_resonant_test.npz") as held,
            np.load(DATA / f"{tag}.npz") as parent,
        ):
            fit, test = dict(model), dict(held)
            above = fit["z"].real >= parent["ion_threshold"]
        chosen = check(tag, fit, test)
        with np.load(folder / f"{tag}_resonant_limit.npz") as result:
            tables["limits"].extend(limits(fit, dict(result)))
            diagnostic_seconds = float(result["seconds"])
        all_hashes.update(test["digests"])
        bands, spectra, curves[tag] = band_audit(tag, fit, test, chosen, above)
        tables["rounds"].extend(nested(tag, fit, above))
        tables["bands"].extend(bands)
        tables["spectra"].extend(spectra)
        tables["lines"].extend(line_audit(tag, fit, test, chosen))
        tables["peaks"].extend(peaks(tag, fit["z"], curves[tag][1]))
        tables["cost"].append(
            dict(
                tag=tag,
                frequencies=len(fit["z"]),
                raw=len(fit["eigen"]),
                rank=int(fit["rank"]),
                base=int(fit["base"]),
                measure_s=float(fit["measurement_seconds"]),
                solve_s=float(fit["seconds"]),
                pairs_s=float(test["sample_seconds"]),
                test_s=float(test["seconds"]),
                limit_s=diagnostic_seconds,
            )
        )
        if tag.endswith("_repeat"):
            first = curves[tag.removesuffix("_repeat")]
            for i, method in enumerate(("prior", "selected")):
                y = curves[tag][i]
                mid = (first[i] + y) / 2
                diff = first[i] - y
                tables["seeds"].append(
                    dict(
                        system=tag.split("_")[0],
                        method=method,
                        all_pct=100 * np.linalg.norm(diff) / np.linalg.norm(mid),
                        above_pct=100
                        * np.linalg.norm(diff[above])
                        / np.linalg.norm(mid[above]),
                    )
                )
        print(
            tag, VARIANTS[chosen], bands[len(VARIANTS) + chosen]["gain_pct"], flush=True
        )
    np.testing.assert_equal(len(all_hashes), 8 * len(TAGS))
    out.mkdir(exist_ok=True, parents=True)
    for key, table in tables.items():
        with (out / f"resonant_{key}.csv").open("w", newline="") as f:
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
