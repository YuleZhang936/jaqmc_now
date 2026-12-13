# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare fresh source and spatial variations with the same evaluation scrambles."""

import argparse
import csv
from pathlib import Path

import numpy as np
from atomic_lines import BE_STRENGTH, LEVELS
from audit import DATA, control
from dipole_controls import fit, held_corrections
from local_solve import METHODS
from scipy.signal import find_peaks
from source_response import NAMES

TAGS = ("be", "be_repeat", "lih_polar", "lih_polar_repeat")


def means(groups: np.ndarray) -> np.ndarray:
    """Return full and delete-one means in that order."""
    return np.concatenate(
        (groups.mean(0)[None], (groups.sum(0) - groups) / (len(groups) - 1))
    )


def se(values: np.ndarray) -> np.ndarray:
    """Return standard errors from values at full and delete-one means."""
    return values[1:].std(0) * np.sqrt(len(values) - 2)


def compare_lih(tag: str, omega: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Return whole-grid, subinterval and pointwise errors against finite CI."""
    row: dict[str, float] = {}
    with np.load(DATA / f"{tag}.npz") as raw:
        threshold = float(raw["ion_threshold"])
    x, ci = control("lih")
    at = np.searchsorted(omega + 1e-10, x)
    np.testing.assert_allclose(omega[at], x, atol=1e-10)
    delta = y[:, at] - ci
    for label, mask in (
        ("all", np.ones(len(x), bool)),
        ("below", x < threshold),
        ("above", x >= threshold),
    ):
        l2 = 100 * np.linalg.norm(delta[:, mask], axis=1) / np.linalg.norm(ci[mask])
        row[f"l2_{label}_pct"] = l2[0]
        row[f"l2_{label}_se"] = float(se(l2))
    rel = abs(delta[0] / ci)
    row.update(
        mean_pct=100 * rel.mean(),
        max_pct=100 * rel.max(),
        within_2pct=int((rel <= 0.02).sum()),
    )
    return row


def check_controls(
    folder: Path, tag: str, local: np.lib.npyio.NpzFile, neutral: str
) -> tuple[tuple[str, ...], np.ndarray]:
    """Check control fits, unchanged pole functions and shifted dipoles.

    Returns:
        Available models and the paired validation corrections.
    """
    with np.load(folder / f"{tag}_divergence.npz") as saved:
        np.testing.assert_equal(saved["digests"], local["digests"])
        np.testing.assert_equal(saved["seed"], local["seed"])
        sums = saved["sums"]
        coefficients = fit(
            saved["grams"].sum(0), sums[:4, -5:].mean(0), float(saved["ridge"])
        )
        np.testing.assert_allclose(coefficients, saved["coefficients"], atol=1e-8)
        cross = held_corrections(saved["grams"], sums[:4], float(saved["ridge"]))
        np.testing.assert_allclose(cross, saved["corrections"], atol=1e-8)
        reduction = means(sums[4:, :-5] @ coefficients)
    methods: tuple[str, ...] = (*NAMES, *METHODS) if neutral == "products" else METHODS
    if "dipole_correction" in local:
        np.testing.assert_allclose(local["dipole_correction"], cross.mean(0))
        for key in ("energies", "pole_vectors", "pole_moments"):
            np.testing.assert_array_equal(
                local[f"controlled_{key}"], local[f"directional_{key}"]
            )
        raw = local["directional_dipoles"].copy()
        idx = np.flatnonzero(local["directional_energies"] >= local["omega"][0])[:2]
        raw[idx] -= np.sign(raw[idx]) * cross.mean(0)
        np.testing.assert_allclose(local["controlled_dipoles"], raw)
        methods = (*methods, "controlled")
    return methods, reduction


def audit(
    folder: Path, tag: str, neutral: str = "products"
) -> list[dict[str, float | str]]:
    """Return per-peak diagnostics for the source and response controls."""
    results = []
    index = NAMES.index(neutral)
    label = tag if neutral == "products" else f"{tag}_{neutral}"
    with (
        np.load(folder / f"{tag}_response.npz") as ref,
        np.load(folder / f"{label}_local.npz") as local,
    ):
        for key in ("tag", "seed", "zeros", "ends", "omega", "eta"):
            np.testing.assert_equal(local[key], ref[key])
        np.testing.assert_equal(str(ref["tag"]), tag)
        np.testing.assert_equal(str(local.get("neutral", "products")), neutral)
        np.testing.assert_equal(
            local["digests"],
            np.r_[ref["stream_353_digests"], ref["stream_359_digests"]],
        )
        np.testing.assert_equal(len(set(local["digests"])), 12)
        np.testing.assert_equal(ref["eta"], 0.003)
        np.testing.assert_equal(ref["shifts"][index], local["shift"])
        np.testing.assert_equal(ref["offsets"][index], local["offset"])
        np.testing.assert_allclose(
            local["mass"], ref[f"{neutral}_source_by_group"], rtol=1e-8
        )
        for key in ("norm", "rho"):
            np.testing.assert_allclose(
                local[f"parent_{key}"], ref[f"{neutral}_{key}"], rtol=1e-4
            )
        methods, reduction = check_controls(folder, tag, local, neutral)
        omega = ref["omega"]
        is_atom = tag.startswith("be")
        if is_atom:
            with np.load(DATA / f"{tag}_zero.npz") as previous:
                np.testing.assert_equal(previous["zero"], ref["zeros"][1])
                np.testing.assert_equal(previous["seed"], ref["seed"])
                pair = means(previous["groups"][:, :, 1, 1])
                ground_anchor = pair[:, 1] / pair[:, 0]
        zeros = means(ref["ground_groups"][:, 1] / ref["ground_groups"][:, 0])
        seed = int(ref["seed"])
        print(
            label,
            seed,
            "seconds",
            float(ref["seconds"]),
            float(local["seconds"]),
            np.sum(local["group_seconds"]),
        )
        for name in methods:
            spatial = name not in NAMES
            run = local if spatial else ref
            ground_index = index if spatial else NAMES.index(name)
            groups = run[f"{name}_by_group"]
            np.testing.assert_equal(groups.shape, (8, 2, len(omega)))
            np.testing.assert_(np.all(groups > 0) and np.isfinite(groups).all())
            mass = run["mass"] if spatial else ref[f"{name}_source_by_group"]
            y, r = means(groups).transpose(1, 0, 2)
            rho = np.sqrt(r / means(mass)[:, None])
            np.testing.assert_allclose(y[0], run[f"{name}_norm"])
            np.testing.assert_allclose(rho[0], run[f"{name}_rho"])
            pk = find_peaks(y[0], prominence=10)[0][:2]
            np.testing.assert_equal(pk, run[f"{name}_peaks"])
            q = np.sqrt(r[0] / y[0]) / ref["eta"]
            e = run[f"{name}_energies"]
            lines = np.flatnonzero(e >= omega[0])[:2]
            energy = e[lines]
            strength = 2 * energy * run[f"{name}_dipoles"][lines] ** 2
            n, h, k, mu = means(run[f"{name}_pole_moments"]).transpose(1, 0, 2)
            sigma = np.sqrt(k / n - (h / n) ** 2)
            # Use the same group omissions for both Rayleigh quotients.
            excited = h / n + ref["shifts"][ground_index]
            gap = excited - zeros[:, ground_index : ground_index + 1]
            held = 2 * gap * mu**2 / n
            orientation = np.sign(run[f"{name}_dipoles"][lines])
            corrected = 2 * gap * (orientation * mu / np.sqrt(n) - reduction) ** 2
            if name in ("base", "parent"):
                previous_rho = rho[:, pk]
                previous_f = held
            change = rho[:, pk] - previous_rho
            diff = held - previous_f
            print(
                name,
                len(e),
                "grid",
                omega[pk],
                y[0, pk].round(),
                "rho",
                rho[0, pk],
                "paired",
                change[0],
                se(change),
                "sigma",
                sigma[0],
            )
            if spatial:
                inside, outside = run[f"{name}_split"]
                np.testing.assert_allclose(
                    np.hypot(inside, outside), rho[0, pk], rtol=1e-5
                )
                print(
                    "    inside",
                    inside,
                    "outside",
                    outside,
                    "floor",
                    run[f"{name}_floor"],
                )
            for j, peak in enumerate(pk):
                row: dict[str, float | str] = dict(
                    tag=tag,
                    seed=seed,
                    neutral=NAMES[ground_index],
                    method=name,
                    rank=len(e),
                    peak=j + 1,
                    omega_ha=omega[peak],
                    height=y[0, peak],
                    height_se=float(se(y[:, peak])),
                    rho=rho[0, peak],
                    rho_se=float(se(rho[:, peak])),
                    rho_change=change[0, j],
                    rho_change_se=se(change)[j],
                    energy_ha=energy[j],
                    strength=strength[j],
                    gap_ha=gap[0, j],
                    gap_se_ha=se(gap)[j],
                    sigma_ha=sigma[0, j],
                    held_strength=held[0, j],
                    held_strength_se=se(held)[j],
                    controlled_strength=corrected[0, j],
                    controlled_strength_se=se(corrected)[j],
                    held_change=diff[0, j],
                    held_change_se=se(diff)[j],
                    best_q=q.min(),
                    sufficient_points=int(sum(q <= 1 - 1 / np.sqrt(1.02))),
                )
                if spatial:
                    row.update(
                        inside=inside[j],
                        outside=outside[j],
                        floor_at_first=float(run[f"{name}_floor"]),
                    )
                if is_atom:
                    # Replace just the control's energy by its independent estimate.
                    anchored = gap[:, j] + zeros[:, 0] - ground_anchor[0]
                    row.update(
                        error_mha=1e3 * (energy[j] - LEVELS["be"][j]),
                        error_pct=100 * (strength[j] / BE_STRENGTH[j] - 1),
                        held_error_mha=1e3 * (gap[0, j] - LEVELS["be"][j]),
                        held_error_pct=100 * (held[0, j] / BE_STRENGTH[j] - 1),
                        controlled_error_pct=100
                        * (corrected[0, j] / BE_STRENGTH[j] - 1),
                        anchored_error_mha=1e3 * (anchored[0] - LEVELS["be"][j]),
                        anchored_se_mha=1e3 * np.hypot(se(anchored), se(ground_anchor)),
                    )
                else:
                    row.update(compare_lih(tag, omega, y))
                results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    rows = [
        row
        for name in args.tags or TAGS
        for neutral in NAMES
        for row in audit(args.source, name, neutral)
    ]
    if args.csv:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
