# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Collect all-electron runs and audit the direct and complementary readouts."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
TAGS = [
    "he",
    "he_lower",
    "he_ratio",
    "he_ext",
    "he_dense",
    "he_repeat",
    "h2",
    "h2_lower",
    "h2_ratio",
    "h2_ext",
    "h2_dense",
    "lih",
    "lih_ratio",
    "lih_ext",
]
CONDITIONED = [
    "lih_cond",
    "lih_local",
    "lih_cross",
    "lih_repeat",
    "lih_polar",
    "lih_polar_repeat",
    "lih_contact",
    "lih_contact_repeat",
]
PAIRS = [
    "he_cusp",
    "h2_cusp",
    "lih_pair",
    "lih_sample",
    "lih_cusp",
    "lih_both",
    "lih_wide",
]


def control(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the control curve at its native resolution."""
    if name == "he":
        path = HERE.parent / "frequency_he_10000.csv"
        col = 3
    else:
        path = HERE.parent / "nes_molecules" / f"{name}_reference.csv"
        col = 1
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    return a[:, 0], a[:, col]


def collect(root: Path, tag: str) -> None:
    """Keep neural weights, fit and validation statistics, and per-group spectra."""
    path = root / tag
    fields = (
        "method axes eta seed omega total_seconds ground_energy ground_step "
        "ground_coefficients ground_validation ground_validation_columns "
        "source_centers source_strength source_strength_by_group radial_even "
        "radial_odd "
        "packet_initial packet_omega packet_loss response_parameters rank_tolerance "
        "fit_samples blind_samples eval_pool_sha256 blind_importance_ess "
        "ion_energy ion_threshold ion_radius ion_momenta ion_coefficients ion_branches "
        "ion_features pair_energy "
        "pooled_energies pooled_vectors pooled_dipoles stage_names stage_norm "
        "stage_norm_by_group stage_residual stage_residual_by_group signed_lit "
        "signed_lit_standard_error equation_relative_residual in_space_residual "
        "out_of_space_residual protocol_passed stage_internal_pass "
        "stage_group_internal_pass"
    )
    with np.load(path / "lit_spectrum.npz") as d:
        out = {k: d[k] for k in fields.split() if k in d}
        cfg = yaml.safe_load((path / "lit_config.yaml").read_text())
        out["packet_objective"] = np.asarray(
            cfg["lit"]["packet"].get("objective", "lower")
        )
        out.update({k: d[k] for k in d if k.startswith("region_")})
        for option in (
            "pair_sampling",
            "cusp",
            "ion_width",
            "packet_width",
            "perimetric",
            "condition_pair",
            "condition_ion",
            "polarize_ion",
            "contact_radius",
        ):
            out[option] = np.asarray(cfg["lit"]["packet"].get(option, 0))
        if "variational_by_group" in d:
            out.update({k: d[k] for k in d if k.startswith("variational_")})
        else:
            # Early runs saved all moments before the paired diagnostic was added.
            from jaqmc_contrib_lit.packet_bounds import packet_bounds

            moments = {k: d[k] for k in d if k.startswith(("pooled_", "blind_"))}
            z = d["omega"] + 1j * d["eta"]
            out.update(packet_bounds(moments | out, z))
        for key in ("overlap", "action", "squared"):
            out[f"blind_mean_{key}"] = np.mean(
                [d[f"blind_{i}_{key}"] for i in range(len(d["ground_validation"]))],
                axis=0,
            )
        if "pair_energy" in d and tag.split("_")[0] == "lih":
            from jaqmc_contrib_lit.packet_bounds import ResponseForms

            rx, ref = control(tag.split("_")[0])
            first = find_peaks(ref, prominence=10)[0][0]
            floors = []
            for i in range(len(d["ground_validation"])):
                forms = ResponseForms.project(
                    d["pooled_vectors"],
                    1,
                    d[f"blind_{i}_overlap"],
                    d[f"blind_{i}_action"],
                    d[f"blind_{i}_squared"],
                )
                floor, _ = forms.minimum_residual_at_strength(
                    rx[first] + 1j * d["eta"], 0, 0.98 * ref[first], 1.02 * ref[first]
                )
                floors.append(floor)
            out["first_control_floor_by_group"] = np.asarray(floors)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / f"{tag}.npz", **out)


def dominant_modes(d: np.lib.npyio.NpzFile, peaks: np.ndarray) -> None:
    """Report the held-out energy mean and spread of each leading fitted mode."""
    s, t, k = (d[f"blind_mean_{key}"] for key in ("overlap", "action", "squared"))
    for index in peaks[:2]:
        z = d["omega"][index] + 1j * d["eta"]
        weights = abs(d["pooled_dipoles"][:, 0] / (d["pooled_energies"] - z)) ** 2
        j = int(weights.argmax())
        mode = d["pooled_vectors"][:, j]
        norm = mode @ s @ mode
        mean = mode @ t @ mode / norm
        sigma = np.sqrt(mode @ k @ mode / norm - mean**2)
        strength = (mode @ s[:, 0]) ** 2 / norm
        print(
            "Dominant mode, projected fraction, fit, held-out mean, sigma, strength",
            j,
            weights[j] / weights.sum(),
            d["pooled_energies"][j],
            mean,
            sigma,
            strength,
        )


def audit_pair(d: np.lib.npyio.NpzFile, x: np.ndarray, peak: np.ndarray) -> None:
    """Report stability of the active pair solution."""
    dominant_modes(d, peak)
    ess = d["blind_importance_ess"][:, 2 : 2 + int(d["packet_width"])]
    separate = []
    for curve in d["stage_norm"][:2, :, 0]:
        maxima = find_peaks(curve, prominence=10)[0]
        separate.append(x[maxima[0]] if maxima.size else np.nan)
    print("Separate first peaks", separate, "median pair ESS", np.median(ess))
    if "first_control_floor_by_group" in d:
        print("First control minimum by group", d["first_control_floor_by_group"])
    print("Outside residual", d["out_of_space_residual"][0, peak])


def audit(tag: str, *, feasibility: bool = False) -> None:
    """Check the independent group reductions and report unshifted grid peaks.

    Raises:
        ValueError: The reconstructed response misses the requested strength.
    """
    name = tag.split("_")[0]
    with np.load(DATA / f"{tag}.npz") as d:
        x, y = d["omega"], d["signed_lit"][0]
        rho = d["equation_relative_residual"][0]
        mass = d["source_strength_by_group"][:, 0]
        norm = d["stage_norm_by_group"][:, -1, :, 0]
        groups = d["stage_residual_by_group"][:, -1, :, 0]
        np.testing.assert_allclose(y, norm.mean(0))
        np.testing.assert_allclose(rho**2, np.average(groups**2, axis=0, weights=mass))
        if "region_sums_by_group" in d:
            index = int(d["region_peak_index"][0])
            sums = d["region_sums_by_group"][:, 0].sum(axis=2)
            expected = np.column_stack(
                (
                    norm[:, index],
                    mass * groups[:, index] ** 2,
                    d["ground_validation"][:, 1],
                    mass,
                )
            )
            np.testing.assert_allclose(
                sums, np.broadcast_to(expected[:, None], sums.shape), rtol=1e-5
            )
        # Reconstruct X = B c and the full residual = AB c - B b.
        z = x + 1j * d["eta"]
        c = d["pooled_vectors"] @ (
            d["pooled_dipoles"] / (d["pooled_energies"][:, None] - z)
        )
        b = z * c
        b[0] += 1
        s, t, k = (d[f"blind_mean_{key}"] for key in ("overlap", "action", "squared"))
        measured = (c.conj() * (s @ c)).real.sum(0)
        defect = c.conj() * (k @ c) + b.conj() * (s @ b - 2 * (t @ c))
        np.testing.assert_allclose(measured, y, rtol=1e-5)
        np.testing.assert_allclose(
            defect.real.sum(0) / mass.mean(), rho**2, rtol=1e-3, atol=1e-5
        )
        lower, upper, skew = d["variational_by_group"].mean(0)[:, :, 0]
        for field, values in zip(
            ("lower", "upper", "skew"), (lower, upper, skew), strict=True
        ):
            np.testing.assert_allclose(values, d[f"variational_{field}"][0])
        np.testing.assert_allclose(
            (upper - lower + skew) * d["eta"] ** 2,
            mass.mean() * d["variational_relative_residual"][0] ** 2,
            atol=1e-10,
        )
        peak = find_peaks(y, prominence=10)[0][:3]
        print(
            tag,
            "seconds",
            round(float(d["total_seconds"]), 2),
            "ground RMS",
            np.sqrt(d["ground_validation"][:, 1].mean()),
            "pass",
            bool(d["protocol_passed"]),
            "rho < 1%",
            sum(rho < 0.01),
        )
        print("Peaks, heights, residuals", np.c_[x[peak], y[peak], rho[peak]])
        if "pair_energy" in d:
            audit_pair(d, x, peak)
        if name == "be":
            return
        rx, ref = control(name)
        i = find_peaks(ref, prominence=10)[0][:3]
        print("Control", np.c_[rx[i], ref[i]])
        if name == "lih":
            # Compare only coincident frequencies, including the control peak.
            ix = np.rint((rx - x[0]) / (x[1] - x[0])).astype(int)
            np.testing.assert_allclose(x[ix], rx)
            print("Values at control maxima", y[ix[i]])
            print("Relative L1 on common grid", abs(y[ix] - ref).sum() / ref.sum())
        if feasibility:
            from jaqmc_contrib_lit.packet_bounds import ResponseForms

            u = d["pooled_vectors"]
            forms = ResponseForms.project(u, 1, s, t, k)
            for index in i:
                shift = rx[index] + 1j * d["eta"]
                lo, hi = 0.98 * ref[index], 1.02 * ref[index]
                floor, coeff = forms.minimum_residual_at_strength(shift, 0, lo, hi)
                # Verify the witness in the raw basis independently of the
                # generalized eigenproblem in reduced coordinates.
                a = u @ coeff
                b = shift * a
                b[0] += 1
                norm2 = np.vdot(a, s @ a).real
                if not lo * (1 - 1e-6) <= norm2 <= hi * (1 + 1e-6):
                    raise ValueError("Residual minimizer outside requested interval")
                defect2 = (np.vdot(a, k @ a) + np.vdot(b, s @ b - 2 * (t @ a))).real
                np.testing.assert_allclose(
                    defect2 / s[0, 0], floor**2, rtol=1e-4, atol=1e-6
                )
                print(
                    "Control frequency, strength and minimum residual",
                    rx[index],
                    norm2,
                    floor,
                )
        if name == "he":
            np.testing.assert_allclose(x, rx)
            err = abs(y / ref - 1)
            print(
                "Mean, max, within 2%, mean above 0.905",
                err.mean(),
                err.max(),
                sum(err < 0.02),
                err[x >= 0.905].mean(),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument(
        "--feasibility",
        action="store_true",
        help="Minimize the residual within 2% of each control maximum",
    )
    study = parser.add_mutually_exclusive_group()
    study.add_argument(
        "--conditioned", action="store_true", help="Audit the conditioned ion study"
    )
    study.add_argument(
        "--pairs", action="store_true", help="Audit the correlated pair study"
    )
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    labels = CONDITIONED if args.conditioned else (PAIRS if args.pairs else TAGS)
    for label in args.tags or labels:
        if args.collect:
            collect(args.collect, label)
        audit(label, feasibility=args.feasibility)
