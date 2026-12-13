# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Collect portable spectra, fitted weights and a fixed-ground ablation."""

import argparse
from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.nes_projection import action_ordered_projection, nes_projection

HERE = Path(__file__).resolve().parent


def summarize(source: Path, name: str) -> None:
    """Repeat the response fit after removing the frozen excited-state outputs."""
    with np.load(source / name / "lit_spectrum.npz") as data:
        fields = (
            "omega eta total_seconds ground_energy uncorrected_ground_energy "
            "ground_coefficients radial_ground_coefficients radial_even radial_odd "
            "packet_initial packet_omega packet_loss ground_step rank_tolerance "
            "fit_samples blind_samples eval_pool_sha256 pooled_energies pooled_dipoles "
            "pooled_vectors pooled_projected_lit stage_norm stage_residual "
            "signed_lit signed_lit_standard_error equation_relative_residual "
            "protocol_passed ground_validation source_strength"
        )
        result = {key: data[key] for key in fields.split() if key in data}
        # First column is the exact centered source for the fitted ground.
        first = 1 + len(data["ground_coefficients"])
        keep = np.r_[0, first : len(data["pooled_overlap"])]
        s, h, k = (
            data[f"pooled_{key}"][np.ix_(keep, keep)]
            for key in ("overlap", "action", "squared")
        )
        initial = nes_projection(s, h, 1, float(data["rank_tolerance"]))
        fit = action_ordered_projection(initial, h, k)
        z = data["omega"] + 1j * data["eta"]
        result["omit_states_projected"] = (abs(fit.amplitudes(z)) ** 2).sum(1).T
    np.savez_compressed(HERE / "results" / f"{name}.npz", **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    for label in args.names:
        summarize(args.directory, label)
