# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Freeze the previous full spectrum and expose its first two response modes."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from channel_solve import parent_space
from grow_response import read_group
from jaqmc_contrib_lit.orbital import Ritz
from scipy import linalg
from shell_models import shell_models
from solve_ions import measure


def compress(folder: Path, tag: str, output: Path) -> None:
    """Retain both low modes, the correction directions and the pole snapshots."""
    start = perf_counter()
    with (
        np.load(DATA / f"{tag}_dipole_local.npz") as local,
        np.load(DATA / f"{tag}.npz") as ion,
        np.load(DATA / f"{tag}_shells.npz") as ref,
    ):
        seed = int(local["seed"])
        ends = tuple(int(n) for n in local["ends"])
        base, size = int(local["local_ends"][0]), int(local["local_ends"][-1])
        waves = 2 * len(ion["ion_momenta"])
        z = local["omega"] + 1j * local["eta"]
        shift = float(ref["zero"])
        correction = local["dipole_correction"]
        locked = int(ref["locked_count"])
        digests = ref["digests"][:4]
        directions = ref["directions"]
        coefficients = ref["amplitudes"]
        energy = ref["paired_energies"]
        dipole = ref["paired_dipoles"]
        expected = ref["step_3_fit"]
        held = ref["step_3_groups"]
        original = local["controlled_pole_vectors"]
    for i in range(4):
        with np.load(folder / f"{i}.npz") as group:
            np.testing.assert_equal(group["digest"], digests[i])
            np.testing.assert_equal(group["stream"], 353)
    train = np.stack([read_group(folder, i, tag) for i in range(4)])
    fit = train.mean(0)
    s = fit[0]
    parent = parent_space(fit[:, :size, :size], z, ends, base, correction)
    span = np.pad(parent.vectors, ((0, len(s) - size), (0, 0)))
    fixed = Ritz(parent.energy[:locked], span[:, :locked], parent.dipoles[:locked])
    model = shell_models(fixed, span, size, waves, fit, train[:, 0], {"tag": tag})[
        "paired"
    ]
    del train
    np.testing.assert_allclose(model.energy, energy, rtol=2e-5, atol=1e-7)
    np.testing.assert_allclose(
        abs(model.dipoles[:locked, 0]), abs(dipole[:locked]), rtol=1e-6
    )
    idx = np.arange(locked - 2, locked)
    low = model.vectors[:, idx]
    dots = original.T @ s[:size] @ low
    np.testing.assert_allclose(abs(dots), np.eye(2), atol=2e-6)
    signs = np.sign(dots.diagonal())
    # Separating the resonant columns avoids large cancellations when
    # changing the wavefunctions later. The other shifts share a real span.
    a = model.amplitudes(z)[:, :, 0].T
    a[idx] = 0
    scale = np.hypot(1, model.energy)
    weighted = a * scale[:, None]
    norm = linalg.norm(weighted, axis=0)
    scaled = weighted / norm
    u, sv, _ = linalg.svd(
        np.column_stack((scaled.real, scaled.imag)), full_matrices=False
    )
    q = u[:, sv > sv[0] * 1e-11]
    b = q.T @ weighted
    error = np.max(linalg.norm(weighted - q @ b, axis=0) / norm)
    np.testing.assert_(error < 1e-8)
    fields = np.column_stack(
        (low * signs, model.vectors @ (q / scale[:, None]), directions)
    )
    d = model.dipoles[idx, 0] * signs
    amplitudes = np.vstack((d[:, None] / (energy[idx, None] - z), b, coefficients))
    c = fields @ amplitudes
    calculated = measure(fit, c, z)
    np.testing.assert_allclose(calculated, expected, rtol=1e-5)
    points = np.unique(
        np.r_[np.arange(0, len(z), 71), len(z) - 1, calculated[0].argmax()]
    )
    for i in range(8):
        check = measure(read_group(folder, i + 4, tag), c[:, points], z[points])
        np.testing.assert_allclose(check, held[i][:, points], rtol=1e-5)
    print(tag, fields.shape, error, d, perf_counter() - start, flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        z=z,
        zero=shift,
        fields=fields,
        amplitudes=amplitudes,
        energy=energy[idx],
        dipole=d,
        error=error,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compress(args.input, args.tag, args.output)
