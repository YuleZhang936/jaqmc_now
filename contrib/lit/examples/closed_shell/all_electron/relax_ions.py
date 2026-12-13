# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure neutral response and ionic variations on common Sobol draws."""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA, HERE
from jaqmc_contrib_lit.config import GroundStateConfig, PacketConfig, ResponseConfig
from jaqmc_contrib_lit.fermi_packets import FermiPackets
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.ion_relaxation import RelaxedFields, radial_readout
from jaqmc_contrib_lit.ionic import IonicChannels
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.pair_packets import PairFields
from jaqmc_contrib_lit.sampling import batched


def restore(tag: str, coupling: bool) -> RelaxedFields:
    """Return trained active features with the two lowest in-band modes."""
    checkpoints = HERE / "checkpoints"
    name = tag.split("_")[0]
    with np.load(DATA / f"{tag}.npz") as d:
        seed = int(d["seed"])
        opt = PacketConfig(
            pair_checkpoint=str(checkpoints / f"{name}_dication"),
            ion_modes=len(d["ion_momenta"]),
            ion_checkpoint=str(checkpoints / f"{name}_ion"),
            ion_width=int(d["ion_width"]),
            condition_pair=bool(d["condition_pair"]),
            condition_ion=bool(d["condition_ion"]),
            polarize_ion=bool(d["polarize_ion"]),
            environment=d["ion_features"].shape[1] > 8,
            packet_width=int(d["packet_width"]),
            pair_sampling=True,
        )
        ground = load_ground(GroundStateConfig(checkpoint_path=str(checkpoints / name)))
        net = FermiPackets(ground, opt, seed)
        core = load_ground(GroundStateConfig(checkpoint_path=opt.pair_checkpoint))
        pair = PairFields(net, d["source_centers"], (2,), core)
        net.params = jnp.asarray(d["response_parameters"])
        ion = IonicChannels(net, opt)
        grid = d["omega"] + 1j * d["eta"]
        info = ion.fit(
            ResponseConfig(), np.random.default_rng(0), seed, ground.energy, grid
        )
        for key in ("ion_features", "ion_momenta", "ion_branches"):
            np.testing.assert_allclose(info[key], d[key], atol=1e-12, rtol=1e-12)
        energy = d["pooled_energies"]
        idx = np.flatnonzero((energy >= grid[0].real) & (energy <= grid[-1].real))[:2]
        return RelaxedFields(pair, ion, d["pooled_vectors"][:, idx], coupling=coupling)


def layout(fields: RelaxedFields, tag: str, out: Path) -> None:
    """Record the nested basis sizes from the restored models."""
    shape = jax.eval_shape(fields.values, fields.net.ground.data.electrons)
    width = len(fields.modes)
    ionic = width + fields.modes.shape[1] * sum(
        state.model.ndets
        + radial_readout(
            state.data.electrons, fields.net.atoms, fields.net.charges
        ).size
        for state in (fields.core, fields.cation)
    )
    ends = (width, ionic, shape.shape[0] - 1) if fields.coupling else (width, ionic)
    np.testing.assert_equal(ends[-1], shape.shape[0] - 1)
    np.savez(out / "layout.npz", tag=tag, ends=ends, contacts=fields.coupling)


def measure(tag: str, out: Path, contacts: bool) -> None:
    """Accumulate overlap, Hamiltonian and action Gram matrices for each group."""
    fields = restore(tag, contacts)
    out.mkdir(parents=True, exist_ok=True)
    layout(fields, tag, out)
    with np.load(DATA / f"{tag}.npz") as d:
        seed = int(d["seed"])
        expected = d["eval_pool_sha256"][0]
    rng = np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(73 if contacts else 1,))
    )
    # The parent spent its first scramble on the ground dipole center.
    rng.integers(2**32)
    digest = hashlib.sha256()
    for i in range(7):
        x, logq = molecular_sobol(
            fields.net,
            rng,
            131072 if i < 2 else 65536,
            branches=fields.ion.branches,
            paired=True,
            contacts=contacts,
        )
        if i >= 2:
            digest.update(x.tobytes())
        v, w = batched(fields.batch, x, 512)
        weight = np.exp(-0.5 * logq)
        weight /= np.linalg.norm(v[:, 0] * weight)
        v *= weight[:, None]
        w *= weight[:, None]
        v, w = v[:, 1:], w[:, 1:]
        print(i, v.shape, digest.hexdigest(), flush=True)
        np.savez(
            out / f"{i}.npz", s=v.T @ v, t=v.T @ w, k=w.T @ w, digest=digest.hexdigest()
        )
    if not contacts:
        np.testing.assert_equal(digest.hexdigest(), expected)


def main() -> None:
    """Run the measurement on one archived parent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tag", choices=["be", "be_repeat", "lih_polar", "lih_polar_repeat"]
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--contacts",
        action="store_true",
        help="Add the coupled readout and sample contacts on a fresh seed stream.",
    )
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.out, args.contacts)


if __name__ == "__main__":
    main()
