# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Re-evaluate two frozen responses on common contact-enriched quadratures."""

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
from jaqmc_contrib_lit.ionic import IonicChannels
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.packet_regions import EDGES, residual_regions
from jaqmc_contrib_lit.pair_packets import PairFields
from jaqmc_contrib_lit.sampling import batched

SEED = 476512
COUNT = 65536
GROUPS = 5


def check(path: Path, cutoff: float) -> tuple[np.ndarray, complex, str]:
    """Return regional integrals at the original projected maximum and a pool digest."""
    checkpoints = HERE / "checkpoints"
    with np.load(path) as d:
        seed = int(d["seed"])
        opt = PacketConfig(
            pair_checkpoint=str(checkpoints / "lih_dication"),
            ion_modes=72,
            ion_checkpoint=str(checkpoints / "lih_ion"),
            ion_width=96,
            condition_pair=True,
            condition_ion=True,
            contact_radius=cutoff,
            environment=True,
            packet_width=96,
            pair_sampling=True,
        )
        ground = load_ground(
            GroundStateConfig(checkpoint_path=str(checkpoints / "lih"))
        )
        net = FermiPackets(ground, opt, seed)
        core = load_ground(GroundStateConfig(checkpoint_path=opt.pair_checkpoint))
        fields = PairFields(net, d["source_centers"], (2,), core)
        net.params = jnp.asarray(d["response_parameters"])
        ion = IonicChannels(net, opt)
        grid = d["omega"] + 1j * d["eta"]
        info = ion.fit(
            ResponseConfig(), np.random.default_rng(0), seed, ground.energy, grid
        )
        for key in ("ion_features", "ion_momenta", "ion_branches"):
            np.testing.assert_allclose(info[key], d[key], atol=1e-12, rtol=1e-12)
        z = grid[d["region_peak_index"][0]]
        c = d["pooled_vectors"] @ (
            d["pooled_dipoles"] / (d["pooled_energies"][:, None] - z)
        )

    def values(x: jax.Array) -> jax.Array:
        return jnp.concatenate((fields.values(x), ion.evaluate(x, fields.axes)))

    evaluate = jax.jit(jax.vmap(lambda x: net.action(values, x)))
    digest = hashlib.sha256()
    rng = np.random.default_rng(SEED)
    groups = []
    for i in range(GROUPS):
        x, logq = molecular_sobol(
            net, rng, COUNT, branches=ion.branches, paired=True, contacts=True
        )
        digest.update(x.tobytes())
        v, w = batched(evaluate, x, 512)
        weight = np.exp(-0.5 * logq)
        weight /= np.linalg.norm(weight * v[:, 0])
        v *= weight[:, None]
        w *= weight[:, None]
        bins = residual_regions(x, np.asarray(net.atoms), v, w, c, np.atleast_1d(z))[0]
        groups.append(bins)
        print(path, i, z, bins[0].sum(0), flush=True)
    return np.stack(groups), z, digest.hexdigest()


def main() -> None:
    """Save paired measurements, without refitting any coefficients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "contact_check.npz")
    args = parser.parse_args()
    tags = ["lih_repeat", "lih_contact_repeat"]
    results = []
    with jax.enable_x64():
        for tag, radius in zip(tags, (0.0, 0.5), strict=True):
            path = (
                args.source / tag / "lit_spectrum.npz"
                if args.source
                else DATA / f"{tag}.npz"
            )
            results.append(check(path, radius))
    sums, peaks, hashes = zip(*results, strict=True)
    np.testing.assert_equal(hashes[0], hashes[1])
    np.testing.assert_allclose(
        np.sum(sums[0], axis=2)[:, :, 2:], np.sum(sums[1], axis=2)[:, :, 2:], rtol=1e-8
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        tags=tags,
        sums=sums,
        z=peaks,
        digest=hashes[0],
        edges=EDGES,
        seed=SEED,
        count=COUNT,
    )
    for tag, bins in zip(tags, sums, strict=True):
        m = bins.sum(0)
        a, r, _, s = m[0].sum(0)
        print(
            tag,
            "L",
            a / GROUPS,
            "rho",
            np.sqrt(r / s),
            "eN, ee below 0.05",
            m[:2, :2, 1].sum(1) / r,
        )


if __name__ == "__main__":
    main()
