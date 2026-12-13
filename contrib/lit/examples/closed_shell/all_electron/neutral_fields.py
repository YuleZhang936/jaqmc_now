# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure a scalar neural correction space and its coupling to frozen poles."""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA, HERE
from jaqmc_contrib_lit.config import GroundStateConfig
from jaqmc_contrib_lit.correction_fields import CorrectionFields, orbital_tangents
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.ion_relaxation import radial_readout
from jaqmc_contrib_lit.nes_packets import PacketNetwork
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore


def measure(tag: str, source: Path, checkpoint: Path, out: Path) -> None:
    """Build field moments without using the transition dipoles in the fit."""
    parent = restore(tag, True)
    net = parent.net
    g = load_ground(GroundStateConfig(checkpoint_path=str(checkpoint)))
    np.testing.assert_equal(g.system.electron_spins, net.spins)
    np.testing.assert_equal(np.asarray(g.data.charges), np.asarray(net.charges))
    np.testing.assert_allclose(g.data.atoms, net.atoms, atol=1e-12)
    with np.load(source / f"{tag}_growth.npz") as fit:
        seed = int(fit["seed"])
        key = f"step_{int(fit['rounds'])}"
        c = jnp.column_stack(
            (fit[f"{key}_pole_vectors"], fit[f"{key}_snapshot_vectors"])
        )
        e = fit[f"{key}_energies"]
        energies = np.r_[e[e >= fit["omega"][0]][:2], fit[f"{key}_snapshot_energy"]]
    states = CorrectionFields(parent, seed + 423)
    rng = np.random.default_rng(seed + 901)
    mix = rng.normal(size=(4, g.model.ndets, 2, net.ne))
    directions = jnp.asarray(np.repeat(mix, net.spins, axis=2))
    scalar = PacketNetwork(
        net.atoms,
        net.charges,
        net.spins,
        384,
        seed + 900,
        environment=True,
        perimetric=True,
    )
    scalar.scale = jnp.asarray(1.0)
    pair = parent.pair
    shift = net.shift - g.energy

    def values(x: jax.Array) -> jax.Array:
        determinants = g.determinants(x)
        base = determinants.sum()
        ion = pair.signs * jax.vmap(parent.core.amplitude)(x[pair.rows])
        return jnp.concatenate(
            (
                jnp.stack((base, net.ground.amplitude(x))),
                determinants,
                base * radial_readout(x, net.atoms, net.charges),
                orbital_tangents(g, x, directions),
                scalar.evaluate(x, ion),
            )
        )

    def evaluate(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, w = net.action(values, x)
        return v, w + shift * v

    def transitions(x: jax.Array) -> jax.Array:
        u = states.values(x)[1:] @ c
        return jnp.stack((u, (parent.pair.center[2] - x[:, 2].sum()) * u))

    batch = jax.jit(jax.vmap(evaluate))
    probe = jax.jit(jax.vmap(transitions))
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(221,)))
    digest = hashlib.sha256()
    for i in range(7):
        if i == 2:
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(231,)))
        x, logq = molecular_sobol(
            net,
            rng,
            131072 if i < 2 else 65536,
            branches=parent.ion.branches,
            paired=True,
            contacts=True,
        )
        v, w = batched(batch, x, 512)
        weight = np.exp(-logq / 2)
        weight /= np.linalg.norm(v[:, 0] * weight)
        v *= weight[:, None]
        w *= weight[:, None]
        if i >= 2:
            digest.update(x.tobytes())
            (du,) = batched(probe, x, 512)
            mass = (du[:, 0, :] ** 2 * weight[:, None] ** 2).sum(0)
            u = du[:, 1, :]
            u *= weight[:, None]
        else:
            u = np.empty((len(x), 0))
            mass = np.empty(0)
        np.savez(
            out / f"{i}.npz",
            s=v.T @ v,
            t=v.T @ w,
            k=w.T @ w,
            d=v.T @ u,
            da=w.T @ u,
            mass=mass,
            tag=tag,
            seed=seed,
            energies=energies,
            zero=g.energy,
            digest=digest.hexdigest(),
        )
        print(tag, i, v.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "checkpoints/be_long")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.source, args.checkpoint, args.out)
