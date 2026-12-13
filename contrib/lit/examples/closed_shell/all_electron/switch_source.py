# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Replace only the neutral source for frozen response states on common draws."""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.config import GroundStateConfig
from jaqmc_contrib_lit.correction_fields import CorrectionFields
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore


def measure(tag: str, folder: Path, checkpoint: Path, output: Path) -> None:
    """Compare two normalized dipole sources against the very same pole vectors."""
    parent = restore(tag, True)
    net = parent.net
    new = load_ground(GroundStateConfig(checkpoint_path=str(checkpoint)))
    np.testing.assert_equal(new.system.electron_spins, net.spins)
    np.testing.assert_equal(np.asarray(new.data.charges), np.asarray(net.charges))
    np.testing.assert_allclose(new.data.atoms, net.atoms, atol=1e-12)
    with np.load(folder / f"{tag}_growth.npz") as d:
        seed = int(d["seed"])
        prefix = f"step_{int(d['rounds'])}"
        c = jnp.column_stack(
            (d[f"{prefix}_pole_vectors"], d[f"{prefix}_snapshot_vectors"])
        )
    with np.load(folder / f"{tag}_transition.npz") as control:
        expected = str(control["eval_pool_sha256"])
        before = control["gram"]
        energies = control["energies"]
    fields = CorrectionFields(parent, seed + 423)
    shift = net.ground.energy - new.energy

    def evaluate(x: jax.Array) -> jax.Array:
        g, a = net.action(
            lambda y: jnp.stack((net.ground.amplitude(y), new.amplitude(y))), x
        )
        a = a.at[1].add(shift * g[1])
        dipole = parent.pair.center[2] - x[:, 2].sum()
        u = fields.values(x)[1:] @ c
        return jnp.concatenate((g, a, dipole * g, dipole * a, u))

    batch = jax.jit(jax.vmap(evaluate))
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(197,)))
    digest = hashlib.sha256()
    groups = []
    for i in range(len(before)):
        x, logq = molecular_sobol(
            net, rng, 65536, branches=parent.ion.branches, paired=True, contacts=True
        )
        digest.update(x.tobytes())
        (rows,) = batched(batch, x, 512)
        rows *= np.exp(-logq[:, None] / 2)
        norms = np.linalg.norm(rows[:, :2], axis=0)
        rows[:, :8] /= np.tile(norms, 4)
        rows[:, 8:] /= norms[0]
        gram = rows.T @ rows
        old = [0, 2, 4, 6, 8, 9, 10, 11]
        match = [0, 10, 1, 20, 2, 3, 4, 5]
        np.testing.assert_allclose(
            gram[np.ix_(old, old)],
            before[i][np.ix_(match, match)],
            rtol=1e-5,
            atol=1e-8,
        )
        groups.append(gram)
        print(
            tag,
            i,
            2 * energies[:2] * gram[4:6, 8:10] ** 2 / np.diag(gram)[8:10],
            flush=True,
        )
    np.testing.assert_equal(digest.hexdigest(), expected)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        gram=groups,
        energies=energies,
        ground_steps=[net.ground.step, new.step],
        ground_energies=[net.ground.energy, new.energy],
        eval_pool_sha256=expected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.source, args.checkpoint, args.output)
