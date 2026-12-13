# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Ordered HF orbital initialization and determinant-ensemble VMC."""

import logging
from collections.abc import Callable
from itertools import combinations
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from pyscf import gto, scf
from upath import UPath

from jaqmc.utils.checkpoint import tree_from_npz, tree_to_npz
from jaqmc_contrib_lit.nes import NESNetwork, nes_energy, nes_score
from jaqmc_contrib_lit.workflow import _write_archive

logger = logging.getLogger(__name__)


def ordered_occupations(
    energy: np.ndarray, spins: tuple[int, int], count: int, singlets: bool
) -> np.ndarray:
    """Order spin-conserving singles and doubles by orbital-energy cost.

    For singlet targeting, first cover distinct spatial occupations instead
    of spending the initial states on both spin orientations of a promotion.

    Returns:
        Occupied orbital indices in spin-block order.

    Raises:
        ValueError: The basis cannot supply the requested number of configurations.
    """
    base = tuple(i for n in spins for i in range(n))
    virtual = [range(n, min(len(energy), n + count)) for n in spins]
    moves = [(i, a) for i in range(len(base)) for a in virtual[int(i >= spins[0])]]
    candidates = {base}
    for size in (1, 2):
        for excitation in combinations(moves, size):
            if size == 2 and excitation[0][0] == excitation[1][0]:
                continue
            occ = list(base)
            for i, a in excitation:
                occ[i] = a
            up = sorted(occ[: spins[0]])
            down = sorted(occ[spins[0] :])
            if len(set(up)) == len(up) and len(set(down)) == len(down):
                candidates.add(tuple(up + down))
    ranked = sorted(candidates, key=lambda occ: (sum(energy[i] for i in occ), occ))
    if singlets:
        distinct: dict[tuple[int, ...], tuple[int, ...]] = {}
        for configuration in ranked:
            distinct.setdefault(tuple(sorted(configuration)), configuration)
        ranked = list(distinct.values())
    if len(ranked) < count:
        raise ValueError("Insufficient independent HF occupations for this NES basis")
    return np.asarray(ranked[:count])


def initial_positions(
    net: NESNetwork, rng: np.random.Generator, count: int
) -> np.ndarray:
    centers = np.asarray(net.atoms)[rng.integers(len(net.atoms), size=(count, net.ne))]
    return centers + rng.normal(size=centers.shape) * net.opt.system.electron_init_width


def pretrain(
    net: NESNetwork, p: dict, rng: np.random.Generator
) -> tuple[dict, np.ndarray]:
    opt = net.opt
    mol = gto.M(
        atom=[(a.symbol, a.coords) for a in opt.system.atoms],
        unit="Bohr",
        basis=opt.hf_basis,
        charge=opt.system.total_charge,
        spin=abs(net.spins[0] - net.spins[1]),
        verbose=0,
    )
    hf = scf.RHF(mol).run()
    if not hf.converged:
        raise ValueError("HF initialization did not converge")
    occ = (
        ordered_occupations(
            hf.mo_energy,
            net.spins,
            opt.states * opt.determinants,
            net.spin_target == 0 and opt.spin_penalty > 0,
        )
        .reshape(opt.determinants, opt.states, net.ne)
        .transpose(1, 0, 2)
    )
    # Fit the short core and diffuse virtual orbitals on a common spatial pool.
    x = initial_positions(net, rng, 16384)
    x[::2] = (
        np.asarray(net.atoms)[rng.integers(len(net.atoms), size=x[::2].shape[:-1])]
        + rng.normal(size=x[::2].shape) * 2.5
    )
    ao = mol.eval_gto("GTOval_sph", x.reshape(-1, 3))
    mo = (ao @ hf.mo_coeff).reshape(len(x), net.ne, -1)
    targets = tuple(
        jnp.asarray(mo[:, s, :][:, :, occ[:, :, s]].transpose(0, 2, 3, 4, 1))
        for s in net.channels
    )
    data = jnp.asarray(x)
    optimizer = optax.adam(
        optax.cosine_decay_schedule(0.001, opt.pretrain_steps, alpha=0.1)
    )

    def loss(params: dict, idx: jax.Array) -> jax.Array:
        blocks = jax.vmap(net.orbitals, (None, 0))(params, data[idx])
        total = jnp.zeros(())
        for block, target in zip(blocks, targets, strict=True):
            total += jnp.sum((block - target[idx]) ** 2)
        return total / len(idx)

    @jax.jit
    def step(params: dict, state: optax.OptState, idx: jax.Array) -> tuple:
        value, grad = jax.value_and_grad(loss)(params, idx)
        updates, state = optimizer.update(grad, state)
        return optax.apply_updates(params, updates), state, value

    state = optimizer.init(p)
    for _ in range(opt.pretrain_steps):
        p, state, value = step(p, state, rng.integers(len(x), size=512))
    logger.info(
        "Ordered HF pretraining %d updates, loss %.6g", opt.pretrain_steps, value
    )
    return p, occ


def joint_moves(
    net: NESNetwork, p: dict, x: jax.Array, key: jax.Array, width: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return joint walkers and the mean acceptance of single-row proposals."""
    rows = jnp.arange(len(x))
    f = jax.vmap(jax.vmap(net.states, (None, 0)), (None, 0))(p, x)

    def move(carry: tuple, subkey: jax.Array) -> tuple:
        x, f, logdet = carry
        choose, noise, uniform = jax.random.split(subkey, 3)
        i = jax.random.randint(choose, (len(x),), 0, net.opt.states)
        old = x[rows, i]
        proposal = old + width * jax.random.normal(noise, old.shape)
        new_row = jax.vmap(net.states, (None, 0))(p, proposal)
        candidate = f.at[rows, i].set(new_row)
        new_logdet = jnp.linalg.slogdet(candidate)[1]
        take = jnp.log(jax.random.uniform(uniform, (len(x),))) < 2 * (
            new_logdet - logdet
        )
        x = x.at[rows, i].set(jnp.where(take[:, None, None], proposal, old))
        return (
            x,
            jnp.where(take[:, None, None], candidate, f),
            jnp.where(take, new_logdet, logdet),
        ), take.mean()

    start = (x, f, jnp.linalg.slogdet(f)[1])
    acceptance: jax.Array
    final, acceptance = jax.lax.scan(move, start, jax.random.split(key, net.opt.moves))
    return final[0], acceptance.mean()


def train_nes(
    net: NESNetwork,
    rng: np.random.Generator,
    save: Callable[[dict, np.ndarray, np.ndarray], None] | None = None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    opt = net.opt
    start = perf_counter()
    p, occ = pretrain(net, net.initialize(rng), rng)
    x = jnp.asarray(initial_positions(net, rng, opt.walkers * opt.states)).reshape(
        opt.walkers, opt.states, net.ne, 3
    )
    sample = jax.jit(
        lambda params, batch, key, scale: joint_moves(net, params, batch, key, scale)
    )
    width = jnp.array(0.45)
    key = jax.random.key(int(rng.integers(2**31)))
    for _ in range(max(10, (30 * opt.states + opt.moves - 1) // opt.moves)):
        key, draw = jax.random.split(key)
        x, acceptance = sample(p, x, draw, width)
        width *= jnp.exp(0.5 * (acceptance - 0.5))

    optimizer = optax.adam(
        optax.cosine_decay_schedule(opt.learning_rate, opt.steps, alpha=0.05)
    )
    state = optimizer.init(p)

    @jax.jit
    def update(params: dict, state: optax.OptState, batch: jax.Array) -> tuple:
        flat = batch.reshape(-1, net.ne, 3)
        f, g = jax.vmap(net.training_fields, (None, 0))(params, flat)
        matrix = f.reshape(-1, opt.states, opt.states)
        energy = nes_energy(matrix, g.reshape(matrix.shape))
        score = nes_score(matrix, energy).reshape(f.shape)
        _, pull = jax.vjp(
            lambda theta: jax.vmap(net.states, (None, 0))(theta, flat), params
        )
        (grad,) = pull(score)
        updates, state = optimizer.update(grad, state)
        return (
            optax.apply_updates(params, updates),
            state,
            energy.mean(),
            energy.var(ddof=1),
        )

    history = []
    for step in range(1, opt.steps + 1):
        key, draw = jax.random.split(key)
        x, acceptance = sample(p, x, draw, width)
        p, state, energy, variance = update(p, state, x)
        history.append(jnp.stack((energy, variance, acceptance)))
        if save is not None and step in opt.save_steps and step < opt.steps:
            save(p, np.asarray(history), occ)
        if step == 1 or step % 500 == 0 or step == opt.steps:
            if not np.isfinite(float(energy) + float(variance)):
                raise FloatingPointError(f"Nonfinite NES joint energy at step {step}")
            logger.info(
                "NES step %d, trace %.7g, variance %.5g, acceptance %.3g, %.1f s",
                step,
                energy,
                variance,
                acceptance,
                perf_counter() - start,
            )
    return p, np.asarray(history), occ


def frozen_parameters(
    net: NESNetwork, seed: int, path: UPath
) -> tuple[dict, np.ndarray]:
    """Train and save the NES ensemble, or restore a compatible frozen one.

    Returns:
        Shared parameters and per-update diagnostics.

    Raises:
        ValueError: The checkpoint belongs to a different system or architecture.
    """
    rng = np.random.default_rng(seed)
    metadata: dict[str, jax.Array | tuple[int, int] | int] = dict(
        atoms=net.atoms,
        charges=net.charges,
        spins=net.spins,
        layers=net.opt.layers,
        width=net.opt.width,
        pair_width=net.opt.pair_width,
        states=net.opt.states,
        determinants=net.opt.determinants,
    )
    if net.opt.checkpoint:
        with UPath(net.opt.checkpoint).open("rb") as stream, np.load(stream) as data:
            for name, value in metadata.items():
                if not np.array_equal(data[name], value):
                    raise ValueError(f"NES checkpoint differs in {name}")
            restored = tree_from_npz(data, {"params": net.initialize(rng)})
            return restored["params"], data["history"]

    def save(params: dict, history: np.ndarray, occupations: np.ndarray) -> None:
        step = len(history)
        name = (
            "nes_network.npz"
            if step == net.opt.steps
            else f"nes_network_{step:06d}.npz"
        )
        _write_archive(
            path / name,
            dict(
                **metadata,
                **tree_to_npz({"params": params}),
                history=history,
                occupations=occupations,
                seed=seed,
                spin_penalty=net.opt.spin_penalty,
            ),
        )

    params, history, occupations = train_nes(net, rng, save)
    save(params, history, occupations)
    return params, history
