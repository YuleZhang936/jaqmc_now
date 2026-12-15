# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent transition estimates with pilot balancing of frozen NES blocks."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import block_diag

from jaqmc.array_types import ArrayDict
from jaqmc.utils.yaml_format import load_yaml
from jaqmc_contrib_excited.geminal import PairedStates
from jaqmc_contrib_excited.nes import move
from jaqmc_contrib_excited.singlet import quadrature
from jaqmc_contrib_excited.subspace import diagonalize, measure


@dataclass(frozen=True)
class FrozenBlock:
    """A trained model and its frozen parameters."""

    model: PairedStates
    params: ArrayDict

    @classmethod
    def load(cls, directory: Path) -> "FrozenBlock":
        """Read the final JaQMC checkpoint and its accompanying model config.

        Returns:
            A frozen block with the original network architecture.

        Raises:
            ValueError: The saved step or parameters do not match the run.
        """
        config = load_yaml((directory / "train_config.yaml").read_text())
        spec = config["model"]
        spec["charges"] = tuple(spec["charges"])
        spec["atoms"] = tuple(tuple(x) for x in spec["atoms"])
        # The first checkpoint format fixed the pair slope by electron count.
        spec.setdefault("pair_slope", 0.5 if spec["electrons"] == 2 else 0.36)
        model = PairedStates(**spec)
        step = config["train"]["run"]["iterations"] - 1
        with np.load(
            directory / f"train_ckpt_{step:06d}.npz", allow_pickle=False
        ) as data:
            if int(data["step"]) != step:
                raise ValueError("Mismatched checkpoint step")
            params = {
                k.removeprefix("params/"): jnp.asarray(data[k])
                for k in data
                if k.startswith("params/")
            }
        key = jax.random.key(0)
        template = model.init_params(model.data_init(1, key), key)
        if jax.tree.map(np.shape, params) != jax.tree.map(np.shape, template):
            raise ValueError("Mismatched checkpoint parameters")
        return cls(model, params)


@dataclass(frozen=True)
class Mixture:
    """One unrestricted ensemble or disjoint scalar and polar singlet blocks.

    Args:
        block: Frozen unrestricted or polar states.
        ground: Separate scalar state for a polar block.
        scalar_factor: Optional differentiable scalar multiplier of the separate
            ground state. It must preserve electron exchange and spatial symmetries.
    """

    block: FrozenBlock
    ground: FrozenBlock | None = None
    scalar_factor: Callable[[jax.Array], jax.Array] | None = None

    def __post_init__(self) -> None:
        model = self.block.model
        if self.ground is None:
            if self.scalar_factor is not None:
                raise ValueError("A scalar factor needs a separate ground state")
            if model.sector != "all" or model.states < 2:
                raise ValueError("A single ensemble must include the ground state")
            return
        gs = self.ground.model
        if (gs.sector, gs.states, model.sector) != ("s", 1, "p"):
            raise ValueError("Expected one scalar ground state and a polar block")
        if (gs.atoms, gs.charges, gs.electrons) != (
            model.atoms,
            model.charges,
            model.electrons,
        ):
            raise ValueError("Different physical systems in the two blocks")
        origin = np.average(model.atoms, axis=0, weights=model.charges)
        nuclei = np.asarray(model.atoms) - origin
        reflected = nuclei * np.array([1, 1, -1])
        # Ground and polar z states are orthogonal only in a valid symmetry.
        if not all(
            any(
                z == other and np.allclose(x, y, atol=1e-10, rtol=0)
                for other, y in zip(model.charges, nuclei, strict=True)
            )
            for z, x in zip(model.charges, reflected, strict=True)
        ):
            raise ValueError("Separate blocks require reflection symmetry in z")

    @property
    def multiplet(self) -> bool:
        return self.ground is not None and len(self.block.model.atoms) == 1

    @property
    def size(self) -> int:
        return self.block.model.states + int(self.ground is not None)

    def scalar(self, x: jax.Array) -> jax.Array:
        """Evaluate the scalar network including any fitted correlation factor.

        Returns:
            A single ground-state amplitude.

        Raises:
            ValueError: There is no separate ground state.
        """
        if self.ground is None:
            raise ValueError("Missing scalar block")
        g = self.ground.model.amplitudes(self.ground.params, x)
        if self.scalar_factor is None:
            return g
        return g * jnp.asarray(self.scalar_factor(x)).reshape(())

    def amplitudes(self, x: jax.Array) -> jax.Array:
        """Collect one row per orientation in a common column space.

        Returns:
            A matrix with the ground state first for split blocks.
        """
        model, p = self.block.model, self.block.params
        if self.ground is None:
            return model.amplitudes(p, x)[None, :]
        g = self.scalar(x)
        axes = range(3) if self.multiplet else (2,)
        rows = [jnp.concatenate((g, model.amplitudes(p, x, i))) for i in axes]
        return jnp.stack(rows)

    def fields(self, x: jax.Array) -> tuple[jax.Array, ...]:
        """Collect values, actions and derivatives with common orientation indexing.

        Returns:
            Matrices of shape (axes, states) and a Cartesian derivative tensor.
        """
        model, p = self.block.model, self.block.params
        if self.ground is None:
            return tuple(a[None] for a in model.fields(p, x))
        g = self.ground.model.action(self.scalar, x)
        axes = range(3) if self.multiplet else (2,)
        polar = [model.fields(p, x, i) for i in axes]
        return tuple(
            jnp.stack([jnp.concatenate((a, b), -1) for b in parts])
            for a, parts in zip(g, zip(*polar, strict=True), strict=True)
        )

    def balance(self, x: jax.Array, basis: np.ndarray) -> np.ndarray:
        """Whiten the pilot density within the allowed mixing blocks.

        Returns:
            Column transform for approximately equal state weights.

        Raises:
            FloatingPointError: The pilot has insufficient rank.
        """
        val = jax.vmap(self.amplitudes)(x) @ basis
        norm = jnp.sum(val**2, axis=(1, 2), keepdims=True)
        metric = np.asarray(jnp.einsum("bki,bkj->ij", val / norm, val) / len(x))
        start = int(self.ground is not None)
        eigenvalues, columns = np.linalg.eigh(metric[start:, start:])
        if not (eigenvalues[0] > 0 and metric[0, 0] > 0):
            raise FloatingPointError("Singular pilot density")
        change = columns / np.sqrt(eigenvalues)
        if start:
            change = block_diag(1 / np.sqrt(metric[0, 0]), change)
        return change / np.sqrt(self.size)

    def matrices(
        self, x: jax.Array, basis: jax.Array, weights: jax.Array | None = None
    ) -> jax.Array:
        """Accumulate matrix elements with quadrature or inverse-density weights.

        Returns:
            S, H, action Gram, dipole and derivative matrices. For a polar
            block only the last two z matrices are needed after averaging.
        """
        psi, hpsi, derivative = jax.vmap(self.fields)(x)
        psi, hpsi, derivative = psi @ basis, hpsi @ basis, derivative @ basis
        if weights is None:
            weight = 1 / ((psi * psi).sum(axis=(1, 2), keepdims=True) * len(x))
        else:
            weight = weights[:, None, None]
        bra = psi * weight

        def gram(a: jax.Array, b: jax.Array) -> jax.Array:
            return jnp.einsum("bki,bkj->ij", a, b)

        basic = jnp.stack([gram(bra, psi), gram(bra, hpsi), gram(hpsi * weight, hpsi)])
        position = (x - self.block.model.center).sum(axis=1)
        if self.ground is None:
            d = jnp.einsum("bki,ba,bkj->aij", bra, position, psi)
            v = jnp.einsum("bki,bkaj->aij", bra, derivative)
            return jnp.concatenate((basic, d, v))
        # Sum the three equivalent Cartesian contractions at the same geometry.
        # This integrates the laboratory orientation before Monte Carlo averaging.
        if self.multiplet:
            idx = jnp.arange(3)
            grad = derivative[:, idx, idx, :]
        else:
            position = position[:, 2:]
            grad = derivative[:, :, 2, :]
        dipole = gram(bra * position[:, :, None], psi)
        momentum = gram(bra, grad)
        # Average the integrand over reflection-related configurations.
        scalar = jnp.arange(self.size) == 0
        even = scalar[:, None] == scalar[None, :]
        return jnp.concatenate((basic * even, jnp.stack([dipole, momentum]) * ~even))


def atomic_integrals(
    mix: Mixture, orders: tuple[int, ...], batch: int = 1024
) -> np.ndarray:
    """Check the frozen Cartesian singlet blocks using deterministic integration.

    Returns:
        One set of operator matrices for each perimetric grid.

    Raises:
        ValueError: Incompatible sector, electron count or grid size.
    """
    if not mix.multiplet or mix.block.model.electrons != 2 or batch < 1 or not orders:
        raise ValueError("Need two-electron atomic S and P blocks and a positive grid")
    sample = jax.jit(mix.matrices)
    basis = jnp.eye(mix.size)
    center = np.asarray(mix.block.model.center)
    results = []
    for order in orders:
        r, s, u, w = quadrature(mix.block.model.charges[0], order).T
        # The three contractions in matrices average all laboratory orientations.
        z = (r * r + s * s - u * u) / (2 * r)
        x = np.zeros((len(r), 2, 3))
        x[:, 0, 2] = r
        x[:, 1, 2] = z
        x[:, 1, 0] = np.sqrt(np.maximum(s * s - z * z, 0))
        x += center
        pad = -len(r) % batch
        x = np.pad(x, ((0, pad), (0, 0), (0, 0)), mode="edge")
        weights = np.pad(w / 3, (0, pad))
        total = jnp.zeros((5, mix.size, mix.size))
        for i in range(0, len(x), batch):
            total += sample(x[i : i + batch], basis, weights[i : i + batch])
        results.append(np.asarray(total))
    return np.stack(results)


def configurations(
    mix: Mixture,
    *,
    seed: int,
    batch: int,
    groups: int,
    draws: int,
    warmup: int,
    steps: int,
    first: int = 0,
    frozen_basis: np.ndarray | None = None,
) -> Iterator[tuple[jax.Array, np.ndarray]]:
    """Generate the original chain batches or replay groups with a saved pilot.

    Args:
        mix: Frozen neural ensemble.
        seed: Independent chain seed.
        batch: Walkers in each group.
        groups: Number of groups to generate.
        draws: Retained draws per group.
        warmup: Discarded draws per group and per pilot round.
        steps: Proposals between draws.
        first: Zero-based index of the first group.
        frozen_basis: Saved basis for replay without pilot resampling.

    Yields:
        Physical configurations and the fixed basis used to sample them.
    """
    model = mix.block.model

    shape = (batch, 1, model.electrons, 3)

    @jax.jit
    def advance(key: jax.Array, x: jax.Array, basis: jax.Array) -> jax.Array:
        def logprob(y: jax.Array) -> jax.Array:
            values = jax.vmap(mix.amplitudes)(y[:, 0]) @ basis
            return jnp.log(jnp.sum(values**2, axis=(1, 2)))

        return move(key, x, logprob, model.center, 0.21, steps)[0]

    key = jax.random.key(seed)
    key, initial = jax.random.split(key)
    skip = first * (1 + warmup + draws)
    if frozen_basis is None:
        x = jax.random.normal(initial, shape) + model.center
        basis = np.eye(mix.size)
        for _ in range(3):
            for _ in range(warmup):
                key, k = jax.random.split(key)
                x = advance(k, x, basis)
            basis = basis @ mix.balance(x[:, 0], basis)
    else:
        basis = frozen_basis
        skip += 3 * warmup
    # Preserve the random stream when replaying just one group.
    for _ in range(skip):
        key, _ = jax.random.split(key)
    for _ in range(groups):
        key, initial = jax.random.split(key)
        x = jax.random.normal(initial, shape) + model.center
        for step in range(warmup + draws):
            key, k = jax.random.split(key)
            x = advance(k, x, basis)
            if step >= warmup:
                yield x[:, 0], basis


def collect(
    mix: Mixture,
    *,
    seed: int,
    batch: int,
    groups: int,
    draws: int,
    warmup: int = 30,
    steps: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw fresh chains in groups, freezing the proposal density after a pilot.

    Returns:
        Group integrals and the pilot basis transform.

    Raises:
        ValueError: Too few samples or chains.
        FloatingPointError: The pilot or measurement was numerically singular.
    """
    if min(warmup, steps, draws) < 1 or groups < 4 or batch <= mix.size:
        raise ValueError(
            "Need >=4 groups, positive sample counts and sufficient walkers"
        )
    sample = jax.jit(mix.matrices)
    stream = configurations(
        mix,
        seed=seed,
        batch=batch,
        groups=groups,
        draws=draws,
        warmup=warmup,
        steps=steps,
    )
    stats = []
    for _ in range(groups):
        total = jnp.zeros((5 if mix.ground else 9, mix.size, mix.size))
        for _ in range(draws):
            x, basis = next(stream)
            total += sample(x, basis)
        stats.append(np.asarray(total / draws))
        if not np.isfinite(stats[-1]).all():
            raise FloatingPointError("Non-finite operator integral")
    return np.stack(stats), basis


def fitted_states(fit: np.ndarray) -> np.ndarray:
    """Rotate Ritz columns within their own symmetry blocks.

    Returns:
        The fitted ground and excited vectors in the measurement basis.

    Raises:
        ValueError: A state block lost rank.
    """
    split = fit.shape[0] == 5
    s, h = fit[:2]
    start = int(split)
    vectors = diagonalize(s[start:, start:], h[start:, start:]).vectors
    if start:
        vectors = block_diag(1.0, vectors)
    if vectors.shape[1] != len(s):
        raise ValueError("Loss of rank in the fitted state block")
    return vectors


def observables(
    fit: np.ndarray, validation: np.ndarray, *, multiplet: bool
) -> np.ndarray:
    """Determine Ritz coefficients on fit groups and apply to validation groups.

    Returns:
        Ground energy, gaps, length and velocity strengths, then full residuals.

    """
    vectors = fitted_states(fit)
    dipole, gradient = np.split(validation[3:], 2)
    report = measure(
        vectors, validation[0], validation[1], validation[2], dipole, gradient
    )
    factor = 3 if multiplet else 1
    return np.concatenate(
        (
            report.energies[:1],
            report.energies[1:] - report.energies[0],
            factor * report.length,
            factor * report.velocity,
            report.residuals,
        )
    )


def uncertainty(
    groups: np.ndarray, *, multiplet: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a separate delete-one-group jackknife to each independent half.

    Returns:
        Point estimates and standard errors due to fit and validation sampling.

    Raises:
        ValueError: Either half has too few groups for jackknifing.
    """
    if len(groups) < 4:
        raise ValueError("Need at least two fit and two validation groups")
    mid = len(groups) // 2
    train = groups[:mid]
    check = groups[mid:]
    fit = train.mean(0)
    validation = check.mean(0)

    def without(blocks: np.ndarray) -> np.ndarray:
        return (blocks.sum(0) - blocks) / (len(blocks) - 1)

    def jackknife(values: list[np.ndarray]) -> np.ndarray:
        return np.std(values, axis=0) * np.sqrt(len(values) - 1)

    return (
        observables(fit, validation, multiplet=multiplet),
        jackknife(
            [observables(v, validation, multiplet=multiplet) for v in without(train)]
        ),
        jackknife([observables(fit, v, multiplet=multiplet) for v in without(check)]),
    )
