# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Full-space, frequency-independent FermiNet response functions."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc.wavefunction.input.atomic import MoleculeFeatures
from jaqmc_contrib_lit.ground import Ground


@jax.custom_jvp
def _large_determinant(matrix: jax.Array) -> jax.Array:
    return jnp.linalg.det(matrix)


@_large_determinant.defjvp
def _determinant_jvp(
    primals: tuple[jax.Array, ...], tangents: tuple[jax.Array, ...]
) -> tuple[jax.Array, jax.Array]:
    (matrix,), (change,) = primals, tangents
    n = matrix.shape[-1]
    # Cofactors are polynomials, including at rank-deficient nodes and underflowed
    # tail orbitals. This remains valid through the mixed third derivatives of HB.
    indices = np.arange(n)
    omit = jnp.asarray([indices[indices != i] for i in indices])
    minors = matrix[..., omit[:, None, :, None], omit[None, :, None, :]]
    signs = jnp.asarray(1 - 2 * ((indices[:, None] + indices) % 2))
    cofactors = signs * determinant(minors)
    return _large_determinant(matrix), (cofactors * change).sum(axis=(-1, -2))


def determinant(matrix: jax.Array) -> jax.Array:
    """Return signed determinants with polynomial derivatives even at nodes."""
    n = matrix.shape[-1]
    if n == 1:
        return matrix[..., 0, 0]
    if n == 4:
        return sum(
            (-1) ** j
            * matrix[..., 0, j]
            * jnp.linalg.det(matrix[..., 1:, [k for k in range(4) if k != j]])
            for j in range(4)
        )
    if n <= 3:
        return jnp.linalg.det(matrix)
    return _large_determinant(matrix)


class CoulombHamiltonian:
    """All-electron Hamiltonian with an optional constant energy shift."""

    def __init__(
        self,
        spins: tuple[int, int],
        atoms: jax.Array,
        charges: jax.Array,
        shift: float = 0.0,
    ) -> None:
        self.spins = spins
        self.ne = sum(self.spins)
        self.atoms = atoms
        self.charges = charges
        self.shift = shift
        self.spin_target = abs(spins[0] - spins[1]) / 2

    def spin_squared(
        self, fun: Callable[[jax.Array], jax.Array], x: jax.Array, value: jax.Array
    ) -> jax.Array:
        result = (self.spin_target**2 + self.ne / 2) * value
        for i in range(self.spins[0]):
            for j in range(self.spins[0], self.ne):
                result = result - fun(x.at[i].set(x[j]).at[j].set(x[i]))
        return result

    def potential(self, x: jax.Array) -> jax.Array:
        nuclei = self.atoms
        a, b = np.tril_indices(len(nuclei), -1)
        i, j = np.tril_indices(self.ne, -1)
        return (
            (
                self.charges[a]
                * self.charges[b]
                / jnp.linalg.norm(nuclei[a] - nuclei[b], axis=-1)
            ).sum()
            - (self.charges / jnp.linalg.norm(x[:, None, :] - nuclei, axis=-1)).sum()
            + (1 / jnp.linalg.norm(x[i] - x[j], axis=-1)).sum()
            - self.shift
        )

    def action(
        self, fun: Callable[[jax.Array], jax.Array], x: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        directions = jnp.eye(x.size).reshape(x.size, *x.shape)

        def second(d: jax.Array) -> jax.Array:
            return jax.jvp(lambda y: jax.jvp(fun, (y,), (d,))[1], (x,), (d,))[1]

        value = fun(x)
        lap = jax.lax.fori_loop(
            0, x.size, lambda i, t: t + second(directions[i]), jnp.zeros_like(value)
        )
        return value, self.potential(x) * value - 0.5 * lap


class MolecularHamiltonian(CoulombHamiltonian):
    """Fixed-nuclei Coulomb Hamiltonian shifted by the checkpoint energy."""

    def __init__(self, ground: Ground) -> None:
        super().__init__(
            ground.system.electron_spins,
            ground.data.atoms,
            ground.data.charges,
            ground.energy,
        )
        self.ground = ground


class ResponseNetwork(MolecularHamiltonian):
    """One trainable two-stream trunk and independent spin-block determinant heads."""

    def __init__(self, ground: Ground, lengths: np.ndarray) -> None:
        super().__init__(ground)
        self.lengths = lengths
        self.features = MoleculeFeatures()
        self.sampling_kernels: tuple[Callable, Callable]
        self.spin_index = jnp.repeat(jnp.arange(2), np.asarray(self.spins))
        self.batched_values = jax.jit(jax.vmap(self.values, in_axes=(None, 0)))
        self.batched_ground = jax.jit(jax.vmap(ground.amplitude))
        self.ground_fields = jax.jit(jax.vmap(self.ground_field))
        self.batched_fields = jax.jit(jax.vmap(self.fields, in_axes=(None, 0)))

        def pull(p: dict, x: jax.Array, gv: jax.Array, ga: jax.Array) -> dict:
            _, backward = jax.vjp(
                lambda params: jax.vmap(self.fields, in_axes=(None, 0))(params, x), p
            )
            return backward((gv, ga))[0]

        self.pull = jax.jit(pull)

    def initialize(self, heads: int, dets: int, rng: np.random.Generator) -> dict:
        model = self.ground.model
        source = self.ground.params["params"]
        native = source["backbone_layer"]
        singles, pairs = [], []
        for i in range(len(model.hidden_dims_single)):
            single = native[f"Dense_{2 * i}"]
            if 0 in self.spins:
                # Native FermiLayers omits empty spin means. Insert their zero
                # rows to keep the manuscript's two explicit spin slots.
                one = model.hidden_dims_single[i - 1] if i else 4 * len(self.atoms)
                two = model.hidden_dims_double[i - 1] if i else 4
                spin = int(self.spins[0] == 0)
                rows = np.r_[
                    np.arange(one),
                    (1 + spin) * one + np.arange(one),
                    3 * one + spin * two + np.arange(two),
                ]
                padded = jnp.zeros((3 * one + 2 * two, single["kernel"].shape[1]))
                single = {**single, "kernel": padded.at[rows].set(single["kernel"])}
            singles.append({k: jnp.stack([v, v]) for k, v in single.items()})
            if i < len(model.hidden_dims_single) - 1 or model.use_last_layer:
                pairs.append(dict(native[f"Dense_{2 * i + 1}"]))
        width = model.hidden_dims_single[-1]
        if model.use_last_layer:
            width = 3 * width + 2 * model.hidden_dims_double[-1]
        return dict(
            single=tuple(singles),
            pair=tuple(pairs),
            heads=self.heads(heads, dets, width, rng),
        )

    def heads(
        self, count: int, dets: int, width: int, rng: np.random.Generator
    ) -> dict:
        orig = self.ground.params["params"]["envelope_layer"]
        lengths = self.lengths[np.arange(count) * len(self.lengths) // count]
        selected = (np.arange(count)[:, None] + np.arange(dets)) % self.ne
        outputs = []
        for spin, n in enumerate(self.spins):
            env = (
                orig[("_env_up", "_env_down")[spin]]
                if "_env_up" in orig
                else orig["_env"]
            )
            offset = 0 if spin == 0 else self.spins[0]

            def copied(key: str) -> np.ndarray:
                values = np.asarray(env[key])[offset : offset + n, :, :]
                return np.tile(
                    values[:, :, np.arange(dets) % values.shape[-1]].transpose(2, 0, 1)[
                        None
                    ],
                    (count, 1, 1, 1),
                )

            decay = np.abs(copied("sigma"))
            if np.any(decay == 0):
                raise ValueError("The checkpoint contains a nondecaying orbital")
            decay = np.where(
                (selected[:, :, None] == np.arange(offset, offset + n))[..., None],
                1 / lengths[:, None, None, None],
                decay,
            )
            outputs.append(
                dict(
                    kernel=rng.normal(size=(width, count, dets, n)) / np.sqrt(width),
                    bias=np.zeros((count, dets, n)),
                    pi=copied("pi"),
                    log_decay=np.log(decay),
                )
            )
        return jax.tree.map(
            jnp.asarray,
            dict(
                spin=tuple(outputs),
                gain=np.ones(count),
                weight=np.ones((count, dets)) / np.sqrt(dets),
            ),
        )

    def grow(self, params: dict, widen: bool, rng: np.random.Generator) -> dict:
        """Double the head bank, optionally widening streams and determinant sums.

        Returns:
            Expanded parameters retaining the original functions in their first slots.
        """
        count, nd = params["heads"]["weight"].shape
        singles, pairs = params["single"], params["pair"]
        old = params["heads"]
        width = old["spin"][0]["kernel"].shape[0]
        if widen:

            def expand(layer: dict, rows: np.ndarray, new_input: int) -> dict:
                w, b = np.asarray(layer["kernel"]), np.asarray(layer["bias"])
                size = w.shape[-1]
                weight = rng.normal(
                    size=(*w.shape[:-2], new_input, 2 * size)
                ) / np.sqrt(new_input)
                weight[..., :, :size] = 0
                weight[..., rows, :size] = w
                return {
                    "kernel": jnp.asarray(weight),
                    "bias": jnp.concatenate((b, jnp.zeros_like(b)), axis=-1),
                }

            def aggregate_rows(i: int) -> np.ndarray:
                a = params["single"][i]["bias"].shape[-1]
                b = params["pair"][i]["bias"].shape[-1]
                dims = [a, a, a, b, b]
                return np.concatenate(
                    [
                        np.arange(n) + 2 * start
                        for n, start in zip(
                            dims, np.r_[0, np.cumsum(dims)[:-1]], strict=True
                        )
                    ]
                )

            singles = tuple(
                expand(
                    layer,
                    aggregate_rows(i - 1)
                    if i
                    else np.arange(layer["kernel"].shape[-2]),
                    layer["kernel"].shape[-2] * (2 if i else 1),
                )
                for i, layer in enumerate(singles)
            )
            pairs = tuple(
                expand(
                    layer,
                    np.arange(layer["kernel"].shape[-2]),
                    layer["kernel"].shape[-2] * (2 if i else 1),
                )
                for i, layer in enumerate(pairs)
            )
            rows = (
                aggregate_rows(-1)
                if self.ground.model.use_last_layer
                else np.arange(width)
            )
            grown = self.heads(count, 2 * nd, 2 * width, rng)
            for previous, target in zip(old["spin"], grown["spin"], strict=True):
                target["kernel"] = (
                    target["kernel"]
                    .at[:, :, :nd]
                    .set(0)
                    .at[rows, :, :nd]
                    .set(previous["kernel"])
                )
                for key in ("bias", "pi", "log_decay"):
                    target[key] = target[key].at[:, :nd].set(previous[key])
            grown["gain"] = old["gain"]
            grown["weight"] = jnp.pad(old["weight"], ((0, 0), (0, nd)))
            old, width, nd = grown, 2 * width, 2 * nd
        new = self.heads(count, nd, width, rng)
        spin = tuple(
            {
                key: jnp.concatenate((a[key], b[key]), axis=int(key == "kernel"))
                for key in a
            }
            for a, b in zip(old["spin"], new["spin"], strict=True)
        )
        return dict(
            single=singles,
            pair=pairs,
            heads=dict(
                spin=spin,
                gain=jnp.concatenate((old["gain"], new["gain"])),
                weight=jnp.concatenate((old["weight"], new["weight"])),
            ),
        )

    def aggregate(self, one: jax.Array, pair: jax.Array) -> jax.Array:
        u, v = [], []
        start = 0
        for n in self.spins:
            if n:
                u.append(jnp.broadcast_to(one[start : start + n].mean(0), one.shape))
                v.append(pair[start : start + n].mean(0))
            else:
                u.append(jnp.zeros_like(one))
                v.append(jnp.zeros_like(pair[0]))
            start += n
        return jnp.concatenate((one, *u, *v), axis=-1)

    @staticmethod
    def residual(
        x: jax.Array, out: jax.Array, layer: int, first_width: int
    ) -> jax.Array:
        # Width growth embeds the first layer's original identity map in its old slots.
        if layer == 0 and x.shape[-1] == first_width:
            return out.at[..., :first_width].add(x)
        if layer > 0 and x.shape == out.shape:
            return out + x
        return out

    def values(self, p: dict, x: jax.Array) -> jax.Array:
        f = self.features(x, self.atoms)
        one, two = f["ae_features"], f["ee_features"]
        for i, layer in enumerate(p["single"]):
            inp = self.aggregate(one, two)
            out = jnp.tanh(
                jnp.einsum("ei,eij->ej", inp, layer["kernel"][self.spin_index])
                + layer["bias"][self.spin_index]
            )
            one = self.residual(one, out, i, self.ground.model.hidden_dims_single[0])
            if i < len(p["pair"]):
                pair_layer = p["pair"][i]
                out = jnp.tanh(two @ pair_layer["kernel"] + pair_layer["bias"])
                two = self.residual(
                    two, out, i, self.ground.model.hidden_dims_double[0]
                )
        if self.ground.model.use_last_layer:
            one = self.aggregate(one, two)
        terms = p["heads"]["weight"]
        start = 0
        for n, head in zip(self.spins, p["heads"]["spin"], strict=True):
            if not n:
                continue
            radii = f["r_ae"][start : start + n]
            orbit = (
                jnp.einsum("ef,fkdp->ekdp", one[start : start + n], head["kernel"])
                + head["bias"]
            )
            env = jnp.sum(
                head["pi"]
                * jnp.exp(-radii[:, None, None, None, :] * jnp.exp(head["log_decay"])),
                axis=-1,
            )
            terms = terms * determinant((env * orbit).transpose(1, 2, 0, 3))
            start += n
        return terms.sum(-1) * jax.lax.stop_gradient(p["heads"]["gain"])

    def fields(self, p: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return self.action(lambda r: self.values(p, r), x)

    def ground_field(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        val, act = self.action(self.ground.amplitude, x)
        grad = jax.grad(self.ground.amplitude)(x).sum(0)
        return val, act, grad
