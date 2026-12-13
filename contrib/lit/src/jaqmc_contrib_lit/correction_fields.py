# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Neural trial directions for residual corrections of a shared response."""

from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc.app.molecule.wavefunction.ferminet import FermiNetWavefunction
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.ion_relaxation import RelaxedFields, radial_readout
from jaqmc_contrib_lit.nes_packets import PacketNetwork
from jaqmc_contrib_lit.network import determinant


def _readout(
    model: FermiNetWavefunction, x: jax.Array, atoms: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    f = model.feature_layer(x, atoms)
    h, _ = model.backbone_layer(f["ae_features"], f["ee_features"])
    return h, model.orbital_layer(h), model.envelope_layer(f["ae_vec"], f["r_ae"])


def orbital_tangents(state: Ground, x: jax.Array, directions: jax.Array) -> jax.Array:
    """Return derivatives of the ionic amplitude with respect to orbital weights.

    Each output direction is shared by rows of a given spin. Every input
    neuron of the FermiNet projection remains independently adjustable.
    The determinant derivative is evaluated without dividing by the ion.
    """
    h, raw, envelope = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        state.model.apply(state.params, x, state.data.atoms, method=_readout),
    )
    grad = jax.grad(lambda a: determinant(a * envelope).sum())(raw)
    return (jnp.einsum("dij,rdij->ri", grad, directions) @ h).ravel()


class CorrectionFields:
    """Combine a frozen parent with orbital tangents and new correlated pairs."""

    def __init__(
        self, parent: RelaxedFields, seed: int, *, rank: int = 2, width: int = 256
    ) -> None:
        self.parent = parent
        net = parent.net
        rng = np.random.default_rng(seed)

        def directions(state: Ground) -> jax.Array:
            spins = state.system.electron_spins
            projections = rng.normal(size=(rank, state.model.ndets, 2, sum(spins)))
            return jnp.asarray(np.repeat(projections, spins, axis=2))

        self.core = directions(parent.core)
        self.cation = directions(parent.cation)
        self.layer = PacketNetwork(
            net.atoms,
            net.charges,
            net.spins,
            width,
            seed,
            environment=True,
            perimetric=True,
        )
        self.layer.scale = jnp.asarray(1.0)
        self.batch = jax.jit(jax.vmap(lambda x: net.action(self.values, x)))

    def values(self, x: jax.Array) -> jax.Array:
        """Return ground, source, retained parent and candidate functions."""
        p = self.parent
        pair = p.pair
        fa, fb = p.active_factors(x)
        core = jax.vmap(lambda r: orbital_tangents(p.core, r, self.core))(x[pair.rows])
        ion = jax.vmap(lambda r: orbital_tangents(p.cation, r, self.cation))(
            x[p.ion.rows]
        )
        da = (fa * pair.signs[:, None]).T @ core
        db = (fb * p.ion.signs[:, None]).T @ ion
        g = pair.signs * jax.vmap(p.core.amplitude)(x[pair.rows])
        active = self.layer.evaluate(x, g, p.axes)
        # Polarize the ion in the field of the active electrons. The
        # scalar and vector terms share the same exchange signs.
        r = x - self.layer.center
        field = r / (1 + (r * r).sum(1, keepdims=True)) ** 1.5
        alignment = (r[pair.rows].sum(1) * field[pair.active].sum(1)).sum(-1)
        polar = self.layer.evaluate(x, g * alignment, p.axes)
        return jnp.concatenate((p.values(x), da.ravel(), db.ravel(), active, polar))


class NeutralFields:
    """Scalar neural variations of a neutral state for ground-state refinement."""

    def __init__(self, parent: RelaxedFields, g: Ground, seed: int) -> None:
        self.parent = parent
        self.ground = g
        net = parent.net
        rng = np.random.default_rng(seed + 901)
        mix = rng.normal(size=(4, g.model.ndets, 2, net.ne))
        self.directions = jnp.asarray(np.repeat(mix, net.spins, axis=2))
        self.scalar = PacketNetwork(
            net.atoms,
            net.charges,
            net.spins,
            384,
            seed + 900,
            environment=True,
            perimetric=True,
        )
        self.scalar.scale = jnp.asarray(1.0)

    def values(self, x: jax.Array) -> jax.Array:
        """Return both neutral anchors, determinant, radial, orbital and pair terms."""
        g = self.ground
        parent = self.parent
        pair = parent.pair
        determinants = g.determinants(x)
        base = determinants.sum()
        ion = pair.signs * jax.vmap(parent.core.amplitude)(x[pair.rows])
        return jnp.concatenate(
            (
                jnp.stack((base, parent.net.ground.amplitude(x))),
                determinants,
                base * radial_readout(x, parent.net.atoms, parent.net.charges),
                orbital_tangents(g, x, self.directions),
                self.scalar.evaluate(x, ion),
            )
        )


def hidden_tangents(state: Ground, x: jax.Array) -> jax.Array:
    """Return derivatives of the signed amplitude for all FermiNet hidden biases."""
    params = state.params["params"]
    backbone = params["backbone_layer"]
    biases = {
        name: layer["bias"] for name, layer in backbone.items() if "bias" in layer
    }

    def amplitude(b: dict[str, jax.Array]) -> jax.Array:
        updated = {
            **backbone,
            **{name: {**backbone[name], "bias": value} for name, value in b.items()},
        }
        variables = {**state.params, "params": {**params, "backbone_layer": updated}}
        return replace(state, params=variables).amplitude(x)

    gradients = jax.grad(amplitude)(biases)
    return jnp.concatenate([gradients[name].ravel() for name in sorted(gradients)])


def hidden_response(parent: RelaxedFields, x: jax.Array) -> jax.Array:
    """Return hidden ionic variations contracted with the signed active amplitudes."""
    fa, fb = parent.active_factors(x)
    pair, ion = parent.pair, parent.ion
    a = jax.vmap(lambda r: hidden_tangents(parent.core, r))(x[pair.rows])
    b = jax.vmap(lambda r: hidden_tangents(parent.cation, r))(x[ion.rows])
    da = (fa * pair.signs[:, None]).T @ a
    db = (fb * ion.signs[:, None]).T @ b
    return jnp.concatenate((da.ravel(), db.ravel()))
