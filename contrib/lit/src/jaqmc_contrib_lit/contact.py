# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Short-range electron contact layer for antisymmetrized ionic products."""

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc.app.molecule.wavefunction.ferminet import FermiNetWavefunction
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.network import determinant


def displacement(r: jax.Array, cutoff: float) -> jax.Array:
    """Return the compact shift making r plus the shift flat at contact."""
    return (cutoff / 3) * jnp.maximum(1 - r / cutoff, 0) ** 3


def contact_factor(x: jax.Array, up: int, cutoff: float) -> jax.Array:
    """Return the nuclear-charge independent Jastrow for all electron pairs."""
    i, j = np.tril_indices(len(x), -1)
    r = jnp.linalg.norm(x[i] - x[j], axis=-1)
    slopes = jnp.asarray(np.where((i < up) == (j < up), 0.25, 0.5))
    return jnp.exp(-slopes @ displacement(r, cutoff))


def _smooth_orbitals(
    model: FermiNetWavefunction, x: jax.Array, atoms: jax.Array, cutoff: float
) -> jax.Array:
    features = model.feature_layer(x, atoms)
    ee = features["ee_features"]
    r = ee[..., 0]
    shift = displacement(r, cutoff) * (1 - jnp.eye(len(x)))
    fixed = ee.at[..., 0].add(shift)
    h, _ = model.backbone_layer(features["ae_features"], fixed)
    return model.orbital_layer(h) * model.envelope_layer(
        features["ae_vec"], features["r_ae"]
    )


def spectator_values(
    ion: Ground, x: jax.Array, rows: jax.Array, up: int, cutoff: float
) -> jax.Array:
    """Return ion amplitudes with one common contact factor on the parent."""
    if not cutoff:
        return jax.vmap(ion.amplitude)(x[rows])

    def smooth(y: jax.Array) -> jax.Array:
        orbitals = cast(
            jax.Array,
            ion.model.apply(
                ion.params, y, ion.data.atoms, cutoff, method=_smooth_orbitals
            ),
        )
        return determinant(orbitals).sum()

    return jax.vmap(smooth)(x[rows]) * contact_factor(x, up, cutoff)
