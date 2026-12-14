# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Resolution, sign and background checks for response wavefunctions."""

import numpy as np
import pytest
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.pole_response import extract_modes, replace_modes


def test_recover_weak_residue_and_replace_without_background_loss() -> None:
    """Resolve a signed weak pole under a strong tail and leave a cluster intact."""
    z = np.linspace(0.15, 0.35, 801) + 0.003j
    energy = np.array([0.19, 0.27003, 0.313, 0.314, 0.33])
    dipoles = np.array([[2.0], [-0.01], [0.013], [0.08], [0.0]])
    initial = Ritz(energy, np.eye(5), dipoles)
    rotation = np.eye(5)
    rotation[1, 1], rotation[4, 1] = 0.8, 0.6
    corrected = Ritz(energy, rotation, dipoles)
    smooth = np.arange(5)[:, None] * (1 + 2 * z + 3 * z**2)
    c = corrected.vectors @ corrected.amplitudes(z)[:, :, 0].T + smooth
    indices, resolved = extract_modes(initial, c, z)
    np.testing.assert_equal(indices, [0, 1])
    np.testing.assert_allclose(resolved.vectors, rotation[:, :2], atol=1e-12)
    np.testing.assert_allclose(resolved.dipoles, dipoles[:2])
    new = Ritz(energy[:2] + 0.001, np.eye(5)[:, :2], dipoles[:2] * 0.95)
    expected = Ritz(
        np.r_[new.energy, energy[2:]], np.eye(5), np.vstack((new.dipoles, dipoles[2:]))
    )
    np.testing.assert_allclose(
        replace_modes(c, z, resolved, new),
        smooth + expected.amplitudes(z)[:, :, 0].T,
        atol=1e-11,
    )


def test_unresolved_and_nonuniform_grids() -> None:
    """Reject a variable width or too few independent offsets in a local fit."""
    model = Ritz(np.array([0.2]), np.eye(1), np.ones((1, 1)))
    z = np.linspace(0.1, 0.3, 5) + 0.003j
    c = model.amplitudes(z)[:, :, 0].T
    with pytest.raises(ValueError, match="resolution"):
        extract_modes(model, c, z)
    z[1] += 0.001j
    with pytest.raises(ValueError, match="width"):
        extract_modes(model, c, z)
