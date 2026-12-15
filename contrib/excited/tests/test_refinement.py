# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent residual and normalization checks for nonlinear optimization."""

import numpy as np
from jaqmc_contrib_excited.refinement import refine
from jaqmc_contrib_excited.singlet import Hidden, integrate, validate
from jaqmc_contrib_excited.subspace import diagonalize


def test_nonlinear_step_reduces_physical_residuals() -> None:
    hidden = Hidden.initialize(2.0, 8, seed=132, radial=3)
    pilot = integrate(hidden, 14)
    g = diagonalize(pilot.sg, pilot.hg, lowest=1)
    p = diagonalize(pilot.sp, pilot.hp, lowest=2)
    ground, gs = refine(hidden, g.vectors, g.energies, "s", seed=19, steps=4, order=12)
    excited, ps = refine(hidden, p.vectors, p.energies, "p", seed=19, steps=4, order=12)
    for history in (gs, ps):
        assert np.all(np.diff(history) <= 1.0e-12)
        assert history[-1] < history[0]
    weights = (g.vectors, p.vectors)
    before = validate(integrate(hidden, 17, weights), g.energies[0], p.energies)
    after = validate(
        integrate(excited, 17, weights, ground_model=ground), g.energies[0], p.energies
    )
    assert after.ground_residual < before.ground_residual
    assert np.linalg.norm(after.residuals) < np.linalg.norm(before.residuals)
    np.testing.assert_array_equal(excited.frequency, hidden.frequency)
