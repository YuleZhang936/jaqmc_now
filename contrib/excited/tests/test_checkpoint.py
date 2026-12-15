# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""A bias-only readout is an analytic product of two 1s orbitals."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_excited.checkpoint import Ensemble


def test_checkpoint_physical_action(tmp_path: Path) -> None:
    path = tmp_path / "bias.npz"
    weights = np.zeros((1, 1, 2, 3))
    weights[..., 2] = 1.0
    params = {
        "params/single/0/0": np.zeros((20, 2)),
        "params/single/0/1": np.zeros(2),
        "params/weight": weights,
        "params/log_decay": np.full((1, 1, 2, 1), np.log(2.0)),
        "params/pi": np.ones((1, 1, 2, 1)),
    }
    np.savez(
        path,
        atoms=np.zeros((1, 3)),
        charges=[2.0],
        spins=[1, 1],
        states=1,
        layers=1,
        spin_penalty=3.0,
        allow_pickle=False,
        **params,
    )
    model = Ensemble(path)
    x = jnp.array([[0.5, 0.0, 0.0], [0.0, 1.0, 0.0]])
    amplitudes, action, derivative = model.fields(x)
    np.testing.assert_allclose(amplitudes, np.exp(-3), rtol=1e-6)
    np.testing.assert_allclose(action / amplitudes, -4 + 1 / np.sqrt(1.25), rtol=1e-6)
    np.testing.assert_allclose(derivative[:, 0] / amplitudes[0], [-2, -2, 0], atol=1e-6)
