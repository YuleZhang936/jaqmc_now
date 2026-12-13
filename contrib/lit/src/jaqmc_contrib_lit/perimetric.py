# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Correlated pair envelopes on three nonnegative triangle coordinates."""

import numpy as np
from scipy.stats import qmc


def pair_rates(width: int, seed: int, *, scalar: bool) -> np.ndarray:
    """Return initial inverse lengths for compact, tight and diffuse pairs.

    The last set of diffuse units factors into a one-electron tail and a
    compact spectator. Nearby nonseparable units allow the spectator to relax.
    All scales refer to the packet layer's length unit.
    """
    draws = qmc.Sobol(4, scramble=True, seed=seed)
    a, b, c, channel = draws.random_base2((width - 1).bit_length())[:width].T
    if scalar:
        u, v, w = 0.72 * 6**a, 0.8 * 5**b, 2 * 3**c
    else:
        u, v, w = 0.18 * 20**a, 0.8 * 4**b, 1.3 * 3.5**c
        tail = channel > 0.7
        u[tail] = 0.09 * 10 ** a[tail]
        v[tail] = 1.5 + b[tail]
        w[tail] = u[tail] + v[tail] + 1.2 * (c[tail] - 0.5)
        product = channel >= 0.96
        u[product] = 0.09 * 8 ** a[product]
        v[product] = 2.0
        w[product] = u[product] + v[product]
    tight = channel < (0.22 if scalar else 0.18)
    for rate, unit in ((u, a), (v, b), (w, c)):
        rate[tight] *= 1 + 8 * unit[tight] ** 2
    return np.column_stack((u, v, w))
