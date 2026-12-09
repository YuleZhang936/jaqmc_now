# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from typing import TypedDict

import jax
from flax import linen as nn
from jax import numpy as jnp
from jax.typing import DTypeLike


class ComplexLogDetOutput(TypedDict):
    """Output of :class:`LogDet` for complex-valued orbital matrices.

    Attributes:
        logpsi: Log wavefunction value (complex scalar).
        sign_logdets: Signs (phases) of individual determinants.
        abs_logdets: Log absolute values of individual determinants.
    """

    logpsi: jnp.ndarray
    sign_logdets: jnp.ndarray
    abs_logdets: jnp.ndarray


class RealLogDetOutput(TypedDict):
    """Output of :class:`LogDet` for real-valued orbital matrices.

    Attributes:
        logpsi: Log absolute wavefunction value (real scalar).
        sign_logpsi: Sign of the wavefunction (+1 or -1).
        sign_logdets: Signs of individual determinants.
        abs_logdets: Log absolute values of individual determinants.
    """

    logpsi: jnp.ndarray
    sign_logpsi: jnp.ndarray
    sign_logdets: jnp.ndarray
    abs_logdets: jnp.ndarray


class LogDet(nn.Module):
    r"""Compute log-determinant sum from orbital matrices.

    Given an orbital tensor of shape ``(ndets, n, n)``, computes

    .. math::

        \log\psi = \log\!\sum_k \operatorname{sign}(\det M_k)\,
        \exp(\log|\det M_k|)

    using the logsumexp trick for numerical stability.

    Args:
        dtype: Factorization dtype for the determinants. ``None`` promotes half
            inputs to at least FP32 while preserving wider and complex dtypes.
            A concrete dtype caps the factorization precision and keeps complex
            inputs complex.
    """

    dtype: DTypeLike | None = None

    def __call__(self, xs: jnp.ndarray) -> RealLogDetOutput | ComplexLogDetOutput:
        """Compute the log-sum of determinants for orbital matrices.

        Args:
            xs: Orbital matrices of shape ``(ndets, n, n)``. Complex-valued
                inputs produce complex output; real-valued inputs produce a
                log-amplitude and sign.

        Returns:
            Structured log-determinant output containing the total ``logpsi``
            and per-determinant signs and log absolute values.
        """
        det_dtype = (
            jnp.result_type(xs.dtype, jnp.float32)
            if self.dtype is None
            else jnp.dtype(self.dtype)
        )
        if jnp.iscomplexobj(xs) and not jnp.issubdtype(det_dtype, jnp.complexfloating):
            det_dtype = jnp.dtype(
                jnp.complex64 if det_dtype == jnp.float32 else jnp.complex128
            )
        with jax.default_matmul_precision("float32"):
            matrices = xs.astype(det_dtype)
            # LU can overflow its reciprocal pivot when an entire row is tiny.
            # Only rescale rows in the underflow regime. Treating the scale as
            # constant in AD preserves the log determinant and its derivatives.
            magnitude = jax.lax.stop_gradient(jnp.max(jnp.abs(matrices), axis=-1))
            scale = jnp.where(
                (magnitude > 0) & (magnitude < jnp.sqrt(jnp.finfo(det_dtype).tiny)),
                magnitude,
                1,
            )
            zero = jnp.any(magnitude == 0, axis=-1)
            scaled = matrices / scale[..., None]
            nonsingular_rows = jnp.where(
                zero[..., None, None], jnp.eye(xs.shape[-1], dtype=det_dtype), scaled
            )
            signs, logdets = jnp.linalg.slogdet(nonsingular_rows)
            signs = jnp.where(zero, 0, signs)
            logdets = jnp.where(
                zero, -jnp.inf, logdets + jnp.sum(jnp.log(scale), axis=-1)
            )
        logmax = jnp.max(logdets)
        # At a common node every log determinant is -inf. Subtracting zero
        # leaves every exponential zero, including in the asymptotic tail.
        logmax = jnp.where(jnp.isneginf(logmax), 0, logmax)
        if jnp.iscomplexobj(xs):
            return ComplexLogDetOutput(
                logpsi=jnp.log(jnp.sum(signs * jnp.exp(logdets - logmax))) + logmax,
                sign_logdets=signs,
                abs_logdets=logdets,
            )
        signed_sum = jnp.sum(signs * jnp.exp(logdets - logmax))
        return RealLogDetOutput(
            sign_logpsi=jnp.sign(signed_sum),
            logpsi=jnp.log(jnp.abs(signed_sum)) + logmax,
            sign_logdets=signs,
            abs_logdets=logdets,
        )
