# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frequency-independent column selection for frozen second derivatives."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.nes_sampling import NESFields, NESPool
from jaqmc_contrib_lit.sampling import batched


@partial(jax.jit, static_argnames=("count",))
def _pivots(
    protected: jax.Array, candidates: jax.Array, count: int
) -> tuple[jax.Array, jax.Array]:
    # Cache the normalized dictionary, never its square Gram matrix. Updating
    # squared distances requires just one pass over the dictionary per pivot.
    scores = jnp.sum(candidates**2, axis=0) - jnp.sum(
        (protected.T @ candidates) ** 2, axis=0
    )
    basis = jnp.pad(protected, ((0, 0), (0, count)))
    pivots = jnp.empty(count, dtype=jnp.int32)
    lengths = jnp.zeros(count, dtype=candidates.dtype)

    def select(i: int, carry: tuple) -> tuple:
        q, dist, order, norms = carry
        j = jnp.argmax(dist).astype(jnp.int32)
        v = candidates[:, j]
        for _ in range(2):
            v = v - q @ (q.T @ v)
        length = jnp.linalg.norm(v)
        vec = v / jnp.where(length > 0, length, 1)
        dist = (dist - (vec @ candidates) ** 2).at[j].set(-jnp.inf)
        return (
            q.at[:, protected.shape[1] + i].set(vec),
            dist,
            order.at[i].set(j),
            norms.at[i].set(length),
        )

    _, _, indices, residual = jax.lax.fori_loop(
        0, count, select, (basis, scores, pivots, lengths)
    )
    return indices, residual


def graph_pivots(
    graph: np.ndarray, sources: int, first: int, count: int, tolerance: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Select original columns after source-first rank-revealing graph QR.

    Args:
        graph: Stacked weighted values and actions in Hartree, normalized in place.
        sources: Number of leading source columns.
        first: Number of single replacements after the sources.
        count: Upper bound on the number of double replacements to select.
        tolerance: Absolute tolerance on normalized graph residuals.

    Returns:
        Offsets into the double replacements, pivot residuals and protected rank.

    Raises:
        ValueError: The graph is nonfinite or has no nonzero source.
    """
    norms = np.sqrt(np.einsum("ij,ij->j", graph, graph))
    if not np.isfinite(norms).all() or np.any(norms[:sources] == 0):
        raise ValueError("Invalid pilot graph or zero dipole source")
    graph /= np.where(norms > 0, norms, 1)
    start = sources + first
    q = np.empty((len(graph), 0))
    for group in (graph[:, :sources], graph[:, sources:start]):
        block = group - q @ (q.T @ group)
        ortho, r, _ = linalg.qr(block, mode="economic", pivoting=True)
        rank = np.count_nonzero(np.abs(r.diagonal()) > tolerance)
        q = np.column_stack((q, ortho[:, :rank]))
    count = min(count, len(graph) - q.shape[1], graph.shape[1] - start)
    if count <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0), q.shape[1]
    order, lengths = _pivots(jnp.asarray(q), jnp.asarray(graph[:, start:]), count)
    residual = np.asarray(lengths)
    size = int(np.flatnonzero(np.r_[residual <= tolerance, True])[0])
    return np.asarray(order)[:size], residual[:size], q.shape[1]


def screen_derivatives(pool: NESPool) -> dict:
    """Return a frozen nested ordering selected from batched pilot fields."""
    fields = pool.fields
    net = fields.net
    opt = net.opt
    indices = net.second_indices()
    n = opt.pilot_samples
    ns = len(fields.axes)
    first = fields.p["weight"].size
    x, logq = pool.positions(n)
    scale = np.exp(-logq / 2)
    graph = np.empty((2 * n, ns + first + len(indices)))
    # Generate on one sample tile at a time. Only V and W enter the graph,
    # and no fields from this pool are reused for integration or validation.
    all_fields = NESFields(
        net, fields.p, fields.root, tuple(np.asarray(fields.axes)), indices
    )

    def action(r: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, hv = net.action(all_fields.values, r)
        return v[1:], hv[1:] - fields.root.energy * v[1:]

    fn = jax.jit(jax.vmap(action))
    batch = min(pool.opt.batch_size, max(1, 2**21 // (graph.shape[1] * net.ne**2)))
    for offset in range(0, n, batch):
        end = min(n, offset + batch)
        v, w = batched(fn, x[offset:end], batch)
        graph[offset:end] = v * scale[offset:end, None]
        graph[n + offset : n + end] = w * scale[offset:end, None]
    order, residual, rank = graph_pivots(
        graph, ns, first, opt.second_order_columns[-1], opt.screen_tolerance
    )
    return dict(
        second_indices=indices[order],
        second_candidate_count=len(indices),
        graph_pivot_residual=residual,
        graph_protected_rank=rank,
        second_index_columns=["state", "determinant", "row_i", "row_j", "mu", "nu"],
    )
