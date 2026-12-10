# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Out-of-sample Ritz defects, stationary spectra and minimum-residual diagnostics."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from jaqmc_contrib_lit.orbital import OrbitalPools, Ritz


@dataclass
class Projection:
    value: np.ndarray
    action: np.ndarray
    source: np.ndarray
    ground: np.ndarray
    ground_action: np.ndarray


def project(
    pools: OrbitalPools, sample: tuple[np.ndarray, np.ndarray], models: list[Ritz]
) -> list[Projection]:
    """Stream raw derivatives once, retaining only projections needed for validation.

    Returns:
        Real weighted Ritz fields on identical configurations for all models.
    """
    n = len(sample[0])
    source = np.empty((n, 3))
    ground = np.empty(n)
    hg = np.empty(n)
    projections = [
        Projection(
            np.empty((n, len(m.energy))),
            np.empty((n, len(m.energy))),
            source,
            ground,
            hg,
        )
        for m in models
    ]
    vecs = [jnp.asarray(m.vectors) for m in models]
    start = 0
    for v, a in pools.blocks(sample):
        sl = slice(start, start + len(v))
        source[sl] = v[:, :3]
        ds = slice(3, 3 + pools.basis.ndet)
        ground[sl] = v[:, ds].sum(1)
        hg[sl] = a[:, ds].sum(1)
        for proj, vec in zip(projections, vecs, strict=True):
            proj.value[sl] = v @ vec
            proj.action[sl] = a @ vec
        start += len(v)
    return projections


@jax.jit
def _contractions(
    v: jax.Array, a: jax.Array, source: jax.Array, c: jax.Array, z: jax.Array
) -> tuple[jax.Array, ...]:
    # Direct batched residuals preserve positivity at every frequency.
    coeff = c.transpose(1, 0, 2).reshape(v.shape[1], -1)
    x = (v @ coeff).reshape(len(v), len(z), 3)
    r = (a @ coeff).reshape(x.shape) - z[None, :, None] * x - source[:, None, :]

    def gram(left: jax.Array, right: jax.Array) -> jax.Array:
        return jnp.einsum("bfi,bfj->fij", left, right)

    f = jnp.einsum("bi,bfj->fij", source, x) - gram(x, r)
    stat = (f + f.swapaxes(-1, -2)).imag / (2 * z.imag[:, None, None])
    return gram(r.conj(), r), stat, gram(x.conj(), x)


def evaluate(
    p: Projection, model: Ritz, z: np.ndarray, chains: int
) -> tuple[tuple[np.ndarray, ...], dict]:
    """Evaluate the two spectra, strong residual and normalized Ritz diagnostics.

    Returns:
        Chain-block sufficient statistics and independent root measurements.
    """
    blocks = []
    diagnostics = []
    for rows in np.array_split(np.arange(chains), min(8, chains)):
        per = len(p.ground) // chains
        sl = slice(rows[0] * per, (rows[-1] + 1) * per)
        v, a, src, g = p.value[sl], p.action[sl], p.source[sl], p.ground[sl]
        vt, at, st = map(jnp.asarray, (v, a, src))
        norm2 = np.asarray((vt * vt).sum(0))
        diag = np.stack(
            (
                norm2,
                np.asarray((vt * at).sum(0)),
                np.asarray(((at - vt * model.energy) ** 2).sum(0)),
                np.asarray(g @ vt),
            )
        )
        diagnostics.append(diag)
        pieces = [
            _contractions(
                vt,
                at,
                st,
                jnp.asarray(model.amplitudes(z[i : i + 16])),
                jnp.asarray(z[i : i + 16]),
            )
            for i in range(0, len(z), 16)
        ]
        t, stat, norm = (np.concatenate(items) for items in zip(*pieces, strict=True))
        blocks.append((g @ g, src.T @ src, t, stat, norm))
    dd = np.stack(diagnostics)
    n, h, defect, overlap = dd.sum(0)
    den = p.ground @ p.ground
    weights = np.column_stack((p.ground, p.source)) ** 2
    normalized = weights / weights.sum(0)
    return tuple(np.stack(items) for items in zip(*blocks, strict=True)), dict(
        importance_ess=1 / np.sum(normalized**2, axis=0),
        max_weight_fraction=normalized.max(0),
        chain_weight_fraction=normalized.reshape(chains, -1, 4).sum(1),
        root_direct_energy=h / n,
        root_defect=np.sqrt(defect / n),
        root_ground_overlap=overlap**2 / (den * n),
        ground_energy_mse=p.ground_action @ p.ground_action / den,
    )


def peak_clusters(model: Ritz, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Locate interior trace-spectrum maxima and sum dipole strengths within one width.

    Returns:
        Up to three centers ordered by height and their cluster strength matrices.
    """
    w = z.real
    y = model.norm(z).trace(axis1=1, axis2=2)
    peak = find_peaks(y)[0]
    peak = peak[np.argsort(y[peak])[::-1]][:3]
    weight = (model.dipoles**2).sum(1)
    eta = z.imag[0]
    centers = []
    strengths = []
    for i in peak:

        def fun(x: float) -> float:
            return float(-np.sum(weight / ((x - model.energy) ** 2 + eta**2)))

        loc = minimize_scalar(
            fun, method="bounded", bounds=(w[i - 1], w[i + 1]), options={"xatol": 1e-12}
        ).x
        centers.append(loc)
        d = model.dipoles[abs(model.energy - loc) <= eta]
        strengths.append(d.T @ d)
    return np.array(centers), np.asarray(strengths).reshape(-1, 3, 3)


@jax.jit
def _factor(data: np.ndarray | jax.Array) -> jax.Array:
    # The raw LAPACK representation avoids forming the orthogonal matrix.
    reflectors, _ = jnp.linalg.qr(jnp.asarray(data), mode="raw")
    return jnp.triu(reflectors.T[: min(data.shape)])


def _sample_qr(p: Projection, sl: slice) -> jax.Array:
    v, a, src = p.value[sl], p.action[sl], p.source[sl]
    r = None
    height = min(4096, max(2048, 2 * v.shape[1] + 3))
    for i in range(0, len(v), height):
        y = jnp.asarray(
            np.column_stack((a[i : i + height], v[i : i + height], src[i : i + height]))
        )
        r = _factor(y if r is None else jnp.vstack((r, y)))
        r.block_until_ready()
    if r is None:
        raise ValueError("Empty residual diagnostic pool")
    return r


def minres_checks(
    p: Projection,
    model: Ritz,
    z: np.ndarray,
    worst: np.ndarray,
    chains: int,
    extra_indices: tuple[int, ...] = (),
) -> dict:
    """Use disjoint development chains to fit and test minimum-residual coefficients.

    Returns:
        Frequencies, spectra and residuals for both coefficient choices.
    """
    y = model.norm(z).trace(axis1=1, axis2=2)
    peaks = find_peaks(y)[0]
    ids = np.unique(
        np.r_[
            np.linspace(0, len(z) - 1, min(9, len(z))).round().astype(int),
            peaks[np.argsort(y[peaks])[-3:]],
            np.argsort(worst)[-3:],
            np.asarray(extra_indices, dtype=int),
        ]
    )
    half = (chains // 2) * (len(p.ground) // chains)
    train = _sample_qr(p, slice(None, half))
    test_v, test_a, rhs = p.value[half:], p.action[half:], p.source[half:]
    rank = len(model.energy)
    keys = [
        "minres_coefficients",
        "minres_train_rho",
        "galerkin_train_rho",
        "pythagoras_relative_error",
        "minres_holdout_rho",
        "galerkin_holdout_rho",
        "minres_holdout_stationary",
        "galerkin_holdout_stationary",
    ]
    result: dict[str, list] = {key: [] for key in keys}
    for index in ids:
        freq = z[index]
        k = train[:, :rank] - freq * train[:, rank : 2 * rank]
        f = train[:, 2 * rank :]
        # Simultaneously triangularize design and RHS; never form K^H K.
        r = np.asarray(_factor(jnp.column_stack((k, f))))
        upper = r[:rank, :rank]
        if (
            len(r) < rank
            or np.min(abs(np.diag(upper)))
            <= np.linalg.norm(upper, np.inf) * np.finfo(float).eps
        ):
            c = linalg.lstsq(np.asarray(k), np.asarray(f), lapack_driver="gelsd")[0]
        else:
            c = linalg.solve_triangular(upper, r[:rank, rank:])
        cg = model.amplitudes(np.array([freq]))[0]
        result["minres_coefficients"].append(c)
        rg, rs = np.asarray(k @ cg - f), np.asarray(k @ c - f)
        delta = rg - rs
        tg, ts = rg.conj().T @ rg, rs.conj().T @ rs
        err = np.linalg.norm(tg - ts - delta.conj().T @ delta) / max(
            np.linalg.norm(tg), np.finfo(float).tiny
        )
        src = np.asarray(f)

        def rho(t: np.ndarray, source: np.ndarray) -> float:
            return float(np.sqrt(max(0, linalg.eigvalsh(t, source.T @ source)[-1])))

        result["minres_train_rho"].append(rho(ts, src))
        result["galerkin_train_rho"].append(rho(tg, src))
        result["pythagoras_relative_error"].append(err)
        for name, coeff in [("minres", c), ("galerkin", cg)]:
            x = test_v @ coeff.real + 1j * (test_v @ coeff.imag)
            defect = test_a @ coeff.real + 1j * (test_a @ coeff.imag) - freq * x - rhs
            val = rhs.T @ x - x.T @ defect
            result[name + "_holdout_rho"].append(rho(defect.conj().T @ defect, rhs))
            result[name + "_holdout_stationary"].append(
                (val + val.T).imag
                / (2 * freq.imag * (p.ground[half:] @ p.ground[half:]))
            )
    return {"minres_indices": ids, **{k: np.asarray(val) for k, val in result.items()}}


def root_energy_checks(
    pools: OrbitalPools,
    sample: tuple[np.ndarray, np.ndarray],
    model: Ritz,
    z: np.ndarray,
    p: Projection,
) -> dict:
    """Cross-check low roots and leading bright directions by integration by parts.

    Returns:
        Selected Ritz indices, both energies and paired chain-block errors.
    """
    centers, _ = peak_clusters(model, z)
    selected = list(range(min(2, len(model.energy))))
    for loc in centers:
        nearby = np.abs(model.energy - loc) <= z.imag[0]
        if nearby.any():
            selected.append(
                int(np.argmax(np.where(nearby, (model.dipoles**2).sum(1), -1)))
            )
    ids = np.unique(selected)
    vectors = jnp.asarray(model.vectors[:, ids])
    x, w = sample
    kernel = jax.jit(jax.vmap(pools.basis.ibp, in_axes=(0, None, None)))
    ibp = np.concatenate(
        [
            np.asarray(
                kernel(x[i : i + pools.opt.batch_size], pools.density.center, vectors)
            )
            * w[i : i + pools.opt.batch_size, None] ** 2
            for i in range(0, len(x), pools.opt.batch_size)
        ]
    )
    val = p.value[:, ids]
    norm = (val**2).sum(0)
    direct = val * p.action[:, ids]
    chunks = np.array_split(np.arange(pools.opt.chains), min(16, pools.opt.chains))
    per = len(x) // pools.opt.chains
    diff = (ibp - direct).sum(0)
    jack = []
    for group in chunks:
        sl = slice(group[0] * per, (group[-1] + 1) * per)
        jack.append(
            (diff - (ibp[sl] - direct[sl]).sum(0)) / (norm - (val[sl] ** 2).sum(0))
        )
    return dict(
        ibp_root_indices=ids,
        ibp_energy=ibp.sum(0) / norm,
        ibp_direct_energy=direct.sum(0) / norm,
        ibp_difference_se=np.std(jack, axis=0) * np.sqrt(len(jack) - 1),
    )
