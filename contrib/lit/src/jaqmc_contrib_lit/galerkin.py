# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Source-protected Galerkin projection, implicit derivative and tensor residual."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg


class UnresolvedRank(ValueError):
    """The sampled Gram matrix does not resolve the retained segment space."""


def source_space(
    values: np.ndarray, tol: float, chains: int | None = None
) -> np.ndarray:
    """Whiten physical sources first and rank-reveal the neural complement.

    Returns:
        A coefficient transformation whose columns span the retained space.

    Raises:
        UnresolvedRank: Sources or retained directions need more independent samples.
    """
    source, heads = values[:, :3], values[:, 3:]
    gram = source.T @ source
    e, u = np.linalg.eigh(gram)
    if e[0] <= e[-1] * np.finfo(float).eps * len(e) or not np.isfinite(e).all():
        raise UnresolvedRank(
            "Unresolved physical dipole source; enlarge the coefficient sample"
        )
    src = u / np.sqrt(e)
    cross = np.linalg.solve(gram, source.T @ heads)
    complement = heads - source @ cross
    scales = np.linalg.norm(complement, axis=0)
    if np.any(scales == 0):
        scales = np.where(scales > 0, scales, 1)
    _, sing, vh = np.linalg.svd(complement / scales, full_matrices=False)
    keep = sing**2 > tol * sing[0] ** 2
    if not np.any(keep):
        raise UnresolvedRank(
            "No independent neural directions; increase sampling or capacity"
        )
    rem = vh[keep].T / scales[:, None] / sing[keep]
    transform = np.block([[src, -cross @ rem], [np.zeros((heads.shape[1], 3)), rem]])
    if chains is not None:
        mass = (
            ((values @ transform) ** 2).reshape(chains, -1, transform.shape[1]).sum(1)
        )
        lower = mass.mean(0) - 1.96 * mass.std(0, ddof=1) / np.sqrt(chains)
        if np.any(lower <= 0):
            raise UnresolvedRank(
                "Retained overlap norm unresolved by independent chains"
            )
    return transform


def _ritz(s: jax.Array, h: jax.Array) -> tuple[jax.Array, jax.Array]:
    chol = jnp.linalg.cholesky(s)
    inv = jax.scipy.linalg.solve_triangular(chol, jnp.eye(len(s)), lower=True)
    e, w = jnp.linalg.eigh(inv @ h @ inv.T)
    return e, inv.T @ w


def _apply_resolvent(
    e: jax.Array, w: jax.Array, z: jax.Array, rhs: jax.Array
) -> jax.Array:
    return w @ ((w.T @ rhs) / (e[None, :, None] - z[:, None, None]))


@jax.custom_jvp
def coefficients(s: jax.Array, h: jax.Array, b: jax.Array, z: jax.Array) -> jax.Array:
    """Reuse one eigensystem for the grid, with derivative from the linear equation.

    Returns:
        Complex coefficients for every frequency and source.
    """
    e, w = _ritz(s, h)
    return _apply_resolvent(e, w, z, b)


@coefficients.defjvp
def _coefficients_jvp(
    primals: tuple[jax.Array, ...], tangents: tuple[jax.Array, ...]
) -> tuple[jax.Array, jax.Array]:
    s, h, b, z = primals
    ds, dh, db, dz = tangents
    e, w = _ritz(s, h)
    c = _apply_resolvent(e, w, z, b)
    correction = db - (dh - z[:, None, None] * ds) @ c + dz[:, None, None] * (s @ c)
    return c, _apply_resolvent(e, w, z, correction)


@jax.custom_jvp
def largest(a: jax.Array) -> jax.Array:
    """Largest Hermitian eigenvalue with the averaged subgradient at ties.

    Returns:
        One real maximum eigenvalue per matrix.
    """
    return jnp.linalg.eigvalsh(a)[..., -1]


@largest.defjvp
def _largest_jvp(
    primals: tuple[jax.Array, ...], tangents: tuple[jax.Array, ...]
) -> tuple[jax.Array, jax.Array]:
    (a,) = primals
    (da,) = tangents
    e, v = jnp.linalg.eigh(a)
    keep = (e[..., -1:] - e) <= 32 * jnp.finfo(e.dtype).eps * jnp.maximum(
        abs(e[..., -1:]), 1e-300
    )
    weights = keep / keep.sum(axis=-1, keepdims=True)
    proj = (v * weights[..., None, :]) @ adjoint(v)
    return e[..., -1], jnp.einsum("...ij,...ji->...", proj, da).real


def adjoint(a: jax.Array) -> jax.Array:
    return jnp.swapaxes(a.conj(), -1, -2)


def pencil[T: (np.ndarray, jax.Array)](v: T, a: T, t: T) -> tuple[T, T, T]:
    q = v @ t
    k = a @ t
    h = q.T @ k
    return q.T @ q, 0.5 * (h + h.T), q.T @ v[:, :3]


def loss(
    v: jax.Array,
    a: jax.Array,
    y: jax.Array,
    k: jax.Array,
    t: jax.Array,
    z: jax.Array,
    tau: jax.Array,
    final: bool,
) -> jax.Array:
    s, h, b = pencil(v, a, t)
    c = t @ coefficients(s, h, b, z)
    # Y=[HB,B]. Phi consists exactly of the first three B columns.
    eye = jnp.eye(c.shape[1], 3)
    stacked = jnp.column_stack((k, y))
    # Freeze a thin orthonormal basis for the current columns. At this
    # point d||Q.T Y V||² = d||Y V||², even when Y is rank deficient.
    q, _ = jnp.linalg.qr(jax.lax.stop_gradient(stacked), mode="reduced")
    r = (q.T @ stacked) @ jnp.concatenate((c, -z[:, None, None] * c - eye), axis=1)
    gram = adjoint(r) @ r
    g = y[:, :3].T @ y[:, :3]
    inv = jax.scipy.linalg.solve_triangular(
        jnp.linalg.cholesky(g), jnp.eye(3), lower=True
    )
    u = largest(inv @ gram @ inv.T)
    d = jnp.where(final, jnp.maximum(u / 1e-4, largest(gram) / tau), u / 0.01)
    return (d.mean() + d.max()) / 2


loss_gradient = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3)))


def equilibrate(v: np.ndarray, t: np.ndarray, tol: float) -> np.ndarray:
    columns = v @ t
    scale = np.linalg.norm(columns, axis=0)
    if not np.all(scale > 0):
        raise UnresolvedRank("Zero norm in the retained space")
    q = columns / scale
    eig = np.linalg.eigvalsh(q.T @ q)
    ratio = eig[0] / eig[-1]
    if not np.isfinite(ratio) or ratio <= max(
        tol * 1e-2, np.finfo(float).eps * len(eig)
    ):
        raise UnresolvedRank(f"Retained relative overlap eigenvalue {ratio:.3g}")
    return t / scale


def solve(
    v: np.ndarray, a: np.ndarray, t: np.ndarray, z: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = equilibrate(v, t, tol)
    s, h, b = pencil(v, a, t)
    e, w = linalg.eigh(h, s)
    c = t @ w @ ((w.T @ b) / (e[None, :, None] - z[:, None, None]))
    strength = w.T @ b
    norm = np.einsum(
        "mi,mj,fm->fij",
        strength,
        strength,
        1 / abs(e[None, :] - z[:, None]) ** 2,
        optimize=True,
    )
    return c, norm, e


def tensor_blocks(
    v: np.ndarray,
    a: np.ndarray,
    g2: np.ndarray,
    c: np.ndarray,
    z: np.ndarray,
    chains: int,
    maximum_blocks: int = 24,
) -> tuple[np.ndarray, ...]:
    """Contract positive residuals from thin QR factors per independent chain block.

    Returns:
        Unnormalized ground, source, residual, stationary and norm sums.
    """
    m = v.shape[1]
    eye = np.eye(m, 3)
    rv = np.concatenate((c, -z[:, None, None] * c - eye), axis=1)
    outputs = []
    for idx in np.array_split(np.arange(chains), min(chains, maximum_blocks)):
        per = len(v) // chains
        sl = slice(idx[0] * per, (idx[-1] + 1) * per)
        y = np.column_stack((a[sl], v[sl]))
        r = linalg.qr(y, mode="r", check_finite=True)[0][: 2 * m]
        field = r[:, m:] @ c
        src = r[:, m : m + 3]
        defect = r @ rv
        transform = src.T @ field - field.transpose(0, 2, 1) @ defect
        stat = (transform + transform.transpose(0, 2, 1)).imag / (
            2 * z.imag[:, None, None]
        )
        outputs.append(
            (
                g2[sl].sum(),
                src.T @ src,
                defect.conj().transpose(0, 2, 1) @ defect,
                stat,
                field.conj().transpose(0, 2, 1) @ field,
            )
        )
    return tuple(np.stack([b[i] for b in outputs]) for i in range(5))


def metrics(
    den: np.ndarray,
    g: np.ndarray,
    t: np.ndarray,
    stat: np.ndarray,
    norm: np.ndarray,
    *,
    eta: float,
) -> dict:
    den = np.asarray(den)
    g = g / den[..., None, None]
    t = t / den[..., None, None, None]
    stat = stat / den[..., None, None, None]
    norm = norm / den[..., None, None, None]
    inv = np.linalg.inv(np.linalg.cholesky(g))[..., None, :, :]
    u = np.linalg.eigvalsh(inv @ t @ inv.swapaxes(-1, -2))[..., -1]
    bound = np.linalg.eigvalsh(t)[..., -1] / eta**2
    least = np.linalg.eigvalsh(stat)[..., 0]
    ratio = np.full_like(least, np.inf)
    np.divide(bound, least * 0.02 / 1.02, out=ratio, where=least > 0)
    return dict(
        t=t,
        g=g,
        stationary=stat,
        norm=norm,
        worst=np.sqrt(np.maximum(u, 0)),
        bound=bound,
        least=least,
        score=np.maximum(u / 1e-4, ratio),
    )


def blind_metrics(
    blocks: tuple[np.ndarray, ...], eta: float, rng: np.random.Generator, repeats: int
) -> dict:
    out = metrics(*(b.sum(axis=0) for b in blocks), eta=eta)
    n = len(blocks[0])
    weights = rng.multinomial(n, np.ones(n) / n, size=repeats)
    scores, bounds, lower = [], [], []
    for w in weights:
        m = metrics(*(np.einsum("b,b...->...", w, b) for b in blocks), eta=eta)
        scores.append(m["score"])
        bounds.append(m["bound"])
        lower.append(m["least"])
    out["point_upper"] = np.quantile(scores, 0.95, axis=0, method="higher")
    out["global_upper"] = np.quantile(np.max(scores, axis=1), 0.95, method="higher")
    out["bound_upper"] = np.quantile(bounds, 0.95, axis=0, method="higher")
    out["least_lower"] = np.quantile(lower, 0.05, axis=0, method="lower")
    return out
