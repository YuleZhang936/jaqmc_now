# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Paired frozen determinant spaces on a shared physical sampling mixture."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jaqmc_contrib_lit.frequency import projected_space
from jaqmc_contrib_lit.frequency_pools import restore
from jaqmc_contrib_lit.network import determinant
from jaqmc_contrib_lit.sampling import Density, batched, metropolis_kernel


def collect(run: Path, out: Path, nfit: int, nblind: int, seed: int) -> None:
    """Sample joint determinant and Hamiltonian fields at a frozen checkpoint.

    Raises:
        ValueError: Unsupported sample count or multiple selected dipole axes.
        FloatingPointError: Calibration failed to resolve a component.
    """
    if min(nfit, nblind) <= 0 or nfit % 8192 or nblind % 8192:
        raise ValueError(
            "Fit and blind sample counts must be positive multiples of 8192"
        )
    out.mkdir(parents=True, exist_ok=True)
    exp, step = restore(run, seed)
    bank = exp.bank
    (axis,) = exp.axes
    nets = exp.opt.functions
    nd = bank.ground.model.ndets

    def individual(p: dict, x: jax.Array) -> jax.Array:
        data = bank.ground.data.merge({"electrons": x})

        def one(params: dict) -> jax.Array:
            return determinant(bank.model.orbitals(params, data, precision="standard"))

        return jax.vmap(one)(p).reshape(nets * nd)

    values = jax.jit(jax.vmap(individual, in_axes=(None, 0)))

    def raw_fields(p: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return bank.action(lambda xx: individual(p, xx), x)

    fields = jax.jit(jax.vmap(raw_fields, in_axes=(None, 0)))
    initial = exp.guide.sample(exp.rng, 32768)
    weight = np.exp(-exp.guide.logpdf(initial) / 2)
    batch = exp.opt.batch_size
    gs = batched(bank.batched_ground, initial, batch)[0] * weight
    src = (exp.density.center - initial.sum(1))[:, axis] * gs
    ds = batched(values, initial, batch, exp.p)[0] * weight[:, None]
    norms = np.r_[np.mean(gs * gs), np.mean(src * src), np.mean(ds**2, axis=0)]
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise FloatingPointError("An unresolved determinant norm prevents calibration")
    scales = np.sqrt(norms[1] / norms[2:])
    b0, w0 = batched(bank.batched_fields, initial[:32], 32, exp.p)
    b1, w1 = batched(fields, initial[:32], 32, exp.p)
    for raw, aggregate in [(b1, b0), (w1, w0)]:
        np.testing.assert_allclose(
            raw.reshape(32, nets, nd).sum(2), aggregate, atol=1e-11, rtol=1e-9
        )

    def target(
        p: dict, center: jax.Array, norm: jax.Array, x: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        g = bank.batched_ground(x)
        s = (center - x.sum(1))[:, axis] * g
        d = values(p, x)
        logg = exp.guide._logpdf(x, jnp, jsp.special.logsumexp)
        components = jnp.column_stack(
            (
                jnp.log(0.15 / norm[0]) + 2 * jnp.log(abs(g)),
                jnp.log(0.15 / norm[1]) + 2 * jnp.log(abs(s)),
                jnp.log(0.65 / len(scales) / norm[2:]) + 2 * jnp.log(abs(d)),
                jnp.log(0.05) + logg,
            )
        )
        return jsp.special.logsumexp(components, axis=1), logg

    kernels = metropolis_kernel(target)
    density = Density(exp.density.center, norms)

    def pool(n: int) -> tuple[np.ndarray, float, float]:
        chain = exp.chain(exp.opt.eval_chains)
        rows = []
        g2 = 0
        s2 = 0
        s4 = 0
        for _ in range(n // 8192):
            x, logq = chain.draw(density, exp.guide, exp.p, kernels, 8192, exp.opt)
            weights = np.exp(-logq / 2)
            sv, sa, g = batched(
                lambda xx: bank.source_fields(xx, density.center), x, batch
            )
            d, h = batched(fields, x, batch, exp.p)
            w = np.column_stack((sa, h * scales)) * weights[:, None]
            v = np.column_stack((sv, d * scales)) * weights[:, None]
            rows.append(np.linalg.qr(np.column_stack((w, v)), mode="r"))
            g2 += ((g * weights) ** 2).sum()
            s2 += (v[:, 0] ** 2).sum()
            s4 += (v[:, 0] ** 4).sum()
        return np.linalg.qr(np.vstack(rows), mode="r"), g2, s2**2 / s4

    fits = [pool(nfit) for _ in range(2)]
    blinds = [pool(nblind) for _ in range(3)]
    print("Collected independent fit and blind fields", flush=True)
    np.savez(
        out / "split_fields.npz",
        fits=[r for r, _, _ in fits],
        fit_g2=[g for _, g, _ in fits],
        blind=[r for r, _, _ in blinds],
        blind_g2=[g for _, g, _ in blinds],
        source_ess=[e for _, _, e in fits + blinds],
        scales=scales,
        z=exp.z,
        step=step,
        nfit=nfit,
        nblind=nblind,
        seed=seed,
        networks=nets,
        determinants=nd,
    )


@jax.jit
def solve_residual(
    s: jax.Array,
    aa: jax.Array,
    ab: jax.Array,
    bb: jax.Array,
    asrc: jax.Array,
    bsrc: jax.Array,
) -> jax.Array:
    def one(u: jax.Array) -> jax.Array:
        gram = aa - u * ab - u.conj() * ab.T + abs(u) ** 2 * bb
        chol = jnp.linalg.cholesky(gram)
        return jsp.linalg.cho_solve((chol, True), asrc - u.conj() * bsrc)

    return jax.vmap(one)(s)


def compare(out: Path) -> None:
    """Measure nested determinant spaces on shared blind pools.

    Raises:
        FloatingPointError: The minimum-residual solve is singular.
    """
    start = perf_counter()

    with np.load(out / "split_fields.npz") as saved:
        fits = list(zip(saved["fits"], saved["fit_g2"], strict=True))
        blinds = list(zip(saved["blind"], saved["blind_g2"], strict=True))
        z, scales = saved["z"], saved["scales"]
        nets, nd = int(saved["networks"]), int(saved["determinants"])
    max_dim = 1 + nets * nd
    reports = []
    group_counts = sorted({count for count in (1, 4, nd) if nd % count == 0})
    for heads in group_counts:
        dim = 1 + heads * nets
        mix = np.zeros((1 + nets * nd, dim))
        mix[0, 0] = 1
        indices = np.arange(len(scales))
        mix[1 + indices, 1 + indices // (nd // heads)] = 1 / scales
        mix /= np.max(abs(mix), axis=0)
        for i, (r, ground) in enumerate(fits):
            hamiltonian_fields, basis_fields = np.hsplit(r, 2)
            v = basis_fields @ mix
            w = hamiltonian_fields @ mix
            for cutoff in (1e-8, 1e-6):
                model = projected_space(v, w, np.array([np.sqrt(ground)]), 1, cutoff)
                vectors = model.vectors
                dim_eff = vectors.shape[1]
                pv = v @ vectors / np.sqrt(ground)
                pw = w @ vectors / np.sqrt(ground)
                pivot = z.real.mean()
                a = pw - pivot * pv
                moments = [
                    jnp.asarray(m)
                    for m in (
                        a.T @ a,
                        a.T @ pv,
                        pv.T @ pv,
                        a.T @ v[:, 0] / np.sqrt(ground),
                        pv.T @ v[:, 0] / np.sqrt(ground),
                    )
                ]
                coords = []
                for shift in np.array_split(z - pivot, (len(z) + 15) // 16):
                    coords.extend(
                        np.asarray(solve_residual(jnp.asarray(shift), *moments))
                    )
                free = np.asarray(coords).T
                proj = model.amplitudes(z)[:, :, 0].T
                if not np.all(np.isfinite(free)):
                    raise FloatingPointError(
                        "Unresolved minimum-residual normal equations"
                    )
                norms = []
                rho = []
                widths = []
                for br, bg in blinds:
                    bw, bv = np.hsplit(br, 2)
                    b = bv @ mix @ vectors / np.sqrt(bg)
                    a = bw @ mix @ vectors / np.sqrt(bg)
                    src = bv[:, 0, None] / np.sqrt(bg)
                    widths.append(
                        np.linalg.norm(a - b * model.energy, axis=0)
                        / np.linalg.norm(b, axis=0)
                    )
                    cc = np.column_stack((free, proj))
                    x = b @ cc
                    residual = a @ cc - np.tile(z, 2) * x - src
                    norms.append((abs(x) ** 2).sum(0).reshape(2, len(z)))
                    rho.append(
                        ((abs(residual) ** 2).sum(0) / (src**2).sum()).reshape(
                            2, len(z)
                        )
                    )
                reports.append(
                    dict(
                        heads=heads,
                        fi=i,
                        cutoff=cutoff,
                        rank=dim_eff,
                        norm=norms,
                        rho2=rho,
                        energy=np.pad(
                            model.energy, (0, max_dim - dim_eff), constant_values=np.nan
                        ),
                        dipole2=np.pad(
                            model.dipoles[:, 0] ** 2,
                            (0, max_dim - dim_eff),
                            constant_values=np.nan,
                        ),
                        widths=np.pad(
                            np.mean(widths, axis=0),
                            (0, max_dim - dim_eff),
                            constant_values=np.nan,
                        ),
                    )
                )
                print(
                    heads,
                    i,
                    cutoff,
                    dim_eff,
                    "s=",
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    np.savez_compressed(
        out / "split.npz", z=z, **{k: [r[k] for r in reports] for k in reports[0]}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed single-axis He frequency run")
    parser.add_argument(
        "output", type=Path, help="Directory for sampled fields and spectra"
    )
    parser.add_argument("--fit-samples", type=int, default=262144)
    parser.add_argument("--blind-samples", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=41963)
    args = parser.parse_args()
    with jax.enable_x64():
        collect(args.run, args.output, args.fit_samples, args.blind_samples, args.seed)
        compare(args.output)
