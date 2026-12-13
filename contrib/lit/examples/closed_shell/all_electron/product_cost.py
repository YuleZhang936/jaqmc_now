# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare the shared solve at two snapshot limits with direct factorization."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.band_fit import solve_band
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_fit import relax_response
from product_solve import equation, fit_controls


def compare(folder: Path, output: Path) -> None:
    """Repeat the same final fit with identical projected moment matrices."""
    out, models, raw = fit_controls(folder, DATA)
    model, cols = models["updated_dressed"]
    args = cols, out["grounds"][1], out["sources"][1], out["shifts"][1]
    fit = np.mean([equation(g, *args) for g in raw], axis=0)
    forms = ResponseForms.project(model.vectors, 1, *fit)
    for gram in (forms.overlap, forms.squared):
        gram[:] = (gram + gram.T) / 2
    z = out["omega"] + 1j * out["eta"]
    cutoff = z.real[-1]
    tag = str(out["tag"])
    print(tag, "direct", flush=True)
    start = perf_counter()
    direct = relax_response(model, forms, z, cutoff)[:, :, 0].T
    elapsed = perf_counter() - start
    data = dict(
        tag=tag, seed=out["seed"], omega=z.real, eta=z.imag[0], direct_seconds=elapsed
    )
    norm = np.sum(direct.conj() * (fit[0] @ direct), axis=0).real
    for limit in (64, 128):
        start = perf_counter()
        result = solve_band(model, forms, z, cutoff, limit=limit)
        duration = perf_counter() - start
        diff = result.coefficients - direct
        error = np.sqrt(np.sum(diff.conj() * (fit[0] @ diff), axis=0).real / norm)
        np.testing.assert_array_less(error, result.relative_bound + 2e-8)
        print(
            tag,
            limit,
            len(result.indices),
            len(result.direct),
            elapsed,
            duration,
            error.max(),
            flush=True,
        )
        data[f"seconds_{limit}"] = duration
        data[f"selected_{limit}"] = result.indices
        data[f"fallback_{limit}"] = result.direct
        data[f"bound_{limit}"] = result.relative_bound
        data[f"error_{limit}"] = error
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.input, args.output)
