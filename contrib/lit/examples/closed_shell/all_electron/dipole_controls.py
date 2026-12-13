# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Learn zero-integral corrections from previous modes on fitting rows."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.divergence import divergences


def fit(gram: np.ndarray, moments: np.ndarray, ridge: float) -> np.ndarray:
    """Minimize row variance for the two normalized previous dipoles.

    Returns:
        Control coefficients for the signed transition matrix elements,
        oriented so that both old dipoles are positive.
    """
    mass = moments[0]
    norm = moments[1:3]
    scale = np.sqrt(mass * norm)
    d = moments[3:5] / scale
    derivative = np.vstack(
        (-d / (2 * mass), np.diag(-d / (2 * norm)), np.diag(1 / scale))
    )
    g = gram[:-5, :-5]
    # Standardize the divergences before adding the ridge.
    matrix = g + ridge * np.diag(np.diag(g))
    return np.linalg.solve(matrix, gram[:-5, -5:] @ derivative) * np.sign(d)


def held_corrections(grams: np.ndarray, sums: np.ndarray, ridge: float) -> np.ndarray:
    """Return four fit corrections with the evaluated scramble left out."""
    results = []
    for i in range(4):
        others = np.arange(4) != i
        coeff = fit(grams[others].sum(0), sums[others, -5:].mean(0), ridge)
        results.append(sums[i, :-5] @ coeff)
    return np.array(results)


def measure(tag: str, folder: Path, output: Path) -> None:
    """Fit on the first four groups and record independent integrated controls."""
    start = perf_counter()
    with np.load(DATA / f"{tag}_product.npz") as prev:
        center = float(prev["center"])
        seed = int(prev["seed"])
    grams = []
    sums = []
    digests = []
    ridge = 1e-5
    for i in range(12):
        with np.load(folder / f"{i}.npz") as raw:
            np.testing.assert_equal(raw["seed"], seed)
            np.testing.assert_equal(str(raw["tag"]), tag)
            np.testing.assert_equal(raw["stream"], 353 if i < 4 else 359)
            digests.append(str(raw["digest"]))
            x = raw["x"]
            atoms, charges = raw["atoms"], raw["charges"]
            v = raw["v"][:, :3].copy()
            gradient = raw["grad"][:, :, :3].copy()
        dipole = center - x[:, :, 2].sum(1)
        old = np.column_stack((v**2, (dipole * v[:, 0])[:, None] * v[:, 1:]))
        np.testing.assert_allclose(old[:, 0].sum(), 1.0, atol=1e-10)
        blocks = []
        gram = None
        for first in range(0, len(x), 4096):
            sl = slice(first, first + 4096)
            c = divergences(x[sl], atoms, charges, v[sl], gradient[sl], 2)
            b = np.column_stack((c, old[sl]))
            blocks.append(b.sum(0))
            if i < 4:
                m = b.T @ b
                gram = m if gram is None else gram + m
        sums.append(np.sum(blocks, 0))
        if i < 4:
            assert gram is not None
            grams.append(gram)
        if i == 3:
            training = np.asarray(grams)
            coeff = fit(training.sum(0), np.mean(sums, axis=0)[-5:], ridge)
            corrections = held_corrections(training, np.asarray(sums), ridge)
            print("correction", corrections.mean(0), flush=True)
        print(tag, i, perf_counter() - start, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        grams=training,
        corrections=corrections,
        sums=sums,
        digests=digests,
        coefficients=coeff,
        ridge=ridge,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.tag, args.input, args.output)
