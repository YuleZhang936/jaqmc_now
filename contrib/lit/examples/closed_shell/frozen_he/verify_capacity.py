# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Verify disjoint forced-pole intervals against the archived decimal spectra."""

import csv
import json
from fractions import Fraction as Q
from itertools import pairwise
from math import comb, factorial
from pathlib import Path


def positive_on_half_line(c: list[int]) -> bool:
    # Transform s in [0, infinity) to u=s/(1+s). Coefficients in the
    # Bernstein basis are c[k]/binom(n,k). The scale makes them integers.
    n = len(c) - 1
    b = [ck * (factorial(n) // comb(n, k)) for k, ck in enumerate(c)]

    def split(v: list[int], depth: int) -> bool:
        if min(v) >= 0:
            return True
        if depth > 60 or v[0] < 0 or v[-1] < 0:
            return False
        left, right = [], []
        for j in range(n + 1):
            left.append(v[0] << (n - j))
            right.append(v[-1] << (n - j))
            v = [a + b for a, b in pairwise(v)]
        return split(left, depth + 1) and split(right[::-1], depth + 1)

    return split(b, 0)


def times_quadratic(p: list[int], off: int, sign: int) -> list[int]:
    out = [0] * (len(p) + 2)
    for j, v in enumerate(p):
        out[j] += v * (off**2 + 144)
        out[j + 1] += v * 2 * sign * off
        out[j + 2] += v
    return out


def verify() -> None:
    here = Path(__file__).resolve().parent
    archive = here.parent / "frequency_he_10000.csv"
    eta = Q(3, 1000)
    with archive.open() as stream:
        rows = list(csv.DictReader(stream))
    bounds = []
    for j, row in enumerate(rows):
        y = Q(row["reference_Lz"])
        x = Q(row["omega_Ha"])
        nominal = Q(3, 4) + Q(j, 4000)
        # For every kernel and positive mixture the ratio between the two grid
        # values is at most (1 + |x - nominal| / eta)^2 in either direction.
        factor = (1 + abs(x - nominal) / eta) ** 2
        bounds.append((Q(98, 100) * y / factor, Q(102, 100) * y * factor))

    intervals = json.loads((here / "capacity" / "windows.json").read_text())
    previous = 0
    for left, right, ix, q in intervals:
        if not (
            previous <= left < right < len(rows)
            and len(ix) == len(q)
            and all(0 <= j < len(rows) for j in ix)
        ):
            raise ValueError("Invalid interval or coefficients")
        previous = right
        margin = sum(a * bounds[j][int(a < 0)] for a, j in zip(q, ix, strict=True))
        if margin <= 0:
            raise ValueError(
                "Tolerance box intersects the wrong side of the hyperplane"
            )
        for edge, sign in ((left, -1), (right, 1)):
            den, num = [1], [0]
            for j, a in zip(ix, q, strict=True):
                num = times_quadratic(num, edge - j, sign)
                for i, d in enumerate(den):
                    num[i] -= a * d
                den = times_quadratic(den, edge - j, sign)
            if num[-2:] != [0, 0] or not positive_on_half_line(num[:-2]):
                raise ValueError("Continuous outside-kernel sign test failed")
    print(
        f"Verified {len(intervals)} disjoint open intervals at 2% pointwise tolerance "
        f"on {len(rows)} frequencies."
    )

    check_upper_witnesses(here, rows, eta)


def check_upper_witnesses(here: Path, rows: list[dict[str, str]], eta: Q) -> None:
    # Upper witnesses use the deposited decimals. Rescale the constrained weights
    # rationally so their total is exactly 0.744, including roundoff in the CSV.
    for filename in ("ideal_52.csv", "ideal_52_mass.csv"):
        file = here / "capacity" / filename
        with file.open() as stream:
            poles = [
                (Q(row["energy_Ha"]), Q(row["weight"]))
                for row in csv.DictReader(stream)
            ]
        if min(w for _, w in poles) < 0:
            raise ValueError("Negative weight in upper witness")
        mass = sum(w for _, w in poles)
        scale = Q(744, 1000) / mass if "_mass" in file.stem else Q(1)
        err = Q(0)
        for row in rows:
            x, y = Q(row["omega_Ha"]), Q(row["reference_Lz"])
            val = sum(scale * w / ((x - e) ** 2 + eta**2) for e, w in poles if w)
            err = max(err, abs(val / y - 1))
        if err > Q(2, 100):
            raise ValueError("Pointwise tolerance exceeded")
        print(
            f"{file.name}: {sum(w > 0 for _, w in poles)} positive poles, "
            f"maximum relative error {float(100 * err):.6f}%, "
            f"total mass {float(mass * scale):.7f}"
        )


if __name__ == "__main__":
    verify()
