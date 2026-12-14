# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Vary the width on frozen poles to test the resolution of the outer channels."""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from absorption import oscillator_density
from audit import DATA
from audit_local import TAGS


def sensitivity(folder: Path, tag: str) -> list[dict[str, Any]]:
    """Return the change in oscillator density on adding and screening outer shells."""
    rows = []
    with (
        np.load(folder / f"{tag}_shells.npz") as d,
        np.load(DATA / f"{tag}.npz") as base,
    ):
        end = d["omega"][-1]
        # Resolve each physical width on a 0.1 mHa mesh, matching both ends.
        x = end + np.arange(-1500, 301) * 0.0001
        for eta in float(d["eta"]) / np.array([1.0, 2.0, 4.0]):
            previous = None
            for key in ("relaxed", "outer", "unscreened", "paired"):
                y = oscillator_density(d, key, x, eta)
                if previous is not None:
                    for name, mask in (
                        ("above", (x > float(base["ion_threshold"])) & (x <= end)),
                        ("prediction", x > end),
                    ):
                        delta = y[mask] - previous[mask]
                        rows.append(
                            dict(
                                tag=tag,
                                eta=eta,
                                method=key,
                                region=name,
                                points=mask.sum(),
                                change_pct=100
                                * np.linalg.norm(delta)
                                / np.linalg.norm(previous[mask]),
                                maximum_ha=x[mask][np.argmax(y[mask])],
                                height=y[mask].max(),
                            )
                        )
                previous = y
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for tag in TAGS for row in sensitivity(args.source, tag)]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
