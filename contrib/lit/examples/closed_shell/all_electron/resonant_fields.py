# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Cache the previous solution on fresh angular pairs for the resonant study."""

import argparse
from pathlib import Path

import jax
from audit import DATA
from partition_fields import cache_pairs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--stream", type=int, default=541)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        cache_pairs(
            args.tag,
            DATA / f"{args.tag}_ion_modes.npz",
            [(args.stream, args.input)],
            args.output,
        )
