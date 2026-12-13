#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Start at the repository root with the archived parent results and checkpoints.
set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/product_replay}
export OPENBLAS_NUM_THREADS=1
mkdir -p "$out"
for tag in be be_repeat lih_polar lih_polar_repeat; do
    if [[ $tag == be* ]]; then
        checkpoint="$d/checkpoints/be_long"
    else
        checkpoint="$d/checkpoints/lih"
    fi
    python "$d/product_fields.py" "$tag" --checkpoint "$checkpoint" --out "$out/$tag"
    python "$d/train_product.py" --input "$out/$tag" --out "$out/${tag}_fit"
    python "$d/product_solve.py" --input "$out/${tag}_fit" --output "$out/${tag}_product.npz"
    python "$d/product_gauge.py" --input "$out/$tag" --prediction "$out/${tag}_product.npz" --output "$out/${tag}_gauge.npz"
    python "$d/product_source.py" --input "$out/$tag" --prediction "$out/${tag}_product.npz" --output "$out/${tag}_source_probe.npz"
    python "$d/product_cost.py" --input "$out/${tag}_fit" --output "$out/${tag}_cost.npz"
    if [[ $tag == be* ]]; then
        cp "$d/results/${tag}_neutral.npz" "$out/"
        python "$d/product_zero.py" "$tag" --source "$out" --checkpoint "$checkpoint" --output "$out/${tag}_zero.npz"
    fi
done
python "$d/audit_product.py" --source "$out" --plot "$out/product.png"
