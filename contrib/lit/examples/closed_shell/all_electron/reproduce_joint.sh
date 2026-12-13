#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Run at the repository root after installing the LIT package and Matplotlib.
set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/joint_response}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1
for tag in be be_repeat lih_polar lih_polar_repeat; do
    if [[ $tag == be* ]]; then
        checkpoint="$d/checkpoints/be_long"
    else
        checkpoint="$d/checkpoints/lih"
    fi
    cp "$d/results/${tag}_growth.npz" "$out/"
    python "$d/neutral_fields.py" "$tag" --source "$out" --checkpoint "$checkpoint" --out "$out/${tag}_neutral"
    python "$d/refine_source.py" --input "$out/${tag}_neutral" --output "$out/${tag}_neutral.npz"
    python "$d/joint_fields.py" "$tag" --source "$out" --checkpoint "$checkpoint" --out "$out/$tag"
    python "$d/joint_response.py" --input "$out/$tag" --source "$out" --output "$out/${tag}_joint.npz"
    python "$d/joint_limits.py" --input "$out/$tag" --source "$out" --output "$out/${tag}_limits.npz"
    if [[ $tag == be* ]]; then
        python "$d/joint_regions.py" "$tag" --source "$out" --checkpoint "$checkpoint" --output "$out/${tag}_regions.npz"
    fi
done
python "$d/audit_joint.py" --source "$out" --plot "$out/joint.png"
