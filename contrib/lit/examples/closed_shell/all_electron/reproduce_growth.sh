#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Run at the repository root with the archived parents and checkpoints.
set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/residual_growth}
export OPENBLAS_NUM_THREADS=1
for tag in be be_repeat lih_polar lih_polar_repeat; do
    python "$d/growth_fields.py" "$tag" --out "$out/$tag"
    python "$d/grow_response.py" --input "$out/$tag" --output "$out/${tag}_growth.npz"
    python "$d/growth_controls.py" --input "$out/$tag" --source "$out" --output "$out/${tag}_controls.npz"
done
for tag in be be_repeat; do
    python "$d/transition_check.py" "$tag" --source "$out" --output "$out/${tag}_transition.npz"
    python "$d/switch_source.py" "$tag" --source "$out" --checkpoint "$d/checkpoints/be_long" --output "$out/${tag}_switch.npz"
    python "$d/neutral_fields.py" "$tag" --source "$out" --out "$out/${tag}_neutral"
    python "$d/refine_source.py" --input "$out/${tag}_neutral" --output "$out/${tag}_neutral.npz"
done
python "$d/audit_growth.py" --source "$out" --plot "$out/growth.png"
