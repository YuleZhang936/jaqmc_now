#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/channel_replay}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
label=channels
options=()
if [[ ${2-} == --pairs ]]; then
    label=pairs
    options=(--pairs)
elif [[ ${2-} == --shells ]]; then
    label=shells
    options=(--shells)
    JAX_PLATFORMS=cpu python "$d/radial_limit.py" --output "$out/radial_limit.npz"
    for scale in 2 4; do
        JAX_PLATFORMS=cpu python "$d/radial_limit.py" --scale "$scale" --output "$out/radial_limit_$scale.npz"
    done
fi
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    fields=("${options[@]}")
    if [[ $label == shells ]]; then
        python -u "$d/core_fit.py" "$tag" --output "$out/${tag}_leg.npz"
        fields=(--leg "$out/${tag}_leg.npz")
    fi
    python -u "$d/channel_fields.py" "$tag" --checkpoint "$d/checkpoints/$checkpoint" --out "$out/$tag" "${fields[@]}"
    JAX_PLATFORMS=cpu python -u "$d/channel_solve.py" "$tag" --input "$out/$tag" --output "$out/${tag}_${label}.npz" "${options[@]}"
done
JAX_PLATFORMS=cpu python "$d/audit_channels.py" --source "$out" --out "$out" "${options[@]}"
if [[ $label == shells ]]; then
    JAX_PLATFORMS=cpu python "$d/absorption.py" --source "$out" --output "$out/be_features.csv"
    JAX_PLATFORMS=cpu python "$d/resolution.py" --source "$out" --output "$out/resolution.csv"
fi
