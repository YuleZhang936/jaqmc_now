#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/channel_replay}
label=channels
options=()
if [[ ${2-} == --pairs ]]; then
    label=pairs
    options=(--pairs)
fi
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    python -u "$d/channel_fields.py" "$tag" --checkpoint "$d/checkpoints/$checkpoint" --out "$out/$tag" "${options[@]}"
    JAX_PLATFORMS=cpu python -u "$d/channel_solve.py" "$tag" --input "$out/$tag" --output "$out/${tag}_${label}.npz" "${options[@]}"
done
JAX_PLATFORMS=cpu python "$d/audit_channels.py" --source "$out" --out "$out" "${options[@]}"
