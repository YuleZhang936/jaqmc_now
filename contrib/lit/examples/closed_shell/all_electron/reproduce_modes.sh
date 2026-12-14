#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/mode_replay}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=src:contrib/lit/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    source="$d/checkpoints/$checkpoint"
    if [[ -n ${2-} ]]; then
        JAX_PLATFORMS=cpu python "$d/mode_span.py" "$tag" --input "$2/$tag" --output "$out/${tag}_span.npz"
    else
        cp "$d/results/${tag}_span.npz" "$out/"
    fi
    span="$out/${tag}_span.npz"
    train="$out/${tag}_trained.npz"
    models="$out/${tag}_modes.npz"
    python "$d/orbit_fields.py" "$tag" --checkpoint "$source" --out "$out/orbit/$tag"
    JAX_PLATFORMS=cpu python "$d/train_modes.py" "$tag" --orbit "$out/orbit/$tag" --output "$train"
    python "$d/mode_fields.py" "$tag" --checkpoint "$source" --span "$span" --output "$out/$tag"
    python "$d/mode_moments.py" --training "$train" --input "$out/$tag" --output "$out/grams/$tag"
    JAX_PLATFORMS=cpu python "$d/mode_solve.py" --span "$span" --training "$train" --input "$out/grams/$tag" --output "$models"
    python "$d/mode_fields.py" "$tag" --pairs --checkpoint "$source" --span "$span" --output "$out/pairs/$tag"
    JAX_PLATFORMS=cpu python "$d/mode_moments.py" --pairs --training "$train" --input "$out/pairs/$tag" --output "$out/paired_grams/$tag"
    JAX_PLATFORMS=cpu python "$d/project_modes.py" --span "$span" --models "$models" --input "$out/paired_grams/$tag" --output "$out/${tag}_projected.npz"
    python "$d/spectator_fit.py" "$tag" --output "$out/${tag}_spectator.npz"
    python "$d/spectator_fields.py" "$tag" --input "$out/$tag" --checkpoint "$source" --profile "$out/${tag}_spectator.npz" --output "$out/extra/$tag"
    JAX_PLATFORMS=cpu python "$d/spectator_solve.py" --input "$out/extra/$tag" --span "$span" --models "$models" --output "$out/${tag}_outgoing.npz"
    python "$d/confirm_modes.py" "$tag" --source "$out" --input "$out/pairs/$tag" --output "$out/${tag}_combined.npz"
done
JAX_PLATFORMS=cpu python "$d/audit_modes.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_modes.py" --source "$out" --output "$out/modes.png"
