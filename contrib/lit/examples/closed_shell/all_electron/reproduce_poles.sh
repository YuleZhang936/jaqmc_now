#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=$1
train=$2
selection=$3
readout=$4
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
export PYTHONPATH=src:contrib/lit/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    python "$d/pole_train.py" "$tag" --folder "$train/test/$tag" --cache "$train/fields/$tag" --output "$out/${tag}_pole_train.npz"
    python "$d/pole_solve.py" "$tag" select --root "$selection" --out "$out"
    python "$d/pole_solve.py" "$tag" fit --root "$readout" --out "$out"
    python "$d/mode_fields.py" "$tag" --pairs --pair-stream 761 --count 16384 --checkpoint "$d/checkpoints/$checkpoint" --span "$d/results/${tag}_span.npz" --output "$out/pairs/$tag"
    python "$d/resonant_fields.py" "$tag" --stream 761 --input "$out/pairs/$tag" --output "$out/fields/$tag"
    python "$d/drive_parent.py" "$tag" --input "$out" --stream 761 --output "$out/test/$tag"
    python "$d/pole_solve.py" "$tag" test --root "$out" --out "$out"
done
JAX_PLATFORMS=cpu python "$d/audit_poles.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_bound.py" --study pole --source "$out" --output "$out/pole.png"
