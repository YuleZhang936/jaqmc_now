#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/drive_replay}
old=${2:-$out/previous}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
export PYTHONPATH=src:contrib/lit/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
for tag in be lih_polar be_repeat lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    base=("$tag" --pairs --checkpoint "$d/checkpoints/$checkpoint" --span "$d/results/${tag}_span.npz")
    train="$out/train/$tag"
    test="$out/test/$tag"
    params="$out/${tag}_drive_train.npz"
    model="$out/${tag}_drive.npz"
    if [[ ! -f "$old/fields/$tag/631_7.npz" ]]; then
        python "$d/mode_fields.py" "${base[@]}" --pair-stream 631 --count 16384 --output "$old/pairs/$tag"
        python "$d/resonant_fields.py" "$tag" --stream 631 --input "$old/pairs/$tag" --output "$old/fields/$tag"
    fi
    JAX_PLATFORMS=cpu python "$d/drive_parent.py" "$tag" --input "$old" --stream 631 --output "$train"
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python "$d/drive_train.py" "$tag" --input "$train" --output "$params"
    JAX_PLATFORMS=cpu python "$d/drive_grams.py" "$tag" --input "$train" --trained "$params" --output "$out/grams/$tag"
    JAX_PLATFORMS=cpu python "$d/drive_solve.py" "$tag" --input "$train" --grams "$out/grams/$tag" --output "$model"
    python "$d/mode_fields.py" "${base[@]}" --pair-stream 673 --count 16384 --output "$out/pairs/$tag"
    python "$d/resonant_fields.py" "$tag" --stream 673 --input "$out/pairs/$tag" --output "$out/fields/$tag"
    python "$d/drive_parent.py" "$tag" --input "$out" --stream 673 --output "$test"
    python "$d/drive_validate.py" "$tag" --input "$test" --fit "$model" --output "$out/${tag}_drive_test.npz"
    python "$d/mode_fields.py" "${base[@]}" --pair-stream 571 --count 16384 --output "$out/other/pairs/$tag"
    python "$d/resonant_fields.py" "$tag" --stream 571 --input "$out/other/pairs/$tag" --output "$out/other/fields/$tag"
    python "$d/drive_parent.py" "$tag" --input "$out/other" --stream 571 --output "$out/readout/$tag"
    second="$out/${tag}_drive_read.npz"
    python "$d/drive_readout.py" "$tag" --input "$out/readout/$tag" --fit "$model" --output "$second"
    python "$d/drive_validate.py" "$tag" --input "$test" --fit "$model" --readout "$second" --output "$out/${tag}_drive_read_test.npz"
done
JAX_PLATFORMS=cpu python "$d/audit_drive.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/audit_drive.py" --readout --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_drive.py" --source "$out" --output "$out/drive.png"
