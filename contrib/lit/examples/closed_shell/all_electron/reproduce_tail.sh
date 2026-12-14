#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/tail_replay}
previous=${2:-$out/previous}
ions=${3:-$out/ions}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
export PYTHONPATH=src:contrib/lit/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
for tag in be lih_polar be_repeat lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    prefix="$out/${tag}_tail"
    if [[ ! -f "$ions/$tag/19.npz" ]]; then
        JAX_PLATFORMS=cpu python "$d/scatter_ion.py" "$tag" --output "$ions/$tag"
    fi
    JAX_PLATFORMS=cpu python "$d/tail_ion.py" "$tag" --output "${prefix}_ion.npz"
    JAX_PLATFORMS=cpu python "$d/tail_align.py" "$tag" --source "$ions/$tag" --fit "${prefix}_ion.npz" --output "${prefix}_align.npz"
    JAX_PLATFORMS=cpu python "$d/tail_stress.py" "$tag" --fit "${prefix}_ion.npz" --output "${prefix}_stress.npz"
    for stream in 673 701; do
        root=$out
        if [[ $stream == 673 ]]; then root=$previous; fi
        if [[ ! -f "$root/fields/$tag/${stream}_7.npz" ]]; then
            python "$d/mode_fields.py" "$tag" --pairs --checkpoint "$d/checkpoints/$checkpoint" --span "$d/results/${tag}_span.npz" --pair-stream "$stream" --count 16384 --output "$root/pairs/$tag"
            python "$d/resonant_fields.py" "$tag" --stream "$stream" --input "$root/pairs/$tag" --output "$root/fields/$tag"
        fi
        if [[ ! -f "$root/test/$tag/parent.npz" ]]; then
            python "$d/drive_parent.py" "$tag" --input "$root" --stream "$stream" --output "$root/test/$tag"
        fi
    done
    python "$d/tail_fields.py" "$tag" --folder "$previous/test/$tag" --cache "$previous/fields/$tag" --source "$out" --output "$out/${tag}_train.npz"
    JAX_PLATFORMS=cpu python "$d/tail_solve.py" "$tag" --input "$out/${tag}_train.npz" --output "$prefix.npz"
    python "$d/tail_validate.py" "$tag" --folder "$out/test/$tag" --cache "$out/fields/$tag" --source "$out" --output "${prefix}_test.npz"
    python "$d/tail_relax.py" "$tag" --folder "$out/test/$tag" --cache "$out/fields/$tag" --source "$out" --output "${prefix}_relax.npz"
done
JAX_PLATFORMS=cpu python "$d/audit_tail.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_drive.py" --study tail --source "$out" --output "$out/tail.png"
