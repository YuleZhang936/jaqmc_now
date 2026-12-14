#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/balance_replay}
selection=${2:-$out/selection}
readout=${3:-$out/readout}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
export PYTHONPATH=src:contrib/lit/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
for tag in be lih_polar be_repeat lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    prefix="$out/${tag}_balance"
    for stream in 701 673 727; do
        root=$out
        if [[ $stream == 701 ]]; then root=$selection; fi
        if [[ $stream == 673 ]]; then root=$readout; fi
        if [[ ! -f "$root/fields/$tag/${stream}_7.npz" ]]; then
            python "$d/mode_fields.py" "$tag" --pairs --checkpoint "$d/checkpoints/$checkpoint" --span "$d/results/${tag}_span.npz" --pair-stream "$stream" --count 16384 --output "$root/pairs/$tag"
            python "$d/resonant_fields.py" "$tag" --stream "$stream" --input "$root/pairs/$tag" --output "$root/fields/$tag"
        fi
        if [[ ! -f "$root/test/$tag/parent.npz" ]]; then
            python "$d/drive_parent.py" "$tag" --input "$root" --stream "$stream" --output "$root/test/$tag"
        fi
    done
    python "$d/balance_fields.py" "$tag" --folder "$selection/test/$tag" --cache "$selection/fields/$tag" --output "$out/${tag}_train.npz"
    JAX_PLATFORMS=cpu python "$d/balance_solve.py" "$tag" --input "$out/${tag}_train.npz" --output "${prefix}_select.npz"
    python "$d/balance_refit.py" "$tag" --folder "$readout/test/$tag" --cache "$readout/fields/$tag" --fit "${prefix}_select.npz" --output "$prefix.npz"
    python "$d/balance_validate.py" "$tag" --folder "$out/test/$tag" --cache "$out/fields/$tag" --fit "$prefix.npz" --output "${prefix}_test.npz"
    python "$d/bound_response.py" "$tag" --folder "$out/test/$tag" --cache "$out/fields/$tag" --fit "$prefix.npz" --output "$out/${tag}_bound_test.npz"
done
python "$d/balance_pilot.py" --folder "$selection/test/be" --cache "$selection/fields/be" --fit "$out/be_balance_select.npz" --output "$out/balance_pilot.csv"
JAX_PLATFORMS=cpu python "$d/audit_balance.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_drive.py" --study balance --source "$out" --output "$out/balance.png"
JAX_PLATFORMS=cpu python "$d/audit_bound.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_bound.py" --source "$out" --output "$out/bound.png"
