#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/scatter_replay}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
export PYTHONPATH=src:contrib/lit/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    base=("$tag" --pairs --checkpoint "$d/checkpoints/$checkpoint" --span "$d/results/${tag}_span.npz")
    ion="$out/ions/$tag"
    trained="$out/${tag}_scatter_train.npz"
    profile="$out/${tag}_scatter_fit.npz"
    JAX_PLATFORMS=cpu python "$d/scatter_ion.py" "$tag" --output "$ion"
    JAX_PLATFORMS=cpu python "$d/scatter_train.py" "$tag" --input "$ion" --output "$trained"
    JAX_PLATFORMS=cpu python "$d/scatter_fit.py" "$tag" --input "$ion" --trained "$trained" --output "$profile"
    JAX_PLATFORMS=cpu python "$d/scatter_fit.py" "$tag" --input "$ion" --trained "$trained" --test "$profile" --output "$out/${tag}_scatter_held.npz"
    train="$out/train/$tag"
    tune="$out/tune/$tag"
    for stream in 541 521 571; do
        path="$out/pairs/$tag"
        count=16384
        if [[ $stream == 541 ]]; then path=$train; count=32768; fi
        if [[ $stream == 521 ]]; then path=$tune; fi
        python "$d/mode_fields.py" "${base[@]}" --pair-stream "$stream" --count "$count" --output "$path"
        python "$d/resonant_fields.py" "$tag" --stream "$stream" --input "$path" --output "$out/fields/$tag"
    done
    model="$out/${tag}_scatter.npz"
    python "$d/scatter_grams.py" "$tag" --profile "$profile" --train "$train" --train-cache "$out/fields/$tag" --tune "$tune" --tune-cache "$out/fields/$tag" --output "$out/grams/$tag"
    JAX_PLATFORMS=cpu python "$d/scatter_solve.py" "$tag" --input "$out/grams/$tag" --output "$model"
    python "$d/scatter_validate.py" "$tag" --input "$out/pairs/$tag" --cache "$out/fields/$tag" --profile "$profile" --model "$model" --output "$out/${tag}_scatter_test.npz"
done
JAX_PLATFORMS=cpu python "$d/audit_scatter.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_resonant.py" --scatter --source "$out" --output "$out/scatter.png"
