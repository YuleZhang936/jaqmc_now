#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/resonant_replay}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
export PYTHONPATH=src:contrib/lit/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    base=("$tag" --pairs --checkpoint "$d/checkpoints/$checkpoint" --span "$d/results/${tag}_span.npz")
    training="$out/train/$tag"
    tuning="$out/tune/$tag"
    cache="$out/dev_fields/$tag"
    python "$d/mode_fields.py" "${base[@]}" --output "$training"
    python "$d/mode_fields.py" "${base[@]}" --pair-stream 521 --count 16384 --output "$tuning"
    python "$d/partition_fields.py" "$tag" --dev "$training" --test "$tuning" --profile "$d/results/${tag}_ion_modes.npz" --output "$cache"
    JAX_PLATFORMS=cpu python "$d/resonant_grams.py" "$tag" --train "$training" --tune "$tuning" --cache "$cache" --output "$out/grams/$tag"
    model="$out/${tag}_resonant.npz"
    JAX_PLATFORMS=cpu python "$d/resonant_solve.py" "$tag" --input "$out/grams/$tag" --output "$model"
    JAX_PLATFORMS=cpu python "$d/resonant_limit.py" "$tag" --input "$out/grams/$tag" --model "$model" --output "$out/${tag}_resonant_limit.npz"
    test="$out/pairs/$tag"
    python "$d/mode_fields.py" "${base[@]}" --pair-stream 541 --count 32768 --output "$test"
    python "$d/resonant_fields.py" "$tag" --input "$test" --output "$out/fields/$tag"
    python "$d/resonant_validate.py" "$tag" --model "$model" --input "$test" --cache "$out/fields/$tag" --output "$out/${tag}_resonant_test.npz"
done
JAX_PLATFORMS=cpu python "$d/audit_resonant.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_resonant.py" --source "$out" --output "$out/resonant.png"
