#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/match_replay}
previous=${2:-$out/previous}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
export PYTHONPATH=src:contrib/lit/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    base=("$tag" --pairs --checkpoint "$d/checkpoints/$checkpoint" --span "$d/results/${tag}_span.npz")
    ions="$previous/ions/$tag"
    grams="$previous/grams/$tag"
    if [[ ! -f "$ions/7.npz" ]]; then
        JAX_PLATFORMS=cpu python "$d/scatter_ion.py" "$tag" --output "$ions"
    fi
    if [[ ! -f "$grams/521_1.npz" ]]; then
        train="$previous/train/$tag"
        tune="$previous/tune/$tag"
        cache="$previous/fields/$tag"
        python "$d/mode_fields.py" "${base[@]}" --pair-stream 541 --count 32768 --output "$train"
        python "$d/mode_fields.py" "${base[@]}" --pair-stream 521 --count 16384 --output "$tune"
        python "$d/resonant_fields.py" "$tag" --stream 541 --input "$train" --output "$cache"
        python "$d/resonant_fields.py" "$tag" --stream 521 --input "$tune" --output "$cache"
        python "$d/scatter_grams.py" "$tag" --profile "$d/results/${tag}_scatter_fit.npz" --train "$train" --tune "$tune" --train-cache "$cache" --tune-cache "$cache" --output "$grams"
    fi
    ion="$out/${tag}_match_ion.npz"
    model="$out/${tag}_match.npz"
    vectors="$out/models/$tag"
    pairs="$out/pairs/$tag"
    fields="$out/fields/$tag"
    JAX_PLATFORMS=cpu python "$d/match_ion.py" "$tag" --input "$ions" --output "$ion"
    JAX_PLATFORMS=cpu python "$d/match_solve.py" "$tag" --input "$grams" --profile "$ion" --output "$model" --cache "$vectors"
    python "$d/mode_fields.py" "${base[@]}" --pair-stream 631 --count 16384 --output "$pairs"
    python "$d/resonant_fields.py" "$tag" --stream 631 --input "$pairs" --output "$fields"
    JAX_PLATFORMS=cpu python "$d/match_sum.py" "$tag" --input "$pairs" --output "$out/${tag}_match_sum.npz"
    python "$d/match_validate.py" "$tag" --input "$pairs" --cache "$fields" --model "$model" --vectors "$vectors" --output "$out/${tag}_match_test.npz"
done
JAX_PLATFORMS=cpu python "$d/audit_match.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_match.py" --source "$out" --output "$out/match.png"
