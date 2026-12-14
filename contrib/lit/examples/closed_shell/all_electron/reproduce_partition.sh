#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/partition_replay}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=src:contrib/lit/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    base=("$tag" --pairs --checkpoint "$d/checkpoints/$checkpoint" --span "$d/results/${tag}_span.npz")
    profile="$out/${tag}_ion_modes.npz"
    dev="$out/dev/$tag"
    if [[ -n ${2-} ]]; then
        dev="$2/$tag"
    else
        python "$d/mode_fields.py" "${base[@]}" --output "$dev"
    fi
    test="$out/pairs/$tag"
    cache="$out/fields/$tag"
    python "$d/ion_modes.py" "$tag" --output "$profile"
    python "$d/mode_fields.py" "${base[@]}" --pair-stream 521 --count 16384 --output "$test"
    python "$d/partition_fields.py" "$tag" --dev "$dev" --test "$test" --profile "$profile" --output "$cache"
    python "$d/partition_solve.py" "$tag" --dev "$dev" --test "$test" --cache "$cache" --output "$out/${tag}_partition.npz"
    JAX_PLATFORMS=cpu python "$d/pole_defect.py" "$tag" --test "$test" --cache "$cache" --model "$out/${tag}_partition.npz" --output "$out/${tag}_pole_defect.npz"
done
JAX_PLATFORMS=cpu python "$d/audit_partition.py" --source "$out" --out "$out"
JAX_PLATFORMS=cpu python "$d/plot_partition.py" --source "$out" --output "$out/partition.png"
