#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/symmetry}
source_dir=${2:-$d/results}
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    python -u "$d/symmetry.py" "$tag" --source "$source_dir" --checkpoint "$d/checkpoints/$checkpoint" --output "$out/${tag}_symmetry.npz"
    if [[ ! "$source_dir" -ef "$out" ]]; then cp "$source_dir/${tag}_local.npz" "$out/"; fi
done
python "$d/audit_symmetry.py" --source "$out" --csv "$out/symmetry.csv" be be_repeat lih_polar lih_polar_repeat
