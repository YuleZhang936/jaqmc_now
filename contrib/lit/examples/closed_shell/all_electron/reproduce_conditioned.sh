#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Run from the repository root with the all-electron checkpoints in place.
set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/conditioned}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}

run_conditioned() {
    local tag=$1 width=$2 seed=$3
    shift 3
    jaqmc lit run --yml "$d/lih.yml" \
        lit.packet.pair_checkpoint="$d/checkpoints/lih_dication" \
        lit.packet.ion_checkpoint="$d/checkpoints/lih_ion" \
        lit.packet.ion_modes=72 lit.packet.ion_width="$width" \
        lit.packet.pair_sampling=true lit.packet.condition_pair=true \
        workflow.seed="$seed" workflow.save_path="$out/lih_$tag" "$@"
}

run_conditioned cond 96 3842
run_conditioned local 288 3842
run_conditioned cross 96 3842 lit.packet.condition_ion=true
run_conditioned repeat 96 8453 lit.packet.condition_ion=true
run_conditioned polar 96 3842 lit.packet.condition_ion=true lit.packet.polarize_ion=true
run_conditioned polar_repeat 96 8453 lit.packet.condition_ion=true lit.packet.polarize_ion=true
run_conditioned contact 96 3842 lit.packet.condition_ion=true lit.packet.contact_radius=0.5
run_conditioned contact_repeat 96 8453 lit.packet.condition_ion=true lit.packet.contact_radius=0.5

python "$d/contact_check.py" --source "$out" --output "$out/contact_check.npz"
