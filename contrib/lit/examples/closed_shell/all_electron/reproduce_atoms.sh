#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Run at repository root with the archived checkpoint directories in place.
set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/atomic_comparison}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
python "$d/atomic_window.py" --output "$out/he_window.npz"
python "$d/atomic_window.py" --width 896 --order 8 --seed 8453 --output "$out/he_window_repeat.npz"
python "$d/atomic_window.py" --helium4 --output "$out/he_recoil.npz"
python "$d/atomic_window.py" --helium4 --width 896 --order 8 --seed 8453 --output "$out/he_recoil_repeat.npz"
jaqmc lit run --yml "$d/be.yml" workflow.save_path="$out/be"
jaqmc lit run --yml "$d/be.yml" workflow.seed=8453 workflow.save_path="$out/be_repeat"
jaqmc lit run --yml "$d/be.yml" lit.packet.perimetric=true workflow.save_path="$out/be_exp"
jaqmc lit run --yml "$d/lih.yml" lit.packet.pair_checkpoint="$d/checkpoints/lih_dication" \
    lit.packet.ion_modes=72 lit.packet.ion_checkpoint="$d/checkpoints/lih_ion" \
    lit.packet.pair_sampling=true lit.packet.ion_width=96 lit.packet.condition_pair=true \
    lit.packet.perimetric=true lit.packet.polarize_ion=true lit.packet.condition_ion=true \
    workflow.save_path="$out/lih_exp"
