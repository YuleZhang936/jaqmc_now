#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Run from the repository root in an environment with jaqmc-contrib-lit.
set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/correlated_pairs}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}

for name in h2 he; do
    jaqmc lit run --yml "$d/../neural_packets/$name.yml" \
        lit.packet.environment=true lit.packet.ion_modes=192 lit.packet.cusp=true \
        workflow.save_path="$out/${name}_cusp"
done

lih() {
    local tag=$1
    shift
    jaqmc lit run --yml "$d/lih.yml" lit.packet.ion_modes=72 \
        lit.packet.ion_checkpoint="$d/checkpoints/lih_ion" \
        lit.packet.pair_checkpoint="$d/checkpoints/lih_dication" \
        workflow.save_path="$out/lih_$tag" "$@"
}

lih pair
lih sample lit.packet.pair_sampling=true
lih cusp lit.packet.pair_sampling=true lit.packet.cusp=true
lih both lit.packet.pair_sampling=true lit.packet.ion_width=96
lih wide lit.packet.pair_sampling=true lit.packet.ion_width=96 lit.packet.packet_width=256
