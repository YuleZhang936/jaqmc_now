#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Run from the repository root in an environment with jaqmc-contrib-lit.
set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/ionic_packets}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}

fermi() {
    local tag=$1
    shift
    jaqmc lit run --yml "$d/lih.yml" workflow.save_path="$out/$tag" "$@"
}

pair() {
    local tag=$1
    shift
    jaqmc lit run --yml "$d/../neural_packets/${tag%%_*}.yml" \
        lit.packet.environment=true workflow.save_path="$out/$tag" "$@"
}

fermi lih
fermi h2 lit.ground.checkpoint_path="$d/checkpoints/h2" \
    lit.omega.minimum=.4 lit.omega.maximum=.7 lit.omega.points=1201
fermi he lit.ground.checkpoint_path="$d/checkpoints/he" \
    lit.omega.minimum=.75 lit.omega.maximum=1.05 lit.omega.points=1201
fermi lih_ratio lit.packet.objective=ratio lit.packet.packet_width=192 \
    lit.packet.packet_steps=160 lit.packet.pilot_samples=16384
fermi lih_ext lit.packet.ion_modes=72 lit.packet.ion_checkpoint="$d/checkpoints/lih_ion"
dense=(lit.packet.ion_modes=192 lit.response.fit_samples=524288 lit.response.blind_samples=131072)
for name in he h2; do
    for objective in lower ratio; do
        pair "${name}_$objective" lit.packet.objective="$objective" \
            lit.packet.packet_width=288 lit.packet.packet_steps=160 \
            lit.packet.pilot_samples=16384 lit.packet.packet_shifts=24
    done
    pair "${name}_ext" lit.packet.ion_modes=192
    pair "${name}_dense" "${dense[@]}"
done
pair he_repeat "${dense[@]}" workflow.seed=8453
