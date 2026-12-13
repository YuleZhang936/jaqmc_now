#!/bin/bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
set -eu
data=contrib/lit/examples/closed_shell/nes_packets
base=contrib/lit/examples/he/config/nes_packets.yml
out=runs/nes_packets
for seed in dz tz; do
    checkpoint="$data/checkpoints/$seed.npz"
    jaqmc lit run --yml "$base" lit.nes.checkpoint="$checkpoint" \
        workflow.save_path="$out/${seed}_trained"
    jaqmc lit run --yml "$base" lit.nes.checkpoint="$checkpoint" \
        lit.nes.packet_width=384 lit.nes.packet_steps=150 lit.nes.packet_shifts=32 \
        lit.nes.pilot_samples=16384 lit.nes.rank_tolerance=1e-12 \
        lit.response.fit_samples=262144 workflow.save_path="$out/${seed}_wide"
done
jaqmc lit run --yml "$base" lit.nes.checkpoint="$data/checkpoints/tz.npz" \
    lit.nes.packet_steps=0 workflow.save_path="$out/tz_frozen"
jaqmc lit run --yml "$base" lit.nes.checkpoint="$data/../nes_he/nes_network.npz" \
    workflow.save_path="$out/long_trained"
jaqmc lit run --yml "$data/../nes_h2.yml" \
    lit.nes.checkpoint="$data/../nes_molecules/h2_network.npz" \
    lit.nes.packet_width=192 lit.nes.packet_steps=100 lit.nes.rank_tolerance=1e-11 \
    lit.nes.radial_order=0 'lit.nes.envelope_scales=[]' \
    lit.response.fit_samples=131072 lit.response.blind_samples=65536 \
    workflow.save_path="$out/h2_trained"
