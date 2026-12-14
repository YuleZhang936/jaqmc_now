#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/orbit_replay}
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    python "$d/orbit_fields.py" "$tag" --checkpoint "$d/checkpoints/$checkpoint" --out "$out/$tag"
done
python "$d/audit_orbit.py" --cache "$out" --source "$out"
