#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/confirmation}
source_dir=${2:-$d/results}
for tag in be be_repeat; do
    python -u "$d/confirmation.py" "$tag" --source "$source_dir" --checkpoint "$d/checkpoints/be_long" --output "$out/${tag}_confirmation.npz"
    if [[ ! "$source_dir" -ef "$out" ]]; then cp "$source_dir/${tag}_dipole_local.npz" "$out/"; fi
    python "$d/audit_confirmation.py" --source "$out" "$tag"
done
