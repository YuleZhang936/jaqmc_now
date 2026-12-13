#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/local_replay}
export OPENBLAS_NUM_THREADS=1
bash "$d/reproduce_source.sh" "$out"
for tag in be be_repeat lih_polar lih_polar_repeat; do
    python "$d/source_fields.py" "$tag" --input "$out/$tag" --out "$out/${tag}_local_fit" --local
    python "$d/dipole_controls.py" "$tag" --input "$out/$tag" --output "$out/${tag}_divergence.npz"
    for neutral in base dipole products; do
        label=${tag}_${neutral}
        options=()
        if [[ $neutral == products ]]; then label=$tag; fi
        if [[ $neutral == dipole ]]; then options=(--controls "$out/${tag}_divergence.npz"); fi
        python "$d/local_solve.py" --input "$out/${tag}_local_fit" --baseline "$out/${tag}_response.npz" \
            --neutral "$neutral" "${options[@]}" --output "$out/${label}_local.npz"
    done
done
python "$d/audit_local.py" --source "$out" --csv "$out/local.csv"
