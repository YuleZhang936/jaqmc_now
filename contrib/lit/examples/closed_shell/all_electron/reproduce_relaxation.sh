#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Run at the repository root with the archived parents and checkpoints.
set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/ionic_relaxation}
export OPENBLAS_NUM_THREADS=1
for tag in be be_repeat lih_polar lih_polar_repeat; do
    python "$d/relax_ions.py" "$tag" --out "$out/$tag"
    python "$d/solve_ions.py" "$tag" --input "$out/$tag" --output "$out/${tag}_relaxed.npz"
    python "$d/relax_ions.py" "$tag" --out "$out/${tag}_contact" --contacts
    python "$d/solve_ions.py" "$tag" --input "$out/${tag}_contact" --output "$out/${tag}_relaxed_contact.npz"
done
for tag in be lih_polar; do
    python "$d/check_ions.py" "$tag" --source "$out" --output "$out/${tag}_relaxed_check.npz"
done
