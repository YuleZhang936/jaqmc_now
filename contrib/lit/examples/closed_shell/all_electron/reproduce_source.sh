#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# The product weights and ground variations are frozen in the repository.
set -eu
d=contrib/lit/examples/closed_shell/all_electron
out=${1:-runs/source_replay}
export OPENBLAS_NUM_THREADS=1
for tag in be be_repeat lih_polar lih_polar_repeat; do
    checkpoint=be_long
    if [[ $tag == lih* ]]; then checkpoint=lih; fi
    python "$d/product_fields.py" "$tag" --checkpoint "$d/checkpoints/$checkpoint" --fresh --out "$out/$tag"
    python "$d/source_fields.py" "$tag" --input "$out/$tag" --out "$out/${tag}_fit"
    python "$d/source_response.py" --input "$out/${tag}_fit" --output "$out/${tag}_response.npz"
    python "$d/audit_source.py" "$out/${tag}_response.npz"
done
