#!/bin/bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
set -eu
here=contrib/lit/examples/closed_shell/neural_packets
out=${1:-runs/neural_packets}
for name in he h2plus h2 hehplus h3plus lih; do
    jaqmc lit run --yml "$here/$name.yml" workflow.save_path="$out/$name"
    if test "$name" != he; then
        jaqmc lit run --yml "$here/$name.yml" lit.packet.environment=true \
            workflow.save_path="$out/${name}_env"
    fi
done
python "$here/audit.py" --collect "$out"
