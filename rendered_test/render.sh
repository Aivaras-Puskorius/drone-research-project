#!/bin/bash
# Build and render the rendered test video S1: 4 places x 3 observer modes, four clips each (48 clips).
# Usage: render.sh <street-scene renders folder with fl_c1 fl_k1 fl_a1 fl_e1> <out folder> [noblur]
# Environment: BLENDER (Blender 4.3.2). Rendering needs an NVIDIA GPU with OptiX. The paper's clips were rendered as
# 12 separate jobs, one per place and mode, on NVIDIA H100 and H200 GPUs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
B=${BLENDER:?set BLENDER}; SCENES=$(cd "${1:?usage: render.sh <scenes> <out> [noblur]}" && pwd); OUT=${2:?usage: render.sh <scenes> <out> [noblur]}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
for P in c k a e; do
    for M in hover move turn; do
        "$B" -b --disable-autoexec "$SCENES/fl_${P}1/scene.blend" --python-exit-code 1 --python "$here/make_clips.py" -- \
            "$here/../dataset_creation/realistic_drone_flight_generator_v1_5.py" "$here/spots.json" "$P" "$M" "$OUT" ${3:-}
    done
done
