#!/bin/bash
# Encode every rendered S1 clip's frames into <clip>/clip.mp4, like the street scenes: encode.sh <out folder of render.sh>
# Environment: BLENDER (Blender 4.3.2).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
B=${BLENDER:?set BLENDER}; OUT=$(cd "${1:?usage: encode.sh <clips folder>}" && pwd)
for clip in "$OUT"/*/; do
    n=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['frames'])" "$clip/clip.json")
    [ -s "$clip/clip.mp4" ] || "$B" -b --factory-startup --python "$here/../street_scenes/encode.py" -- "$clip/frames_jpg" "$clip/clip.mp4" "$n" jpg
done
