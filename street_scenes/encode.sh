#!/bin/bash
# Encode a street scene's 1,248 rendered frames into <scene folder>/0001-1248.mp4: encode.sh <scene folder>
# Environment: BLENDER (Blender 4.3.2).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
B=${BLENDER:?set BLENDER}; S=$(cd "${1:?usage: encode.sh <scene folder>}" && pwd)
"$B" -b --factory-startup --python "$here/encode.py" -- "$S/frames_jpg" "$S/0001-1248.mp4" 1248 jpg
