#!/bin/bash
# Build one street scene (scene.blend and label CSVs) by running steps 1-4 in Blender: make_scene.sh <name> <out folder>
# The scene's terrain and seed come from scenes.csv. Writes <out folder>/<name>/. Intermediate scenes go to
# <out folder>/<name>_steps/ and are removed once the next step has saved its own.
# Environment:
#   BLENDER      Blender 4.3.2
#   ASSETS       folder holding the scene file 3d_env.blend and photogrametry/<terrain>/odm_textured_model_geo.obj
#   WORLD_BLEND  the later version of 3d_env.blend, whose World step 4 uses
#   ADDON        the flight add-on (default: ../dataset_creation/realistic_drone_flight_generator_v1_5.py)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
B=${BLENDER:?set BLENDER}; A=${ASSETS:?set ASSETS}; W=${WORLD_BLEND:?set WORLD_BLEND}
ADD=${ADDON:-$here/../dataset_creation/realistic_drone_flight_generator_v1_5.py}
NAME=${1:?usage: make_scene.sh <name> <out folder>}; mkdir -p "${2:?usage: make_scene.sh <name> <out folder>}"
ROOT=$(cd "$2" && pwd); O=$ROOT/$NAME; T=$ROOT/${NAME}_steps
row=$(awk -F, -v n="$NAME" '$1 == n' "$here/scenes.csv")
[ -n "$row" ] || { echo "unknown scene $NAME (see scenes.csv)"; exit 1; }
TERRAIN=$(echo "$row" | cut -d, -f2); SEED=$(echo "$row" | cut -d, -f3)
TERR=(); [ "$TERRAIN" = centras ] || TERR=("$A/photogrametry/$TERRAIN/odm_textured_model_geo.obj")
run() {  # run <scene .blend> <script> <arguments...>: Blender in the .blend's folder
    local blend=$1 script=$2; shift 2
    (cd "$(dirname "$blend")" && "$B" -b --disable-autoexec "$(basename "$blend")" --python-exit-code 1 --python "$here/$script" -- "$@")
}
echo "$NAME: terrain $TERRAIN, seed $SEED"
mkdir -p "$T"
run "$A/3d_env.blend" step1_drones.py "$ADD" "$T/1" "$SEED" "${TERR[@]}"
run "$T/1/scene.blend" step2_real_size.py "$T/2"; rm -rf "$T/1"
run "$T/2/scene.blend" step3_straight_down.py "$T/3"; rm -rf "$T/2"
run "$T/3/scene.blend" step4_render_settings.py "$ADD" "$W" "$O"; rm -rf "$T/3"
rmdir "$T"
echo "$NAME done: $O"
