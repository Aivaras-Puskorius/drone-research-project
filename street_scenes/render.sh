#!/bin/bash
# Render frames of a street scene with Cycles on NVIDIA GPUs (OptiX) as JPEG at quality 95: render.sh <scene folder> [first last]
# Frames go to <scene folder>/frames_jpg/####.jpg. The default range is the video's 1-1248. Ranges can run on
# several GPUs at once, and frames that already exist are skipped. Environment: BLENDER (Blender 4.3.2).
set -euo pipefail
B=${BLENDER:?set BLENDER}; S=$(cd "${1:?usage: render.sh <scene folder> [first last]}" && pwd); FIRST=${2:-1}; LAST=${3:-1248}
cd "$S"
"$B" -b --disable-autoexec scene.blend --python-expr 'import bpy; p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices(); [setattr(d, "use", d.type == "OPTIX") for d in p.devices]; bpy.context.scene.cycles.device = "GPU"; bpy.context.scene.render.use_overwrite = False; im = bpy.context.scene.render.image_settings; im.file_format = "JPEG"; im.color_mode = "RGB"; im.quality = 95' \
    -o "$S/frames_jpg/####" -s "$FIRST" -e "$LAST" -a
