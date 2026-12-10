"""Step 4 of a street scene: frame rate, lighting and render settings of the scenario set's renders, and the labels.

- 29.97 fps: every animation key (camera, drones, the drones' hide_render windows) moves to 1 + (t - 1) r,
  r = (30000 / 1001) / 24, so the motion per second stays the same. The scene then has frames 1-1249, and the
  video uses frames 1-1248.
- The World of the later scene file (Nishita sky, background strength 0.3) is appended and used, and the scene's sun
  gets that file's sun (energy 2.3165, rotation 59.6, 0, 305.1 degrees).
- Render settings: exposure -0.2, adaptive threshold 0.03, motion blur with shutter 0.285.
Writes <out>/scene.blend, drone<i>_flight.csv for i = 1..7 and camera_flight.csv (the add-on's export), where a
drone's row counts as visible only on frames where the drone is not hidden.
Run: blender -b --disable-autoexec <step 3 scene.blend> --python step4_render_settings.py -- <add-on .py> <later 3d_env.blend> <out>
"""
import importlib.util
import math
import sys
from pathlib import Path

import bpy

addon_path, final_blend, out = sys.argv[sys.argv.index('--') + 1:][:3]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('flightgen', addon_path)
addon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(addon)
scene = bpy.context.scene
R = (30000 / 1001) / 24
END = 1 + int(round(999 * R))
for action in bpy.data.actions:
    for curve in action.fcurves:
        for key in curve.keyframe_points:
            for point in (key.co, key.handle_left, key.handle_right):
                point[0] = 1 + (point[0] - 1) * R
scene.render.fps, scene.render.fps_base = 30000, 1001
scene.frame_start, scene.frame_end = 1, END
with bpy.data.libraries.load(final_blend, link=False) as (src, dst):
    dst.worlds = ['World']
world = dst.worlds[0]
scene.world = world
sun = next(o for o in bpy.data.objects if o.type == 'LIGHT' and o.data.type == 'SUN')
sun.data.energy = 2.3165295124053955
sun.rotation_mode = 'XYZ'
sun.rotation_euler = (math.radians(59.6), 0.0, math.radians(305.1))
if sun.animation_data:
    sun.animation_data_clear()
scene.view_settings.exposure = -0.2
scene.cycles.samples = 64
scene.cycles.adaptive_threshold = 0.03
scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = 0.28542885184288025
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'))
drones = [bpy.data.objects[f'Drone{i + 1}'] for i in range(7)]
for i, d in enumerate(drones):
    path = out / f'drone{i + 1}_flight.csv'
    addon.save_flight_csv(scene, d, str(path), None, float(END), 0.0)
    hidden = set()
    for f in range(1, END + 1):
        scene.frame_set(f)
        if d.hide_render:
            hidden.add(f)
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    rows = [lines[0]] + [line if int(line.split(',')[0]) not in hidden else line[:line.rindex(',')] + ',0' for line in lines[1:]]
    path.write_text('\r\n'.join(rows) + '\r\n', encoding='utf-8-sig')  # the add-on's csv.writer ends lines with CRLF
    print(f'CSV drone{i + 1}: {len(rows) - 1} rows, visible {sum(r.endswith(",1") for r in rows[1:])}', flush=True)
addon.save_flight_csv(scene, scene.camera, str(out / 'camera_flight.csv'), None, float(END), 0.0)
print('STEP4_DONE', out, flush=True)
