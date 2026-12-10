"""Step 3 of a street scene: the camera turned to look straight down.

Per frame the camera keeps its position and heading (its rotation becomes (0, 0, heading)), and each drone keeps its
position relative to the camera (camera + R_new R_old^T (drone - camera)), so drones keep their image position, size
and motion. The drones keep their own world rotation, so they are now seen from above, and the background becomes
the ground below. Visibility windows, grey tones, render settings and the hidden flock stay.
Writes <out>/scene.blend.
Run: blender -b --disable-autoexec <step 2 scene.blend> --python step3_straight_down.py -- <out>
"""
import sys
from pathlib import Path

import bpy
from mathutils import Euler

out = Path(sys.argv[sys.argv.index('--') + 1])
out.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
camera = scene.camera
assert camera.parent is None and not camera.constraints
drones = [bpy.data.objects[f'Drone{i + 1}'] for i in range(7)]
FRAMES = range(1, 1001)
cam_keys, drone_keys = [], {d.name: [] for d in drones}
for f in FRAMES:
    scene.frame_set(f)
    m = camera.matrix_world.copy()
    t, r_old = m.translation.copy(), m.to_3x3()
    heading = m.to_euler('XYZ').z
    r_new = Euler((0.0, 0.0, heading), 'XYZ').to_matrix()
    cam_keys.append((f, t, heading))
    for d in drones:
        drone_keys[d.name].append((f, t + r_new @ (r_old.transposed() @ (d.matrix_world.translation - t))))
camera.rotation_mode = 'XYZ'
action = camera.animation_data.action
for c in [c for c in action.fcurves if c.data_path in ('rotation_euler', 'rotation_quaternion')]:
    action.fcurves.remove(c)
for f, t, heading in cam_keys:
    camera.rotation_euler = (0.0, 0.0, heading)
    camera.keyframe_insert('rotation_euler', frame=f)
for d in drones:
    act = d.animation_data.action
    for c in [c for c in act.fcurves if c.data_path == 'location']:
        act.fcurves.remove(c)
    for f, place in drone_keys[d.name]:
        d.location = place
        d.keyframe_insert('location', frame=f)
for obj in [camera] + drones:
    for c in obj.animation_data.action.fcurves:
        if c.data_path in ('location', 'rotation_euler'):
            for key in c.keyframe_points:
                key.interpolation = 'LINEAR'
scene.frame_set(500)
scene.frame_start, scene.frame_end = 1, 1000
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'))
print('STEP3_DONE', out, flush=True)
