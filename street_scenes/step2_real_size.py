"""Step 2 of a street scene: the drones at real size, keeping their image positions and sizes.

Every drone empty (the box cube with the drone model as its child) is scaled by K = 0.18 / 0.4316 about its own
origin, the real-size empty scale over the scene file's, and moved towards the camera, per frame, to
camera + K (drone - camera). A point and an object scaled by K about the camera's centre project to the same image,
so each drone keeps its image position and size and becomes a real-size drone 17-38 m from the camera. Paths,
visibility windows and grey tones stay. The scene's bird flock (the objects Bird, Plane, Plane.001 and Plane.002)
is hidden from the render.
Writes <out>/scene.blend.
Run: blender -b --disable-autoexec <step 1 scene.blend> --python step2_real_size.py -- <out>
"""
import sys
from pathlib import Path

import bpy

out = Path(sys.argv[sys.argv.index('--') + 1])
out.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
camera = scene.camera
K = 0.18 / 0.4316
FRAMES = range(1, 1001)

for name in ('Bird', 'Plane.001', 'Plane', 'Plane.002'):
    bpy.data.objects[name].hide_render = True
drones = [bpy.data.objects[f'Drone{i + 1}'] for i in range(7)]
for d in drones:
    assert d.parent is None and not d.constraints, d.name

for d in drones:
    curves = [c for c in (d.animation_data.action.fcurves if d.animation_data and d.animation_data.action else []) if c.data_path == 'scale']
    if curves:
        for c in curves:
            for key in c.keyframe_points:
                key.co[1] *= K
                key.handle_left[1] *= K
                key.handle_right[1] *= K
    else:
        d.scale = d.scale * K

moved = {d.name: [] for d in drones}
for f in FRAMES:
    scene.frame_set(f)
    cam = camera.matrix_world.translation.copy()
    for d in drones:
        moved[d.name].append(cam + K * (d.matrix_world.translation - cam))
for d in drones:
    action = d.animation_data.action
    for c in [c for c in action.fcurves if c.data_path == 'location']:
        action.fcurves.remove(c)
    for f, loc in zip(FRAMES, moved[d.name]):
        d.location = loc
        d.keyframe_insert('location', frame=f)
    for c in action.fcurves:
        if c.data_path == 'location':
            for key in c.keyframe_points:
                key.interpolation = 'LINEAR'

scene.frame_start, scene.frame_end = 1, 1000
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'))
print('STEP2_DONE', out, flush=True)
