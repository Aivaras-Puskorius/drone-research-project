"""Step 1 of a street scene: seven grey drones on random paths in the scene file 3d_env.blend.

The scene file holds a photogrammetry terrain, a camera path over it at 24 fps and seven drones (Drone1 to Drone7,
each a box empty with the drone model as its child). With a terrain .obj, that terrain replaces the scene's own
one: it is imported (forward Y, up Z) and moved up or down so that its median ground height under the camera path
equals the replaced terrain's there. Each drone's texture colour goes through a hue/saturation node with saturation
0, so the drones keep their texture detail but turn white, grey or black (drone i gets value 1.4, 0.9 or 0.3 in
turn). Drone i is placed for frame 1 + 140 i on the camera's centre ray, 40-90 m from the camera and up to 8 m
across the view, then flies the add-on's random 240-frame path at 3-6 m/s, starting 120 frames earlier (not before
frame 1). Outside its path the drone is hidden from the render (keyed hide_render). The seed fixes every random draw.
Writes <out>/scene.blend, frames 1-1000.
Run: blender -b --disable-autoexec 3d_env.blend --python step1_drones.py -- <add-on .py> <out> <seed> [<terrain .obj>]
"""
import importlib.util
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index('--') + 1:]
addon_path, out, seed = args[0], Path(args[1]), int(args[2])
terrain_obj = args[3] if len(args) > 3 else None
out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('flightgen', addon_path)
addon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(addon)
scene = bpy.context.scene
camera = scene.camera
rng = random.Random(seed)


def flight(obj, start, frames, speed, wind, flight_seed):
    p = SimpleNamespace(start_frame=start, frame_count=frames, average_speed=speed, altitude_min=0.0, altitude_max=0.6,
                        direction_randomness=0.45, direction_change_seconds=3.5, wind_strength=wind,
                        wind_vertical=wind / 4, wind_frequency=0.12, stabilization=0.7, tilt_strength=0.035,
                        max_roll=0.35, max_pitch=0.25, micro_motion=0.008, seed=flight_seed, samples_per_second=4,
                        heading=0.0)  # the add-on reads p.heading (commit 8f3cf90); heading 0 gives the paths of the scenes used
    addon.generate_flight(obj, p)


def ground(terrain, x, y):
    to_local = terrain.matrix_world.inverted()
    top, bottom = to_local @ Vector((x, y, 2000.0)), to_local @ Vector((x, y, -2000.0))
    hit, location, _, _ = terrain.ray_cast(top, (bottom - top).normalized())
    return (terrain.matrix_world @ location).z if hit else None


if terrain_obj:
    old = bpy.data.objects['odm_textured_model_geo']
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=terrain_obj, forward_axis='Y', up_axis='Z')
    new = next(o for o in bpy.data.objects if o not in before and o.type == 'MESH')
    under = []
    for frame in range(1, 1001, 25):
        scene.frame_set(frame)
        c = camera.matrix_world.translation
        g_old, g_new = ground(old, c.x, c.y), ground(new, c.x, c.y)
        if g_old is not None and g_new is not None:
            under.append(g_new - g_old)
    under.sort()
    new.location.z -= under[len(under) // 2]
    bpy.data.objects.remove(old, do_unlink=True)
    print(f'TERRAIN {terrain_obj}: moved by {-under[len(under) // 2]:.1f} m', flush=True)

for i in range(7):
    for child in bpy.data.objects[f'Drone{i + 1}'].children_recursive:
        for slot in getattr(child, 'material_slots', []):
            if slot.material is None or not slot.material.use_nodes:
                continue
            slot.material = material = slot.material.copy()  # per drone, so each drone gets its own tone
            tree = material.node_tree
            bsdf = next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf is None or not bsdf.inputs['Base Color'].is_linked:
                continue
            link = bsdf.inputs['Base Color'].links[0]
            tone = tree.nodes.new('ShaderNodeHueSaturation')
            tone.inputs['Saturation'].default_value, tone.inputs['Value'].default_value = 0.0, (1.4, 0.9, 0.3)[i % 3]
            tree.links.new(link.from_socket, tone.inputs['Color'])
            tree.links.new(tone.outputs['Color'], bsdf.inputs['Base Color'])

for i in range(7):
    drone = bpy.data.objects[f'Drone{i + 1}']
    drone.animation_data_clear()
    frame = 1 + 140 * i
    scene.frame_set(frame)
    matrix = camera.matrix_world
    forward = -(matrix.to_3x3() @ Vector((0, 0, 1))).normalized()
    right = (matrix.to_3x3() @ Vector((1, 0, 0))).normalized()
    up = (matrix.to_3x3() @ Vector((0, 1, 0))).normalized()
    distance = rng.uniform(40, 90)
    drone.location = (matrix.translation + forward * distance + right * rng.uniform(-8, 8) + up * rng.uniform(-8, 8))
    begin = max(1, frame - 120)
    flight(drone, begin, 240, rng.uniform(3, 6), 0.8, seed * 10 + i)
    for obj in [drone, *drone.children_recursive]:
        for key_frame, hidden in ((1, True), (begin, False), (begin + 240, True)):
            obj.hide_render = hidden
            obj.keyframe_insert('hide_render', frame=key_frame)

# WARN: the add-on's generate_flight sets the scene's frame range to the last flight's range, so it is set back here.
scene.frame_start, scene.frame_end = 1, 1000
scene.render.filepath = str(out / 'frames' / '####')
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'), copy=True)
print('STEP1_DONE', out, flush=True)
