"""The rendered test video S1: one place's four clips for one observer mode, keyed, labelled and rendered in a street
scene's file (../street_scenes builds them).

Each place has four spots (spots.json: x, y and street level in the scene), one height difference per spot (20, 30, 40,
50 m). A Mavic 3 model flies straight and level at 5 m/s, 50 m above the street, and crosses the image centre in the clip's
middle frame. The observer is H metres above it with the camera pointing straight down: still (hover), flying straight at 5,
7 or 9 m/s across the drone's path (move), or flying so while turning at 20 degrees per second (turn). The drone's tone
(white, grey, dark), the drone's heading and the camera's heading vary by place and spot in a fixed pattern. A clip is the
run of frames, at most 160, in which the whole label box lies inside the image, after 4 earlier frames for the model's input.

Writes <out>/<place>_<H>_<mode>/: drone1_flight.csv and camera_flight.csv (the add-on's export, CSV frame n is video frame
n - 1), clip.json (the clip's settings and frames) and frames_jpg/ (the rendered frames, unless norender).
Options: norender (keys and labels only), test (one frame per clip, the middle one), noblur (motion blur off, for the blur
test in the paper).
Run: blender -b --disable-autoexec <renders>/fl_<place>1/scene.blend --python make_clips.py -- <add-on .py> <spots.json> <place c|k|a|e> <hover|move|turn> <out> [norender | test] [noblur]
This is the script that made the paper's S1, with only this docstring rewritten.
"""
import importlib.util, json, math, sys
from pathlib import Path
import bpy
from bpy_extras.object_utils import world_to_camera_view  # noqa: F401 (the add-on's box uses it)
from mathutils import Vector
addon_path, spots, place, mode, out, *opt = sys.argv[sys.argv.index('--') + 1:]
spec = importlib.util.spec_from_file_location('flightgen', addon_path); addon = importlib.util.module_from_spec(spec); spec.loader.exec_module(addon)
assert mode in ('hover', 'move', 'turn')
H = (20, 30, 40, 50); FPS = 30000 / 1001; SPEED = 5.0; TURN = 20.0; N = 160; PRE = 4
p = 'ckae'.index(place); s = bpy.context.scene; cam = s.camera
s.render.fps, s.render.fps_base = 30000, 1001; cam.data.lens = 12.35
assert cam.parent is None and not cam.constraints
prefs = bpy.context.preferences.addons['cycles'].preferences; prefs.compute_device_type = 'OPTIX'; prefs.get_devices()
for d in prefs.devices: d.use = d.type == 'OPTIX'
s.cycles.device = 'GPU'; s.render.use_overwrite = False
if 'noblur' in opt: s.render.use_motion_blur = False  # plan.md, blur test
im = s.render.image_settings; im.file_format, im.color_mode, im.quality = 'JPEG', 'RGB', 95
drones = [bpy.data.objects[f'Drone{i + 1}'] for i in range(7)]
for d in drones:
    for o in [d, *d.children_recursive]:
        if o.animation_data and o.animation_data.action:
            for c in [c for c in o.animation_data.action.fcurves if c.data_path == 'hide_render']: o.animation_data.action.fcurves.remove(c)
        o.hide_render = True
def key(obj, frames):
    """Linear motion through (frame, location, rotation) keys, the same speed before and after them."""
    obj.animation_data_clear(); obj.rotation_mode = 'XYZ'
    for f, loc, rot in frames:
        obj.location, obj.rotation_euler = loc, rot
        obj.keyframe_insert('location', frame=f); obj.keyframe_insert('rotation_euler', frame=f)
    for c in obj.animation_data.action.fcurves:
        c.extrapolation = 'LINEAR'
        for k in c.keyframe_points: k.interpolation = 'LINEAR'
for i, h in enumerate(H):
    x, y, street = json.loads(Path(spots).read_text())[place][i]
    tone = (p + i) % 3; drone = drones[tone]  # Drone1 white, Drone2 grey, Drone3 dark (make_variant.py's grey)
    for d in drones:
        for o in [d, *d.children_recursive]: o.hide_render = d is not drone
    heading = math.radians((37 + 61 * p + 97 * i) % 360)   # the target's direction of flight
    yaw = math.radians((11 + 83 * p + 53 * i) % 360)       # the camera's at the middle frame
    side = 1 if (p + i) % 2 else -1; v_obs = (5.0, 7.0, 9.0)[(p + 2 * i) % 3]
    vt = Vector((math.cos(heading), math.sin(heading), 0)) * SPEED
    vo = Vector((-math.sin(heading), math.cos(heading), 0)) * v_obs * side if mode != 'hover' else Vector((0, 0, 0))
    rate = math.radians(TURN) * side if mode == 'turn' else 0.0
    mid, M = 1000, 1000  # everything is keyed about frame `mid` and shifted afterwards
    target, obs = Vector((x, y, street + 50.0)), Vector((x, y, street + 50.0 + h))
    tilt = math.radians(8)  # nose down in forward flight
    def keys(zero):
        a, b = zero - M, zero + M
        key(drone, [(f, target + vt * ((f - zero) / FPS), (tilt, 0, heading - math.pi / 2)) for f in (a, b)])
        key(cam, [(f, obs + vo * ((f - zero) / FPS), (0, 0, yaw + rate * (f - zero) / FPS)) for f in (a, b)])
    keys(mid)
    inside = []
    for f in range(mid - N // 2, mid + N // 2):
        s.frame_set(f); b = addon.projected_empty_bounding_box(s, cam, drone)
        inside.append(bool(b) and b[0] >= 0 and b[1] >= 0 and b[2] <= 3840 and b[3] <= 2160)
    lo = hi = N // 2
    assert inside[lo], (place, h, mode, 'drone not in the image at the middle frame')
    while lo > 0 and inside[lo - 1]: lo -= 1
    while hi < N - 1 and inside[hi + 1]: hi += 1
    count = hi - lo + 1
    # frame PRE + 1 is the run's first frame: the middle frame becomes PRE + 1 + (N / 2 - lo)
    zero = PRE + 1 + N // 2 - lo; keys(zero); s.frame_start, s.frame_end = 1, PRE + count
    name = f'{place}_{h}_{mode}'; folder = Path(out) / name; folder.mkdir(parents=True, exist_ok=True)
    addon.save_flight_csv(s, drone, str(folder / 'drone1_flight.csv'), None, 2000.0, 0.0)
    addon.save_flight_csv(s, cam, str(folder / 'camera_flight.csv'), None, 2000.0, 0.0)
    (folder / 'clip.json').write_text(json.dumps({'name': name, 'place': place, 'height_difference_m': h, 'mode': mode, 'frames': PRE + count, 'start': PRE, 'count': count, 'middle_frame': zero, 'tone': ('white', 'grey', 'dark')[tone],
        'observer_speed_m_s': 0 if mode == 'hover' else v_obs, 'observer_turn_deg_s': math.degrees(rate), 'target_speed_m_s': SPEED, 'spot': [x, y, street], 'lens_mm': cam.data.lens, 'target_heading_deg': math.degrees(heading), 'camera_yaw_deg': math.degrees(yaw)}) + '\n')
    print('CLIP', name, 'frames', PRE + count, 'tone', tone, flush=True)
    if 'norender' in opt: continue
    if 'test' in opt: s.frame_start = s.frame_end = zero
    s.render.filepath = str(folder / 'frames_jpg' / '####'); bpy.ops.render.render(animation=True)
    have = len(list((folder / 'frames_jpg').glob('*.jpg'))); print('RENDERED', name, have, 'of', 1 if 'test' in opt else PRE + count, flush=True)
    assert 'test' in opt or have == PRE + count
