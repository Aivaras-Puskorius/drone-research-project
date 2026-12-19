"""
Builds one .blend per flight scenario (S1-S9) from 3d_env.blend. Render settings are not changed.

    blender -b 3d_env.blend --python make_scenarios.py [-- S1 S3]

Observer = scene camera looking straight down. Targets = Drone1..3. One pass = PASS_S s straight flight,
passes follow each other on the timeline (one marker per pass). Add-on CSVs go to renders/<scenario>/.
"""
import bpy, math, os, sys, random
from mathutils import Vector, Matrix

OBS_AGL = 85.0          # m above ground
TARGETS = ["Drone1", "Drone2", "Drone3"]
TARGET_AGL = (50.0, 60.0)  # m above ground, random per pass
SPACING = 6.0
PASS_S = 10.0
ACCEL = 3.0             # m/s2, S8 and S9
SEED = 1
ONLY = None
SAVE_CSV = True

ENV = bpy.data.filepath
ROOT = os.path.dirname(ENV)
OUT = os.path.join(ROOT, "renders")


def passes():
    """List of passes: (scenario, pass number, label, duration_s, observer(u, t), target(u, t, obs) or None).
    observer(u, t) -> (along_f, along_r, dz, yaw_deg): offset from the start point, m and degrees.
    target(u, t, obs) -> (along_r, along_f): offset from the view centre, m.
    t = time in the pass, u = t - duration/2 (0 at mid-pass). f = image up on the ground, r = image right."""
    L = []
    hover = lambda u, t: (0, 0, 0, 0)
    still = lambda u, t, o: (0, 0)
    for k, dh in enumerate((20, 35, 50), 1):
        L.append(("S1_both_hover", k, "dh%d" % dh, PASS_S, hover, still))
    dirs = {"across": (1, 0), "diagonal": (1 / math.sqrt(2), -1 / math.sqrt(2)), "toward_camera": (0, -1)}
    for k, (v, d) in enumerate(zip((2, 4, 6, 8, 10, 12), ["across", "diagonal", "toward_camera"] * 2), 1):
        dr, df = dirs[d]
        L.append(("S2_target_moves", k, "v%d_%s" % (v, d), PASS_S, hover,
                  lambda u, t, o, v=v, dr=dr, df=df: (v * u * dr, v * u * df)))
    for k, v in enumerate((2, 4, 6, 8, 10, 12), 1):
        L.append(("S3_observer_moves", k, "obs%d" % v, PASS_S, lambda u, t, v=v: (v * u, 0, 0, 0), still))
    for k, v in enumerate((2, 4, 6, 8, 10, 12), 1):
        L.append(("S4_perpendicular", k, "obs%d_tgt5" % v, PASS_S,
                  lambda u, t, v=v: (v * u, 0, 0, 0), lambda u, t, o: (5 * u, 0)))
    k = 0
    for v in (5, 10):
        for s, nm in ((1, "same_dir"), (-1, "opposite")):
            k += 1
            L.append(("S5_parallel", k, "v%d_%s" % (v, nm), PASS_S,
                      lambda u, t, v=v: (v * u, 0, 0, 0), lambda u, t, o, v=v, s=s: (0, s * v * u)))
    for k, w in enumerate((3, 10, 30), 1):
        L.append(("S6_rotate_climb", k, "rot%d" % w, PASS_S,
                  lambda u, t, w=w: (0, 0, 0, w * t), lambda u, t, o: (5 * u, 0)))
    for k, (s, nm) in enumerate(((1, "climb2"), (-1, "descend2")), 4):
        L.append(("S6_rotate_climb", k, nm, PASS_S,
                  lambda u, t, s=s: (0, 0, s * 2 * u, 0), lambda u, t, o: (5 * u, 0)))
    # S8: targets speed up / brake, S9: observer speeds up / brakes (ACCEL m/s2, like a Mavic-class drone)
    fly5 = lambda u, t: (5 * u, 0, 0, 0)
    L.append(("S8_targets_accelerate", 1, "obs5_tgt0-12_across", PASS_S, fly5, lambda u, t, o, s=ramp(0, 12, 1): (s(t), 0)))
    L.append(("S8_targets_accelerate", 2, "obs5_tgt12-0_across", PASS_S, fly5, lambda u, t, o, s=ramp(12, 0, 4): (s(t), 0)))
    L.append(("S8_targets_accelerate", 3, "obs5_tgt0-12_opposite", PASS_S, fly5, lambda u, t, o, s=ramp(0, 12, 1): (0, -s(t))))
    L.append(("S9_observer_accelerates", 1, "obs0-12_tgt5_across", PASS_S, lambda u, t, s=ramp(0, 12, 1): (s(t), 0, 0, 0),
              lambda u, t, o: (5 * u, 0)))
    L.append(("S9_observer_accelerates", 2, "obs12-0_tgt5_across", PASS_S, lambda u, t, s=ramp(12, 0, 4): (s(t), 0, 0, 0),
              lambda u, t, o: (5 * u, 0)))
    L.append(("S9_observer_accelerates", 3, "obs0-12_tgt5_same_dir", PASS_S, lambda u, t, s=ramp(0, 12, 1): (s(t), 0, 0, 0),
              lambda u, t, o: (0, 5 * u)))
    # S7: no drones at all, observer does the motions of scenarios 1-6
    obs7 = [("hover", hover), ("fly5", lambda u, t: (5 * u, 0, 0, 0)), ("fly12", lambda u, t: (12 * u, 0, 0, 0)),
            ("rot10", lambda u, t: (0, 0, 0, 10 * t)), ("climb2", lambda u, t: (0, 0, 2 * u, 0)),
            ("descend2", lambda u, t: (0, 0, -2 * u, 0))]
    for k, (nm, fn) in enumerate(obs7, 1):
        L.append(("S7_no_target", k, nm, PASS_S, fn, None))
    return L


def ramp(v0, v1, t0, a=ACCEL):
    """Distance along the path: speed v0 until t0, then changes to v1 at a m/s2. Zero at mid-pass."""
    tr = abs(v1 - v0) / a
    sg = 1 if v1 > v0 else -1

    def s(t):
        if t <= t0:
            return v0 * t
        dt = min(t - t0, tr)
        x = v0 * t0 + v0 * dt + 0.5 * sg * a * dt * dt
        if t > t0 + tr:
            x += v1 * (t - t0 - tr)
        return x
    return lambda t: s(t) - s(PASS_S / 2)


def is_drone(o):
    while o:
        if o.name.lower().startswith("drone") or o.type == 'CAMERA':
            return True
        o = o.parent
    return False


def ground_z(scene, x, y):
    dg = bpy.context.evaluated_depsgraph_get()
    z = 5000.0
    for _ in range(50):
        hit, loc, _, _, ob, _ = scene.ray_cast(dg, Vector((x, y, z)), Vector((0, 0, -1)))
        if not hit:
            return 0.0
        if not is_drone(ob):
            return loc.z
        z = loc.z - 0.05
    return 0.0


def open_scene(scn, n_targets):
    """Fresh 3d_env (render settings untouched); camera freed; drones prepared. Returns (scene, cam, tgts, fps, gz, p0, yaw0)."""
    bpy.ops.wm.open_mainfile(filepath=ENV)
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'
    cam = scene.camera
    mw = cam.matrix_world.copy()
    cam.parent = None
    cam.matrix_world = mw
    for c in cam.constraints:
        c.mute = True
    if cam.animation_data:
        cam.animation_data.action = None
    cam.rotation_mode = 'XYZ'
    rx = mw.to_3x3().normalized().col[0]
    yaw0 = math.atan2(rx.y, rx.x)
    for o in scene.objects:
        if o.type == 'EMPTY' and o.name.lower().startswith("drone") and o.parent is None:
            for c in [o] + list(o.children_recursive):
                c.hide_render = c.hide_viewport = (o.name not in TARGETS[:n_targets])
    tgts = [bpy.data.objects[n] for n in TARGETS[:n_targets]]
    for o in tgts:
        for c in o.constraints:
            c.mute = True
        if o.animation_data:
            o.animation_data.action = None
        o.rotation_mode = 'XYZ'
    p0 = mw.translation.copy()
    gz = ground_z(scene, p0.x, p0.y)
    for m in list(scene.timeline_markers):
        scene.timeline_markers.remove(m)
    return scene, cam, tgts, fps, gz, p0, yaw0


def add_pass(S, start, scn, k, label, dur, obs_fn, tgt_fn, heights):
    """Keyframes one pass from frame `start`. Frames start-1 and end+1 are extra keys only (not rendered),
    so motion blur at the pass edges is right. Returns (name, first, last) rendered frames."""
    scene, cam, tgts, fps, gz, p0, yaw0 = S
    name = "%s_p%02d%s" % (scn.split("_")[0], k, "_" + label if label else "")
    rot0 = Matrix.Rotation(yaw0, 3, 'Z')  # camera straight down, 3d_env heading
    r = Vector((math.cos(yaw0), math.sin(yaw0), 0))  # image right on the ground
    f = Vector((-r.y, r.x, 0))  # image up on the ground
    d = -rot0.col[2]
    obs0 = Vector((p0.x, p0.y, gz + OBS_AGL))
    centres = [obs0 + d * ((OBS_AGL - h) / -d.z) for h in heights]

    use_t = tgts[:len(heights)] if tgt_fn is not None else []
    a, b = (tgt_fn(dur / 2, dur, (0, 0)), tgt_fn(-dur / 2, 0, (0, 0))) if use_t else ((0, 0), (0, 0))
    mv = (a[0] - b[0], a[1] - b[1])
    n = math.hypot(*mv)
    across = (-mv[1] / n, mv[0] / n) if n > 1e-6 else (1, 0)
    offs = [(i - (len(use_t) - 1) / 2) * SPACING for i in range(len(use_t))]
    mvw = r * mv[0] + f * mv[1]
    yaw_start = math.atan2(mvw.y, mvw.x) if n > 1e-6 else math.atan2(f.y, f.x)

    nfr = int(round(dur * fps))
    prev_e = None
    prev_p = [None] * len(use_t)
    prev_y = [None] * len(use_t)
    for i in range(-1, nfr + 1):
        fr = start + i
        t = i / fps
        u = t - dur / 2
        af, ar, dz, yaw = obs_fn(u, t)
        R = Matrix.Rotation(math.radians(yaw), 3, 'Z') @ rot0
        cam.location = obs0 + f * af + r * ar + Vector((0, 0, dz))
        cam.rotation_euler = R.to_euler('XYZ', prev_e) if prev_e else R.to_euler('XYZ')
        prev_e = cam.rotation_euler.copy()
        cam.keyframe_insert("location", frame=fr)
        cam.keyframe_insert("rotation_euler", frame=fr)

        tr, tf = tgt_fn(u, t, (af, ar)) if use_t else (0, 0)
        for j, o in enumerate(use_t):
            c = centres[j]
            tp = Vector((c.x, c.y, gz + heights[j])) + r * (tr + across[0] * offs[j]) + f * (tf + across[1] * offs[j])
            if prev_p[j] is not None and (tp - prev_p[j]).length > 1e-4:
                v = tp - prev_p[j]
                yw = math.atan2(v.y, v.x)
                if prev_y[j] is not None:
                    while yw - prev_y[j] > math.pi: yw -= math.tau
                    while yw - prev_y[j] < -math.pi: yw += math.tau
            else:
                yw = prev_y[j] if prev_y[j] is not None else yaw_start
            o.location = tp
            o.rotation_euler = (0, 0, yw)
            o.keyframe_insert("location", frame=fr)
            o.keyframe_insert("rotation_euler", frame=fr)
            prev_p[j], prev_y[j] = tp, yw
    scene.timeline_markers.new(name, frame=start)
    print("  %-44s frames %5d-%5d  targets %s m AGL"
          % (name, start, start + nfr - 1, ("/".join("%.0f" % h for h in heights) if use_t else "none")))
    return name, start, start + nfr - 1


def make_scenario(scn, plist):
    S = open_scene(scn, max([len(p[6]) for p in plist if p[5] is not None] or [0]))
    scene, cam, tgts = S[0], S[1], S[2]
    print("%s: observer %.0f m AGL (ground %.1f m)" % (scn, OBS_AGL, S[4]))
    ranges, start = [], 2
    for p in plist:
        rg = add_pass(S, start, *p)
        ranges.append(rg)
        start = rg[2] + 4  # end+1 key, 1 empty frame, start-1 key of next pass
    scene.frame_start, scene.frame_end = ranges[0][1], ranges[-1][2]
    scene.frame_set(scene.frame_start)
    scene["passes"] = ";".join("%s:%d-%d" % rg for rg in ranges)

    folder = os.path.join(OUT, scn)
    scene.render.filepath = "//renders/%s/%s_" % (scn, scn.split("_")[0])
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, scn + ".blend"), relative_remap=True)

    if SAVE_CSV and hasattr(bpy.ops.drone, "save_csv"):
        os.makedirs(folder, exist_ok=True)
        scene.frame_start, scene.frame_end = ranges[0][1], ranges[-1][2]
        for who, ob in [(o.name, o) for o in tgts] + [("camera", cam)]:
            try:
                bpy.ops.object.select_all(action='DESELECT')
                ob.select_set(True)
                bpy.context.view_layer.objects.active = ob
                bpy.ops.drone.save_csv(filepath=os.path.join(folder, "%s_flight.csv" % who.lower()))
            except Exception as e:
                print("  CSV failed (%s): %s" % (who, e))
    print("saved %s.blend, %d passes, frames %d-%d\n" % (scn, len(ranges), ranges[0][1], ranges[-1][2]))


if "--" in sys.argv and sys.argv[sys.argv.index("--") + 1:]:
    ONLY = sys.argv[sys.argv.index("--") + 1:]
rng = random.Random(SEED)
todo = {}
for p in passes():
    lo, hi = TARGET_AGL
    n = len(TARGETS)
    hs = [lo + (hi - lo) * (i + rng.random()) / n for i in range(n)]
    rng.shuffle(hs)
    if p[0].startswith("S1"):
        hs = [OBS_AGL - float(p[2][2:])]
    if ONLY is None or p[0].split("_")[0] in ONLY:
        todo.setdefault(p[0], []).append(p + (hs,))
print("Making %d scenario files into %s" % (len(todo), ROOT))
for scn, plist in todo.items():
    make_scenario(scn, plist)
print("DONE. Nothing rendered. Open any S*.blend and press Ctrl+F12 to render it.")
