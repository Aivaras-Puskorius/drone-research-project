"""Encode rendered frames <frames>/0001.<ext> .. into an MP4 at 29.97 fps: MPEG-4, H.264, constant rate factor HIGH,
preset GOOD, a keyframe every 12 frames, no B-frames, and the Standard view transform, so the rendered frames are not
toned a second time.
Run: blender -b --factory-startup --python encode.py -- <frames folder> <out.mp4> <frame count> [png|jpg]"""
import sys
from pathlib import Path

import bpy

args = sys.argv[sys.argv.index('--') + 1:]
frames, out, count = args[:3]
ext = args[3] if len(args) > 3 else 'png'
count = int(count)
files = [Path(frames) / f'{i:04d}.{ext}' for i in range(1, count + 1)]
missing = [p.name for p in files if not p.exists()]
if missing:
    raise SystemExit(f'missing {missing[:5]}')
scene = bpy.context.scene
scene.render.fps, scene.render.fps_base = 30000, 1001
scene.view_settings.view_transform, scene.view_settings.look = 'Standard', 'None'
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 3840, 2160, 100
seq = scene.sequence_editor_create()
strip = seq.sequences.new_image('frames', str(files[0]), 1, 1)
for p in files[1:]:
    strip.elements.append(p.name)
scene.frame_start, scene.frame_end = 1, count
r = scene.render
r.image_settings.file_format = 'FFMPEG'
r.ffmpeg.format, r.ffmpeg.codec = 'MPEG4', 'H264'
r.ffmpeg.constant_rate_factor, r.ffmpeg.ffmpeg_preset = 'HIGH', 'GOOD'
r.ffmpeg.gopsize, r.ffmpeg.max_b_frames, r.ffmpeg.use_max_b_frames = 12, 0, False
r.use_sequencer = True
r.filepath = out
bpy.ops.render.render(animation=True)
print('ENCODED', out, count, flush=True)
