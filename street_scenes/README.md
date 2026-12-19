# Street scenario scenes

Scripts that build, render and encode the 12 rendered scenes of the street scenario used for training the detector in `../model`. In each scene a camera looks straight down while it moves over a photogrammetry terrain, and seven real-size grey drones fly random curving paths 17-38 m below it, each in the scene for about 10 s. There are three scenes, with different drone seeds, on each of four terrains (`scenes.csv`).

## What is needed

- Blender 4.3.2 and, for rendering, an NVIDIA GPU with OptiX.
- The flight add-on `../dataset_creation/realistic_drone_flight_generator_v1_5.py`, loaded by the scripts (it need not be installed in Blender).
- The scene assets described in `../dataset_creation/readme.md`, in one folder (`ASSETS`):
  - `3d_env.blend`, the scene file with the terrain, the camera path and the drone models.
  - `photogrametry/<terrain>/odm_textured_model_geo.obj` with its material and textures, for the terrains `ktuxi`, `amaliai` and `eiguliai` (`centras` is the one inside `3d_env.blend`).
- A later version of `3d_env.blend` (`WORLD_BLEND`), from which only its World (sky and lighting) is taken.

The files used:

| File | SHA-256 |
| --- | --- |
| `3d_env.blend` | `059c2aa7b6fe2208ee1e54178e81d6f311ff74e323aec0b262309c2f3ec9b5e0` |
| later `3d_env.blend` | `df6f729df50a32b3534406d31d25c49393d1742fdea3b6587b798720bd9af73f` |
| `photogrametry/ktuxi/odm_textured_model_geo.obj` | `916cded4012f08d80b35b231096c77242ad082bd35e92f70a274f15fc8e9afdd` |
| `photogrametry/amaliai/odm_textured_model_geo.obj` | `65c798a5e304860b4092a64626a3d68431ae604d8a9771c91ae37cf4b6002b5b` |
| `photogrametry/eiguliai/odm_textured_model_geo.obj` | `3dc81439722e2a0041d84476d3d7e3d546fc5b5d521d8813123753bcac685a7c` |

## Building a scene

```bash
export BLENDER=/path/to/blender-4.3.2-linux-x64/blender ASSETS=/path/to/assets WORLD_BLEND=/path/to/later/3d_env.blend
./make_scene.sh fl_c1 /path/to/renders      # scene.blend and the label CSVs in /path/to/renders/fl_c1
./render.sh /path/to/renders/fl_c1          # frames 1-1248 as JPEG, or a range (render.sh <folder> 1 208) per GPU
./encode.sh /path/to/renders/fl_c1          # /path/to/renders/fl_c1/0001-1248.mp4
```

`make_scene.sh` runs four Blender scripts, each on the scene the previous one saved:

1. `step1_drones.py`: in `3d_env.blend`, the scene's terrain is replaced by the named one, if any, and moved to the same ground height under the camera path. The seven drones are turned grey and placed along the camera's view, each flying a random 240-frame path from the add-on and hidden from the render outside it.
2. `step2_real_size.py`: the drones are scaled to real size and moved towards the camera by the same factor, so their image positions and sizes stay. The scene's bird flock is hidden.
3. `step3_straight_down.py`: the camera turns to look straight down, and the drones move with it, so they keep their place in the image and are seen from above.
4. `step4_render_settings.py`: the scene is retimed to 29.97 fps, takes the later file's World, sun and render settings, and writes `drone1_flight.csv` to `drone7_flight.csv` and `camera_flight.csv` with the add-on's export. A drone's row counts as visible only on frames where it is rendered.

Each script's docstring gives its exact rule. The seeds in `scenes.csv` fix every random draw, so a scene is rebuilt with the same drone paths and the same CSVs. The tile builder (`../model/drone_model/build_tiles.py`) reads `<renders>/<name>/0001-1248.mp4` and the drone CSVs. CSV frame n is video frame n-1.

## What has been checked

- With these scripts and the add-on as it is in this repository, `fl_c1` and `fl_k1` rebuild with byte-identical CSVs to the scenes used for training (`fl_c1` checked again after the add-on gained its `heading` setting), and their `scene.blend` files have the same frame range, frame rate, render settings, World, sun, camera and per-frame positions and visibility of the camera and drones.
- Rendered pixels were not compared. Cycles renders on other GPUs or drivers can differ in noise. The renders used for training were made on NVIDIA H100 and H200 GPUs.
