# Rendered test video (S1)

Scripts that build, render and encode S1, the rendered test video of the paper: 48 clips in which one drone crosses the
image while the observer hovers, flies straight or turns, scored with exactly the same evaluation as the real flights.
None of these clips is used for training.

## What S1 is

- **Places.** The four reconstructed places of the training data, in the street scenes' files `fl_c1`, `fl_k1`, `fl_a1`
  and `fl_e1` (built with [`../street_scenes`](../street_scenes)), with their sky, sun and render settings.
- **Spots.** Four per place ([`spots.json`](spots.json): x, y and street level in the scene), on ground the training
  cameras never flew over: at least 130 m from every camera position of the training data, with reconstructed ground all
  round, and at least 80 m apart.
- **Height differences.** One per spot: 20, 30, 40 or 50 m. The target flies 50 m above street level and the observer
  70 to 100 m, as in the real flights R1.
- **Target.** A Mavic 3 model, flying straight and level at 5 m/s and crossing the image centre in the clip's middle frame,
  in white, grey or dark grey.
- **Observer modes.** The same crossing is filmed three times: by a hovering observer (`hover`), by one flying straight at
  5, 7 or 9 m/s across the drone's path (`move`), and by one that also turns at 20°/s (`turn`). The camera points straight
  down. In the middle frame the three show the same picture except for the motion blur.
- **Clips.** A clip is the run of frames, at most 160, in which the whole label box lies inside the image, after 4 earlier
  frames for the model's input: 2,528 frames with a hovering, 1,970 with a moving and 1,978 with a turning observer.
- **Labels.** The add-on's exact box of the drone (`drone1_flight.csv`).

## What is needed

- Blender 4.3.2 and, for rendering, an NVIDIA GPU with OptiX.
- The four street scenes `fl_c1`, `fl_k1`, `fl_a1` and `fl_e1`, each a folder with its `scene.blend`, built with
  `../street_scenes/make_scene.sh` (no rendering needed).
- The flight add-on in [`../dataset_creation`](../dataset_creation), loaded by the script (it need not be installed).

## Building

```bash
export BLENDER=/path/to/blender-4.3.2-linux-x64/blender
./render.sh /path/to/street_renders /path/to/s1   # 48 folders such as /path/to/s1/a_20_hover, rendered frames in frames_jpg/
./encode.sh /path/to/s1                          # /path/to/s1/a_20_hover/clip.mp4, and so on
```

`render.sh` runs [`make_clips.py`](make_clips.py) once per place and observer mode. Each run keys the camera and the drone,
finds the clip's frames, writes the labels and `clip.json` (the clip's settings) and renders the frames. With `noblur` as
the third argument the clips are rendered without motion blur, as in the paper's blur test. `make_clips.py`'s docstring
gives its exact rule.

Then build the window plan with the labels and evaluate as for the other test sets ([`../model/README.md`](../model/README.md),
steps 4 and 5):

```bash
cd ../model
python -m drone_model.make_plans --set rendered_test --videos /path/to/s1 --out plans/rendered_test.json
python -m drone_model.evaluate --weights rgb_motion_seed2{3,4,5,6,7}.pt --windows plans/rendered_test.json --out results/s1 --hits 4
```

[`../model/windows/rendered_test.json`](../model/windows/rendered_test.json) lists the 48 windows with the SHA-256 of the
paper's videos and labels. `make_plans` stops if your labels differ from these. A new render differs in its noise, so its
videos do not match the listed SHA-256: run `evaluate` with `--skip-video-hash` on your own render.

## What has been checked

- `make_clips.py` is the script that made the paper's S1, with only its docstring rewritten.
- Run with `norender` from this repository, with the add-on as it is here, it rebuilds the labels (`drone1_flight.csv`,
  `camera_flight.csv`) and `clip.json` of all 12 clips of place `c` byte for byte.
- Rendered pixels were not compared. Cycles renders on other GPUs or drivers can differ in noise.
- `drone_model.make_plans --set rendered_test` gives the same boxes as the paper's plan on clip `c_30_hover`, and its labels
  and video match the listed SHA-256.
