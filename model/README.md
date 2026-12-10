# Drone detector

This folder holds the detector: code that turns rendered video into training tiles, trains a small detector on them, and tests it on real video filmed from one drone of another, looking straight down. The detector is trained only on rendered video and never sees a real pixel in training.

## How it works

1. **Input.** Each video frame is cut into 640 px tiles that overlap by 128 px (32 tiles for a 4K frame). A tile has five channels: the current frame in colour, plus the gray frames from 2 and 4 frames earlier.
2. **Alignment.** The earlier frames are moved so that their background lines up with the current frame: first one shift for the whole frame, then one per tile. A moving drone then stands out where the frames differ.
3. **Detection.** A YOLO26n network (Ultralytics) proposes drone boxes on every tile. It is trained from random weights.
4. **Tracking.** The most confident box above a threshold goes to one Kalman tracker. A track starts after 4 hits in a row (`--hits 4`) and coasts up to 0.35 s without one.
5. **Scoring.** Each shown box is compared with the labels of the test video.

[How it is tested](docs/testing.md) describes the test sets and the measures. [Data](docs/data.md) describes the training and test data.

## Results

Share of drone frames tracked within 20 px, at confidence 0.25 with 4 hits, median of 5 models (seeds 23-27), each trained on the final training set ([Data](docs/data.md)) for 11 epochs without colour changes or mosaic. The colour-only network is the same YOLO26n trained the same way on the colour channels of the same tiles.

| Flights | Target drone | Drone frames | Colour and motion | Colour only |
| --- | --- | --- | --- | --- |
| Hovering observer, 20 flights | DJI Mavic | 5,906 | 95% | 4% |
| Observer moving at 5, 7 and 9 m/s, 3 flights | DJI Matrice 4T | 1,247 | 81% | 27% |
| Hovering observer, 2 videos of one day | DJI Matrice 4T | 4,715 | 96% | 0% |
| Observer moving at 5 m/s, 3 videos of the same day | DJI Matrice 4T | 5,438 | 79% | 4% |

The first two sets were used while the method was developed. The last two were recorded after the models were fixed. `configs/train.yaml` trains for 31 epochs with colour changes and mosaic (step 3). Models of that recipe are not in this table.

## Setup

Python 3.12 and an NVIDIA GPU with CUDA 12.8. From this folder:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
```

## Running

All commands run from this folder.

**1. Render the training scenes.** The scenario set's 36 scenes come from the team's Blender add-on in [`dataset_creation`](../dataset_creation), rendered without the bird flock. The 12 street-scenario scenes are built with [`street_scenes`](../street_scenes). Each scene folder holds the video and one `drone*_flight.csv` per drone.

**2. Build the training tiles.** `configs/final_scenes.json` lists every scene of the final training set with its video file and clips. The two groups are built separately, then joined:

```bash
SCENARIO=$(python -c "import json; print(' '.join(k for k in json.load(open('configs/final_scenes.json')) if not k.startswith('fl_')))")
STREET="fl_c1 fl_c2 fl_c3 fl_k1 fl_k2 fl_k3 fl_a1 fl_a2 fl_a3 fl_e1 fl_e2 fl_e3"
python -m drone_model.build_tiles --renders /path/to/scenario_renders --out tiles/scenario --scene-table configs/final_scenes.json \
    --cars car_patches --scale-copies --scenes $SCENARIO --standout-scenes $SCENARIO
python -m drone_model.build_tiles --renders /path/to/street_renders --out tiles/street --scene-table configs/final_scenes.json \
    --cars car_patches --scale-copies --scenes $STREET --standout-scenes $STREET
for kind in images labels; do for split in train val; do
    mkdir -p tiles/final/$kind/$split
    find "$PWD/tiles/scenario/$kind/$split" "$PWD/tiles/street/$kind/$split" -type f -exec ln -s -t tiles/final/$kind/$split/ {} +
done; done
printf 'path: %s\ntrain: images/train\nval: images/val\nchannels: 5\nnames:\n  0: drone\n' "$PWD/tiles/final" > tiles/final/dataset.yaml
```

This gives 106,370 training tiles (38,233 with a drone) and 14,057 validation tiles, about 180 GB. `--cars` pastes the rendered car patches of [`car_patches`](car_patches) as unlabelled moving objects, `--scale-copies` adds tiles cut from frames downscaled by 2 or 3 for small drones, and `--standout-scenes` keeps a drone tile only when the drone stands out in the motion channels. The joined folder must hold the tiles themselves or links to them, in one folder per split, because Ultralytics orders the training tiles by path. `python -m drone_model.build_tiles --help` lists the other options.

**3. Train** one model per seed:

```bash
python -m drone_model.train --data tiles/final/dataset.yaml --out runs --name final_seed23 --seed 23
```

`configs/train.yaml` trains for 31 epochs with Ultralytics' colour changes and mosaic. On 5-channel tiles `drone_model/colour_changes.py` applies the colour changes to the colour frame and the same brightness change to both gray frames, because Ultralytics skips colour changes on images without exactly 3 channels. The models in the results table were trained with `--set epochs=11 hsv_h=0 hsv_s=0 hsv_v=0 mosaic=0`. A run on an NVIDIA H100 takes about 2 hours for 11 epochs.

The colour-only network trains on a colour-only copy of the tiles, with the same settings:

```bash
python -m drone_model.colour_tiles tiles/final tiles/final_rgb
python -m drone_model.train --data tiles/final_rgb/dataset.yaml --out runs --name rgb_seed23 --seed 23
```

`--model yolo26n.pt` starts from Ultralytics' COCO-trained weights instead of random ones.

**4. Make the test plans.** `windows/` lists where each test window lies and how it was chosen, without labels. For the public sets, download the dataset, then rebuild the plan with its labels:

```bash
python -m drone_model.make_plans --set ard100 --videos /path/to/ARD100/test_videos --labels /path/to/annotations --out plans/ard100.json
```

The sets are `ard100`, `nps` and `uav_anti_uav`. Each file in `windows/` says which folders `--videos` and `--labels` must point to. The script stops if the label files differ from the ones the reported results used, and the evaluation checks the videos the same way. The videos and labels of the flights in the results table (`windows/flights_*.json`) are not public.

**5. Evaluate** on a plan:

```bash
python -m drone_model.evaluate --weights runs/final_seed2{3,4,5,6,7}/weights/last.pt --windows plans/ard100.json --out results/ard100_final --hits 4
```

`--channels 3` scores a colour-only model. Other options: `--alignment homography` uses a per-tile homography instead of the per-tile shift (on the CPU, about 3 frames per second at 4K), `--past-gap N` matches a model trained with it and `--upscale F` enlarges every frame before tiling. It writes `summary.csv` with one row per model and threshold, per-window counts in `metrics/`, and every proposal in `proposals/`, so other thresholds can be scored later without the GPU.

**6. Measures.** The counts behind the reported measures come from the saved proposals:

```bash
python -m drone_model.measures results/ard100_final.json results/ard100_final plans/ard100.json --frames results/ard100_final_frames.csv.gz
```

It replays the tracker at confidence 0.25 and 0.5 and writes, per model and window, the drone frames tracked within 20 px, the false boxes beyond 50 px, the frames with a proposal within 20 px before tracking, the drone-free frames that show a box and how long the first track held ([How it is tested](docs/testing.md)).

**Stopping and slowing down.** Training and evaluation can be stopped at any time and continued by running the same command with `--resume`. Training loses at most the epoch in progress. `--gpu-share-file FILE` takes a file holding a number from 1 to 100, the percent of normal pace. The file is reread every 5 s, so editing it slows a running job down or speeds it up.

## What has been checked

- The 60 unit tests pass.
- This code reproduces the research code it was cleaned from: identical model inputs on 4K, 1920 × 1080 and 856 × 480 frames, identical proposals from the same weights, identical training weights after 2 short epochs (all 708 tensors of the saved checkpoint), and identical tracker and scorer results on 7,056 saved window replays.
- Step 2 with `--keep-every` (which writes every K-th sampled frame and keeps every random draw) gives tiles identical to the final training set's, checked on every 50th sampled frame of all 48 scenes.
- `drone_model.measures` gives the same counts and per-frame rows as the script behind the reported results, on the saved detections of all four flight sets.
- `drone_model.colour_changes` changes the colour channels exactly as Ultralytics changes a 3-channel image, from the same random draws.
- Not measured: speed on a drone's onboard computer.

## Layout

| Path | What it is |
| --- | --- |
| `drone_model/build_tiles.py` | Rendered scenes to 5-channel training tiles |
| `drone_model/colour_tiles.py` | Colour-only copy of a tile set |
| `drone_model/train.py` | Training from random weights |
| `drone_model/colour_changes.py` | Colour changes on 5-channel training tiles |
| `drone_model/evaluate.py` | Detection, tracking and scoring on labelled video windows |
| `drone_model/measures.py` | Per-window counts behind the reported measures |
| `drone_model/make_plans.py` | Test plans with labels, rebuilt from each public dataset's own files |
| `drone_model/inputs.py` | Tiles, model inputs and tiled detection |
| `drone_model/alignment.py` | Whole-frame and per-tile alignment, on CPU or GPU |
| `drone_model/tracking.py` | The one-target tracker |
| `drone_model/scoring.py` | Comparing tracked boxes with labels |
| `drone_model/gpu_share.py` | Slowing a running job down |
| `configs/train.yaml` | Training settings |
| `configs/final_scenes.json` | Video file and clips of every scene of the final training set |
| `car_patches/` | Rendered car patches pasted into training tiles, with how they were cut (`index.json`) |
| `windows/` | Where each test window lies and how it was chosen, without labels |
| `tests/` | Unit tests |
| `docs/` | How it is tested, data |

No videos, tiles, labels or trained weights are stored here.

## Licence

GNU Affero General Public License, version 3 or (at your option) any later version (AGPL-3.0-or-later). See [LICENSE](../LICENSE). Ultralytics, which the detector is built on, uses the same licence, and Ultralytics states that models trained with its code fall under it too.
