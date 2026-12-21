# Motion-Aware Air-to-Air UAV Detection and Tracking Using Synthetic Training Data

Code for the paper *Motion-Aware Air-to-Air UAV Detection and Tracking Using Synthetic Training Data*
(Kaunas University of Technology, in preparation). A small temporal
detector, trained only on video rendered in photogrammetric reconstructions of real places, finds and tracks a drone
seen from above by another drone in real 4K video.

<p align="center">
  <a href="visualisations/R1_detection.mp4">
    <img src="visualisations/R1_detection.gif" alt="Detection and tracking of a DJI Mavic 3E seen from a hovering DJI Mavic 3M, R1 flight" width="100%">
  </a>
  <br>
  <em>Detection and tracking on a real R1 flight: a DJI Mavic 3E seen from a hovering DJI Mavic 3M.
  Yellow: tracker, cyan: detection, green: label. The inset zooms in on the drone, and the timeline at the
  bottom shows which frames were tracked within 20 px. Click for the <a href="visualisations/R1_detection.mp4">full-quality video</a>.</em>
</p>

## Overview

1. **Rendered training data.** Four real urban places are photographed from the air and reconstructed as textured 3D
   meshes. A Blender add-on flies the observer camera and the target drones through them in ten flight scenarios and
   exports an exact bounding box of every drone in every frame. No real image enters training.

   ![From an aerial survey to exact labels: survey flight, photo set, textured 3D mesh with the observer camera and target drone, and per-frame labels](visualisations/synthetic_prep.drawio.png)
   *From a real place to labelled training video: the survey photos are reconstructed into a textured mesh, the
   observer camera renders the target drone flying over it, and every frame's box comes from the simulator, not from
   hand annotation.*

2. **Temporal detector.** YOLO26n with a five-channel input: the current RGB frame and two earlier grey frames
   (2 and 4 frames back), aligned to it by a whole-frame shift and then one shift per 640 px tile, so that the ground
   cancels and a moving drone stands out. It is trained from random weights on 640 px tiles of the 4K frames.
3. **Tracker.** A constant-velocity Kalman filter follows the frame's most confident detection, shows a box after 4
   detections in a row and coasts up to 0.35 s without one.

   ![Temporal five-channel input, the tiled YOLO26n detector and the Kalman tracker with its gate](visualisations/det_track.drawio.png)
   *Detection and tracking: two earlier grey frames are aligned to the current one and stacked with its RGB channels,
   YOLO26n runs on the 640 px tiles of each 4K frame and the merged detections feed a gated Kalman filter. A box is
   shown only from the fourth detection in a row.*

4. **Evaluation.** Whole video windows are replayed frame by frame and every shown box is compared with the label: a
   frame is tracked when the box lies within 20 px of the drone, and a box farther than 50 px is a false box.

## Results

Share of the drone frames tracked within 20 px at confidence 0.25 (median of 5 models). RGB only is the same YOLO26n
trained the same way on the RGB channels of the same tiles.

| Data set | Target drone | Observer | Drone frames | RGB + motion | RGB only |
| --- | --- | --- | --- | --- | --- |
| S1, rendered test video | Mavic 3 model | hovering | 2,528 | 98% | 79% |
| S1, rendered test video | Mavic 3 model | flying straight at 5-9 m/s | 1,970 | 93% | 67% |
| R1, own flights | DJI Mavic 3E | hovering at 70-100 m | 5,906 | 95% | 10% |
| R2, own flights | DJI Matrice 4T | hovering at 100 m | 4,715 | 98% | 47% |
| R3, own flights | DJI Matrice 4T | moving at 5 m/s | 5,438 | 79% | 42% |

The observer is a DJI Mavic 3M with its camera pointing straight down in every real flight. Most of the misses on R3
fall in the observer's sharp turns, because the alignment is a shift and cannot remove a rotation.

## Repository

| Folder | What it holds | Details |
| --- | --- | --- |
| [`dataset_creation`](dataset_creation) | The Blender add-on *Realistic Drone Flight Generator* (random flights, DJI waypoint missions, per-frame CSV export of the drone's box), the script that builds the flight scenarios S1-S9, and the blur metric that compares rendered and real motion blur | [readme](dataset_creation/readme.md) |
| [`street_scenes`](street_scenes) | Scripts that build, render and encode the 12 scenes of the street scenario: a camera moving along streets while seven drones fly random curving paths below it | [README](street_scenes/README.md) |
| [`rendered_test`](rendered_test) | Scripts that build, render and encode the rendered test video S1: one drone crossing the image at 16 new spots, filmed by a hovering, a moving and a turning observer | [README](rendered_test/README.md) |
| [`model`](model) | The detector: training tiles from rendered video, training, tiled detection with frame alignment, the tracker, evaluation on labelled windows and the reported measures, with unit tests | [README](model/README.md), [testing](model/docs/testing.md), [data](model/docs/data.md) |

## From rendered scenes to results

1. **Scene assets.** Download the photogrammetric terrains and the base scene (links in
   [`dataset_creation/readme.md`](dataset_creation/readme.md#scene-setup)). They are too large for Git.
2. **Scenes.** Build the nine straight-pass scenarios with `dataset_creation/make_scenarios.py` and the street scenario
   with [`street_scenes`](street_scenes), then render them (Blender 4.3, NVIDIA GPU with OptiX).
3. **Motion blur check.** `dataset_creation/blur_metric.py` compares the blur of the rendered drones with real footage.
4. **Tiles and training.** `python -m drone_model.build_tiles` cuts the five-channel tiles (106,370 training tiles),
   and `python -m drone_model.train` trains one model per seed, 31 epochs, about 6 hours on an NVIDIA H100.
5. **Evaluation.** [`rendered_test`](rendered_test) builds the rendered test video S1. `python -m drone_model.evaluate` runs detection and tracking on the test windows, and
   `python -m drone_model.measures` gives the counts behind the reported measures.

Exact commands, options and the checks that were run are in [`model/README.md`](model/README.md).

## Data

| Data | Where |
| --- | --- |
| Photogrammetric terrains and base scene | Linked from [`dataset_creation/readme.md`](dataset_creation/readme.md#scene-setup) |
| Training scene list and clips | [`model/configs/final_scenes.json`](model/configs/final_scenes.json) |
| Test windows (where each window lies and how it was chosen, without labels) | [`model/windows`](model/windows) |
| Rendered test video S1 | Built with [`rendered_test`](rendered_test), windows in [`model/windows/rendered_test.json`](model/windows/rendered_test.json) |
| Trained weights: the five models of each network in the results table | Release [`weights-v1`](https://github.com/Aivaras-Puskorius/drone-research-project/releases/tag/weights-v1) |
| Own flight videos and their labels | Not public |

No videos, tiles or labels are stored in this repository.

## Citation

Citation details will follow publication.

## Licence

GNU Affero General Public License, version 3 or (at your option) any later version (AGPL-3.0-or-later), see
[LICENSE](LICENSE). Ultralytics, on which the detector is built, uses the same licence. The drone model in
`dataset_creation/drone_models/mavic` is "DJI Mavic 3" by llirikslon, licensed under CC-BY-4.0.
