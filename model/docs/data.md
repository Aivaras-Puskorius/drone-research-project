# Data

No videos, image tiles or labels are stored in this repository. The trained weights are in the release [`weights-v1`](https://github.com/Aivaras-Puskorius/drone-research-project/releases/tag/weights-v1). This page says what the model uses and where each part comes from.

## Training data: rendered video

The detector is trained only on video rendered from photogrammetry models of real places, with exact per-frame boxes of every drone. The camera looks straight down. No real image enters training, not even through pretrained weights.

| Part | Scenes | How it is made |
| --- | --- | --- |
| Scenario set | 36: 9 flight scenarios at 4 places | The team's Blender add-on in [`dataset_creation`](../../dataset_creation), rendered without the bird flock |
| Street scenario | 12: 3 drone layouts at each of 4 places | [`street_scenes`](../../street_scenes): seven drones of real size on random curving paths, filmed by a turning camera |

`configs/final_scenes.json` lists each scene's video and its clips. A scene video can hold several clips with a camera jump between them, and the earlier frames of a tile always come from the same clip.

The tiles (`drone_model/build_tiles.py`): every second frame of each clip from its fourth frame on, up to 3 tiles that each hold a visible drone and one tile without a drone per sampled frame, every tenth sampled frame to validation. Rendered car patches ([`car_patches`](../car_patches)) are pasted into the frames as unlabelled moving objects, tiles cut from frames downscaled by 2 or 3 add small drones, and a drone tile is kept only when the drone stands out in the motion channels. The final training set has 106,370 training tiles, 38,233 of them with a drone, and 14,057 validation tiles.

## Test data

| Set | Source | Use terms | In this repository |
| --- | --- | --- | --- |
| Flights with a hovering or moving observer | Recorded by the team | Not public | Windows only, without videos and labels |
| S1, rendered test video | Rendered by the team with [`rendered_test`](../../rendered_test), not used for training | The repository's licence | Windows with the SHA-256 of the videos and labels |
| ARD100 | Public drone-to-drone dataset, copy on Zenodo | Zenodo lists CC-BY-4.0. The copy was uploaded by a third party, and the authors state rights for the annotations only | Windows only |
| UAV-Anti-UAV | Public benchmark | Academic, non-commercial and non-military use only | Windows only |
| NPS-Drones | Public dataset of fixed-wing drones | BSD 3-Clause | Windows only |

These terms have not been checked by the university. The files in [`windows/`](../windows) say where each test window lies and how it was chosen, without labels. `python -m drone_model.make_plans` rebuilds the labels of the public sets from a copy of each dataset and checks them by SHA-256.

## Software

The detector is YOLO26n from Ultralytics, trained from random weights. Ultralytics is released under AGPL-3.0, so this repository is too: it is licensed under the GNU Affero General Public License, version 3 or (at your option) any later version. See [LICENSE](../../LICENSE).
