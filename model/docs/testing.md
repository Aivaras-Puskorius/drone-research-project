# How it is tested

Every model is trained only on rendered video and tested on real video it never saw, filmed from one drone of another. A test replays whole video windows frame by frame, the way the detector would run on a drone, and counts how often the shown box sits on the real drone and how often it sits on something else.

## Test data

None of these videos is used for training.

| Test set | What it is | Windows | Drone frames | Frames with no drone |
| --- | --- | --- | --- | --- |
| R1, hovering observer (`windows/flights_hovering.json`) | 20 flights: a hovering DJI Mavic 3M films a DJI Mavic 3E below it, 3840 × 2160 | 42 | 5,906 | 640 |
| R2 and R3, both observers, one day (`windows/flights_hovering_and_moving.json`) | 5 videos at one place: a DJI Mavic 3M 100 m above ground films a DJI Matrice 4T at 50 m, hovering in 2 videos and moving at 5 m/s in 3, 3840 × 2160 | 67 | 4,715 hovering, 5,438 moving | 1,200 hovering, 4,800 moving |
| S1, rendered test video (`windows/rendered_test.json`) | 48 rendered clips at 16 spots of the four training places that no training camera flew over: one drone crossing at 5 m/s, 20-50 m below a hovering, a moving or a turning observer, 3840 × 2160 ([`../../rendered_test`](../../rendered_test)) | 48 | 6,476 | 0 |
| ARD100 | Public drone-to-drone video, drones mostly under 20 px | 26 | 3,799 | 361 |
| UAV-Anti-UAV | Public video filmed from one drone of another, mostly 856 × 480 | 274 | 31,586 | 8,490 |
| NPS | Public video of fixed-wing drones, mostly seen from above | 50 | 7,444 | 0 |

On the flights, a person checked the labels in a box editor that shows no detector output. How each set's windows were chosen and labelled is written in its file in [`windows/`](../windows). The public sets test how far the detector transfers to other cameras and drones.

## What one test run does

1. **Replay.** A window of consecutive frames is played in order. At each frame the detector sees only the current frame and two earlier ones (2 and 4 frames back), never the future.
2. **Align.** Each earlier frame is shifted so its background lines up with the current frame: first one shift for the whole frame, then one per 640 px tile. A moving drone then stands out in the difference between the frames.
3. **Detect.** The frame is cut into 640 px tiles with 128 px overlap (32 tiles in a 4K frame). The detector gets five channels per tile: the current frame in colour plus the two aligned earlier frames in gray. It proposes boxes with a confidence score.
4. **Track.** The most confident proposal above the confidence threshold goes to one tracker, the same for every model. It starts a track after 4 hits in a row and keeps it for up to 0.35 s without a hit.
5. **Score.** Each frame's shown box is compared with the label.

## What is counted

`python -m drone_model.measures` counts, per model and window, at confidence 0.25 and 0.5:

| Measure | Meaning |
| --- | --- |
| Tracked | Drone frames whose shown box lies within 20 px of the labelled drone's centre |
| Detected | Drone frames whose most confident proposal above the threshold lies within 20 px of the drone, before tracking |
| Precision | Tracked frames divided by drone frames that show a box |
| False boxes | Drone frames whose shown box lies more than 50 px from the drone |
| Boxes with no drone in view | Frames labelled as having no drone that still show a box |
| First track on the drone | Windows whose first track started on the drone |
| Held | Drone frames in a row tracked from the first tracked frame on |

Shares are summed over the windows of a set. Each recipe is trained with 5 random seeds (23-27), results are the median over the 5 models, and two recipes are compared with an exact rank-sum test over the seeds' results.

## Not measured

- Speed on a drone's onboard computer. On a desktop NVIDIA RTX 4070 the detector runs at about 12 frames per second on 4K video.
