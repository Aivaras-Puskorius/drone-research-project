#!/usr/bin/env python3
"""Per-window counts behind the reported measures, from saved detections: python -m drone_model.measures.

Reads the proposals that evaluate.py saved (<folder>/proposals/<model>/<window>.jsonl), replays the tracker on
them at confidence 0.25 and 0.5 with 4 hits to start a track, and compares every labelled frame with its labels.
A drone frame counts as tracked when the shown box lies within 20 px of a labelled box centre, and a shown box
as false when it lies more than 50 px from every centre. Counts per model, window and threshold:

- drone, empty: labelled frames with and without a drone (frames without a label are skipped)
- tracked, shown, false: drone frames with the shown box within 20 px, with any shown box, with a false one
- detected: drone frames with any proposal above the threshold within 20 px, before tracking
- best, best_false: drone frames whose most confident proposal lies within 20 px, or more than 50 px away
- empty_shown, best_empty: drone-free frames with a shown box, or with any proposal above the threshold
- first_any, first_on_drone: whether a track started on a labelled frame, and whether the first one started on
  the drone
- first_tracked, held, after: index of the first tracked drone frame, how many drone frames in a row from there
  were tracked, and how many drone frames followed from there
- losses: tracks started again after the first

Shares follow from the sums over windows: tracked / drone, detected / drone, tracked / shown (precision),
empty_shown / empty.

--labels-from PLAN takes each present window's labels from PLAN by original frame number, for plans whose
windows list `original_frames` (clips with frames left out). --frames writes one row per frame at 0.25.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from drone_model.tracking import replay_window

TRACKED_PX, FALSE_PX, HITS, THRESHOLDS = 20.0, 50.0, 4, (0.25, 0.5)
FRAME_COLUMNS = ['model', 'window', 'frame', 'drone', 'nearest_detection_px', 'best_detection_px', 'any_detection',
                 'track_px', 'track_shown', 'track_started']


def first_run(flags: list[bool]) -> tuple[int | None, int]:
    """Index of the first true flag and the length of the run of true flags from there."""
    start = next((i for i, f in enumerate(flags) if f), None)
    if start is None:
        return None, 0
    end = next((i for i in range(start, len(flags)) if not flags[i]), len(flags))
    return start, end - start


def relabel(plan: list[dict], source: Path) -> None:
    """Replace the labels of each present window by those of its original frames in the source plan."""
    labels = {w['key']: {r['source_frame_zero_based']: r['boxes_xywh'] for r in w['references']}
              for w in json.loads(source.read_text())['windows']}
    for window in plan:
        if window['kind'] == 'present':
            if len(window['original_frames']) != len(window['references']):
                raise ValueError(f"{window['key']}: original_frames and references differ in length")
            for frame, reference in zip(window['original_frames'], window['references']):
                reference['boxes_xywh'] = labels[window['key']][frame]


def window_counts(rows: list[dict], window: dict, threshold: float, frame_rows: list | None, model: str) -> dict:
    width, height = window['dimensions']
    labels = {r['source_frame_zero_based']: r['boxes_xywh'] for r in window['references']}
    frames, events = replay_window(rows, window['fps'], width, height, threshold=threshold, hits_required=HITS)
    started = {e['frame'] for e in events}
    counts: dict[str, int | None] = dict.fromkeys(('drone', 'tracked', 'shown', 'false', 'detected', 'best', 'best_false', 'empty',
                            'empty_shown', 'best_empty', 'first_on_drone', 'first_any'), 0)
    flags, distance = [], {}
    for row, state in zip(rows, frames):
        if row['frame'] != state['frame']:
            raise ValueError(f"{window['key']}: replayed frame {state['frame']} against saved frame {row['frame']}")
        boxes = labels[row['frame']]
        if boxes is None:
            continue
        above = [p for p in row['proposals'] if p['confidence'] >= threshold]
        top = min(above, key=lambda p: (-p['confidence'], p['x'], p['y'])) if above else None
        nearest = best = shown = None
        if boxes:
            centres = [(x + w / 2, y + h / 2) for x, y, w, h in boxes]

            def away(x: float, y: float) -> float:
                return min(math.hypot(x - cx, y - cy) for cx, cy in centres)

            nearest = min((away(p['x'], p['y']) for p in above), default=None)
            best = away(top['x'], top['y']) if top else None
            shown = away(*state['point']) if state['box'] is not None else None
            counts['drone'] += 1
            counts['tracked'] += shown is not None and shown <= TRACKED_PX
            counts['shown'] += shown is not None
            counts['false'] += shown is not None and shown > FALSE_PX
            counts['detected'] += nearest is not None and nearest <= TRACKED_PX
            counts['best'] += best is not None and best <= TRACKED_PX
            counts['best_false'] += best is not None and best > FALSE_PX
            flags.append(shown is not None and shown <= TRACKED_PX)
            distance[row['frame']] = shown
        else:
            counts['empty'] += 1
            counts['empty_shown'] += state['box'] is not None
            counts['best_empty'] += top is not None
        if frame_rows is not None:
            def rounded(v):
                return '' if v is None else round(v, 1)
            frame_rows.append([model, window['key'], row['frame'], int(bool(boxes)), rounded(nearest), rounded(best),
                               int(top is not None), rounded(shown), int(state['box'] is not None),
                               int(row['frame'] in started)])
    first = next((e for e in events if e['frame'] in distance), None)
    counts['first_any'] = int(first is not None)
    counts['first_on_drone'] = int(first is not None and distance[first['frame']] is not None
                                   and distance[first['frame']] <= TRACKED_PX)
    start, held = first_run(flags)
    counts.update(first_tracked=start, held=held, after=len(flags) - start if start is not None else 0,
                  losses=sum(e['kind'] == 'reacquisition' for e in events))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, help='JSON file: model -> window -> threshold -> counts')
    parser.add_argument('folder', type=Path, help="evaluate.py's output folder")
    parser.add_argument('plan', type=Path, help='window plan with labels')
    parser.add_argument('--labels-from', type=Path, help='plan whose labels replace those of the present windows')
    parser.add_argument('--frames', type=Path, help='gzipped CSV, one row per frame at threshold 0.25')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())['windows']
    if args.labels_from:
        relabel(plan, args.labels_from)
    results, frame_rows = {}, []
    for folder in sorted(p for p in (args.folder / 'proposals').iterdir() if p.is_dir()):
        results[folder.name] = {}
        for window in plan:
            rows = [json.loads(line) for line in (folder / f"{window['key']}.jsonl").read_text().splitlines()]
            results[folder.name][window['key']] = {
                str(t): window_counts(rows, window, t, frame_rows if args.frames and t == 0.25 else None, folder.name)
                for t in THRESHOLDS}
    args.out.write_text(json.dumps(results))
    if args.frames:
        with gzip.open(args.frames, 'wt', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(FRAME_COLUMNS)
            writer.writerows(frame_rows)
    for model, windows in results.items():
        print(model, 'drone frames', sum(w['0.25']['drone'] for w in windows.values()),
              'tracked', sum(w['0.25']['tracked'] for w in windows.values()))


if __name__ == '__main__':
    main()
