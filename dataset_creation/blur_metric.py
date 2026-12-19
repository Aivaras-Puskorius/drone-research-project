"""
Drone blur: dD = D(drone square) - median D(background squares), D = skimage blur_effect.

    python blur_metric.py measure 018_Create-Area-Route5.mp4 labels.csv real.csv --clip 018
    python blur_metric.py measure renders/route5 "renders/route5/p018_drone*_flight.csv" synth.csv
    python blur_metric.py compare real.csv synth.csv
"""
import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from skimage.measure import blur_effect

SMALL = 1.0       # square side, in drone sizes
SHIFT = 3.0       # distance to background squares, in drone sizes
N_BG = 8
MIN_BG = 4
MIN_SIDE = 7
MAX_DRONES = 300


def load_boxes(pattern, clip=None):
    tables = []
    for f in sorted(glob.glob(pattern)):
        t = pd.read_csv(f, encoding="utf-8-sig")
        if "box_x0" in t:  # real labels.csv, frames from 0
            if clip is not None:
                t = t[t["clip"].astype(str).str.startswith(clip)]
            t = t.rename(columns={"box_x0": "x0", "box_y0": "y0", "box_x1": "x1", "box_y1": "y1"})
            t["frame_img"] = t["frame"]
            t["pad"] = 0.0
        else:  # Blender add-on CSV, frames from 1
            t = t[t["bbox_visible"].astype(bool)]
            t = t.rename(columns={"bbox_xmin_px": "x0", "bbox_ymin_px": "y0",
                                  "bbox_xmax_px": "x1", "bbox_ymax_px": "y1"})
            t["frame_img"] = t["frame"] - 1
            t["pad"] = 0.5
        tables.append(t[["frame_img", "frame", "x0", "y0", "x1", "y1", "pad"]])
    if not tables:
        raise SystemExit(f"no box CSV found: {pattern}")
    return pd.concat(tables, ignore_index=True)


def read_frame(images, cap, frame_img, frame):
    if cap is None:
        return cv2.imread(os.path.join(images, f"f_{int(frame):04d}.png"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_img))
    ok, img = cap.read()
    return img if ok else None


def square(cx, cy, side, W, H):
    h = side / 2
    x0, y0, x1, y1 = (int(round(v)) for v in (cx - h, cy - h, cx + h, cy + h))
    return (x0, y0, x1, y1) if x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H else None


def overlaps(q, boxes):
    return any(not (q[2] <= b[0] or b[2] <= q[0] or q[3] <= b[1] or b[3] <= q[1]) for b in boxes)


def measure_drone(gray, box, all_boxes, pad_frac):
    H, W = gray.shape
    x0, y0, x1, y1 = box
    cx, cy, size = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
    side = SMALL * size
    s = square(cx, cy, side, W, H)
    if s is None or side < MIN_SIDE:
        return None

    # background squares in a ring around the drone, skipping any that touch a drone
    pad = pad_frac * size
    keep_out = [(a - pad, b - pad, c + pad, d + pad) for a, b, c, d in all_boxes]
    bg = []
    for k in range(N_BG):
        a = 2 * np.pi * k / N_BG
        q = square(cx + SHIFT * size * np.cos(a), cy + SHIFT * size * np.sin(a), side, W, H)
        if q is not None and not overlaps(q, keep_out):
            bg.append(q)
    if len(bg) < MIN_BG:
        return None

    D = lambda q: blur_effect(gray[q[1]:q[3], q[0]:q[2]])
    d_drone = D(s)
    d_bg = float(np.median([D(q) for q in bg]))
    return dict(size_px=size, D_drone=d_drone, D_bg=d_bg, dD=d_drone - d_bg, n_bg=len(bg))


def measure(images, boxes_pattern, out_csv, clip=None):
    boxes = load_boxes(boxes_pattern, clip)
    pick = boxes.iloc[np.linspace(0, len(boxes) - 1, min(MAX_DRONES, len(boxes))).astype(int)]
    cap = None if os.path.isdir(images) else cv2.VideoCapture(images)

    rows = []
    for (frame_img, frame), drones in pick.groupby(["frame_img", "frame"]):
        img = read_frame(images, cap, frame_img, frame)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        in_frame = boxes[boxes.frame_img == frame_img][["x0", "y0", "x1", "y1"]].values.tolist()
        for r in drones.itertuples():
            m = measure_drone(gray, (r.x0, r.y0, r.x1, r.y1), in_frame, r.pad)
            if m:
                rows.append(dict(frame=int(frame), **m))

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"{len(df)} drones -> {out_csv}")
    print(df[["size_px", "D_drone", "D_bg", "dD"]].median().round(3).to_string())


def compare(csv_a, csv_b):
    a, b = pd.read_csv(csv_a), pd.read_csv(csv_b)
    print(f"{'':8s}{os.path.basename(csv_a):>14s}{os.path.basename(csv_b):>14s}   Mann-Whitney p")
    for c in ["D_drone", "D_bg", "dD"]:
        p = mannwhitneyu(a[c], b[c]).pvalue
        print(f"{c:8s}{a[c].median():14.3f}{b[c].median():14.3f}   {p:.2g}")
    print(f"n       {len(a):14d}{len(b):14d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("images", help=".mp4 or folder with f_0001.png ...")
    m.add_argument("boxes", help="labels.csv or add-on *_flight.csv (glob allowed)")
    m.add_argument("out")
    m.add_argument("--clip")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "measure":
        measure(args.images, args.boxes, args.out, args.clip)
    else:
        compare(args.a, args.b)
