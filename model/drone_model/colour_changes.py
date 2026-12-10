"""Ultralytics' colour changes (hsv_h, hsv_s, hsv_v) on 5-channel tiles.

Ultralytics 8.4.160 leaves every training image without exactly 3 channels unchanged (data/augment.py,
RandomHSV.apply_image). install() replaces that method. A 5-channel tile (B, G, R of the current frame, then the
aligned gray frames from 2 and 4 frames earlier) gets Ultralytics' own change on its colour channels, from the same
random draws, and both gray frames get the same brightness change as the colour frame's value channel. A brightness
change then acts on all three frames like a camera exposure change and adds no difference between them. Hue and
saturation have no gray counterpart. 3-channel images go to Ultralytics' code unchanged. With all three gains at 0
nothing changes and no random number is drawn, as in Ultralytics.
"""
from __future__ import annotations

import cv2
import numpy as np
import ultralytics
from ultralytics.data import augment

_ULTRALYTICS = augment.RandomHSV.apply_image


def apply_image(self, labels: dict, params: dict | None = None) -> dict:
    img = labels['img']
    if img.shape[-1] != 5:
        return _ULTRALYTICS(self, labels, params)
    if img.dtype != np.uint8:
        raise ValueError(f'colour changes expect 8-bit tiles, got {img.dtype}')
    if self.hgain or self.sgain or self.vgain:
        # WARN: these lines repeat RandomHSV.apply_image of ultralytics 8.4.160, so that the colour channels change
        # exactly as a 3-channel image would. install() refuses other versions until they are compared.
        r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain]
        x = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x + r[0] * 180) % 180).astype(np.uint8)
        lut_sat = np.clip(x * (r[1] + 1), 0, 255).astype(np.uint8)
        lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(np.uint8)
        lut_sat[0] = 0
        hue, sat, val = cv2.split(cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_BGR2HSV))
        changed = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        img[:, :, :3] = cv2.cvtColor(changed, cv2.COLOR_HSV2BGR)
        img[:, :, 3:] = lut_val[img[:, :, 3:]]
    return labels


def install() -> None:
    """Use apply_image for every RandomHSV in this process and in data loader processes forked from it."""
    if ultralytics.__version__ != '8.4.160':
        raise RuntimeError(f'colour_changes.py follows ultralytics 8.4.160, found {ultralytics.__version__}')
    augment.RandomHSV.apply_image = apply_image
