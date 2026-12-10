import unittest

import numpy as np
from ultralytics.data import augment

ULTRALYTICS = augment.RandomHSV.apply_image  # taken before colour_changes replaces it

from drone_model import colour_changes  # noqa: E402

GAINS = (0.015, 0.7, 0.4)  # hsv_h, hsv_s, hsv_v of configs/train.yaml
TILE = np.random.default_rng(1).integers(0, 256, (64, 64, 5), dtype=np.uint8)


def run(apply, image, seed, gains=GAINS):
    """The changed image, and the next value of numpy's global generator after the call."""
    np.random.seed(seed)
    out = apply(augment.RandomHSV(*gains), {'img': image.copy()})['img']
    return out, np.random.uniform()


class ColourChanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        colour_changes.install()

    def test_installed(self):
        self.assertIs(augment.RandomHSV.apply_image, colour_changes.apply_image)
        colour_changes.install()  # a second call changes nothing
        self.assertIs(colour_changes._ULTRALYTICS, ULTRALYTICS)

    def test_three_channel_images_as_ultralytics(self):
        for seed in range(20):
            expected, after_expected = run(ULTRALYTICS, TILE[:, :, :3], seed)
            out, after = run(colour_changes.apply_image, TILE[:, :, :3], seed)
            self.assertTrue(np.array_equal(out, expected))
            self.assertEqual(after, after_expected)

    def test_colour_frame_as_ultralytics(self):
        for seed in range(20):
            out, after = run(colour_changes.apply_image, TILE, seed)
            expected, after_expected = run(ULTRALYTICS, TILE[:, :, :3], seed)
            self.assertTrue(np.array_equal(out[:, :, :3], expected))  # same change from the same random draws
            self.assertEqual(after, after_expected)
            self.assertFalse(np.array_equal(expected, TILE[:, :, :3]))

    def test_grey_frames_get_the_brightness_change(self):
        for seed in range(20):
            out, _ = run(colour_changes.apply_image, TILE, seed)
            np.random.seed(seed)
            gain = np.random.uniform(-1, 1, 3)[2] * GAINS[2]
            lut = np.clip(np.arange(256) * (gain + 1), 0, 255).astype(np.uint8)
            self.assertTrue(np.array_equal(out[:, :, 3:], lut[TILE[:, :, 3:]]))
            self.assertFalse(np.array_equal(out[:, :, 3:], TILE[:, :, 3:]))

    def test_zero_gains_leave_the_tile(self):
        out, after = run(colour_changes.apply_image, TILE, 0, gains=(0, 0, 0))
        np.random.seed(0)
        self.assertTrue(np.array_equal(out, TILE))
        self.assertEqual(after, np.random.uniform())  # no random draw, as in ultralytics

    def test_rejects_16_bit_tiles(self):
        with self.assertRaises(ValueError):
            run(colour_changes.apply_image, TILE.astype(np.uint16), 0)


if __name__ == '__main__':
    unittest.main()
