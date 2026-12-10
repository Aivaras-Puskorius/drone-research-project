import unittest

from drone_model.measures import first_run, window_counts


def proposal(x, y, confidence):
    return {'x': x, 'y': y, 'xyxy': [x - 5, y - 5, x + 5, y + 5], 'confidence': confidence}


def window(boxes):
    """A window of consecutive frames from 100, labels per frame (None: no label, []: no drone)."""
    return {'key': 'w', 'dimensions': [1920, 1080], 'fps': 30.0, 'start': 100, 'count': len(boxes),
            'references': [{'source_frame_zero_based': 100 + i, 'boxes_xywh': b} for i, b in enumerate(boxes)]}


def rows(proposals):
    return [{'frame': 100 + i, 'proposals': p, 'background_shift': [0.0, 0.0]} for i, p in enumerate(proposals)]


class FirstRun(unittest.TestCase):
    def test_runs(self):
        self.assertEqual(first_run([False, True, True, False, True]), (1, 2))
        self.assertEqual(first_run([False, False]), (None, 0))
        self.assertEqual(first_run([True]), (0, 1))


class WindowCounts(unittest.TestCase):
    def test_drone_followed_from_the_fourth_hit(self):
        boxes = [[[490 + 2 * i, 290, 20, 20]] for i in range(10)]
        found = [[proposal(500 + 2 * i, 300, 0.9), proposal(900, 700, 0.3)] for i in range(10)]
        c = window_counts(rows(found), window(boxes), 0.25, None, 'm')
        self.assertEqual((c['drone'], c['detected'], c['best'], c['best_false']), (10, 10, 10, 0))
        # 4 hits start the track, so a box is shown from the fourth frame on
        self.assertEqual((c['tracked'], c['shown'], c['false']), (7, 7, 0))
        self.assertEqual((c['first_tracked'], c['held'], c['after']), (3, 7, 7))
        self.assertEqual((c['first_any'], c['first_on_drone'], c['losses']), (1, 1, 0))

    def test_stronger_box_elsewhere_is_followed(self):
        boxes = [[[490, 290, 20, 20]] for _ in range(10)]
        found = [[proposal(500, 300, 0.4), proposal(900, 700, 0.8)] for _ in range(10)]
        c = window_counts(rows(found), window(boxes), 0.25, None, 'm')
        self.assertEqual((c['detected'], c['best'], c['best_false']), (10, 0, 10))
        self.assertEqual((c['tracked'], c['false'], c['first_on_drone']), (0, 7, 0))
        self.assertEqual(c['first_tracked'], None)

    def test_threshold_and_unlabelled_and_empty_frames(self):
        boxes = [None, [], [], [[490, 290, 20, 20]]]
        found = [[proposal(500, 300, 0.9)], [proposal(500, 300, 0.3)], [], [proposal(500, 300, 0.3)]]
        frame_rows = []
        c = window_counts(rows(found), window(boxes), 0.5, None, 'm')
        self.assertEqual((c['drone'], c['empty'], c['best_empty'], c['detected']), (1, 2, 0, 0))
        c = window_counts(rows(found), window(boxes), 0.25, frame_rows, 'm')
        self.assertEqual((c['empty'], c['best_empty'], c['detected']), (2, 1, 1))
        self.assertEqual([r[2] for r in frame_rows], [101, 102, 103])  # the unlabelled frame is skipped


if __name__ == '__main__':
    unittest.main()
