"""가장자리 추적과 한글 미검출 시 자리 추정 테스트."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import cv2 as cv
from PIL import Image, ImageDraw, ImageFont
import korean
from analysis_plate import track


def plate_video(path, positions):
    plate = Image.new('RGB', (240, 60), 'white')
    ImageDraw.Draw(plate).text((120, 26), '123가4567', anchor='mm', fill='black',
                               font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf', 46))
    video = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*'MJPG'), 30, (640, 360))
    for x, y in positions:
        a = np.full((360, 640, 3), 85, np.uint8)
        a[y:y + 60, x:x + 240] = np.asarray(plate)
        video.write(a)
    video.release()


def digit(x, score=.8):
    return dict(char='1', score=score, box=[x - 20, 30, 40, 100])


class TestEdgeTracking(unittest.TestCase):
    def check(self, positions):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'edge.avi'
            plate_video(path, positions)
            x, y = positions[0]
            rows = track(path, 0, (x, y, 240, 60), len(positions) - 1, lambda _: None)
        self.assertEqual(len(rows), len(positions))
        for (u, v), (_, box, _, _) in zip(positions, rows):
            self.assertLessEqual(abs(box[0] - u), 2)
            self.assertLessEqual(abs(box[1] - v), 2)

    def test_left_edge(self):
        self.check([(3 + i * 4, 150) for i in range(15)])

    def test_top_edge(self):
        self.check([(200, 2 + i * 3) for i in range(15)])


class TestSeekGuard(unittest.TestCase):
    def test_view_must_match_seed_frame(self):
        box = (100, 150, 240, 60)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'seek.avi'
            plate_video(path, [(100 + i * 4, 150) for i in range(10)])
            cap = cv.VideoCapture(str(path))
            frames = [cv.cvtColor(cap.read()[1], cv.COLOR_BGR2GRAY) for _ in range(10)]
            cap.release()
            x, y, w, h = box
            shown = frames[5][y:y + h, x:x + w]
            other = frames[6][y:y + h, x:x + w]
            self.assertEqual(len(track(path, 5, box, 2, lambda _: None, shown)), 5)
            with self.assertRaisesRegex(ValueError, '프레임 위치'):
                track(path, 5, box, 2, lambda _: None, other)


class TestHangulGap(unittest.TestCase):
    def test_three_digit_prefix(self):
        hits = [digit(x) for x in (60, 140, 220, 380, 460, 540, 620)]
        self.assertAlmostEqual(korean.gap_center(hits), 300)

    def test_two_digit_prefix(self):
        hits = [digit(x) for x in (90, 170, 330, 410, 490, 570)]
        self.assertAlmostEqual(korean.gap_center(hits), 250)

    def test_no_clear_gap(self):
        hits = [digit(x) for x in (60, 140, 220, 300, 380, 460, 540)]
        self.assertIsNone(korean.gap_center(hits))

    def test_weak_digits_ignored(self):
        hits = [digit(x, .1) for x in (60, 140, 220, 380, 460, 540, 620)]
        self.assertIsNone(korean.gap_center(hits))

    def test_geometry_without_hangul(self):
        items = [dict(glyphs=[digit(x + d) for x in (60, 140, 220, 380, 460, 540, 620)]) for d in (0, 3)]
        geometry = korean.text_geometry(items, '판독 보류')
        self.assertIsNotNone(geometry)
        self.assertEqual(geometry['prefix'], 3)


if __name__ == '__main__':
    unittest.main()
