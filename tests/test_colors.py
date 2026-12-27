"""Testy próbkowania kolorów, masek HSV i trackera autek."""

from __future__ import annotations

import unittest
from dataclasses import replace

import cv2
import numpy as np

from cameralap.colors import (
    ColorTracker,
    build_color_sample,
    mask_for_object,
    mask_for_sample,
    suggest_color_name,
)
from cameralap.models import ColorSample, DetectionSettings, TrackedObject


def solid_bgr(rgb: tuple[int, int, int], width: int = 60, height: int = 40) -> np.ndarray:
    b, g, r = rgb[2], rgb[1], rgb[0]
    return np.full((height, width, 3), (b, g, r), dtype=np.uint8)


def draw_rect_rgb(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    rgb: tuple[int, int, int],
) -> None:
    bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
    cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, thickness=-1)


RED = (230, 30, 30)
GREEN = (30, 210, 45)
BLUE = (30, 60, 230)


def hue_distance(a: float, b: float) -> float:
    diff = abs(a - b) % 180.0
    return min(diff, 180.0 - diff)


class ColorSampleTests(unittest.TestCase):
    def test_build_sample_for_basic_colors(self) -> None:
        cases = [
            (RED, "czerwony", 0.0),
            (GREEN, "zielony", 60.0),
            (BLUE, "niebieski", 115.5),
        ]
        for rgb, expected_name, expected_hue in cases:
            with self.subTest(color=expected_name):
                sample = build_color_sample(solid_bgr(rgb))
                self.assertLess(hue_distance(sample.hue_center, expected_hue), 4.0)
                self.assertEqual(suggest_color_name(sample.hue_center), expected_name)
                for actual, expected in zip(sample.rgb, rgb):
                    self.assertAlmostEqual(actual, expected, delta=2)
                self.assertGreaterEqual(sample.s_high, 200)
                self.assertGreaterEqual(sample.s_low, 180)

    def test_rejects_gray_and_tiny_samples(self) -> None:
        gray = np.full((20, 20, 3), 128, dtype=np.uint8)
        with self.assertRaises(ValueError):
            build_color_sample(gray)

        tiny = np.full((2, 2, 3), (30, 30, 230), dtype=np.uint8)  # tylko 4 piksele
        with self.assertRaises(ValueError):
            build_color_sample(tiny)

        almost_gray = np.full((20, 20, 3), 120, dtype=np.uint8)
        almost_gray[0:2, 0:2] = (30, 30, 230)  # 4 kolorowe piksele na 400
        with self.assertRaises(ValueError):
            build_color_sample(almost_gray)

    def test_suggest_color_names(self) -> None:
        self.assertEqual(suggest_color_name(0), "czerwony")
        self.assertEqual(suggest_color_name(178), "czerwony")
        self.assertEqual(suggest_color_name(25), "żółty")
        self.assertEqual(suggest_color_name(90), "turkusowy")
        self.assertEqual(suggest_color_name(140), "fioletowy")
        self.assertEqual(suggest_color_name(165), "różowy")


class MaskTests(unittest.TestCase):
    def test_red_hue_wraps_around_zero(self) -> None:
        hsv = np.zeros((60, 120, 3), dtype=np.uint8)
        hsv[:, 0:40] = (178, 220, 220)
        hsv[:, 40:80] = (2, 220, 220)
        hsv[:, 80:120] = (60, 220, 220)  # zielony - nie powinien pasować

        sample = ColorSample(
            name="czerwony",
            hue_center=179.0,
            s_low=150,
            s_high=255,
            v_low=100,
            v_high=255,
            rgb=(230, 30, 30),
        )
        settings = DetectionSettings(hue_tolerance=10, sv_margin=20)
        mask = mask_for_sample(hsv, sample, settings)

        self.assertGreater(int(mask[:, 0:40].sum()), 0)
        self.assertGreater(int(mask[:, 40:80].sum()), 0)
        self.assertEqual(int(mask[:, 80:120].sum()), 0)

    def test_sv_margin_limits(self) -> None:
        hsv = np.full((40, 40, 3), (120, 200, 200), dtype=np.uint8)
        sample = ColorSample("niebieski", 120.0, 180, 220, 180, 220, (30, 60, 230))

        tight = mask_for_sample(
            hsv,
            sample,
            DetectionSettings(hue_tolerance=8, sv_margin=0),
        )
        self.assertGreater(int(tight.sum()), 0)

        hsv_dark = np.full((40, 40, 3), (120, 200, 100), dtype=np.uint8)
        no_margin = mask_for_sample(
            hsv_dark,
            sample,
            DetectionSettings(hue_tolerance=8, sv_margin=0),
        )
        wide_margin = mask_for_sample(
            hsv_dark,
            sample,
            DetectionSettings(hue_tolerance=8, sv_margin=100),
        )
        self.assertEqual(int(no_margin.sum()), 0)
        self.assertGreater(int(wide_margin.sum()), 0)

    def test_object_without_colors_returns_none(self) -> None:
        hsv = np.zeros((10, 10, 3), dtype=np.uint8)
        self.assertIsNone(mask_for_object(hsv, TrackedObject(name="Puste"), DetectionSettings()))


class ColorTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = DetectionSettings()  # min 0.03%, max 25%
        self.tracker = ColorTracker()
        self.red_sample = build_color_sample(solid_bgr(RED), "czerwony")
        self.green_sample = build_color_sample(solid_bgr(GREEN), "zielony")
        self.blue_sample = build_color_sample(solid_bgr(BLUE), "niebieski")

    def test_detects_three_cars_with_different_colors(self) -> None:
        frame = np.full((480, 640, 3), (15, 15, 18), dtype=np.uint8)
        draw_rect_rgb(frame, 60, 80, 109, 119, RED)      # 50x40
        draw_rect_rgb(frame, 280, 200, 329, 239, GREEN)  # 50x40
        draw_rect_rgb(frame, 500, 320, 549, 359, BLUE)   # 50x40

        objects = [
            TrackedObject(name="Czerwone", colors=[self.red_sample]),
            TrackedObject(name="Zielone", colors=[self.green_sample]),
            TrackedObject(name="Niebieskie", colors=[self.blue_sample]),
        ]
        detections = self.tracker.detect(frame, objects, self.settings)
        self.assertEqual(len(detections), 3)
        self.assertEqual([d.name for d in detections], ["Czerwone", "Zielone", "Niebieskie"])

        self.assertAlmostEqual(detections[0].center[0], 85.0, delta=4.0)
        self.assertAlmostEqual(detections[0].center[1], 100.0, delta=4.0)
        self.assertAlmostEqual(detections[1].center[0], 305.0, delta=4.0)
        self.assertAlmostEqual(detections[1].center[1], 220.0, delta=4.0)
        self.assertAlmostEqual(detections[2].center[0], 525.0, delta=4.0)
        self.assertAlmostEqual(detections[2].center[1], 340.0, delta=4.0)

    def test_area_filters(self) -> None:
        frame = np.full((480, 640, 3), (15, 15, 18), dtype=np.uint8)
        draw_rect_rgb(frame, 100, 100, 119, 119, RED)  # 20x20 = 400 px
        obj = TrackedObject(name="Czerwone", colors=[self.red_sample])

        # 400 px to ok. 0.13% klatki 640x480.
        detected = self.tracker.detect(frame, [obj], self.settings)
        self.assertEqual(len(detected), 1)

        too_big_min = DetectionSettings(min_area_pct=1.0, max_area_pct=25.0)
        self.assertEqual(self.tracker.detect(frame, [obj], too_big_min), [])

        too_small_max = DetectionSettings(min_area_pct=0.01, max_area_pct=0.05)
        self.assertEqual(self.tracker.detect(frame, [obj], too_small_max), [])

    def test_multiple_colors_on_one_car(self) -> None:
        frame = np.full((480, 640, 3), (15, 15, 18), dtype=np.uint8)
        draw_rect_rgb(frame, 60, 100, 139, 179, RED)     # większa plamka
        draw_rect_rgb(frame, 90, 150, 129, 189, GREEN)   # mniejsza plamka obok
        obj = TrackedObject(
            name="Wielokolorowe",
            colors=[self.green_sample, self.red_sample],
        )
        detections = self.tracker.detect(frame, [obj], self.settings)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].object_id, obj.id)
        # Powinna zostać wybrana większa plamka (czerwona).
        self.assertAlmostEqual(detections[0].center[0], 100.0, delta=8.0)
        self.assertAlmostEqual(detections[0].center[1], 140.0, delta=8.0)

    def test_same_blob_is_not_assigned_to_two_objects(self) -> None:
        frame = np.full((480, 640, 3), (15, 15, 18), dtype=np.uint8)
        draw_rect_rgb(frame, 200, 200, 259, 259, RED)
        obj_a = TrackedObject(name="A", colors=[self.red_sample])
        obj_b = TrackedObject(name="B", colors=[replace(self.red_sample)])

        detections = self.tracker.detect(frame, [obj_a, obj_b], self.settings)
        self.assertEqual(len(detections), 1)

    def test_two_blobs_two_objects_with_same_color(self) -> None:
        frame = np.full((480, 640, 3), (15, 15, 18), dtype=np.uint8)
        draw_rect_rgb(frame, 60, 200, 119, 259, RED)
        draw_rect_rgb(frame, 420, 200, 479, 259, RED)
        obj_a = TrackedObject(name="A", colors=[self.red_sample])
        obj_b = TrackedObject(name="B", colors=[replace(self.red_sample)])

        detections = self.tracker.detect(frame, [obj_a, obj_b], self.settings)
        self.assertEqual(len(detections), 2)
        self.assertEqual(len({d.object_id for d in detections}), 2)
        centers_x = sorted(d.center[0] for d in detections)
        self.assertAlmostEqual(centers_x[0], 90.0, delta=5.0)
        self.assertAlmostEqual(centers_x[1], 450.0, delta=5.0)

    def test_empty_or_dark_frame_returns_no_detections(self) -> None:
        frame = np.full((480, 640, 3), (15, 15, 18), dtype=np.uint8)
        obj = TrackedObject(name="Czerwone", colors=[self.red_sample])
        self.assertEqual(self.tracker.detect(frame, [obj], self.settings), [])
        self.assertEqual(self.tracker.detect(None, [obj], self.settings), [])
        self.assertEqual(self.tracker.detect(frame, [], self.settings), [])


if __name__ == "__main__":
    unittest.main()
