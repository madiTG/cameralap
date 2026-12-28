"""Testy modeli danych oraz zapisu/odczytu profilu i raportu sesji."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from cameralap.models import (
    RACE_MODE_BEST_LAP,
    ActivationZone,
    ColorSample,
    DetectionSettings,
    Profile,
    RaceSettings,
    TimingSettings,
    TrackedObject,
)
from cameralap.storage import (
    PROFILE_FILENAME,
    SessionLogger,
    StorageError,
    create_session_log_path,
    load_profile,
    save_profile,
)
from cameralap.timing import SessionTimer


class ActivationZoneTests(unittest.TestCase):
    def test_normalizes_coordinates(self) -> None:
        zone = ActivationZone(0.8, 1.2, -0.2, 0.4).normalized()
        self.assertEqual((zone.x1, zone.y1, zone.x2, zone.y2), (0.0, 0.4, 0.8, 1.0))
        self.assertAlmostEqual(zone.width, 0.8)
        self.assertAlmostEqual(zone.height, 0.6)

    def test_contains_inclusive(self) -> None:
        zone = ActivationZone(0.25, 0.5, 0.75, 0.9)
        self.assertTrue(zone.contains(0.5, 0.7))
        self.assertTrue(zone.contains(0.25, 0.5))
        self.assertFalse(zone.contains(0.24, 0.7))
        self.assertFalse(zone.contains(0.5, 0.49))


class ModelsTests(unittest.TestCase):
    def test_detection_settings_are_clamped(self) -> None:
        settings = DetectionSettings(
            hue_tolerance=500,
            sv_margin=-10,
            min_area_pct=10.0,
            max_area_pct=2.0,
        ).normalized()
        self.assertEqual(settings.hue_tolerance, 90)
        self.assertEqual(settings.sv_margin, 0)
        self.assertGreater(settings.max_area_pct, settings.min_area_pct)
        self.assertLessEqual(settings.max_area_pct, 95.0)

    def test_timing_settings_are_clamped(self) -> None:
        self.assertEqual(TimingSettings().min_lap_time, 1.5)
        self.assertEqual(TimingSettings().first_lap_grace_time, 3.0)
        self.assertEqual(TimingSettings().normalized().min_lap_time, 1.5)
        self.assertEqual(TimingSettings().normalized().first_lap_grace_time, 3.0)
        self.assertEqual(TimingSettings(min_lap_time=-5).normalized().min_lap_time, 0.0)
        self.assertEqual(TimingSettings(min_lap_time=120).normalized().min_lap_time, 60.0)
        self.assertEqual(
            TimingSettings(first_lap_grace_time=-1).normalized().first_lap_grace_time,
            0.0,
        )
        self.assertEqual(
            TimingSettings(first_lap_grace_time=999).normalized().first_lap_grace_time,
            60.0,
        )
        # Starszy profil bez nowego pola dostaje domyślny grace pierwszego okrążenia.
        old = TimingSettings.from_dict({"min_lap_time": 2.0})
        self.assertEqual(old.min_lap_time, 2.0)
        self.assertEqual(old.first_lap_grace_time, 3.0)
        self.assertEqual(
            TimingSettings.from_dict({"first_lap_grace_time": "zły"}).first_lap_grace_time,
            3.0,
        )

    def test_profile_round_trip(self) -> None:
        sample = ColorSample(
            name="czerwony",
            hue_center=178.5,
            s_low=140,
            s_high=255,
            v_low=90,
            v_high=250,
            rgb=(220, 30, 40),
        )
        obj = TrackedObject(name="Auto Żółć", colors=[sample])
        profile = Profile(
            camera_index=2,
            camera_fps=60,
            zone=ActivationZone(0.1, 0.2, 0.3, 0.9),
            objects=[obj],
            detection=DetectionSettings(hue_tolerance=14, sv_margin=50),
            timing=TimingSettings(min_lap_time=2.0, first_lap_grace_time=4.5),
            race=RaceSettings(
                enabled=True,
                laps=30,
                mode=RACE_MODE_BEST_LAP,
                starter_enabled=False,
                direction_lock_enabled=False,
            ),
        )

        restored = Profile.from_dict(json.loads(json.dumps(profile.to_dict())))

        self.assertEqual(restored.camera_index, 2)
        self.assertEqual(restored.camera_fps, 60)
        self.assertEqual(len(restored.objects), 1)
        self.assertEqual(restored.objects[0].id, obj.id)
        self.assertEqual(restored.objects[0].name, "Auto Żółć")
        self.assertEqual(restored.objects[0].colors[0].name, "czerwony")
        self.assertEqual(restored.objects[0].colors[0].rgb, (220, 30, 40))
        self.assertAlmostEqual(restored.zone.x2, 0.3)
        self.assertEqual(restored.detection.hue_tolerance, 14)
        self.assertEqual(restored.timing.min_lap_time, 2.0)
        self.assertEqual(restored.timing.first_lap_grace_time, 4.5)
        self.assertTrue(restored.race.enabled)
        self.assertEqual(restored.race.laps, 30)
        self.assertEqual(restored.race.mode, RACE_MODE_BEST_LAP)
        self.assertFalse(restored.race.starter_enabled)
        self.assertFalse(restored.race.direction_lock_enabled)

    def test_profile_skips_damaged_entries(self) -> None:
        data = {
            "camera_index": 1,
            "objects": [
                {"name": "Dobre", "colors": [{"name": "zielony", "hue_center": 60}, "zły"]},
                {"name": ""},
                "kompletnie zły",
                {"name": "Drugie", "id": "zły:id", "colors": []},
            ],
            "detection": {"hue_tolerance": "nie-liczba"},
        }
        profile = Profile.from_dict(data)
        self.assertEqual([obj.name for obj in profile.objects], ["Dobre", "Drugie"])
        self.assertNotIn(":", profile.objects[1].id)
        self.assertEqual(profile.detection.hue_tolerance, 12)

    def test_profile_fps_defaults_and_clamps(self) -> None:
        legacy = Profile.from_dict({"camera_index": 0})
        self.assertEqual(legacy.camera_fps, 30)
        self.assertEqual(Profile.from_dict({"camera_fps": "zły"}).camera_fps, 30)
        self.assertEqual(Profile.from_dict({"camera_fps": 1000}).camera_fps, 240)
        self.assertEqual(Profile.from_dict({"camera_fps": 1}).camera_fps, 5)
        self.assertEqual(Profile(camera_fps=60).to_dict()["camera_fps"], 60)

    def test_profile_camera_resolution_defaults_and_validation(self) -> None:
        self.assertEqual((Profile().camera_width, Profile().camera_height), (1280, 720))
        legacy = Profile.from_dict({"camera_index": 0})
        self.assertEqual((legacy.camera_width, legacy.camera_height), (1280, 720))
        full_hd = Profile.from_dict({"camera_width": 1920, "camera_height": 1080})
        self.assertEqual((full_hd.camera_width, full_hd.camera_height), (1920, 1080))
        invalid = Profile.from_dict({"camera_width": 999, "camera_height": 333})
        self.assertEqual((invalid.camera_width, invalid.camera_height), (1280, 720))
        self.assertEqual(
            (Profile(camera_width=640, camera_height=480).to_dict()["camera_width"],
             Profile(camera_width=640, camera_height=480).to_dict()["camera_height"]),
            (640, 480),
        )

    def test_profile_rejects_non_object(self) -> None:
        with self.assertRaises(ValueError):
            Profile.from_dict([1, 2, 3])


class StorageTests(unittest.TestCase):
    def test_save_and_load_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.assertIsNone(load_profile(directory))

            profile = Profile(
                camera_index=1,
                camera_fps=60,
                zone=ActivationZone(0.2, 0.2, 0.4, 0.8),
                objects=[
                    TrackedObject(
                        name="Auto 1",
                        colors=[
                            ColorSample("niebieski", 120.0, 100, 255, 50, 240, (20, 40, 230))
                        ],
                    )
                ],
            )
            path = save_profile(profile, directory)
            self.assertEqual(path.name, PROFILE_FILENAME)
            self.assertTrue(path.exists())

            loaded = load_profile(directory)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.camera_index, 1)
            self.assertEqual(loaded.camera_fps, 60)
            self.assertEqual(loaded.objects[0].colors[0].name, "niebieski")
            self.assertTrue(loaded.saved_at)

    def test_load_corrupted_profile_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / PROFILE_FILENAME).write_text("{to nie jest json", encoding="utf-8")
            with self.assertRaises(StorageError):
                load_profile(directory)

    def test_session_log_path_is_unique(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            started = datetime(2026, 12, 27, 14, 5, 0)
            first = create_session_log_path(directory, started)
            self.assertEqual(first.name, "sesja_20261227_140500.txt")
            first.write_text("x", encoding="utf-8")
            second = create_session_log_path(directory, started)
            self.assertEqual(second.name, "sesja_20261227_140500_2.txt")

    def test_session_logger_writes_header_events_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            obj = TrackedObject(name="Auto 1")
            profile = Profile(
                zone=ActivationZone(0.4, 0.1, 0.5, 0.9),
                objects=[obj],
            )
            started = datetime(2026, 12, 27, 14, 5, 0)

            class FakeClock:
                value = 10.0

                def __call__(self) -> float:
                    return self.value

            clock = FakeClock()
            timer = SessionTimer(profile.objects, min_lap_time=1.0, clock=clock)
            timer.start(started)

            path = create_session_log_path(directory, started)
            logger = SessionLogger(path, profile, directory / PROFILE_FILENAME, 0, started)
            clock.value += 4.0
            rec = timer.register_crossing(obj.id)
            assert rec is not None
            logger.log_lap(rec, obj.name)
            clock.value += 1.0
            logger.log_note(
                datetime(2026, 12, 27, 14, 5, 5),
                timer.elapsed(),
                "PAUZA",
            )
            clock.value += 3.0
            end_wall = datetime(2026, 12, 27, 14, 5, 8)
            timer.stop(end_wall)
            logger.write_summary(timer, end_wall)
            logger.close()

            text = path.read_text(encoding="utf-8")
            self.assertIn("CAMERA LAP - RAPORT SESJI", text)
            self.assertIn("AUTO: Auto 1 | OKRĄŻENIE: 1", text)
            self.assertIn("CZAS OKR.: 00:04.000", text)
            self.assertIn("PAUZA", text)
            self.assertIn("--- PODSUMOWANIE ---", text)
            self.assertIn("Auto 1: okrążenia=1 | najlepsze=00:04.000", text)
            self.assertIn("--- KONIEC RAPORTU ---", text)


if __name__ == "__main__":
    unittest.main()
