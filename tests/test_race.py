"""Testy trybów wyścigu, klasyfikacji i raportu wyścigu."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from cameralap.models import (
    RACE_MODE_BEST_LAP,
    RACE_MODE_FIRST_TO_FINISH,
    RaceSettings,
    TrackedObject,
)
from cameralap.storage import SessionLogger, create_session_log_path
from cameralap.timing import RaceController, SessionTimer


class FakeClock:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class RaceTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.car_a = TrackedObject(name="Auto A")
        self.car_b = TrackedObject(name="Auto B")
        self.clock = FakeClock()
        self.timer = SessionTimer(
            [self.car_a, self.car_b],
            min_lap_time=0.0,
            first_lap_grace_time=0.0,
            clock=self.clock,
        )
        self.timer.start(datetime(2026, 12, 27, 15, 0, 0))

    def complete_lap(self, car: TrackedObject, seconds: float):
        self.clock.advance(seconds)
        record = self.timer.register_crossing(car.id)
        self.assertIsNotNone(record)
        return record


class RaceControllerFirstToFinishTests(RaceTestBase):
    def make_controller(self, laps: int = 3) -> RaceController:
        return RaceController(
            [self.car_a, self.car_b],
            RaceSettings(enabled=True, laps=laps, mode=RACE_MODE_FIRST_TO_FINISH),
        )

    def test_first_car_to_target_wins_and_ends_race(self) -> None:
        controller = self.make_controller(3)

        self.complete_lap(self.car_a, 2.0)
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_a.id))
        self.complete_lap(self.car_b, 1.0)  # t=3
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_b.id))
        self.assertEqual(controller.leader_summary(self.timer), "prowadzi Auto A (1/3 okr.)")

        self.complete_lap(self.car_a, 2.0)  # t=5, A ma 2 okr.
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_a.id))
        self.assertEqual(controller.leader_summary(self.timer), "prowadzi Auto A (2/3 okr.)")

        self.complete_lap(self.car_a, 2.0)  # t=7, A ma 3 okr. - koniec
        outcome = controller.on_lap_completed(self.timer, self.car_a.id)
        self.assertIsNotNone(outcome)
        assert outcome is not None
        self.assertTrue(outcome.auto)
        self.assertTrue(outcome.completed)
        self.assertEqual(outcome.winner_id, self.car_a.id)
        self.assertEqual(outcome.winner_name, "Auto A")
        self.assertAlmostEqual(outcome.winning_time or 0.0, 7.0)
        self.assertIn("Auto A wygrywa: 3 okr. w czasie 00:07.000", outcome.message)

        self.assertEqual(len(outcome.standings), 2)
        first, second = outcome.standings
        self.assertEqual(first.name, "Auto A")
        self.assertTrue(first.winner)
        self.assertTrue(first.finished)
        self.assertEqual(first.lap_count, 3)
        self.assertAlmostEqual(first.finish_time or 0.0, 7.0)
        self.assertEqual(second.name, "Auto B")
        self.assertFalse(second.winner)
        self.assertFalse(second.finished)
        self.assertEqual(second.lap_count, 1)

        self.assertTrue(controller.is_finished(self.car_a.id))
        self.assertFalse(controller.is_finished(self.car_b.id))
        # Po zakończeniu wyścigu kolejne wywołanie nie zmienia wyniku.
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_b.id))
        self.assertIs(controller.finish_manually(self.timer), outcome)

    def test_manual_finish_without_finisher_has_no_winner(self) -> None:
        controller = self.make_controller(3)
        self.complete_lap(self.car_a, 1.5)
        controller.on_lap_completed(self.timer, self.car_a.id)

        outcome = controller.finish_manually(self.timer)
        self.assertFalse(outcome.auto)
        self.assertFalse(outcome.completed)
        self.assertIsNone(outcome.winner_id)
        self.assertEqual(
            outcome.message,
            "Brak zwycięzcy - żadne autko nie ukończyło 3 okr.",
        )
        self.assertEqual(len(outcome.standings), 2)
        self.assertFalse(outcome.standings[0].winner)
        self.assertTrue(all(not s.finished for s in outcome.standings))

    def test_leader_summary_before_any_lap(self) -> None:
        controller = self.make_controller(3)
        self.assertEqual(
            controller.leader_summary(self.timer),
            "jeszcze bez ukończonego okrążenia",
        )


class RaceControllerBestLapTests(RaceTestBase):
    def make_controller(self, laps: int = 2) -> RaceController:
        return RaceController(
            [self.car_a, self.car_b],
            RaceSettings(enabled=True, laps=laps, mode=RACE_MODE_BEST_LAP),
        )

    def test_all_cars_must_finish_and_best_lap_wins(self) -> None:
        controller = self.make_controller(2)

        self.complete_lap(self.car_a, 3.0)  # t=3, A lap 3.0
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_a.id))
        self.assertEqual(
            controller.leader_summary(self.timer),
            "najlepsze okrążenie: Auto A 00:03.000",
        )

        self.complete_lap(self.car_a, 3.0)  # t=6, A kończy: best 3.0, total 6.0
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_a.id))
        self.assertTrue(controller.is_finished(self.car_a.id))
        self.assertFalse(controller.is_finished(self.car_b.id))

        self.complete_lap(self.car_b, 4.0)  # t=10, B pierwsze okr. 10.0
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_b.id))
        self.complete_lap(self.car_b, 2.0)  # t=12, B kończy: best 2.0, total 12.0
        outcome = controller.on_lap_completed(self.timer, self.car_b.id)
        self.assertIsNotNone(outcome)
        assert outcome is not None
        self.assertTrue(outcome.auto)
        self.assertTrue(outcome.completed)
        self.assertEqual(outcome.winner_id, self.car_b.id)
        self.assertEqual(outcome.winner_name, "Auto B")
        self.assertAlmostEqual(outcome.winning_time or 0.0, 2.0)
        self.assertIn(
            "Auto B wygrywa najlepszym okrążeniem 00:02.000 (2 okr.)",
            outcome.message,
        )

        # Klasyfikacja: najpierw zwycięzca (najlepsze okrążenie), potem drugi finisher.
        self.assertEqual([s.name for s in outcome.standings], ["Auto B", "Auto A"])
        self.assertTrue(outcome.standings[0].winner)
        self.assertAlmostEqual(outcome.standings[0].best_lap or 0.0, 2.0)
        self.assertAlmostEqual(outcome.standings[0].finish_time or 0.0, 12.0)
        self.assertTrue(outcome.standings[1].finished)
        self.assertFalse(outcome.standings[1].winner)
        self.assertAlmostEqual(outcome.standings[1].best_lap or 0.0, 3.0)

    def test_manual_finish_ranks_only_cars_that_completed_distance(self) -> None:
        controller = self.make_controller(3)

        self.complete_lap(self.car_a, 2.0)  # A lap 2
        self.complete_lap(self.car_b, 3.0)  # B lap 5
        self.complete_lap(self.car_a, 1.5)  # A lap 1.5
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_a.id))
        self.complete_lap(self.car_a, 1.5)  # A kończy 3 okr., best 1.5, total 8
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_a.id))
        self.complete_lap(self.car_b, 2.0)  # B ma dopiero 2 okr.
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_b.id))

        outcome = controller.finish_manually(self.timer)
        self.assertFalse(outcome.auto)
        self.assertTrue(outcome.completed)
        self.assertEqual(outcome.winner_id, self.car_a.id)
        self.assertAlmostEqual(outcome.winning_time or 0.0, 1.5)
        self.assertEqual(len(outcome.standings), 2)
        self.assertEqual(outcome.standings[0].name, "Auto A")
        self.assertTrue(outcome.standings[0].winner)
        self.assertTrue(outcome.standings[0].finished)
        self.assertEqual(outcome.standings[1].name, "Auto B")
        self.assertFalse(outcome.standings[1].finished)
        self.assertEqual(outcome.standings[1].lap_count, 2)

    def test_manual_finish_before_any_finisher_has_no_winner(self) -> None:
        controller = self.make_controller(3)
        self.complete_lap(self.car_a, 2.0)
        self.complete_lap(self.car_b, 1.5)
        controller.on_lap_completed(self.timer, self.car_a.id)
        controller.on_lap_completed(self.timer, self.car_b.id)

        outcome = controller.finish_manually(self.timer)
        self.assertFalse(outcome.auto)
        self.assertFalse(outcome.completed)
        self.assertIsNone(outcome.winner_id)
        self.assertIn("Brak zwycięzcy", outcome.message)

    def test_lower_total_time_breaks_equal_best_lap_tie(self) -> None:
        controller = self.make_controller(2)

        self.complete_lap(self.car_a, 2.0)  # t=2, A best 2.0
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_a.id))
        self.complete_lap(self.car_b, 1.0)  # t=3, B lap 3.0
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_b.id))
        self.complete_lap(self.car_a, 3.0)  # t=6, A kończy: best 2.0, total 6.0
        self.assertIsNone(controller.on_lap_completed(self.timer, self.car_a.id))
        self.complete_lap(self.car_b, 2.0)  # t=8, B kończy: best 2.0, total 8.0
        outcome = controller.on_lap_completed(self.timer, self.car_b.id)

        self.assertIsNotNone(outcome)
        assert outcome is not None
        self.assertEqual(outcome.winner_id, self.car_a.id)
        self.assertAlmostEqual(outcome.winning_time or 0.0, 2.0)
        self.assertAlmostEqual(outcome.standings[0].finish_time or 0.0, 6.0)
        self.assertAlmostEqual(outcome.standings[1].finish_time or 0.0, 8.0)


class RaceSettingsTests(unittest.TestCase):
    def test_race_settings_normalization_and_round_trip(self) -> None:
        self.assertEqual(RaceSettings(laps=0).normalized().laps, 1)
        self.assertEqual(RaceSettings(laps=5000).normalized().laps, 999)
        self.assertEqual(
            RaceSettings(mode="nieznany").normalized().mode,
            RACE_MODE_FIRST_TO_FINISH,
        )
        self.assertTrue(RaceSettings().normalized().starter_enabled)
        self.assertTrue(RaceSettings().normalized().direction_lock_enabled)
        self.assertFalse(RaceSettings(starter_enabled=False).normalized().starter_enabled)
        self.assertFalse(
            RaceSettings(direction_lock_enabled=False).normalized().direction_lock_enabled
        )

        restored = RaceSettings.from_dict(
            {
                "enabled": "tak",
                "laps": 35,
                "mode": RACE_MODE_BEST_LAP,
                "starter_enabled": False,
                "direction_lock_enabled": False,
            }
        )
        self.assertTrue(restored.enabled)
        self.assertEqual(restored.laps, 35)
        self.assertEqual(restored.mode, RACE_MODE_BEST_LAP)
        self.assertFalse(restored.starter_enabled)
        self.assertFalse(restored.direction_lock_enabled)

        legacy = RaceSettings.from_dict({"enabled": True, "laps": 10})
        self.assertTrue(legacy.starter_enabled, "Stary profil bez pola startera ma go domyślnie włączyć")
        self.assertTrue(
            legacy.direction_lock_enabled,
            "Stary profil bez pola blokady kierunku ma ją domyślnie włączyć",
        )

        fallback = RaceSettings.from_dict({"enabled": False, "laps": "złe", "mode": 123})
        self.assertFalse(fallback.enabled)
        self.assertEqual(fallback.laps, 20)
        self.assertEqual(fallback.mode, RACE_MODE_FIRST_TO_FINISH)
        self.assertTrue(fallback.starter_enabled)
        self.assertTrue(fallback.direction_lock_enabled)


class RaceLogTests(RaceTestBase):
    def test_log_contains_race_section_and_winner(self) -> None:
        car_a = self.car_a
        car_b = self.car_b
        profile = RaceSettings(enabled=True, laps=2, mode=RACE_MODE_FIRST_TO_FINISH)
        controller = RaceController([car_a, car_b], profile)
        self.complete_lap(car_a, 4.0)
        controller.on_lap_completed(self.timer, car_a.id)
        self.complete_lap(car_b, 1.0)
        controller.on_lap_completed(self.timer, car_b.id)
        self.complete_lap(car_a, 3.0)
        outcome = controller.on_lap_completed(self.timer, car_a.id)
        assert outcome is not None

        from cameralap.models import Profile

        full_profile = Profile(
            objects=[car_a, car_b],
            race=profile,
        )
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            started = datetime(2026, 12, 27, 15, 0, 0)
            log_path = create_session_log_path(directory, started)
            logger = SessionLogger(
                log_path,
                full_profile,
                directory / "profil_sesji.json",
                camera_index=0,
                started_at=started,
            )
            end_wall = datetime(2026, 12, 27, 15, 0, 8)
            self.timer.stop(end_wall)
            logger.log_note(end_wall, self.timer.elapsed(), f"KONIEC WYŚCIGU (automatyczny) | {outcome.message}")
            logger.write_summary(self.timer, end_wall, race_outcome=outcome)
            logger.close()

            text = log_path.read_text(encoding="utf-8")
            self.assertIn("Grace period     : 1.50 s", text)
            self.assertIn("Grace 1. okr.    : 3.00 s", text)
            self.assertIn("Wyścig          : 2 okr., tryb: Kto pierwszy", text)
            self.assertIn("Starter          : 5-4-3-2-1-START", text)
            self.assertIn("Kierunek mety   : auto po 1. przejściu", text)
            self.assertIn("KONIEC WYŚCIGU (automatyczny)", text)
            self.assertIn("--- WYŚCIG ---", text)
            self.assertIn("Dystans          : 2 okr.", text)
            self.assertIn("Tryb             : Kto pierwszy", text)
            self.assertIn("Zakończenie      : automatyczne", text)
            self.assertIn("Wynik            : Auto A wygrywa: 2 okr. w czasie 00:08.000", text)
            self.assertIn("Klasyfikacja:", text)
            self.assertIn("1. Auto A | okrążenia 2/2", text)
            self.assertIn("WYGRYWA", text)
            self.assertIn("2. Auto B | okrążenia 1/2", text)
            self.assertIn("NIE UKOŃCZYŁ", text)

    def test_log_header_shows_disabled_direction_lock(self) -> None:
        from cameralap.models import Profile

        profile = Profile(
            objects=[self.car_a],
            race=RaceSettings(
                enabled=True,
                laps=5,
                starter_enabled=False,
                direction_lock_enabled=False,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            started = datetime(2026, 12, 27, 16, 0, 0)
            log_path = create_session_log_path(directory, started)
            logger = SessionLogger(
                log_path,
                profile,
                directory / "profil_sesji.json",
                camera_index=0,
                started_at=started,
            )
            logger.close()
            text = log_path.read_text(encoding="utf-8")
            self.assertIn("Starter          : wyłączony", text)
            self.assertIn("Kierunek mety   : wyłączona", text)
            self.assertIn("Grace period     : 1.50 s", text)
            self.assertIn("Grace 1. okr.    : 3.00 s", text)


if __name__ == "__main__":
    unittest.main()
