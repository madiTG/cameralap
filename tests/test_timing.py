"""Testy pomiaru czasu, okrążeń i wykrywania wejścia do strefy."""

from __future__ import annotations

import unittest
from datetime import datetime

from cameralap.models import ActivationZone, TrackedObject
from cameralap.timing import (
    SessionState,
    SessionTimer,
    ZoneCrossingTracker,
    format_time,
)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.value = start

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class FormatTimeTests(unittest.TestCase):
    def test_formats(self) -> None:
        self.assertEqual(format_time(None), "--:--.---")
        self.assertEqual(format_time(0), "00:00.000")
        self.assertEqual(format_time(65.4321), "01:05.432")
        self.assertEqual(format_time(3661.5), "1:01:01.500")
        self.assertEqual(format_time(-3), "00:00.000")
        self.assertEqual(format_time(59.9996), "01:00.000")


class SessionTimerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.car1 = TrackedObject(name="Auto 1")
        self.car2 = TrackedObject(name="Auto 2")
        self.clock = FakeClock()
        self.timer = SessionTimer(
            [self.car1, self.car2],
            min_lap_time=1.5,
            clock=self.clock,
        )

    def test_initial_state(self) -> None:
        self.assertEqual(self.timer.state, SessionState.IDLE)
        self.assertEqual(self.timer.elapsed(), 0.0)
        self.assertIsNone(self.timer.current_lap_time(self.car1.id))
        snapshots = self.timer.snapshot()
        self.assertEqual(len(snapshots), 2)
        self.assertIsNone(snapshots[0].last_lap)
        self.assertIsNone(snapshots[0].current_lap)

    def test_laps_debounce_and_best(self) -> None:
        start_wall = datetime(2026, 12, 27, 12, 0, 0)
        self.timer.start(start_wall)
        self.assertEqual(self.timer.state, SessionState.RUNNING)

        # Pierwsze okrążenie liczone od startu, nawet jeśli jest krótsze niż debounce.
        self.clock.advance(0.4)
        first = self.timer.register_crossing(self.car1.id)
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.number, 1)
        self.assertAlmostEqual(first.lap_time, 0.4)
        self.assertAlmostEqual(first.total_time, 0.4)

        # Zbyt szybkie kolejne przejście jest ignorowane.
        self.clock.advance(0.5)
        self.assertIsNone(self.timer.register_crossing(self.car1.id))

        # Po pełnym czasie debounce liczy się kolejne okrążenie.
        self.clock.advance(3.0)  # łącznie 3.9 s od startu
        second = self.timer.register_crossing(self.car1.id)
        self.assertIsNotNone(second)
        assert second is not None
        self.assertEqual(second.number, 2)
        self.assertAlmostEqual(second.lap_time, 3.5)
        self.assertAlmostEqual(second.total_time, 3.9)

        self.clock.advance(2.0)  # łącznie 5.9 s
        third = self.timer.register_crossing(self.car1.id)
        assert third is not None
        self.assertAlmostEqual(third.lap_time, 2.0)

        self.clock.advance(0.5)
        snapshot = {snap.object_id: snap for snap in self.timer.snapshot()}
        car1_snap = snapshot[self.car1.id]
        self.assertEqual(car1_snap.lap_count, 3)
        self.assertAlmostEqual(car1_snap.last_lap, 2.0)
        self.assertAlmostEqual(car1_snap.best_lap, 0.4)
        self.assertAlmostEqual(car1_snap.current_lap, 0.5)
        self.assertAlmostEqual(car1_snap.total_time, 5.9)
        self.assertAlmostEqual(car1_snap.average_lap, (0.4 + 3.5 + 2.0) / 3)

        car2_snap = snapshot[self.car2.id]
        self.assertEqual(car2_snap.lap_count, 0)
        self.assertAlmostEqual(car2_snap.current_lap, 6.4)
        self.assertIsNone(car2_snap.total_time)

    def test_pause_excludes_time_from_lap_timers(self) -> None:
        self.timer.start(datetime(2026, 12, 27, 12, 0, 0))
        self.clock.advance(2.0)
        self.timer.pause()
        self.assertEqual(self.timer.state, SessionState.PAUSED)
        self.clock.advance(10.0)
        self.assertAlmostEqual(self.timer.elapsed(), 2.0)
        self.assertIsNone(self.timer.register_crossing(self.car1.id))

        # Odczyt w pauzie jest zamrożony.
        self.assertAlmostEqual(self.timer.current_lap_time(self.car1.id), 2.0)

        self.timer.resume()
        self.assertEqual(self.timer.state, SessionState.RUNNING)
        self.clock.advance(1.0)
        self.assertAlmostEqual(self.timer.elapsed(), 3.0)
        record = self.timer.register_crossing(self.car1.id)
        assert record is not None
        self.assertAlmostEqual(record.lap_time, 3.0)

    def test_stop_and_restart(self) -> None:
        self.timer.start(datetime(2026, 12, 27, 12, 0, 0))
        self.clock.advance(2.0)
        record = self.timer.register_crossing(self.car1.id)
        assert record is not None
        self.clock.advance(3.0)
        total = self.timer.stop(datetime(2026, 12, 27, 12, 0, 5))
        self.assertAlmostEqual(total, 5.0)
        self.assertEqual(self.timer.state, SessionState.FINISHED)
        self.clock.advance(100.0)
        self.assertAlmostEqual(self.timer.elapsed(), 5.0)
        self.assertIsNone(self.timer.register_crossing(self.car1.id))
        snap = self.timer.snapshot()[0]
        self.assertIsNone(snap.current_lap)
        self.assertEqual(snap.lap_count, 1)

        # Nowa sesja zeruje okrążenia.
        self.timer.start(datetime(2026, 12, 27, 12, 1, 0))
        self.assertEqual(self.timer.snapshot()[0].lap_count, 0)
        self.assertAlmostEqual(self.timer.elapsed(), 0.0)

    def test_set_objects_preserves_order_and_rejects_when_active(self) -> None:
        car3 = TrackedObject(name="Auto 3")
        self.timer.set_objects([car3, self.car1])
        self.assertEqual([snap.name for snap in self.timer.snapshot()], ["Auto 3", "Auto 1"])
        self.timer.start()
        with self.assertRaises(RuntimeError):
            self.timer.set_objects([self.car1])


class ZoneCrossingTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(50.0)
        self.tracker = ZoneCrossingTracker(absence_reset=0.8, clock=self.clock)
        self.zone = ActivationZone(0.4, 0.2, 0.6, 0.8)

    def test_entry_only_after_exit(self) -> None:
        outside = {"car": (0.2, 0.5)}
        inside = {"car": (0.5, 0.5)}
        self.assertEqual(self.tracker.update(outside, self.zone), [])
        self.clock.advance(1.0)
        self.assertEqual(self.tracker.update(inside, self.zone), ["car"])
        # Ciągłe pozostanie w strefie nie generuje kolejnych okrążeń.
        self.clock.advance(0.1)
        self.assertEqual(self.tracker.update(inside, self.zone), [])
        self.clock.advance(1.0)
        self.assertEqual(self.tracker.update(outside, self.zone), [])
        self.clock.advance(1.0)
        self.assertEqual(self.tracker.update(inside, self.zone), ["car"])

    def test_short_detection_gap_does_not_double_count(self) -> None:
        inside = {"car": (0.5, 0.5)}
        self.assertEqual(self.tracker.update(inside, self.zone), ["car"])
        self.clock.advance(0.3)
        self.assertEqual(self.tracker.update({}, self.zone), [])
        self.clock.advance(0.3)
        self.assertEqual(self.tracker.update(inside, self.zone), [])

        # Dłuższa nieobecność resetuje stan "w strefie".
        self.clock.advance(1.0)
        self.assertEqual(self.tracker.update({}, self.zone), [])
        self.clock.advance(0.1)
        self.assertEqual(self.tracker.update(inside, self.zone), ["car"])

    def test_no_zone_clears_state(self) -> None:
        inside = {"car": (0.5, 0.5)}
        self.assertEqual(self.tracker.update(inside, self.zone), ["car"])
        self.assertEqual(self.tracker.update(inside, None), [])
        self.assertEqual(self.tracker.update(inside, self.zone), ["car"])

    def test_multiple_objects_and_forget(self) -> None:
        positions = {"a": (0.5, 0.5), "b": (0.1, 0.1)}
        self.assertEqual(sorted(self.tracker.update(positions, self.zone)), ["a"])
        self.clock.advance(0.2)
        self.tracker.forget("a")
        self.assertEqual(self.tracker.update({"a": (0.5, 0.5)}, self.zone), ["a"])


if __name__ == "__main__":
    unittest.main()
