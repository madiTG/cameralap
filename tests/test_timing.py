"""Testy pomiaru czasu, okrążeń i wykrywania wejścia do strefy."""

from __future__ import annotations

import unittest
from datetime import datetime

from cameralap.models import ActivationZone, TrackedObject
from cameralap.timing import (
    DirectionLock,
    SessionState,
    SessionTimer,
    ZoneCrossingTracker,
    ZoneEntry,
    direction_label,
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
            first_lap_grace_time=3.0,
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

        # Przejścia w grace period pierwszego okrążenia są pomijane.
        self.clock.advance(0.4)
        self.assertIsNone(self.timer.register_crossing(self.car1.id))
        self.clock.advance(0.5)  # łącznie 0.9 s
        self.assertIsNone(self.timer.register_crossing(self.car1.id))

        # Po upływie 3.0 s pierwsze przejście kończy okrążenie nr 1
        # (czas liczony od startu sesji).
        self.clock.advance(2.3)  # łącznie 3.2 s
        first = self.timer.register_crossing(self.car1.id)
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.number, 1)
        self.assertAlmostEqual(first.lap_time, 3.2)
        self.assertAlmostEqual(first.total_time, 3.2)

        # Zbyt szybkie kolejne przejście jest ignorowane.
        self.clock.advance(0.5)
        self.assertIsNone(self.timer.register_crossing(self.car1.id))

        # Po pełnym czasie debounce liczy się kolejne okrążenie.
        self.clock.advance(3.0)  # łącznie 6.7 s od startu
        second = self.timer.register_crossing(self.car1.id)
        self.assertIsNotNone(second)
        assert second is not None
        self.assertEqual(second.number, 2)
        self.assertAlmostEqual(second.lap_time, 3.5)
        self.assertAlmostEqual(second.total_time, 6.7)

        self.clock.advance(2.0)  # łącznie 8.7 s
        third = self.timer.register_crossing(self.car1.id)
        assert third is not None
        self.assertAlmostEqual(third.lap_time, 2.0)

        self.clock.advance(0.5)
        snapshot = {snap.object_id: snap for snap in self.timer.snapshot()}
        car1_snap = snapshot[self.car1.id]
        self.assertEqual(car1_snap.lap_count, 3)
        self.assertAlmostEqual(car1_snap.last_lap, 2.0)
        self.assertAlmostEqual(car1_snap.best_lap, 2.0)
        self.assertAlmostEqual(car1_snap.current_lap, 0.5)
        self.assertAlmostEqual(car1_snap.total_time, 8.7)
        self.assertAlmostEqual(car1_snap.average_lap, (3.2 + 3.5 + 2.0) / 3)

        car2_snap = snapshot[self.car2.id]
        self.assertEqual(car2_snap.lap_count, 0)
        self.assertAlmostEqual(car2_snap.current_lap, 9.2)
        self.assertIsNone(car2_snap.total_time)

    def test_first_lap_grace_ignores_initial_crossing(self) -> None:
        self.timer.start(datetime(2026, 12, 27, 12, 0, 0))
        self.assertTrue(self.timer.is_first_lap_grace_active())

        self.clock.advance(0.5)
        self.assertIsNone(self.timer.register_crossing(self.car1.id))
        self.clock.advance(2.4)  # 2.9 s - nadal w grace period
        self.assertIsNone(self.timer.register_crossing(self.car1.id))
        self.assertTrue(self.timer.is_first_lap_grace_active())

        self.clock.advance(0.2)  # 3.1 s
        self.assertFalse(self.timer.is_first_lap_grace_active())
        first = self.timer.register_crossing(self.car1.id)
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.number, 1)
        self.assertAlmostEqual(first.lap_time, 3.1)
        self.assertAlmostEqual(first.total_time, 3.1)

        # Po pierwszym zaliczonym okrążeniu działa zwykły min_lap_time.
        self.clock.advance(0.5)
        self.assertIsNone(self.timer.register_crossing(self.car1.id))
        self.clock.advance(1.0)  # 1.5 s od poprzedniego okrążenia
        second = self.timer.register_crossing(self.car1.id)
        self.assertIsNotNone(second)
        assert second is not None
        self.assertAlmostEqual(second.lap_time, 1.5)

    def test_first_lap_grace_excludes_pause_time(self) -> None:
        self.timer.start(datetime(2026, 12, 27, 12, 0, 0))
        self.clock.advance(1.0)
        self.timer.pause()
        self.clock.advance(10.0)  # pauza nie skraca grace period
        self.timer.resume()
        self.clock.advance(1.5)  # aktywnie 2.5 s
        self.assertIsNone(self.timer.register_crossing(self.car1.id))
        self.clock.advance(0.6)  # aktywnie 3.1 s
        record = self.timer.register_crossing(self.car1.id)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertAlmostEqual(record.lap_time, 3.1)

    def test_first_lap_grace_zero_allows_immediate_lap(self) -> None:
        timer = SessionTimer(
            [self.car1],
            min_lap_time=1.5,
            first_lap_grace_time=0.0,
            clock=self.clock,
        )
        timer.start(datetime(2026, 12, 27, 12, 0, 0))
        self.clock.advance(0.4)
        record = timer.register_crossing(self.car1.id)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertAlmostEqual(record.lap_time, 0.4)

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
        self.clock.advance(3.0)
        record = self.timer.register_crossing(self.car1.id)
        assert record is not None
        self.clock.advance(3.0)
        total = self.timer.stop(datetime(2026, 12, 27, 12, 0, 6))
        self.assertAlmostEqual(total, 6.0)
        self.assertEqual(self.timer.state, SessionState.FINISHED)
        self.clock.advance(100.0)
        self.assertAlmostEqual(self.timer.elapsed(), 6.0)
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


class DirectionLabelTests(unittest.TestCase):
    def test_horizontal_vertical_and_diagonal_labels(self) -> None:
        self.assertEqual(direction_label((1.0, 0.0)), "lewo → prawo")
        self.assertEqual(direction_label((-1.0, 0.0)), "prawo → lewo")
        self.assertEqual(direction_label((0.0, 1.0)), "góra → dół")
        self.assertEqual(direction_label((0.0, -1.0)), "dół → góra")
        self.assertEqual(direction_label((0.8, 0.6)), "lewo-góra → prawo-dół")
        self.assertEqual(direction_label((0.8, -0.6)), "lewo-dół → prawo-góra")
        self.assertEqual(direction_label((-0.8, 0.6)), "prawo-góra → lewo-dół")
        self.assertEqual(direction_label((-0.8, -0.6)), "prawo-dół → lewo-góra")
        self.assertEqual(direction_label(None), "")


class DirectionLockTests(unittest.TestCase):
    def test_first_crossing_sets_direction_and_reverse_is_rejected(self) -> None:
        lock = DirectionLock(enabled=True)
        left_right = ZoneEntry("a", (1.0, 0.0), "lewo → prawo")
        right_left = ZoneEntry("b", (-1.0, 0.0), "prawo → lewo")
        top_bottom = ZoneEntry("c", (0.0, 1.0), "góra → dół")
        diagonal_same = ZoneEntry("d", (0.8, 0.6), "lewo-góra → prawo-dół")
        diagonal_reverse = ZoneEntry("e", (-0.8, -0.6), "prawo-dół → lewo-góra")

        self.assertFalse(lock.locked)
        self.assertTrue(lock.check(left_right))
        self.assertTrue(lock.locked)
        self.assertEqual(lock.label, "lewo → prawo")

        self.assertTrue(lock.check(left_right))
        self.assertTrue(lock.check(diagonal_same))  # ok. 37 stopni od kierunku
        self.assertFalse(lock.check(right_left))
        self.assertFalse(lock.check(top_bottom))
        self.assertFalse(lock.check(diagonal_reverse))

        lock.reset()
        self.assertFalse(lock.locked)
        self.assertEqual(lock.label, "")

    def test_disabled_lock_allows_all_directions_and_does_not_learn(self) -> None:
        lock = DirectionLock(enabled=False)
        left_right = ZoneEntry("a", (1.0, 0.0), "lewo → prawo")
        right_left = ZoneEntry("b", (-1.0, 0.0), "prawo → lewo")

        self.assertTrue(lock.check(left_right))
        self.assertTrue(lock.check(right_left))
        self.assertFalse(lock.locked)
        self.assertEqual(lock.label, "")

    def test_entry_without_direction_does_not_lock(self) -> None:
        lock = DirectionLock(enabled=True)
        unknown = ZoneEntry("a", None, "")
        left_right = ZoneEntry("b", (1.0, 0.0), "lewo → prawo")

        self.assertTrue(lock.check(unknown))
        self.assertFalse(lock.locked)
        self.assertTrue(lock.check(left_right))
        self.assertTrue(lock.locked)
        self.assertEqual(lock.label, "lewo → prawo")


class ZoneDirectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(10.0)
        self.tracker = ZoneCrossingTracker(absence_reset=0.8, clock=self.clock)

    def _enter(self, zone: ActivationZone, before: tuple[float, float], inside: tuple[float, float]):
        self.assertEqual(self.tracker.update_detailed({"car": before}, zone), [])
        self.clock.advance(0.1)
        entries = self.tracker.update_detailed({"car": inside}, zone)
        self.assertEqual(len(entries), 1)
        return entries[0]

    def test_left_to_right_and_right_to_left(self) -> None:
        zone = ActivationZone(0.4, 0.2, 0.6, 0.8)
        entry = self._enter(zone, (0.2, 0.5), (0.45, 0.5))
        self.assertIsNotNone(entry.direction)
        dx, dy = entry.direction or (0.0, 0.0)
        self.assertGreater(dx, 0.9)
        self.assertAlmostEqual(dy, 0.0, delta=0.1)
        self.assertEqual(entry.label, "lewo → prawo")

        # Wyjazd prawą stroną, a potem wejście od prawej (kierunek przeciwny).
        self.tracker.update_detailed({"car": (0.8, 0.5)}, zone)
        self.clock.advance(0.1)
        entries = self.tracker.update_detailed({"car": (0.55, 0.5)}, zone)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].label, "prawo → lewo")

    def test_top_to_bottom_and_diagonal(self) -> None:
        vertical_zone = ActivationZone(0.2, 0.4, 0.8, 0.6)
        entry = self._enter(vertical_zone, (0.5, 0.1), (0.5, 0.5))
        self.assertEqual(entry.label, "góra → dół")

        diagonal_tracker = ZoneCrossingTracker(clock=FakeClock(20.0))
        diagonal_zone = ActivationZone(0.4, 0.4, 0.6, 0.6)
        diagonal_tracker.update_detailed({"car": (0.2, 0.2)}, diagonal_zone)
        entries = diagonal_tracker.update_detailed({"car": (0.5, 0.5)}, diagonal_zone)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].label, "lewo-góra → prawo-dół")
        self.assertAlmostEqual(entries[0].direction[0], entries[0].direction[1], delta=0.05)  # type: ignore[index]

    def test_fallback_direction_from_nearest_edge_without_history(self) -> None:
        zone = ActivationZone(0.4, 0.2, 0.6, 0.8)
        entries = self.tracker.update_detailed({"car": (0.41, 0.5)}, zone)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].label, "lewo → prawo")

        tracker2 = ZoneCrossingTracker(clock=FakeClock(30.0))
        entries2 = tracker2.update_detailed({"car": (0.5, 0.21)}, zone)
        self.assertEqual(len(entries2), 1)
        self.assertEqual(entries2[0].label, "góra → dół")


if __name__ == "__main__":
    unittest.main()
