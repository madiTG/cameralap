"""Pomiar czasu okrążeń, wykrywanie przejść przez strefę i statystyki sesji."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Iterable

from .models import ActivationZone, TrackedObject


class SessionState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    FINISHED = "finished"


def format_time(seconds: float | None) -> str:
    """Formatuje czas jako MM:SS.mmm (lub H:MM:SS.mmm dla długich sesji)."""
    if seconds is None:
        return "--:--.---"
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}.{millis:03d}"
    return f"{minutes:02d}:{secs:02d}.{millis:03d}"


@dataclass
class LapRecord:
    """Pojedyncze zaliczone okrążenie."""

    number: int
    lap_time: float
    total_time: float
    wall_time: datetime


@dataclass
class CarStats:
    """Statystyki pojedynczego autka w sesji."""

    object_id: str
    name: str
    laps: list[LapRecord] = field(default_factory=list)

    @property
    def lap_count(self) -> int:
        return len(self.laps)

    @property
    def last_lap_time(self) -> float | None:
        return self.laps[-1].lap_time if self.laps else None

    @property
    def best_lap_time(self) -> float | None:
        return min((lap.lap_time for lap in self.laps), default=None)

    @property
    def total_time(self) -> float | None:
        return self.laps[-1].total_time if self.laps else None

    @property
    def average_lap_time(self) -> float | None:
        if not self.laps:
            return None
        return sum(lap.lap_time for lap in self.laps) / len(self.laps)


@dataclass(frozen=True)
class CarSnapshot:
    """Migawka statystyk autka do wyświetlenia w interfejsie."""

    object_id: str
    name: str
    lap_count: int
    last_lap: float | None
    best_lap: float | None
    current_lap: float | None
    total_time: float | None
    average_lap: float | None


class SessionTimer:
    """Stan pomiaru czasu sesji.

    Czas mierzony jest zegarem monotonicznym i nie obejmuje pauz. Pierwsze
    przejście autka przez strefę kończy jego pierwsze okrążenie (czas liczony
    od startu sesji). Kolejne przejścia kończą kolejne okrążenia.
    """

    def __init__(
        self,
        objects: Iterable[TrackedObject] = (),
        min_lap_time: float = 1.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.min_lap_time = max(0.0, float(min_lap_time))
        self.state: SessionState = SessionState.IDLE
        self._active_accum = 0.0
        self._running_since: float | None = None
        self.started_wall: datetime | None = None
        self.finished_wall: datetime | None = None

        self._order: list[str] = []
        self.stats: dict[str, CarStats] = {}
        self.set_objects(objects)

    @property
    def is_active(self) -> bool:
        return self.state in (SessionState.RUNNING, SessionState.PAUSED)

    def set_objects(self, objects: Iterable[TrackedObject]) -> None:
        """Aktualizuje listę autek (możliwe tylko poza aktywną sesją)."""
        if self.is_active:
            raise RuntimeError("Nie można zmieniać listy aut podczas aktywnej sesji.")

        new_order: list[str] = []
        new_stats: dict[str, CarStats] = {}
        for obj in objects:
            new_order.append(obj.id)
            existing = self.stats.get(obj.id)
            if existing is not None:
                existing.name = obj.name
                new_stats[obj.id] = existing
            else:
                new_stats[obj.id] = CarStats(object_id=obj.id, name=obj.name)
        self._order = new_order
        self.stats = new_stats

    def start(self, wall_time: datetime | None = None) -> None:
        """Rozpoczyna nową sesję i zeruje statystyki okrążeń."""
        for stats in self.stats.values():
            stats.laps.clear()
        self._active_accum = 0.0
        self._running_since = self._clock()
        self.started_wall = wall_time or datetime.now()
        self.finished_wall = None
        self.state = SessionState.RUNNING

    def pause(self) -> bool:
        if self.state != SessionState.RUNNING:
            return False
        now = self._clock()
        if self._running_since is not None:
            self._active_accum += max(0.0, now - self._running_since)
        self._running_since = None
        self.state = SessionState.PAUSED
        return True

    def resume(self) -> bool:
        if self.state != SessionState.PAUSED:
            return False
        self._running_since = self._clock()
        self.state = SessionState.RUNNING
        return True

    def stop(self, wall_time: datetime | None = None) -> float:
        """Kończy sesję i zwraca łączny aktywny czas jej trwania."""
        if self.state == SessionState.RUNNING and self._running_since is not None:
            now = self._clock()
            self._active_accum += max(0.0, now - self._running_since)
        if self.state in (SessionState.RUNNING, SessionState.PAUSED):
            self.state = SessionState.FINISHED
            self.finished_wall = wall_time or datetime.now()
        self._running_since = None
        return self._active_accum

    def elapsed(self, now: float | None = None) -> float:
        """Zwraca aktywny czas sesji (bez pauz)."""
        if self.state == SessionState.RUNNING and self._running_since is not None:
            current = self._clock() if now is None else float(now)
            return self._active_accum + max(0.0, current - self._running_since)
        if self.state in (SessionState.PAUSED, SessionState.FINISHED):
            return self._active_accum
        return 0.0

    def register_crossing(
        self,
        object_id: str,
        wall_time: datetime | None = None,
        now: float | None = None,
    ) -> LapRecord | None:
        """Rejestruje przejście autka przez strefę.

        Zwraca zapis okrążenia albo None, gdy sesja nie jest uruchomiona,
        autko nie istnieje lub nie minął minimalny czas między okrążeniami.
        """
        if self.state != SessionState.RUNNING:
            return None
        stats = self.stats.get(object_id)
        if stats is None:
            return None

        current = self.elapsed(now)
        previous_total = stats.laps[-1].total_time if stats.laps else 0.0
        since_previous = current - previous_total

        if stats.laps and since_previous < self.min_lap_time - 1e-9:
            return None

        lap_time = max(0.0, since_previous)
        record = LapRecord(
            number=len(stats.laps) + 1,
            lap_time=lap_time,
            total_time=current,
            wall_time=wall_time or datetime.now(),
        )
        stats.laps.append(record)
        return record

    def current_lap_time(self, object_id: str, now: float | None = None) -> float | None:
        if self.state not in (SessionState.RUNNING, SessionState.PAUSED):
            return None
        stats = self.stats.get(object_id)
        if stats is None:
            return None
        base = stats.laps[-1].total_time if stats.laps else 0.0
        return max(0.0, self.elapsed(now) - base)

    def snapshot(self, now: float | None = None) -> list[CarSnapshot]:
        """Zwraca dane wszystkich autek w ustalonej kolejności."""
        active = self.state in (SessionState.RUNNING, SessionState.PAUSED)
        current_elapsed = self.elapsed(now)
        result: list[CarSnapshot] = []
        for object_id in self._order:
            stats = self.stats[object_id]
            base = stats.laps[-1].total_time if stats.laps else 0.0
            current_lap = max(0.0, current_elapsed - base) if active else None
            result.append(
                CarSnapshot(
                    object_id=object_id,
                    name=stats.name,
                    lap_count=stats.lap_count,
                    last_lap=stats.last_lap_time,
                    best_lap=stats.best_lap_time,
                    current_lap=current_lap,
                    total_time=stats.total_time,
                    average_lap=stats.average_lap_time,
                )
            )
        return result


class ZoneCrossingTracker:
    """Zamienia pozycje autek na zdarzenia wejścia do obszaru aktywacji.

    Okrążenie jest zgłaszane tylko przy przejściu ze stanu "poza strefą" do
    "w strefie". Krótkie zaniki wykrycia (do absence_reset sekund) nie
    powodują sztucznego wyjścia ze strefy, co ogranicza podwójne zliczenia.
    """

    def __init__(self, absence_reset: float = 0.8, clock: Callable[[], float] = time.monotonic) -> None:
        self.absence_reset = max(0.0, float(absence_reset))
        self._clock = clock
        self._inside: dict[str, bool] = {}
        self._last_seen: dict[str, float] = {}

    def reset(self) -> None:
        self._inside.clear()
        self._last_seen.clear()

    def forget(self, object_id: str) -> None:
        self._inside.pop(object_id, None)
        self._last_seen.pop(object_id, None)

    def update(
        self,
        positions: dict[str, tuple[float, float]],
        zone: ActivationZone | None,
        now: float | None = None,
    ) -> list[str]:
        """Aktualizuje stan i zwraca ID autek, które właśnie wjechały do strefy.

        positions: mapowanie id autka -> (x, y) w współrzędnych znormalizowanych
        0..1 względem klatki.
        """
        now = self._clock() if now is None else float(now)

        if zone is None:
            self.reset()
            return []

        normalized_zone = zone.normalized()

        for object_id in list(self._inside.keys()):
            if object_id not in positions:
                if now - self._last_seen.get(object_id, now) > self.absence_reset:
                    self._inside[object_id] = False

        entered: list[str] = []
        for object_id, (nx, ny) in positions.items():
            was_inside = self._inside.get(object_id, False)
            is_inside = normalized_zone.contains(nx, ny)
            if is_inside and not was_inside:
                entered.append(object_id)
            self._inside[object_id] = is_inside
            self._last_seen[object_id] = now
        return entered
