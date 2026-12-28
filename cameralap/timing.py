"""Pomiar czasu okrążeń, wykrywanie przejść przez strefę i statystyki sesji."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Iterable

from .models import (
    RACE_MODE_BEST_LAP,
    RACE_MODE_FIRST_TO_FINISH,
    ActivationZone,
    RaceSettings,
    TrackedObject,
)

RACE_MODE_LABELS = {
    RACE_MODE_FIRST_TO_FINISH: "Kto pierwszy",
    RACE_MODE_BEST_LAP: "Najlepszy czas",
}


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
    przejście autka przez strefę jest liczone dopiero po upływie grace period
    pierwszego okrążenia (czas pierwszego okrążenia liczony od startu sesji);
    wcześniejsze przejścia są pomijane. Kolejne przejścia kończą kolejne
    okrążenia i podlegają ochronie min_lap_time.
    """

    def __init__(
        self,
        objects: Iterable[TrackedObject] = (),
        min_lap_time: float = 1.5,
        first_lap_grace_time: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.min_lap_time = max(0.0, float(min_lap_time))
        self.first_lap_grace_time = max(0.0, float(first_lap_grace_time))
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
        if not stats.laps and current < self.first_lap_grace_time - 1e-9:
            return None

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

    def is_first_lap_grace_active(self, now: float | None = None) -> bool:
        """True, gdy po starcie sesji trwa jeszcze grace period pierwszego okrążenia."""
        if self.state != SessionState.RUNNING:
            return False
        return self.elapsed(now) < self.first_lap_grace_time - 1e-9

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


@dataclass(frozen=True)
class RaceStanding:
    """Pozycja autka w klasyfikacji wyścigu."""

    object_id: str
    name: str
    lap_count: int
    target_laps: int
    finished: bool
    total_time: float | None
    finish_time: float | None
    best_lap: float | None
    winner: bool


@dataclass(frozen=True)
class RaceOutcome:
    """Wynik zakończonego wyścigu."""

    mode: str
    target_laps: int
    auto: bool
    completed: bool
    winner_id: str | None
    winner_name: str | None
    winning_time: float | None
    message: str
    standings: list[RaceStanding]


class RaceController:
    """Logika wyścigu na ustalonym dystansie.

    Tryby:
    - first_to_finish ("Kto pierwszy"): wyścig kończy się w chwili, gdy
      pierwsze autko ukończy ustaloną liczbę okrążeń.
    - best_lap ("Najlepszy czas"): każde autko musi ukończyć ustalony dystans,
      a wygrywa autko z najkrótszym pojedynczym okrążeniem. Wyścig kończy się
      automatycznie, gdy wszystkie autka ukończą dystans.
    """

    def __init__(self, objects: Iterable[TrackedObject], settings: RaceSettings) -> None:
        self.settings = settings.normalized()
        self.enabled = self.settings.enabled
        self.target_laps = self.settings.laps
        self.mode = self.settings.mode
        self._cars: list[tuple[str, str]] = [(obj.id, obj.name) for obj in objects]
        self._names: dict[str, str] = {object_id: name for object_id, name in self._cars}
        self._car_order: dict[str, int] = {
            object_id: index for index, (object_id, _name) in enumerate(self._cars)
        }
        self._finish_order: list[str] = []
        self._finish_times: dict[str, float] = {}
        self.outcome: RaceOutcome | None = None

    def is_finished(self, object_id: str) -> bool:
        """True, gdy autko ukończyło już pełny dystans wyścigu."""
        return object_id in self._finish_times

    def finish_order(self) -> list[str]:
        return list(self._finish_order)

    def on_lap_completed(self, timer: SessionTimer, object_id: str) -> RaceOutcome | None:
        """Wywoływane po zaliczeniu okrążenia; zwraca wynik, gdy wyścig się kończy."""
        if not self.enabled or self.outcome is not None:
            return None
        stats = timer.stats.get(object_id)
        if stats is None or object_id in self._finish_times:
            return None
        if stats.lap_count < self.target_laps:
            return None

        finish_lap = stats.laps[self.target_laps - 1]
        self._finish_order.append(object_id)
        self._finish_times[object_id] = finish_lap.total_time

        if self.mode == RACE_MODE_FIRST_TO_FINISH:
            return self._build_outcome(timer, auto=True)
        if all(car_id in self._finish_times for car_id, _name in self._cars):
            return self._build_outcome(timer, auto=True)
        return None

    def finish_manually(self, timer: SessionTimer) -> RaceOutcome:
        """Kończy wyścig ręcznie (zwycięzcą może zostać tylko autko z pełnym dystansem)."""
        if self.outcome is not None:
            return self.outcome
        return self._build_outcome(timer, auto=False)

    def leader_summary(self, timer: SessionTimer) -> str:
        """Krótki opis aktualnego lidera do banera w interfejsie."""
        items: list[tuple[str, CarStats]] = []
        for object_id, _name in self._cars:
            stats = timer.stats.get(object_id)
            if stats is not None:
                items.append((object_id, stats))
        if not items:
            return "brak autek"

        if self.mode == RACE_MODE_FIRST_TO_FINISH:
            object_id, stats = min(
                items,
                key=lambda item: (
                    -item[1].lap_count,
                    item[1].total_time if item[1].total_time is not None else float("inf"),
                    self._car_order.get(item[0], 0),
                ),
            )
            if stats.lap_count <= 0:
                return "jeszcze bez ukończonego okrążenia"
            laps = min(stats.lap_count, self.target_laps)
            return f"prowadzi {stats.name} ({laps}/{self.target_laps} okr.)"

        with_laps = [
            (object_id, stats)
            for object_id, stats in items
            if stats.best_lap_time is not None
        ]
        if not with_laps:
            return "brak ukończonych okrążeń"
        object_id, stats = min(
            with_laps,
            key=lambda item: (
                item[1].best_lap_time if item[1].best_lap_time is not None else float("inf"),
                item[1].total_time if item[1].total_time is not None else float("inf"),
                self._car_order.get(item[0], 0),
            ),
        )
        return f"najlepsze okrążenie: {stats.name} {format_time(stats.best_lap_time)}"

    def _unfinished_sort_key(self, timer: SessionTimer, object_id: str) -> tuple:
        stats = timer.stats.get(object_id)
        if stats is None:
            return (0, float("inf"), float("inf"), self._car_order.get(object_id, 0))
        return (
            -stats.lap_count,
            stats.total_time if stats.total_time is not None else float("inf"),
            stats.best_lap_time if stats.best_lap_time is not None else float("inf"),
            self._car_order.get(object_id, 0),
        )

    def _build_outcome(self, timer: SessionTimer, auto: bool) -> RaceOutcome:
        finish_order_index = {car_id: index for index, car_id in enumerate(self._finish_order)}
        winner_id: str | None = None
        winning_time: float | None = None

        if self.mode == RACE_MODE_FIRST_TO_FINISH:
            if self._finish_order:
                winner_id = self._finish_order[0]
        else:
            finishers = [car_id for car_id in self._finish_order if car_id in self._finish_times]
            if finishers:
                def best_lap_key(car_id: str) -> tuple:
                    stats = timer.stats.get(car_id)
                    best = stats.best_lap_time if stats is not None else None
                    return (
                        best if best is not None else float("inf"),
                        self._finish_times.get(car_id, float("inf")),
                        finish_order_index.get(car_id, 0),
                    )

                winner_id = min(finishers, key=best_lap_key)

        if winner_id is not None:
            if self.mode == RACE_MODE_FIRST_TO_FINISH:
                winning_time = self._finish_times.get(winner_id)
            else:
                winner_stats = timer.stats.get(winner_id)
                winning_time = winner_stats.best_lap_time if winner_stats is not None else None

        finished_order = list(self._finish_order)
        if self.mode == RACE_MODE_BEST_LAP and finished_order:
            finished_order.sort(
                key=lambda car_id: (
                    timer.stats[car_id].best_lap_time
                    if car_id in timer.stats and timer.stats[car_id].best_lap_time is not None
                    else float("inf"),
                    self._finish_times.get(car_id, float("inf")),
                    finish_order_index.get(car_id, 0),
                )
            )
        unfinished_order = [
            car_id for car_id, _name in self._cars if car_id not in self._finish_times
        ]
        unfinished_order.sort(key=lambda car_id: self._unfinished_sort_key(timer, car_id))

        standings: list[RaceStanding] = []
        for car_id in finished_order + unfinished_order:
            stats = timer.stats.get(car_id)
            name = stats.name if stats is not None else self._names.get(car_id, car_id)
            raw_laps = stats.lap_count if stats is not None else 0
            finished = car_id in self._finish_times
            standings.append(
                RaceStanding(
                    object_id=car_id,
                    name=name,
                    lap_count=min(raw_laps, self.target_laps),
                    target_laps=self.target_laps,
                    finished=finished,
                    total_time=(
                        self._finish_times.get(car_id)
                        if finished
                        else (stats.total_time if stats is not None else None)
                    ),
                    finish_time=self._finish_times.get(car_id),
                    best_lap=stats.best_lap_time if stats is not None else None,
                    winner=(car_id == winner_id),
                )
            )

        winner_name: str | None = None
        if winner_id is not None:
            winner_standing = next(
                (standing for standing in standings if standing.object_id == winner_id),
                None,
            )
            winner_name = (
                winner_standing.name
                if winner_standing is not None
                else self._names.get(winner_id, winner_id)
            )
            if self.mode == RACE_MODE_FIRST_TO_FINISH:
                message = (
                    f"{winner_name} wygrywa: {self.target_laps} okr. "
                    f"w czasie {format_time(winning_time)}"
                )
            else:
                message = (
                    f"{winner_name} wygrywa najlepszym okrążeniem "
                    f"{format_time(winning_time)} ({self.target_laps} okr.)"
                )
        else:
            message = (
                f"Brak zwycięzcy - żadne autko nie ukończyło {self.target_laps} okr."
            )

        outcome = RaceOutcome(
            mode=self.mode,
            target_laps=self.target_laps,
            auto=auto,
            completed=winner_id is not None,
            winner_id=winner_id,
            winner_name=winner_name,
            winning_time=winning_time,
            message=message,
            standings=standings,
        )
        self.outcome = outcome
        return outcome


@dataclass(frozen=True)
class ZoneEntry:
    """Zdarzenie wejścia autka do strefy wraz z kierunkiem przejazdu."""

    object_id: str
    direction: tuple[float, float] | None
    label: str = ""


def direction_label(direction: tuple[float, float] | None) -> str:
    """Opisuje kierunek wejścia do strefy (np. lewo → prawo, góra → dół)."""
    if direction is None:
        return ""
    dx, dy = direction
    ax, ay = abs(dx), abs(dy)
    if ax < 1e-9 and ay < 1e-9:
        return ""
    if ax >= ay * 2.0:
        return "lewo → prawo" if dx > 0 else "prawo → lewo"
    if ay >= ax * 2.0:
        return "góra → dół" if dy > 0 else "dół → góra"
    if dx > 0 and dy > 0:
        return "lewo-góra → prawo-dół"
    if dx > 0 and dy < 0:
        return "lewo-dół → prawo-góra"
    if dx < 0 and dy > 0:
        return "prawo-góra → lewo-dół"
    return "prawo-dół → lewo-góra"


class DirectionLock:
    """Automatyczna blokada kierunku przejazdu przez strefę mety.

    Po pierwszym przejściu (przy włączonej blokadzie) zapamiętywany jest
    wektor kierunku. Kolejne przejazdy są akceptowane tylko wtedy, gdy ich
    kierunek jest zbliżony do zapamiętanego (iloczyn skalarny >= min_cosine).
    Przejazdy w przeciwną stronę (lub mocno odbiegające od kierunku wyścigu)
    są odrzucane.
    """

    def __init__(self, enabled: bool = True, min_cosine: float = 0.25) -> None:
        self.enabled = bool(enabled)
        self.min_cosine = float(min_cosine)
        self.direction: tuple[float, float] | None = None
        self.label = ""

    @property
    def locked(self) -> bool:
        return self.direction is not None

    def reset(self) -> None:
        self.direction = None
        self.label = ""

    def check(self, entry: ZoneEntry) -> bool:
        """Zwraca True, gdy przejazd jest zgodny z kierunkiem wyścigu."""
        if not self.enabled:
            return True
        direction = entry.direction
        if direction is None:
            return True
        length = math.hypot(direction[0], direction[1])
        if length <= 1e-9:
            return True
        unit = (direction[0] / length, direction[1] / length)

        if self.direction is None:
            self.direction = unit
            self.label = entry.label or direction_label(unit)
            return True

        dot = self.direction[0] * unit[0] + self.direction[1] * unit[1]
        return dot >= self.min_cosine


class ZoneCrossingTracker:
    """Zamienia pozycje autek na zdarzenia wejścia do obszaru aktywacji.

    Okrążenie jest zgłaszane tylko przy przejściu ze stanu "poza strefą" do
    "w strefie". Krótkie zaniki wykrycia (do absence_reset sekund) nie
    powodują sztucznego wyjścia ze strefy, co ogranicza podwójne zliczenia.
    Tracker zapamiętuje też kilka pozycji sprzed wejścia, aby wyznaczyć
    kierunek przejazdu przez strefę.
    """

    HISTORY_LENGTH = 6

    def __init__(self, absence_reset: float = 0.8, clock: Callable[[], float] = time.monotonic) -> None:
        self.absence_reset = max(0.0, float(absence_reset))
        self._clock = clock
        self._inside: dict[str, bool] = {}
        self._last_seen: dict[str, float] = {}
        self._outside_history: dict[str, list[tuple[float, float]]] = {}

    def reset(self) -> None:
        self._inside.clear()
        self._last_seen.clear()
        self._outside_history.clear()

    def forget(self, object_id: str) -> None:
        self._inside.pop(object_id, None)
        self._last_seen.pop(object_id, None)
        self._outside_history.pop(object_id, None)

    def update(
        self,
        positions: dict[str, tuple[float, float]],
        zone: ActivationZone | None,
        now: float | None = None,
    ) -> list[str]:
        """Aktualizuje stan i zwraca ID autek, które właśnie wjechały do strefy."""
        return [
            entry.object_id
            for entry in self.update_detailed(positions, zone, now=now)
        ]

    def update_detailed(
        self,
        positions: dict[str, tuple[float, float]],
        zone: ActivationZone | None,
        now: float | None = None,
    ) -> list[ZoneEntry]:
        """Jak update(), ale zwraca też kierunek wejścia każdego autka.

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
                    self._outside_history.pop(object_id, None)

        entered: list[ZoneEntry] = []
        for object_id, (nx, ny) in positions.items():
            was_inside = self._inside.get(object_id, False)
            is_inside = normalized_zone.contains(nx, ny)
            if is_inside:
                if not was_inside:
                    direction = self._entry_direction(
                        object_id, (nx, ny), normalized_zone
                    )
                    entered.append(
                        ZoneEntry(
                            object_id=object_id,
                            direction=direction,
                            label=direction_label(direction),
                        )
                    )
                    self._outside_history.pop(object_id, None)
                self._inside[object_id] = True
            else:
                history = self._outside_history.setdefault(object_id, [])
                if was_inside or not history:
                    history.clear()
                history.append((nx, ny))
                if len(history) > self.HISTORY_LENGTH:
                    del history[: -self.HISTORY_LENGTH]
                self._inside[object_id] = False
            self._last_seen[object_id] = now

        return entered

    def _entry_direction(
        self,
        object_id: str,
        entry: tuple[float, float],
        zone: ActivationZone,
    ) -> tuple[float, float]:
        history = self._outside_history.get(object_id)
        if history:
            ox, oy = history[0]
            dx = entry[0] - ox
            dy = entry[1] - oy
            length = math.hypot(dx, dy)
            if length > 1e-6:
                return (dx / length, dy / length)

        # Awaryjnie: kierunek do wnętrza strefy od najbliższej krawędzi wejścia.
        distances = (
            (entry[0] - zone.x1, (1.0, 0.0)),
            (zone.x2 - entry[0], (-1.0, 0.0)),
            (entry[1] - zone.y1, (0.0, 1.0)),
            (zone.y2 - entry[1], (0.0, -1.0)),
        )
        return min(distances, key=lambda item: item[0])[1]
