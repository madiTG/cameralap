"""Zapis profilu sesji (JSON) oraz raportu tekstowego z sesji."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import TextIO

from .models import Profile
from .timing import RACE_MODE_LABELS, RaceOutcome, SessionTimer, format_time

PROFILE_FILENAME = "profil_sesji.json"
SESSION_PREFIX = "sesja_"


class StorageError(Exception):
    """Czytelny błąd zapisu lub odczytu danych."""


def profile_path(directory: Path | str) -> Path:
    return Path(directory) / PROFILE_FILENAME


def save_profile(profile: Profile, directory: Path | str) -> Path:
    """Zapisuje profil atomowo w katalogu uruchomienia."""
    target = profile_path(directory)
    profile.saved_at = datetime.now().isoformat(timespec="seconds")
    temporary = target.with_name(target.name + ".tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(profile.to_dict(), ensure_ascii=False, indent=2)
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, target)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise StorageError(f"Nie udało się zapisać profilu {target.name}: {exc}") from exc
    return target


def load_profile(directory: Path | str) -> Profile | None:
    """Wczytuje profil z katalogu uruchomienia.

    Zwraca None, gdy profil jeszcze nie istnieje. Uszkodzony plik zgłasza
    jako StorageError, aby interfejs mógł poinformować użytkownika.
    """
    source = profile_path(directory)
    if not source.exists():
        return None
    try:
        raw_text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise StorageError(f"Nie udało się odczytać profilu {source.name}: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise StorageError(
            f"Plik {source.name} nie jest poprawnym plikiem JSON (linia {exc.lineno})."
        ) from exc

    try:
        return Profile.from_dict(data)
    except (ValueError, TypeError, KeyError) as exc:
        raise StorageError(f"Plik {source.name} ma nieprawidłową strukturę: {exc}") from exc


def create_session_log_path(directory: Path | str, started_at: datetime) -> Path:
    """Tworzy unikalną nazwę pliku sesji w katalogu uruchomienia."""
    base = f"{SESSION_PREFIX}{started_at:%Y%m%d_%H%M%S}"
    directory = Path(directory)
    candidate = directory / f"{base}.txt"
    counter = 2
    while candidate.exists():
        candidate = directory / f"{base}_{counter}.txt"
        counter += 1
    return candidate


def _stamp(dt: datetime) -> str:
    return f"{dt:%H:%M:%S}.{dt.microsecond // 1000:03d}"


class SessionLogger:
    """Prowadzi czytelny raport tekstowy z bieżącej sesji.

    Plik jest otwierany na początku sesji i każda linia jest od razu
    zapisywana na dysk, żeby dane nie zginęły w razie nagłego zamknięcia.
    """

    def __init__(
        self,
        path: Path | str,
        profile: Profile,
        profile_file: Path | str,
        camera_index: int,
        started_at: datetime,
    ) -> None:
        self.path = Path(path)
        self._handle: TextIO | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self.path, "w", encoding="utf-8", newline="\n")
            self._write_header(profile, profile_file, camera_index, started_at)
        except OSError as exc:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            raise StorageError(
                f"Nie udało się utworzyć pliku sesji {self.path.name}: {exc}"
            ) from exc

    def _write_header(
        self,
        profile: Profile,
        profile_file: Path | str,
        camera_index: int,
        started_at: datetime,
    ) -> None:
        zone = profile.zone.normalized() if profile.zone is not None else None
        zone_text = (
            f"x {zone.x1 * 100:.1f}%-{zone.x2 * 100:.1f}%, "
            f"y {zone.y1 * 100:.1f}%-{zone.y2 * 100:.1f}%"
            if zone is not None
            else "nie zaznaczono"
        )
        race = profile.race.normalized()
        if race.enabled:
            race_text = (
                f"{race.laps} okr., tryb: {RACE_MODE_LABELS.get(race.mode, race.mode)}"
            )
        else:
            race_text = "wyłączony"
        starter_text = "5-4-3-2-1-START" if race.starter_enabled else "wyłączony"
        direction_text = (
            "auto po 1. przejściu" if race.direction_lock_enabled else "wyłączona"
        )

        timing = profile.timing.normalized()
        lines = [
            "CAMERA LAP - RAPORT SESJI",
            "=" * 60,
            f"Data rozpoczęcia : {started_at:%Y-%m-%d %H:%M:%S}",
            f"Kamera           : {camera_index}",
            f"Profil           : {Path(profile_file).resolve()}",
            f"Obszar aktywacji : {zone_text}",
            f"Grace period     : {timing.min_lap_time:.2f} s",
            f"Grace 1. okr.    : {timing.first_lap_grace_time:.2f} s",
            f"Tolerancja barwy : +/-{profile.detection.normalized().hue_tolerance} (HSV)",
            f"Wyścig          : {race_text}",
            f"Starter          : {starter_text}",
            f"Kierunek mety   : {direction_text}",
            "",
            "Autka i próbki kolorów:",
        ]
        if profile.objects:
            for obj in profile.objects:
                if obj.colors:
                    colors_text = ", ".join(sample.name for sample in obj.colors)
                else:
                    colors_text = "(brak kolorów)"
                lines.append(f"  - {obj.name}: {colors_text}")
        else:
            lines.append("  (brak autek)")
        lines.extend(["", "--- ZDARZENIA ---"])
        for line in lines:
            self._write_line(line)

    def _write_line(self, line: str) -> None:
        if self._handle is None:
            return
        self._handle.write(line + "\n")
        self._handle.flush()

    def log_note(self, wall_time: datetime, active_elapsed: float, text: str) -> None:
        safe_text = " ".join(str(text).splitlines())
        self._write_line(
            f"[{_stamp(wall_time)}] +{format_time(active_elapsed)} | {safe_text}"
        )

    def log_lap(self, record, car_name: str) -> None:
        """Zapisuje zaliczone okrążenie (record: timing.LapRecord)."""
        self._write_line(
            f"[{_stamp(record.wall_time)}] +{format_time(record.total_time)} | "
            f"AUTO: {car_name} | OKRĄŻENIE: {record.number} | "
            f"CZAS OKR.: {format_time(record.lap_time)} | "
            f"ŁĄCZNIE: {format_time(record.total_time)}"
        )

    def write_summary(
        self,
        timer: SessionTimer,
        end_wall: datetime,
        race_outcome: RaceOutcome | None = None,
    ) -> None:
        total = timer.elapsed()
        self._write_line("")
        self._write_line("--- PODSUMOWANIE ---")
        self._write_line(f"Data zakończenia : {end_wall:%Y-%m-%d %H:%M:%S}")
        self._write_line(f"Czas sesji       : {format_time(total)}")
        self._write_line("")

        for snap in timer.snapshot():
            stats = timer.stats.get(snap.object_id)
            if stats is None:
                continue
            if not stats.laps:
                self._write_line(f"{snap.name}: okrążenia=0")
                continue
            self._write_line(
                f"{snap.name}: okrążenia={stats.lap_count} | "
                f"najlepsze={format_time(stats.best_lap_time)} | "
                f"suma={format_time(stats.total_time)} | "
                f"średnia={format_time(stats.average_lap_time)}"
            )
            for lap in stats.laps:
                self._write_line(
                    f"  Okr. {lap.number} | czas {format_time(lap.lap_time)} | "
                    f"łącznie {format_time(lap.total_time)} | "
                    f"godzina {lap.wall_time:%H:%M:%S}.{lap.wall_time.microsecond // 1000:03d}"
                )

        if race_outcome is not None:
            self._write_line("")
            self._write_line("--- WYŚCIG ---")
            self._write_line(f"Dystans          : {race_outcome.target_laps} okr.")
            self._write_line(
                f"Tryb             : {RACE_MODE_LABELS.get(race_outcome.mode, race_outcome.mode)}"
            )
            self._write_line(
                f"Zakończenie      : {'automatyczne' if race_outcome.auto else 'ręczne'}"
            )
            self._write_line(f"Wynik            : {race_outcome.message}")
            self._write_line("Klasyfikacja:")
            for position, standing in enumerate(race_outcome.standings, start=1):
                if standing.winner:
                    status = "WYGRYWA"
                elif standing.finished:
                    status = "UKOŃCZYŁ"
                else:
                    status = "NIE UKOŃCZYŁ"
                self._write_line(
                    f"  {position}. {standing.name} | "
                    f"okrążenia {standing.lap_count}/{standing.target_laps} | "
                    f"czas łączny {format_time(standing.total_time)} | "
                    f"najlepsze okr. {format_time(standing.best_lap)} | {status}"
                )

        self._write_line("")
        self._write_line("--- KONIEC RAPORTU ---")

    def close(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is not None:
            try:
                handle.flush()
            except OSError:
                pass
            try:
                handle.close()
            except OSError:
                pass
