"""Modele danych aplikacji Camera Lap.

Wszystkie klasy w tym module są niezależne od interfejsu graficznego i kamery,
dzięki czemu można je łatwo testować oraz zapisywać w profilu JSON.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

PROFILE_VERSION = 7

CAMERA_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (1280, 720),
    (1920, 1080),
    (640, 480),
)

RACE_MODE_FIRST_TO_FINISH = "first_to_finish"
RACE_MODE_BEST_LAP = "best_lap"
RACE_MODES = (RACE_MODE_FIRST_TO_FINISH, RACE_MODE_BEST_LAP)


def clamp(value: float, low: float, high: float) -> float:
    """Ogranicza wartość do przedziału [low, high]."""
    return max(low, min(high, value))


def _normalize_camera_resolution(width: Any, height: Any) -> tuple[int, int]:
    try:
        pair = (int(width), int(height))
    except (TypeError, ValueError):
        return 1280, 720
    return pair if pair in CAMERA_RESOLUTIONS else (1280, 720)


def _safe_float(data: dict[str, Any], key: str, default: float) -> float:
    try:
        return float(data.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _safe_int(data: dict[str, Any], key: str, default: int) -> int:
    try:
        return int(round(float(data.get(key, default))))
    except (TypeError, ValueError):
        return int(default)


def _safe_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    value = data.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "tak", "yes", "on")
    return bool(default)


def _is_valid_object_id(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value))


@dataclass
class ColorSample:
    """Próbka koloru (np. naklejki) należąca do śledzonego autka.

    Wartości HSV są w skali OpenCV: H 0..179, S 0..255, V 0..255.
    """

    name: str
    hue_center: float
    s_low: int
    s_high: int
    v_low: int
    v_high: int
    rgb: tuple[int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "hue_center": round(float(self.hue_center), 2),
            "s_low": int(self.s_low),
            "s_high": int(self.s_high),
            "v_low": int(self.v_low),
            "v_high": int(self.v_high),
            "rgb": [int(c) for c in self.rgb],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ColorSample":
        if not isinstance(data, dict):
            raise ValueError("Próbka koloru musi być obiektem.")

        name = str(data.get("name", "")).strip() or "kolor"
        hue = _safe_float(data, "hue_center", -1.0)
        if not 0.0 <= hue < 180.0:
            hue %= 180.0

        s_low = int(clamp(_safe_int(data, "s_low", 0), 0, 255))
        s_high = int(clamp(_safe_int(data, "s_high", 255), 0, 255))
        v_low = int(clamp(_safe_int(data, "v_low", 0), 0, 255))
        v_high = int(clamp(_safe_int(data, "v_high", 255), 0, 255))
        if s_low > s_high:
            s_low, s_high = s_high, s_low
        if v_low > v_high:
            v_low, v_high = v_high, v_low

        raw_rgb = data.get("rgb", [128, 128, 128])
        if not isinstance(raw_rgb, (list, tuple)) or len(raw_rgb) < 3:
            raw_rgb = [128, 128, 128]
        try:
            rgb = tuple(int(clamp(int(round(float(c))), 0, 255)) for c in raw_rgb[:3])
        except (TypeError, ValueError):
            rgb = (128, 128, 128)

        return cls(
            name=name,
            hue_center=round(float(hue), 2),
            s_low=s_low,
            s_high=s_high,
            v_low=v_low,
            v_high=v_high,
            rgb=rgb,  # type: ignore[arg-type]
        )


@dataclass
class TrackedObject:
    """Śledzone autko. Może mieć kilka próbek kolorów (np. kilka naklejek)."""

    id: str = field(default_factory=lambda: uuid4().hex)
    name: str = "Auto"
    colors: list[ColorSample] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "colors": [sample.to_dict() for sample in self.colors],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "TrackedObject":
        if not isinstance(data, dict):
            raise ValueError("Autko musi być obiektem.")
        name = str(data.get("name", "")).strip()
        if not name:
            raise ValueError("Autko musi mieć nazwę.")
        raw_id = data.get("id")
        object_id = raw_id if _is_valid_object_id(raw_id) else uuid4().hex

        colors: list[ColorSample] = []
        raw_colors = data.get("colors", [])
        if isinstance(raw_colors, list):
            for raw_sample in raw_colors:
                try:
                    colors.append(ColorSample.from_dict(raw_sample))
                except (ValueError, TypeError, KeyError):
                    continue

        return cls(id=object_id, name=name, colors=colors)


@dataclass
class ActivationZone:
    """Prostokątny obszar aktywacji (start/meta) we współrzędnych znormalizowanych."""

    x1: float
    y1: float
    x2: float
    y2: float

    def normalized(self) -> "ActivationZone":
        ax1, ax2 = sorted((clamp(float(self.x1), 0.0, 1.0), clamp(float(self.x2), 0.0, 1.0)))
        ay1, ay2 = sorted((clamp(float(self.y1), 0.0, 1.0), clamp(float(self.y2), 0.0, 1.0)))
        return ActivationZone(ax1, ay1, ax2, ay2)

    @property
    def width(self) -> float:
        zone = self.normalized()
        return zone.x2 - zone.x1

    @property
    def height(self) -> float:
        zone = self.normalized()
        return zone.y2 - zone.y1

    def contains(self, nx: float, ny: float) -> bool:
        zone = self.normalized()
        return zone.x1 <= nx <= zone.x2 and zone.y1 <= ny <= zone.y2

    def to_dict(self) -> dict[str, float]:
        zone = self.normalized()
        return {
            "x1": round(zone.x1, 6),
            "y1": round(zone.y1, 6),
            "x2": round(zone.x2, 6),
            "y2": round(zone.y2, 6),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ActivationZone":
        if not isinstance(data, dict):
            raise ValueError("Obszar aktywacji musi być obiektem.")
        required = ("x1", "y1", "x2", "y2")
        for key in required:
            if key not in data:
                raise ValueError(f"Brak współrzędnej obszaru: {key}.")
        zone = cls(
            x1=_safe_float(data, "x1", 0.0),
            y1=_safe_float(data, "y1", 0.0),
            x2=_safe_float(data, "x2", 1.0),
            y2=_safe_float(data, "y2", 1.0),
        )
        return zone.normalized()


@dataclass
class DetectionSettings:
    """Parametry wykrywania plamek koloru."""

    hue_tolerance: int = 12
    sv_margin: int = 40
    min_area_pct: float = 0.03
    max_area_pct: float = 25.0

    def normalized(self) -> "DetectionSettings":
        hue = int(clamp(round(self.hue_tolerance), 1, 90))
        sv = int(clamp(round(self.sv_margin), 0, 200))
        min_area = float(clamp(float(self.min_area_pct), 0.001, 50.0))
        max_area = float(clamp(float(self.max_area_pct), 0.01, 95.0))
        if max_area <= min_area:
            max_area = min(95.0, min_area + 0.05)
        return DetectionSettings(
            hue_tolerance=hue,
            sv_margin=sv,
            min_area_pct=round(min_area, 4),
            max_area_pct=round(max_area, 3),
        )

    def to_dict(self) -> dict[str, Any]:
        settings = self.normalized()
        return {
            "hue_tolerance": settings.hue_tolerance,
            "sv_margin": settings.sv_margin,
            "min_area_pct": settings.min_area_pct,
            "max_area_pct": settings.max_area_pct,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "DetectionSettings":
        if not isinstance(data, dict):
            return cls()
        return cls(
            hue_tolerance=_safe_int(data, "hue_tolerance", 12),
            sv_margin=_safe_int(data, "sv_margin", 40),
            min_area_pct=_safe_float(data, "min_area_pct", 0.03),
            max_area_pct=_safe_float(data, "max_area_pct", 25.0),
        ).normalized()


@dataclass
class TimingSettings:
    """Parametry pomiaru czasu."""

    min_lap_time: float = 1.5
    first_lap_grace_time: float = 3.0

    def normalized(self) -> "TimingSettings":
        return TimingSettings(
            min_lap_time=round(float(clamp(self.min_lap_time, 0.0, 60.0)), 2),
            first_lap_grace_time=round(
                float(clamp(self.first_lap_grace_time, 0.0, 60.0)), 2
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        settings = self.normalized()
        return {
            "min_lap_time": settings.min_lap_time,
            "first_lap_grace_time": settings.first_lap_grace_time,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "TimingSettings":
        if not isinstance(data, dict):
            return cls()
        return cls(
            min_lap_time=_safe_float(data, "min_lap_time", 1.5),
            first_lap_grace_time=_safe_float(data, "first_lap_grace_time", 3.0),
        ).normalized()


@dataclass
class RaceSettings:
    """Ustawienia wyścigu, startera i zabezpieczeń przejazdu."""

    enabled: bool = False
    laps: int = 20
    mode: str = RACE_MODE_FIRST_TO_FINISH
    starter_enabled: bool = True
    direction_lock_enabled: bool = True

    def normalized(self) -> "RaceSettings":
        try:
            laps = int(round(float(self.laps)))
        except (TypeError, ValueError):
            laps = 20
        return RaceSettings(
            enabled=bool(self.enabled),
            laps=int(clamp(laps, 1, 999)),
            mode=self.mode if self.mode in RACE_MODES else RACE_MODE_FIRST_TO_FINISH,
            starter_enabled=bool(self.starter_enabled),
            direction_lock_enabled=bool(self.direction_lock_enabled),
        )

    def to_dict(self) -> dict[str, Any]:
        settings = self.normalized()
        return {
            "enabled": settings.enabled,
            "laps": settings.laps,
            "mode": settings.mode,
            "starter_enabled": settings.starter_enabled,
            "direction_lock_enabled": settings.direction_lock_enabled,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "RaceSettings":
        if not isinstance(data, dict):
            return cls()
        mode = data.get("mode", RACE_MODE_FIRST_TO_FINISH)
        if not isinstance(mode, str) or mode not in RACE_MODES:
            mode = RACE_MODE_FIRST_TO_FINISH
        return cls(
            enabled=_safe_bool(data, "enabled", False),
            laps=_safe_int(data, "laps", 20),
            mode=mode,
            starter_enabled=_safe_bool(data, "starter_enabled", True),
            direction_lock_enabled=_safe_bool(data, "direction_lock_enabled", True),
        ).normalized()


@dataclass
class Profile:
    """Profil sesji: autka, kolory, strefa, ustawienia i wybrana kamera."""

    version: int = PROFILE_VERSION
    camera_index: int = 0
    camera_fps: int = 30
    camera_width: int = 1280
    camera_height: int = 720
    zone: ActivationZone | None = None
    objects: list[TrackedObject] = field(default_factory=list)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    timing: TimingSettings = field(default_factory=TimingSettings)
    race: RaceSettings = field(default_factory=RaceSettings)
    saved_at: str = ""

    def get_object(self, object_id: str) -> TrackedObject | None:
        for obj in self.objects:
            if obj.id == object_id:
                return obj
        return None

    def to_dict(self) -> dict[str, Any]:
        width, height = _normalize_camera_resolution(
            self.camera_width, self.camera_height
        )
        return {
            "version": PROFILE_VERSION,
            "camera_index": int(max(0, self.camera_index)),
            "camera_fps": int(clamp(int(self.camera_fps), 5, 240)),
            "camera_width": width,
            "camera_height": height,
            "zone": self.zone.to_dict() if self.zone is not None else None,
            "objects": [obj.to_dict() for obj in self.objects],
            "detection": self.detection.to_dict(),
            "timing": self.timing.to_dict(),
            "race": self.race.to_dict(),
            "saved_at": self.saved_at,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Profile":
        if not isinstance(data, dict):
            raise ValueError("Profil musi być obiektem JSON.")

        camera_index = int(clamp(_safe_int(data, "camera_index", 0), 0, 99))
        camera_fps = int(clamp(_safe_int(data, "camera_fps", 30), 5, 240))
        camera_width, camera_height = _normalize_camera_resolution(
            data.get("camera_width", 1280), data.get("camera_height", 720)
        )

        zone: ActivationZone | None = None
        raw_zone = data.get("zone")
        if isinstance(raw_zone, dict):
            try:
                zone = ActivationZone.from_dict(raw_zone)
            except (ValueError, TypeError):
                zone = None

        objects: list[TrackedObject] = []
        seen_ids: set[str] = set()
        raw_objects = data.get("objects", [])
        if isinstance(raw_objects, list):
            for raw_object in raw_objects:
                try:
                    obj = TrackedObject.from_dict(raw_object)
                except (ValueError, TypeError, KeyError):
                    continue
                if obj.id in seen_ids:
                    obj.id = uuid4().hex
                seen_ids.add(obj.id)
                objects.append(obj)

        return cls(
            version=PROFILE_VERSION,
            camera_index=camera_index,
            camera_fps=camera_fps,
            camera_width=camera_width,
            camera_height=camera_height,
            zone=zone,
            objects=objects,
            detection=DetectionSettings.from_dict(data.get("detection")),
            timing=TimingSettings.from_dict(data.get("timing")),
            race=RaceSettings.from_dict(data.get("race")),
            saved_at=str(data.get("saved_at", "")),
        )
