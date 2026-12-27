"""Definicje parametrów kamery sterowanych przez OpenCV.

OpenCV udostępnia jedną listę właściwości (CAP_PROP_*), ale ich znaczenie,
zakresy i obsługa zależą od kamery, sterownika i backendu (DSHOW, MSMF, V4L2).
Ten moduł zbiera najważniejsze parametry (zoom, ostrość, ekspozycja, czułość/ISO,
balans bieli, jasność, kontrast, nasycenie, ostrość obrazu, gamma) oraz
pomocnicze funkcje normalizujące wartości i przełączniki automatyczne.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2

KIND_SCALE = "scale"
KIND_TOGGLE = "toggle"


@dataclass(frozen=True)
class CameraControlSpec:
    """Opis jednego parametru kamery."""

    key: str
    label: str
    prop_name: str
    kind: str
    minimum: float = 0.0
    maximum: float = 100.0
    step: float = 1.0
    default: float = 0.0
    decimals: int = 0
    auto_key: str | None = None  # przełącznik automatyczny blokujący suwak
    toggle_group: str = ""


@dataclass(frozen=True)
class CameraControlState:
    """Aktualny stan parametru odczytany z kamery."""

    key: str
    raw: float | None = None
    supported: bool | None = None  # None = jeszcze nie testowano
    minimum: float | None = None  # rzeczywisty zakres z V4L2 (gdy znany)
    maximum: float | None = None
    step: float | None = None


SCALE_SPECS: tuple[CameraControlSpec, ...] = (
    CameraControlSpec("zoom", "Zoom", "CAP_PROP_ZOOM", KIND_SCALE, 0.0, 500.0, 5.0, 100.0),
    CameraControlSpec(
        "focus",
        "Ostrość (ręczna)",
        "CAP_PROP_FOCUS",
        KIND_SCALE,
        0.0,
        1023.0,
        5.0,
        0.0,
        auto_key="autofocus",
    ),
    CameraControlSpec(
        "exposure",
        "Ekspozycja",
        "CAP_PROP_EXPOSURE",
        KIND_SCALE,
        -13.0,
        0.0,
        1.0,
        -5.0,
        auto_key="auto_exposure",
    ),
    CameraControlSpec(
        "gain", "Czułość / ISO (Gain)", "CAP_PROP_GAIN", KIND_SCALE, 0.0, 255.0, 1.0, 0.0
    ),
    CameraControlSpec(
        "wb_temperature",
        "Balans bieli (temperatura)",
        "CAP_PROP_WB_TEMPERATURE",
        KIND_SCALE,
        2800.0,
        6500.0,
        50.0,
        4600.0,
        auto_key="auto_wb",
    ),
    CameraControlSpec(
        "brightness", "Jasność", "CAP_PROP_BRIGHTNESS", KIND_SCALE, -64.0, 255.0, 1.0, 0.0
    ),
    CameraControlSpec(
        "contrast", "Kontrast", "CAP_PROP_CONTRAST", KIND_SCALE, 0.0, 255.0, 1.0, 32.0
    ),
    CameraControlSpec(
        "saturation", "Nasycenie", "CAP_PROP_SATURATION", KIND_SCALE, 0.0, 255.0, 1.0, 64.0
    ),
    CameraControlSpec(
        "sharpness",
        "Ostrość obrazu",
        "CAP_PROP_SHARPNESS",
        KIND_SCALE,
        0.0,
        255.0,
        1.0,
        32.0,
    ),
    CameraControlSpec(
        "gamma", "Gamma", "CAP_PROP_GAMMA", KIND_SCALE, 1.0, 500.0, 1.0, 100.0
    ),
)

TOGGLE_SPECS: tuple[CameraControlSpec, ...] = (
    CameraControlSpec(
        "auto_exposure",
        "Auto ekspozycja",
        "CAP_PROP_AUTO_EXPOSURE",
        KIND_TOGGLE,
        0.0,
        1.0,
        1.0,
        1.0,
        toggle_group="exposure",
    ),
    CameraControlSpec(
        "auto_wb",
        "Auto balans bieli",
        "CAP_PROP_AUTO_WB",
        KIND_TOGGLE,
        0.0,
        1.0,
        1.0,
        1.0,
        toggle_group="wb",
    ),
    CameraControlSpec(
        "autofocus",
        "Autofokus",
        "CAP_PROP_AUTOFOCUS",
        KIND_TOGGLE,
        0.0,
        1.0,
        1.0,
        1.0,
        toggle_group="focus",
    ),
)

ALL_SPECS: tuple[CameraControlSpec, ...] = SCALE_SPECS + TOGGLE_SPECS
BY_KEY: dict[str, CameraControlSpec] = {spec.key: spec for spec in ALL_SPECS}


def camera_prop_id(spec: CameraControlSpec) -> int | None:
    """Zwraca identyfikator właściwości OpenCV albo None, gdy go brak w cv2."""
    value = getattr(cv2, spec.prop_name, None)
    return int(value) if value is not None else None


def backend_kind(backend_name: str | None) -> str:
    """Rozpoznaje rodzinę backendu OpenCV na podstawie nazwy."""
    name = (backend_name or "").upper()
    if "V4L" in name:
        return "v4l2"
    if "DSHOW" in name:
        return "dshow"
    if "MSMF" in name:
        return "msmf"
    return "other"


def exposure_range(backend_name: str | None) -> tuple[float, float, float, float]:
    """Zwraca (min, max, krok, domyślna) dla ekspozycji w danym backendzie.

    DirectShow używa wykładnika log2 czasu w sekundach (np. -5 = 31,25 ms),
    natomiast V4L2 i MSMF zwykle wyrażają ekspozycję w krokach 100 us.
    """
    if backend_kind(backend_name) == "dshow":
        return (-13.0, 0.0, 1.0, -5.0)
    return (0.0, 10000.0, 10.0, 156.0)


def spec_for_backend(spec: CameraControlSpec, backend_name: str | None) -> CameraControlSpec:
    """Dostosowuje zakres parametru do backendu (na razie: ekspozycja)."""
    if spec.key == "exposure":
        minimum, maximum, step, default = exposure_range(backend_name)
        return replace(spec, minimum=minimum, maximum=maximum, step=step, default=default)
    return spec


def clamp_scale_value(spec: CameraControlSpec, value: float) -> float:
    """Ogranicza wartość do zakresu i zaokrągla do kroku suwaka."""
    value = max(spec.minimum, min(spec.maximum, float(value)))
    if spec.step > 0:
        steps = round((value - spec.minimum) / spec.step)
        value = spec.minimum + steps * spec.step
    value = max(spec.minimum, min(spec.maximum, value))
    if spec.decimals == 0 and spec.step >= 1.0:
        return float(round(value))
    return round(value, max(spec.decimals, 2))


def format_control_value(key: str, value: float, backend_name: str | None = None) -> str:
    """Formatuje wartość parametru do czytelnej etykiety w interfejsie."""
    spec = BY_KEY.get(key)
    if spec is None:
        return f"{value:g}"
    if key == "exposure":
        if backend_kind(backend_name) == "dshow":
            ev = int(round(value))
            seconds = 2.0 ** ev
            if seconds >= 1.0:
                return f"{ev} EV ({seconds:.2f} s)"
            if seconds >= 0.1:
                return f"{ev} EV ({seconds * 1000:.0f} ms)"
            return f"{ev} EV ({seconds * 1000:.1f} ms)"
        return f"{value / 10.0:.1f} ms"
    if key == "wb_temperature":
        return f"{value:.0f} K"
    if spec.decimals == 0:
        return f"{value:.0f}"
    return f"{value:.{spec.decimals}f}"


def decode_toggle(key: str, raw: float | None, backend_name: str | None = None) -> bool:
    """Interpretuje surową wartość właściwości auto jako stan włączony/wyłączony."""
    if raw is None:
        return False
    if key in ("auto_wb", "autofocus"):
        return raw >= 0.5
    if key == "auto_exposure":
        kind = backend_kind(backend_name)
        if raw >= 2.0:
            return True
        if 0.6 <= raw <= 0.9:
            return True
        if raw <= 0.05:
            # MSMF bywa, że 0 oznacza tryb automatyczny; w DSHOW/V4L2 to ręczny.
            return kind == "msmf"
        if raw <= 0.35:
            return False
        if abs(raw - 1.0) <= 0.25:
            # DSHOW potrafi zgłaszać 1.0 dla trybu automatycznego; V4L2/MSMF
            # używają 1.0 jako trybu ręcznego.
            return kind == "dshow"
        return raw >= 1.5
    return raw >= 0.5


def toggle_candidates(key: str, enabled: bool, backend_name: str | None = None) -> list[float]:
    """Zwraca listę wartości do wypróbowania przy zmianie trybu automatycznego."""
    if key == "auto_wb":
        return [1.0 if enabled else 0.0]
    if key == "autofocus":
        return [1.0 if enabled else 0.0]
    if key == "auto_exposure":
        kind = backend_kind(backend_name)
        if kind == "v4l2":
            return [3.0, 0.75] if enabled else [1.0, 0.25]
        if kind == "dshow":
            return [0.75, 3.0] if enabled else [0.25, 0.0]
        if kind == "msmf":
            return [0.75, 3.0, 0.0] if enabled else [1.0, 0.25]
        return [0.75, 3.0] if enabled else [0.25, 1.0, 0.0]
    return [1.0 if enabled else 0.0]
