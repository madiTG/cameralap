"""Obsługa kamer USB: wykrywanie dostępnych urządzeń i podgląd na żywo."""

from __future__ import annotations

import glob
import math
import queue
import re
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera_controls import (
    ALL_SPECS,
    BY_KEY,
    KIND_SCALE,
    KIND_TOGGLE,
    CameraControlState,
    backend_kind,
    camera_prop_id,
    decode_toggle,
    toggle_candidates,
)
from .v4l2_controls import V4L2ControlInfo, query_v4l2_controls

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30.0
MAX_PROBE_INDEX = 5

try:
    from cv2.utils import logging as _cv_logging
except Exception:  # starsze buildy OpenCV bez modułu logging
    _cv_logging = None


@contextmanager
def _quiet_opencv_logs():
    """Wycisza komunikaty OpenCV na czas odczytu/zapisu właściwości kamery.

    Na V4L2 OpenCV potrafi wypisywać na stderr ostrzeżenia przy próbie
    odczytu właściwości nieobsługiwanej przez kamerę. Nieobsługiwane opcje
    wykrywamy wcześniej, a ewentualne błędy pokazujemy w interfejsie.
    """
    if _cv_logging is None:
        yield
        return
    try:
        previous = _cv_logging.getLogLevel()
        _cv_logging.setLogLevel(_cv_logging.LOG_LEVEL_SILENT)
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            _cv_logging.setLogLevel(previous)
        except Exception:
            pass


@dataclass(frozen=True)
class CameraSnapshot:
    """Bezpieczna migawka stanu strumienia kamery."""

    frame: np.ndarray | None
    seq: int
    state: str  # "connecting" | "live" | "error" | "stopped"
    error: str
    fps: float
    width: int
    height: int
    controls: dict[str, CameraControlState] = field(default_factory=dict)
    backend_name: str = ""


@dataclass
class _CameraCommand:
    """Polecenie wykonywane w wątku kamery (bezpieczny dostęp do VideoCapture)."""

    kind: str  # "set" | "toggle" | "refresh"
    key: str = ""
    value: float = 0.0
    enabled: bool = False
    event: threading.Event = field(default_factory=threading.Event)
    result: list = field(default_factory=list)


def camera_backends() -> list[int]:
    """Zwraca preferowaną kolejność backendów OpenCV dla danego systemu."""
    backends: list[int] = []
    if sys.platform.startswith("win"):
        candidates = [
            getattr(cv2, "CAP_DSHOW", None),
            getattr(cv2, "CAP_MSMF", None),
            getattr(cv2, "CAP_ANY", None),
        ]
    elif sys.platform.startswith("linux"):
        candidates = [
            getattr(cv2, "CAP_V4L2", None),
            getattr(cv2, "CAP_ANY", None),
        ]
    elif sys.platform == "darwin":
        candidates = [
            getattr(cv2, "CAP_AVFOUNDATION", None),
            getattr(cv2, "CAP_ANY", None),
        ]
    else:
        candidates = [getattr(cv2, "CAP_ANY", None)]

    for backend in candidates:
        if backend is not None and backend not in backends:
            backends.append(int(backend))
    if not backends:
        backends.append(0)
    return backends


def _candidate_indices() -> list[int]:
    if sys.platform.startswith("win"):
        return list(range(0, MAX_PROBE_INDEX + 1))

    if sys.platform.startswith("linux"):
        indices: set[int] = set()
        for path in glob.glob("/dev/video*"):
            match = re.search(r"(\d+)$", path)
            if match:
                indices.add(int(match.group(1)))
        return sorted(indices)

    return list(range(0, 4))


def _probe_camera(index: int) -> bool:
    """Sprawdza, czy kamerę o danym indeksie da się otworzyć."""
    for backend in camera_backends():
        capture = None
        try:
            capture = cv2.VideoCapture(index, backend)
            if capture.isOpened():
                return True
        except Exception:
            pass
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
    return False


def enumerate_cameras(active_index: int | None = None) -> list[int]:
    """Zwraca listę indeksów kamer możliwych do otwarcia.

    Aktywna kamera nie jest otwierana ponownie (na Windows niektóre
    przeglądarki mogą wtedy zwrócić błąd), ale zawsze trafia do wyniku.
    """
    result: set[int] = set()
    if active_index is not None:
        result.add(int(active_index))

    for index in _candidate_indices():
        if active_index is not None and index == active_index:
            continue
        if _probe_camera(index):
            result.add(index)

    return sorted(result)


class CameraStream:
    """Czyta klatki z kamery w osobnym wątku.

    Dzięki temu interfejs nie zamarza, gdy kamera jest niedostępna lub
    chwilowo nie dostarcza obrazu. GUI pobiera zawsze najnowszą klatkę.
    """

    def __init__(
        self,
        index: int,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: float = DEFAULT_FPS,
    ) -> None:
        self.index = int(index)
        self._requested_width = int(width)
        self._requested_height = int(height)
        self._requested_fps = float(fps)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._frame: np.ndarray | None = None
        self._seq = 0
        self._state = "connecting"
        self._error = ""
        self._fps = 0.0
        self._width = 0
        self._height = 0
        self._controls: dict[str, CameraControlState] = {}
        self._backend_name = ""
        self._commands: queue.Queue[_CameraCommand] = queue.Queue()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"CameraStream-{self.index}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 1.2) -> None:
        self._stop_event.set()
        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)
        self._fail_pending_commands()

    def snapshot(self) -> CameraSnapshot:
        with self._lock:
            return CameraSnapshot(
                frame=self._frame,
                seq=self._seq,
                state=self._state,
                error=self._error,
                fps=self._fps,
                width=self._width,
                height=self._height,
                controls=dict(self._controls),
                backend_name=self._backend_name,
            )

    def set_control(self, key: str, value: float, timeout: float = 1.0) -> bool:
        """Ustawia parametr suwakowy (np. zoom, ekspozycja) w wątku kamery."""
        spec = BY_KEY.get(key)
        if spec is None or spec.kind != KIND_SCALE:
            return False
        return self._submit_command(
            _CameraCommand(kind="set", key=key, value=float(value)), timeout
        )

    def set_toggle(self, key: str, enabled: bool, timeout: float = 1.5) -> bool:
        """Włącza/wyłącza tryb automatyczny (auto ekspozycja, WB, autofokus)."""
        spec = BY_KEY.get(key)
        if spec is None or spec.kind != KIND_TOGGLE:
            return False
        return self._submit_command(
            _CameraCommand(kind="toggle", key=key, enabled=bool(enabled)), timeout
        )

    def refresh_controls(self, timeout: float = 1.2) -> bool:
        """Ponownie odczytuje wszystkie parametry z kamery."""
        return self._submit_command(_CameraCommand(kind="refresh"), timeout)

    def _submit_command(self, command: _CameraCommand, timeout: float) -> bool:
        if self.snapshot().state != "live":
            return False
        self._commands.put(command)
        if not command.event.wait(max(0.05, float(timeout))):
            return False
        return bool(command.result and command.result[0])

    def _fail_pending_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            command.result.append(False)
            command.event.set()

    def _set_state(self, state: str, error: str = "") -> None:
        with self._lock:
            self._state = state
            self._error = error
            if state == "stopped":
                self._frame = None
            if state in ("stopped", "error"):
                self._controls = {}
                self._backend_name = ""
        if state in ("stopped", "error"):
            self._fail_pending_commands()

    def _run(self) -> None:
        errors: list[str] = []
        v4l2_controls: dict[str, V4L2ControlInfo] | None = None
        v4l2_queried = False

        for backend in camera_backends():
            if self._stop_event.is_set():
                self._set_state("stopped")
                return
            if (
                not v4l2_queried
                and backend == getattr(cv2, "CAP_V4L2", None)
            ):
                v4l2_queried = True
                try:
                    v4l2_controls = query_v4l2_controls(self.index)
                except Exception:
                    v4l2_controls = None

            capture = None
            try:
                capture = cv2.VideoCapture(self.index, backend)
                if not capture.isOpened():
                    errors.append(f"backend {backend}: brak dostępu")
                    continue

                self._configure_capture(capture)
                ok, frame = capture.read()
                if not ok or frame is None:
                    errors.append(f"backend {backend}: brak pierwszej klatki")
                    continue

                backend_name = self._capture_backend_name(capture)
                control_ranges = (
                    v4l2_controls
                    if v4l2_controls and backend_kind(backend_name) == "v4l2"
                    else None
                )
                controls = self._read_controls(
                    capture,
                    backend_name,
                    previous=None,
                    reset_support=True,
                    ranges=control_ranges,
                )

                first_time = time.monotonic()
                with self._lock:
                    self._frame = frame
                    self._seq += 1
                    self._state = "live"
                    self._error = ""
                    self._fps = 0.0
                    self._width = int(frame.shape[1])
                    self._height = int(frame.shape[0])
                    self._backend_name = backend_name
                    self._controls = controls

                last_time = first_time
                fps_smooth = 0.0

                while not self._stop_event.is_set():
                    self._drain_commands(capture, backend_name, control_ranges)
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        self._set_state("error", "Utracono sygnał z kamery. Sprawdź połączenie USB.")
                        return

                    now = time.monotonic()
                    dt = now - last_time
                    last_time = now
                    if 0.0 < dt < 2.0:
                        instant = 1.0 / dt
                        fps_smooth = instant if fps_smooth <= 0.0 else 0.9 * fps_smooth + 0.1 * instant

                    with self._lock:
                        self._frame = frame
                        self._seq += 1
                        self._fps = fps_smooth
                        self._width = int(frame.shape[1])
                        self._height = int(frame.shape[0])

                self._set_state("stopped")
                return

            except Exception as exc:  # np. błąd sterownika OpenCV
                errors.append(str(exc))
            finally:
                if capture is not None:
                    try:
                        capture.release()
                    except Exception:
                        pass

        if not self._stop_event.is_set():
            message = f"Nie udało się otworzyć kamery {self.index}."
            if errors:
                message += " Wybierz inną kamerę lub sprawdź połączenie."
                print(f"[CameraStream {self.index}] {errors[-1]}")
            self._set_state("error", message)

    def _configure_capture(self, capture: cv2.VideoCapture) -> None:
        """Ustawia rozdzielczość i FPS; powyżej 30 FPS próbuje MJPG (USB 2.0)."""
        if self._requested_fps > 30.5:
            try:
                capture.set(
                    cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")
                )
            except Exception:
                pass
        for prop, value in (
            (cv2.CAP_PROP_FRAME_WIDTH, self._requested_width),
            (cv2.CAP_PROP_FRAME_HEIGHT, self._requested_height),
            (cv2.CAP_PROP_FPS, self._requested_fps),
            (cv2.CAP_PROP_BUFFERSIZE, 1),
        ):
            try:
                capture.set(prop, value)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Parametry kamery (zoom, ekspozycja, balans bieli itd.)
    # ------------------------------------------------------------------

    @staticmethod
    def _capture_backend_name(capture) -> str:
        try:
            name = capture.getBackendName()
            return str(name).strip() if name else ""
        except Exception:
            return ""

    @staticmethod
    def _read_controls(
        capture,
        backend_name: str,
        previous: dict[str, CameraControlState] | None,
        reset_support: bool,
        ranges: dict[str, V4L2ControlInfo] | None = None,
    ) -> dict[str, CameraControlState]:
        """Odczytuje wartości parametrów; przy znanych kontrolkach V4L2 pomija brakujące."""
        states: dict[str, CameraControlState] = {}
        kind = backend_kind(backend_name)
        for spec in ALL_SPECS:
            info = ranges.get(spec.key) if ranges is not None else None
            if ranges is not None and info is None:
                states[spec.key] = CameraControlState(spec.key, None, False)
                continue
            prop = camera_prop_id(spec)
            if prop is None:
                states[spec.key] = CameraControlState(spec.key, None, False)
                continue
            min_v = info.minimum if info is not None else None
            max_v = info.maximum if info is not None else None
            step_v = info.step if info is not None else None
            with _quiet_opencv_logs():
                try:
                    raw = float(capture.get(prop))
                except Exception:
                    raw = float("nan")
            unsupported_raw = not math.isfinite(raw)
            if not unsupported_raw:
                if info is not None:
                    tolerance = max(1.0, info.step)
                    if raw < info.minimum - tolerance or raw > info.maximum + tolerance:
                        unsupported_raw = True
                    else:
                        raw = max(info.minimum, min(info.maximum, raw))
                elif kind == "v4l2" and raw < 0:
                    unsupported_raw = True
            if unsupported_raw:
                states[spec.key] = CameraControlState(
                    spec.key, None, False, min_v, max_v, step_v
                )
                continue
            prev = (previous or {}).get(spec.key)
            supported = None if (reset_support or prev is None) else prev.supported
            states[spec.key] = CameraControlState(
                spec.key, raw, supported, min_v, max_v, step_v
            )
        return states

    @staticmethod
    def _read_single_control(
        capture,
        backend_name: str,
        key: str,
        previous: CameraControlState | None,
    ) -> CameraControlState:
        """Odczytuje jeden parametr (np. powiązany z trybem automatycznym)."""
        if previous is not None and previous.supported is False:
            return previous
        spec = BY_KEY.get(key)
        prop = camera_prop_id(spec) if spec is not None else None
        if prop is None:
            return CameraControlState(key, None, False)
        min_v = previous.minimum if previous is not None else None
        max_v = previous.maximum if previous is not None else None
        step_v = previous.step if previous is not None else None
        with _quiet_opencv_logs():
            try:
                raw = float(capture.get(prop))
            except Exception:
                raw = float("nan")
        unsupported = not math.isfinite(raw)
        if not unsupported:
            if min_v is not None and max_v is not None:
                tolerance = max(1.0, step_v or 1.0)
                if raw < min_v - tolerance or raw > max_v + tolerance:
                    unsupported = True
                else:
                    raw = max(min_v, min(max_v, raw))
            elif backend_kind(backend_name) == "v4l2" and raw < 0:
                unsupported = True
        if unsupported:
            return CameraControlState(key, None, False, min_v, max_v, step_v)
        supported = previous.supported if previous is not None else None
        return CameraControlState(key, raw, supported, min_v, max_v, step_v)

    def _refresh_controls(
        self,
        capture,
        backend_name: str,
        reset_support: bool = False,
        ranges: dict[str, V4L2ControlInfo] | None = None,
    ) -> None:
        with self._lock:
            previous = dict(self._controls)
        states = self._read_controls(
            capture,
            backend_name,
            previous=previous,
            reset_support=reset_support,
            ranges=ranges,
        )
        with self._lock:
            self._controls = states

    def _drain_commands(
        self,
        capture,
        backend_name: str,
        ranges: dict[str, V4L2ControlInfo] | None = None,
    ) -> None:
        """Wykonuje polecenia z kolejki w wątku posiadającym VideoCapture."""
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                if command.kind == "refresh":
                    self._refresh_controls(
                        capture,
                        backend_name,
                        reset_support=True,
                        ranges=ranges,
                    )
                    command.result.append(True)
                elif command.kind == "set":
                    command.result.append(
                        self._apply_scale_command(capture, backend_name, command)
                    )
                elif command.kind == "toggle":
                    command.result.append(
                        self._apply_toggle_command(capture, backend_name, command)
                    )
                else:
                    command.result.append(False)
            except Exception:
                command.result.append(False)
            finally:
                command.event.set()

    def _apply_scale_command(
        self, capture, backend_name: str, command: _CameraCommand
    ) -> bool:
        spec = BY_KEY.get(command.key)
        prop = camera_prop_id(spec) if spec is not None else None
        if prop is None:
            return False
        with self._lock:
            states = dict(self._controls)
        state = states.get(command.key)
        if state is not None and state.supported is False:
            return False

        value = float(command.value)
        if (
            state is not None
            and state.minimum is not None
            and state.maximum is not None
        ):
            value = max(float(state.minimum), min(float(state.maximum), value))

        with _quiet_opencv_logs():
            try:
                ok = bool(capture.set(prop, value))
            except Exception:
                ok = False
            try:
                raw = float(capture.get(prop))
            except Exception:
                raw = float("nan")

        min_v = state.minimum if state is not None else None
        max_v = state.maximum if state is not None else None
        step_v = state.step if state is not None else None
        readback_ok = math.isfinite(raw)
        if readback_ok:
            if min_v is not None and max_v is not None:
                tolerance = max(1.0, step_v or 1.0)
                if raw < min_v - tolerance or raw > max_v + tolerance:
                    readback_ok = False
                else:
                    raw = max(min_v, min(max_v, raw))
            elif backend_kind(backend_name) == "v4l2" and raw < 0:
                readback_ok = False
        if not readback_ok:
            raw = state.raw if state is not None else None
            supported = False
        else:
            supported = bool(ok)
        states[command.key] = CameraControlState(
            command.key, raw, supported, min_v, max_v, step_v
        )
        with self._lock:
            self._controls = states
        return bool(ok and readback_ok)

    def _apply_toggle_command(
        self, capture, backend_name: str, command: _CameraCommand
    ) -> bool:
        spec = BY_KEY.get(command.key)
        prop = camera_prop_id(spec) if spec is not None else None
        if prop is None:
            return False
        with self._lock:
            states = dict(self._controls)
        state = states.get(command.key)
        if state is not None and state.supported is False:
            return False

        matched = False
        last_raw: float | None = None
        with _quiet_opencv_logs():
            for candidate in toggle_candidates(
                command.key, command.enabled, backend_name
            ):
                try:
                    wrote = bool(capture.set(prop, float(candidate)))
                except Exception:
                    wrote = False
                try:
                    raw = float(capture.get(prop))
                except Exception:
                    raw = float("nan")
                if math.isfinite(raw):
                    last_raw = raw
                if wrote and math.isfinite(raw):
                    state_ok = (
                        decode_toggle(command.key, raw, backend_name) == command.enabled
                    )
                    value_ok = abs(raw - candidate) <= 0.05
                    if state_ok or value_ok:
                        matched = True
                        break

        if state is None:
            state = CameraControlState(command.key)
        states[command.key] = CameraControlState(
            command.key,
            last_raw if last_raw is not None else state.raw,
            matched,
            state.minimum,
            state.maximum,
            state.step,
        )
        linked_key = {
            "auto_exposure": "exposure",
            "auto_wb": "wb_temperature",
            "autofocus": "focus",
        }.get(command.key)
        if linked_key and linked_key in states:
            states[linked_key] = self._read_single_control(
                capture, backend_name, linked_key, states[linked_key]
            )
        with self._lock:
            self._controls = states
        return matched
