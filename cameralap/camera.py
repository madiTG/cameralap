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
from pathlib import Path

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
from .v4l2_controls import (
    V4L2ControlInfo,
    V4L2FormatInfo,
    query_v4l2_controls,
    query_v4l2_format,
)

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
    fourcc: str = ""
    negotiated_fps: float = 0.0


def decode_fourcc(value: float | int | None) -> str:
    """Zamienia liczbę CAP_PROP_FOURCC na czytelny kod (np. MJPG, YUYV)."""
    try:
        raw_value = int(round(float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    if raw_value <= 0:
        return ""
    try:
        raw = raw_value.to_bytes(4, "little")
    except OverflowError:
        return ""
    if not all(32 <= byte < 127 for byte in raw):
        return ""
    return raw.decode("ascii").strip()


_UNCOMPRESSED_BPP: dict[str, float] = {
    "YUYV": 2.0,
    "YUY2": 2.0,
    "UYVY": 2.0,
    "NV12": 1.5,
    "NV21": 1.5,
    "RGB3": 3.0,
    "BGR3": 3.0,
    "RGB": 3.0,
    "BGR": 3.0,
}
_COMPRESSED_FORMATS = {"MJPG", "JPEG", "H264", "H265", "HEVC"}


def format_stream_diagnostics(snap: CameraSnapshot, requested_fps: float) -> str:
    """Buduje czytelny opis trybu strumienia do zakładki Kamera."""
    if snap.state == "live":
        fmt = snap.fourcc or "nieznany"
        req_fps = int(round(float(requested_fps)))
        fps_text = f"{snap.fps:.1f}" if snap.fps > 0 else "--"
        parts = [
            f"{snap.width}x{snap.height}",
            f"format: {fmt}",
        ]
        if snap.backend_name:
            parts.append(f"backend: {snap.backend_name}")
        mode_info = f"FPS: {fps_text} (żądane {req_fps}"
        if snap.negotiated_fps > 0:
            mode_info += f", tryb {snap.negotiated_fps:.1f}"
        mode_info += ")"
        parts.append(mode_info)
        upper = fmt.upper()
        if upper in _COMPRESSED_FORMATS:
            parts.append("strumień: kompresowany")
        elif upper in _UNCOMPRESSED_BPP and snap.width > 0 and snap.height > 0:
            bpp = _UNCOMPRESSED_BPP[upper]
            calc_fps = snap.fps if snap.fps > 0 else float(max(1, req_fps))
            mbps_now = snap.width * snap.height * bpp * calc_fps * 8 / 1_000_000.0
            mbps_req = (
                snap.width * snap.height * bpp * float(max(1, req_fps)) * 8 / 1_000_000.0
            )
            parts.append(
                f"strumień: niekompresowany ~{mbps_now:.0f} Mb/s "
                f"(przy {req_fps} FPS ~{mbps_req:.0f} Mb/s)"
            )
        elif upper:
            parts.append("strumień: nieznany")
        else:
            parts.append("strumień: brak informacji o formacie")
        if (
            snap.fps > 0.0
            and snap.negotiated_fps > 0.0
            and snap.fps < snap.negotiated_fps * 0.75
        ):
            exp_state = snap.controls.get("auto_exposure")
            auto_on = exp_state is not None and decode_toggle(
                "auto_exposure", exp_state.raw, snap.backend_name
            )
            if auto_on and backend_kind(snap.backend_name) == "v4l2":
                parts.append(
                    "uwaga: niski FPS przy autoekspozycji — wyłącz Auto ekspozycję"
                )
            else:
                parts.append("uwaga: FPS niższy od trybu (światło/USB)")
        return "Diagnostyka: " + " | ".join(parts)
    if snap.state == "connecting":
        backend = f" ({snap.backend_name})" if snap.backend_name else ""
        return f"Diagnostyka: łączenie{backend}..."
    return "Diagnostyka: brak obrazu z kamery."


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
            getattr(cv2, "CAP_MSMF", None),
            getattr(cv2, "CAP_DSHOW", None),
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


def _backend_label(backend: int) -> str:
    """Czytelna nazwa backendu do pokazania w trakcie łączenia."""
    for name, const_name in (
        ("DSHOW", "CAP_DSHOW"),
        ("MSMF", "CAP_MSMF"),
        ("V4L2", "CAP_V4L2"),
        ("AVFOUNDATION", "CAP_AVFOUNDATION"),
    ):
        if backend == getattr(cv2, const_name, None):
            return name
    return ""


_CAPTURE_LOCKS: dict[int, threading.Lock] = {}
_CAPTURE_LOCKS_GUARD = threading.Lock()


def _capture_lock_for(index: int) -> threading.Lock:
    """Zwraca wspólną blokadę dostępu do kamery o danym indeksie."""
    with _CAPTURE_LOCKS_GUARD:
        return _CAPTURE_LOCKS.setdefault(int(index), threading.Lock())


def camera_display_name(index: int) -> str:
    """Czytelna nazwa kamery (Linux: /sys/class/video4linux/videoN/name).

    Na Windows i innych systemach zwraca pusty napis (OpenCV nie udostępnia
    nazw urządzeń). Powtórzone prefiksy typu ``X: X`` są skracane do ``X``.
    """
    if not sys.platform.startswith("linux"):
        return ""
    try:
        name = Path(
            f"/sys/class/video4linux/video{int(index)}/name"
        ).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if not name:
        return ""
    parts = [part.strip() for part in name.split(":") if part.strip()]
    if len(parts) == 2 and parts[0].casefold() == parts[1].casefold():
        name = parts[0]
    name = " ".join(name.split())
    if len(name) > 26:
        name = name[:25].rstrip() + "…"
    return name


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
        self._fourcc = ""
        self._negotiated_fps = 0.0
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
                fourcc=self._fourcc,
                negotiated_fps=self._negotiated_fps,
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
                self._fourcc = ""
                self._negotiated_fps = 0.0
        if state in ("stopped", "error"):
            self._fail_pending_commands()

    def _run(self) -> None:
        """Uruchamia odczyt z blokadą danego indeksu kamery.

        Dzięki blokadzie nowy strumień nie otworzy kamery, dopóki poprzedni
        wątek nie zwolni urządzenia (ważne przy wolnym otwieraniu MSMF).
        """
        lock = _capture_lock_for(self.index)
        lock.acquire()
        try:
            self._run_locked()
        finally:
            lock.release()

    def _open_capture(self, backend: int):
        """Otwiera kamerę; dla MSMF parametry formatu idą w konstruktorze."""
        if backend == getattr(cv2, "CAP_MSMF", None):
            # MSMF wymaga wartości całkowitych w liście parametrów.
            params: list[int] = [
                cv2.CAP_PROP_FRAME_WIDTH,
                int(self._requested_width),
            ]
            if abs(self._requested_fps - 30.0) > 0.5:
                params += [cv2.CAP_PROP_FPS, int(round(self._requested_fps))]
            try:
                return cv2.VideoCapture(self.index, backend, params)
            except (TypeError, cv2.error):
                pass
        return cv2.VideoCapture(self.index, backend)

    def _probe_fps(
        self, capture: cv2.VideoCapture, seconds: float = 0.4, max_frames: int = 20
    ) -> float | None:
        """Mierzy chwilowy FPS; None oznacza przerwanie przez stop()."""
        frames = 0
        start = time.monotonic()
        deadline = start + seconds
        while True:
            if self._stop_event.is_set():
                return None
            ok, frame = capture.read()
            if not ok or frame is None:
                return 0.0
            frames += 1
            now = time.monotonic()
            if now >= deadline or frames >= max_frames:
                return frames / max(1e-6, now - start)

    def _run_locked(self) -> None:
        errors: list[str] = []
        v4l2_controls: dict[str, V4L2ControlInfo] | None = None
        v4l2_queried = False
        backends = camera_backends()

        for backend_index, backend in enumerate(backends):
            msmf_later = any(
                candidate == getattr(cv2, "CAP_MSMF", None)
                for candidate in backends[backend_index + 1 :]
            )
            if self._stop_event.is_set():
                self._set_state("stopped")
                return
            label = _backend_label(backend)
            if label:
                with self._lock:
                    if self._state == "connecting":
                        self._backend_name = label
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
                capture = self._open_capture(backend)
                if self._stop_event.is_set():
                    self._set_state("stopped")
                    return
                if not capture.isOpened():
                    errors.append(f"backend {backend}: brak dostępu")
                    continue

                backend_name = self._capture_backend_name(capture)
                self._configure_capture(capture, backend_name)
                if self._stop_event.is_set():
                    self._set_state("stopped")
                    return
                ok, frame = capture.read()
                if not ok or frame is None:
                    errors.append(f"backend {backend}: brak pierwszej klatki")
                    continue
                if self._stop_event.is_set():
                    self._set_state("stopped")
                    return

                # DirectShow na części kamer (np. Xiaomi/Imilab W90) potrafi
                # zwracać czarne klatki albo działać z 8-16 FPS zamiast 30.
                # Wtedy przechodzimy do MSMF, który negocjuje poprawny strumień.
                if backend == getattr(cv2, "CAP_DSHOW", None):
                    blank_frames = 0 if np.any(frame) else 1
                    for _ in range(2):
                        if blank_frames == 0:
                            break
                        ok2, next_frame = capture.read()
                        if ok2 and next_frame is not None:
                            frame = next_frame
                            blank_frames = blank_frames + 1 if not np.any(frame) else 0
                    if blank_frames >= 3:
                        errors.append(f"backend {backend}: czarny obraz")
                        continue
                    if msmf_later and self._requested_fps >= 10.0:
                        probe_fps = self._probe_fps(capture)
                        if probe_fps is None:
                            self._set_state("stopped")
                            return
                        if probe_fps < self._requested_fps * 0.65:
                            errors.append(
                                f"backend {backend}: zbyt niski FPS (~{probe_fps:.0f})"
                            )
                            continue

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

                # Format i wynegocjowany FPS: na V4L2 pytamy natywnie
                # (VIDIOC_G_FMT/G_PARM), z awaryjnym odczytem z OpenCV.
                format_info: V4L2FormatInfo | None = None
                if backend_kind(backend_name) == "v4l2":
                    try:
                        format_info = query_v4l2_format(self.index)
                    except Exception:
                        format_info = None
                if format_info is not None:
                    frame_h, frame_w = frame.shape[:2]
                    if (format_info.width, format_info.height) != (
                        int(frame_w),
                        int(frame_h),
                    ):
                        # Osobny deskryptor zwrócił inny format niż realnie
                        # dekodowane klatki — wtedy ufamy OpenCV.
                        format_info = None
                fourcc_name = format_info.pixel_format if format_info else ""
                if not fourcc_name:
                    try:
                        fourcc_name = decode_fourcc(capture.get(cv2.CAP_PROP_FOURCC))
                    except Exception:
                        fourcc_name = ""
                negotiated_fps = float(format_info.fps) if format_info else 0.0
                if negotiated_fps <= 0.0:
                    try:
                        negotiated_fps = float(capture.get(cv2.CAP_PROP_FPS))
                    except Exception:
                        negotiated_fps = 0.0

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
                    self._fourcc = fourcc_name
                    self._negotiated_fps = negotiated_fps
                    self._controls = controls

                # FPS mierzymy jako średnią w oknie 0,5 s. Pojedyncze odstępy
                # klatek bywają nierówne (MSMF potrafi dostarczać klatki
                # parami), więc chwilowe 1/dt zawyżałoby wynik (np. 60 zamiast 30).
                fps_window_start = first_time
                fps_window_frames = 0
                fps_smooth = 0.0

                while not self._stop_event.is_set():
                    self._drain_commands(capture, backend_name, control_ranges)
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        self._set_state("error", "Utracono sygnał z kamery. Sprawdź połączenie USB.")
                        return

                    now = time.monotonic()
                    fps_window_frames += 1
                    window_elapsed = now - fps_window_start
                    if window_elapsed >= 0.5:
                        instant = fps_window_frames / window_elapsed
                        fps_smooth = (
                            instant
                            if fps_smooth <= 0.0
                            else 0.8 * fps_smooth + 0.2 * instant
                        )
                        fps_window_start = now
                        fps_window_frames = 0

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

    def _configure_capture(
        self, capture: cv2.VideoCapture, backend_name: str = ""
    ) -> None:
        """Ustawia format i FPS z uwzględnieniem ograniczeń backendu.

        - V4L2: od 20 FPS wymusza MJPG (720p 30 FPS nie zmieści się
          w niekompresowanym YUYV na USB 2.0; dotyczy to też W90 na Ubuntu).
          FOURCC jest ustawiane przed rozdzielczością i ponownie po niej,
          bo OpenCV V4L2 potrafi zgubić format przy zmianie szerokości/wysokości.
        - DSHOW: MJPG powyżej 30 FPS (jak dotychczas).
        - MSMF: format jest przekazywany już w konstruktorze `VideoCapture`
          (parametry szerokości/FPS). Zmiana właściwości po otwarciu potrafi
          zawiesić strumień na kilkanaście sekund albo uszkodzić klatki
          (np. W90), dlatego nie ustawiamy tu nic więcej.
        """
        kind = backend_kind(backend_name)
        if kind == "msmf":
            return
        with _quiet_opencv_logs():
            if kind == "v4l2":
                want_mjpg = self._requested_fps >= 20.0
                mjpg = float(cv2.VideoWriter_fourcc(*"MJPG"))
                if want_mjpg:
                    try:
                        capture.set(cv2.CAP_PROP_FOURCC, mjpg)
                    except Exception:
                        pass
                for prop, value in (
                    (cv2.CAP_PROP_FRAME_WIDTH, self._requested_width),
                    (cv2.CAP_PROP_FRAME_HEIGHT, self._requested_height),
                ):
                    try:
                        capture.set(prop, value)
                    except Exception:
                        pass
                if want_mjpg:
                    try:
                        capture.set(cv2.CAP_PROP_FOURCC, mjpg)
                    except Exception:
                        pass
                try:
                    capture.set(cv2.CAP_PROP_FPS, self._requested_fps)
                except Exception:
                    pass
                if want_mjpg:
                    try:
                        actual_fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
                    except Exception:
                        actual_fourcc = 0
                    if actual_fourcc not in (int(mjpg), 0):
                        # Ostatnia próba: MJPG po ustawieniu FPS.
                        try:
                            capture.set(cv2.CAP_PROP_FOURCC, mjpg)
                            capture.set(cv2.CAP_PROP_FPS, self._requested_fps)
                        except Exception:
                            pass
                try:
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                return
            if kind == "dshow" and self._requested_fps > 30.5:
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
            ):
                try:
                    capture.set(prop, value)
                except Exception:
                    pass
            try:
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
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
        if (
            matched
            and command.key == "auto_exposure"
            and not command.enabled
            and backend_kind(backend_name) == "v4l2"
        ):
            # Na V4L2 (np. Xiaomi W90) samo wyłączenie autoekspozycji nie
            # zawsze przełącza kamerę na 30 FPS — trzeba jawnie zapisać
            # aktualną wartość ekspozycji, żeby wynegocjować tryb ręczny.
            exp_spec = BY_KEY.get("exposure")
            exp_prop = camera_prop_id(exp_spec) if exp_spec is not None else None
            if exp_prop is not None:
                exp_state = states.get("exposure")
                current_exp = exp_state.raw if exp_state is not None else None
                if current_exp is None:
                    with _quiet_opencv_logs():
                        try:
                            current_exp = float(capture.get(exp_prop))
                        except Exception:
                            current_exp = float("nan")
                if current_exp is not None and math.isfinite(float(current_exp)):
                    with _quiet_opencv_logs():
                        try:
                            capture.set(exp_prop, float(current_exp))
                        except Exception:
                            pass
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
