"""Obsługa kamer USB: wykrywanie dostępnych urządzeń i podgląd na żywo."""

from __future__ import annotations

import glob
import re
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30.0
MAX_PROBE_INDEX = 5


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
            )

    def _set_state(self, state: str, error: str = "") -> None:
        with self._lock:
            self._state = state
            self._error = error
            if state == "stopped":
                self._frame = None

    def _run(self) -> None:
        errors: list[str] = []

        for backend in camera_backends():
            if self._stop_event.is_set():
                self._set_state("stopped")
                return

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

                first_time = time.monotonic()
                with self._lock:
                    self._frame = frame
                    self._seq += 1
                    self._state = "live"
                    self._error = ""
                    self._fps = 0.0
                    self._width = int(frame.shape[1])
                    self._height = int(frame.shape[0])

                last_time = first_time
                fps_smooth = 0.0

                while not self._stop_event.is_set():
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
        """Ustawia preferowaną rozdzielczość; kamera może wybrać najbliższą."""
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
