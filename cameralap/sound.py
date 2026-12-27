"""Generowanie i odtwarzanie prostych tonów startera (Windows i Ubuntu).

Tony są syntezowane lokalnie do plików WAV w katalogu tymczasowym, dzięki
czemu aplikacja nie wymaga dołączania plików dźwiękowych ani dodatkowych
bibliotek audio.
"""

from __future__ import annotations

import array
import io
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

SAMPLE_RATE = 44100
COUNTDOWN_TONE_HZ = 700
COUNTDOWN_TONE_MS = 150
START_TONE_HZ = 1050
START_TONE_MS = 450


def build_tone_wav(
    frequency: float,
    duration_ms: int,
    volume: float = 0.35,
    sample_rate: int = SAMPLE_RATE,
) -> bytes:
    """Generuje monofoniczny ton sinusoidalny (PCM 16-bit) jako plik WAV."""
    if duration_ms <= 0:
        raise ValueError("Czas trwania tonu musi być dodatni.")
    frame_count = max(1, int(sample_rate * duration_ms / 1000.0))
    fade_frames = max(1, min(frame_count // 4, int(sample_rate * 0.008)))
    amplitude = max(0.0, min(1.0, float(volume))) * 32767.0
    angular_step = 2.0 * math.pi * float(frequency) / float(sample_rate)

    samples = array.array("h")
    for index in range(frame_count):
        if index < fade_frames:
            envelope = index / float(fade_frames)
        elif index >= frame_count - fade_frames:
            envelope = (frame_count - 1 - index) / float(fade_frames)
        else:
            envelope = 1.0
        value = int(round(amplitude * envelope * math.sin(angular_step * index)))
        samples.append(value)

    if sys.byteorder != "little":
        samples.byteswap()

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


class TonePlayer:
    """Odtwarza tony asynchronicznie, wybierając backend dla systemu.

    - Windows: ``winsound.PlaySound`` z plikiem WAV (asynchronicznie),
    - Linux: ``paplay`` / ``pw-play`` / ``aplay`` / ``ffplay`` / ``play``,
    - macOS: ``afplay``.

    Gdy żaden backend nie jest dostępny, ``play()`` zwraca False i aplikacja
    może użyć awaryjnie systemowego dźwięku Tk (``root.bell()``).
    """

    def __init__(self) -> None:
        self._tempdir: str | None = None
        self._paths: dict[tuple[int, int], Path] = {}
        self._procs: list[subprocess.Popen] = []
        self._backend, self._command = self._detect_backend()

    @staticmethod
    def _detect_backend() -> tuple[str, list[str]]:
        if sys.platform.startswith("win"):
            return "winsound", []
        if sys.platform == "darwin":
            if shutil.which("afplay"):
                return "process", ["afplay"]
            return "none", []
        candidates = (
            ("paplay", ["paplay"]),
            ("pw-play", ["pw-play"]),
            ("aplay", ["aplay", "-q"]),
            ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]),
            ("play", ["play", "-q"]),
        )
        for executable, command in candidates:
            if shutil.which(executable):
                return "process", command
        return "none", []

    def play(self, frequency: float, duration_ms: int) -> bool:
        """Zleca odtworzenie tonu. Zwraca True, jeśli odtwarzanie wystartowało."""
        if self._backend == "none":
            return False
        try:
            path = self._wav_path(int(round(frequency)), int(round(duration_ms)))
            if self._backend == "winsound":
                return self._play_windows(path)
            if self._backend == "process":
                return self._play_process(path)
        except Exception:
            return False
        return False

    def _wav_path(self, frequency: int, duration_ms: int) -> Path:
        key = (frequency, duration_ms)
        cached = self._paths.get(key)
        if cached is not None and cached.exists():
            return cached
        if self._tempdir is None:
            self._tempdir = tempfile.mkdtemp(prefix="cameralap_sound_")
        path = Path(self._tempdir) / f"tone_{frequency}hz_{duration_ms}ms.wav"
        if not path.exists():
            path.write_bytes(build_tone_wav(frequency, duration_ms))
        self._paths[key] = path
        return path

    def _play_windows(self, path: Path) -> bool:
        import winsound  # dostępne tylko na Windows

        flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
        winsound.PlaySound(str(path), flags)
        return True

    def _play_process(self, path: Path) -> bool:
        self._reap_processes()
        process = subprocess.Popen(
            [*self._command, str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._procs.append(process)
        if len(self._procs) > 8:
            oldest = self._procs.pop(0)
            if oldest.poll() is None:
                try:
                    oldest.terminate()
                except Exception:
                    pass
        return True

    def _reap_processes(self) -> None:
        alive: list[subprocess.Popen] = []
        for process in self._procs:
            if process.poll() is None:
                alive.append(process)
        self._procs = alive

    def close(self) -> None:
        """Zatrzymuje odtwarzanie i usuwa tymczasowe pliki WAV."""
        if self._backend == "winsound":
            try:
                import winsound

                winsound.PlaySound(None, 0)
            except Exception:
                pass
        for process in self._procs:
            if process.poll() is None:
                try:
                    process.terminate()
                except Exception:
                    pass
        self._procs.clear()
        if self._tempdir is not None:
            shutil.rmtree(self._tempdir, ignore_errors=True)
            self._tempdir = None
        self._paths.clear()
