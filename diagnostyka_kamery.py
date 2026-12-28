#!/usr/bin/env python3
"""Skrypt diagnostyczny kamery dla Camera Lap.

Uruchom bez otwartej aplikacji:

    .venv/bin/python diagnostyka_kamery.py

Skrypt zapisuje raport do pliku ``diagnostyka_kamery.txt`` w katalogu
repozytorium (obok tego pliku). Raport można przesłać na drugi komputer
przez git:

    git add diagnostyka_kamery.txt
    git commit -m "Diagnostyka kamery"
    git push
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from cameralap import v4l2_controls as v4l2_module
except Exception:  # pragma: no cover - import awaryjny
    v4l2_module = None

try:
    from cameralap.camera import CameraStream, decode_fourcc
except Exception:  # pragma: no cover - import awaryjny
    CameraStream = None

    def decode_fourcc(value) -> str:  # type: ignore[misc]
        try:
            raw = int(round(float(value))).to_bytes(4, "little")
        except (TypeError, ValueError, OverflowError):
            return ""
        if all(32 <= byte < 127 for byte in raw):
            return raw.decode("ascii").strip()
        return ""


class Report:
    """Pisze jednocześnie na terminal i do pliku (na bieżąco)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = path.open("w", encoding="utf-8")

    def line(self, text: str = "") -> None:
        self._handle.write(text + "\n")
        self._handle.flush()
        print(text, flush=True)

    def close(self) -> None:
        self._handle.close()


def _cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "nieznany"


def _sysfs_camera_name(index: int) -> str:
    name_path = Path(f"/sys/class/video4linux/video{index}/name")
    try:
        return name_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _video_devices() -> list[str]:
    return sorted(str(path) for path in Path("/dev").glob("video*"))


def _video_nodes() -> list[tuple[int, str]]:
    nodes: dict[int, str] = {}
    for path in Path("/dev").glob("video*"):
        match = re.search(r"(\d+)$", path.name)
        if match:
            index = int(match.group(1))
            nodes[index] = _sysfs_camera_name(index)
    return sorted(nodes.items())


def _node_formats(index: int) -> list[str]:
    if v4l2_module is None:
        return []
    try:
        modes = v4l2_module.enumerate_v4l2_modes(index)
    except Exception:
        return []
    formats: list[str] = []
    for mode in modes or []:
        if mode.pixel_format not in formats:
            formats.append(mode.pixel_format)
    return formats


def _choose_camera_index(requested: int | None) -> tuple[int, str]:
    if requested is not None:
        return max(0, int(requested)), "podany w --index"
    if not sys.platform.startswith("linux"):
        return 0, "domyślny (poza Linuxem)"
    capture: list[tuple[int, str]] = []
    for index, name in _video_nodes():
        if _node_formats(index):
            capture.append((index, name))
    for index, name in capture:
        low = name.lower()
        if any(key in low for key in ("w90", "xiaomi", "imilab")):
            return index, f"automatycznie: nazwa zawiera W90/Xiaomi ({name or '?'})"
    for index, name in capture:
        low = name.lower()
        if "hp" not in low and "built-in" not in low and "integrated" not in low:
            return index, f"automatycznie: pierwsza zewnętrzna kamera ({name or '?'})"
    if capture:
        return capture[0][0], f"automatycznie: pierwsza kamera ({capture[0][1] or '?'})"
    return 0, "domyślny (nie znaleziono kamer)"


def write_video_devices(report: Report) -> None:
    report.line("")
    report.line("=== URZĄDZENIA /dev/video* ===")
    if not sys.platform.startswith("linux"):
        report.line("Brak /dev/video* (skrypt uruchomiony poza Linuxem).")
        return
    nodes = _video_nodes()
    if not nodes:
        report.line("Brak urządzeń /dev/video*.")
        return
    for index, name in nodes:
        formats = _node_formats(index)
        formats_text = (
            ", ".join(formats)
            if formats
            else "brak trybów przechwytywania (np. węzeł metadanych)"
        )
        report.line(f"  video{index}: {name or '?'} [{formats_text}]")


def _format_fourcc(value) -> str:
    text = decode_fourcc(value)
    if text:
        return text
    try:
        return f"0x{int(round(float(value))) & 0xFFFFFFFF:08X}"
    except (TypeError, ValueError):
        return "?"


def backend_for_platform() -> tuple[int | None, str]:
    if sys.platform.startswith("linux"):
        return getattr(cv2, "CAP_V4L2", None), "V4L2"
    if sys.platform.startswith("win"):
        return getattr(cv2, "CAP_MSMF", None) or getattr(cv2, "CAP_ANY", None), "MSMF"
    return getattr(cv2, "CAP_ANY", None), "ANY"


def write_modes(report: Report, index: int) -> None:
    report.line("")
    report.line("=== TRYBY KAMERY (V4L2) ===")
    if v4l2_module is None or not sys.platform.startswith("linux"):
        report.line("Brak danych V4L2 (skrypt uruchomiony poza Linuxem).")
        return
    try:
        modes = v4l2_module.enumerate_v4l2_modes(index)
    except Exception as exc:
        report.line(f"Błąd enumeracji trybów: {type(exc).__name__}: {exc}")
        return
    if not modes:
        report.line("Nie udało się odczytać trybów (brak dostępu do /dev/video"
                    f"{index} lub urządzenie zajęte).")
        return
    current_format = ""
    for mode in modes:
        if mode.pixel_format != current_format:
            current_format = mode.pixel_format
            report.line(f"  {current_format}:")
        fps_text = (
            ", ".join(f"{fps:g}" for fps in mode.fps) if mode.fps else "?"
        )
        report.line(
            f"    {mode.width}x{mode.height}: {fps_text} fps"
        )


def write_controls(report: Report, index: int) -> None:
    report.line("")
    report.line("=== KONTROLKI V4L2 (dostępne zakresy) ===")
    if v4l2_module is None or not sys.platform.startswith("linux"):
        report.line("Brak danych V4L2 (skrypt uruchomiony poza Linuxem).")
        return
    try:
        controls = v4l2_module.query_v4l2_controls(index)
    except Exception as exc:
        report.line(f"Błąd odczytu kontrolek: {type(exc).__name__}: {exc}")
        return
    if not controls:
        report.line("Nie udało się odczytać kontrolek.")
        return
    for key, info in controls.items():
        report.line(
            f"  {key:15s}: min={info.minimum:g} max={info.maximum:g} "
            f"step={info.step:g} default={info.default:g}"
        )


def raw_capture_test(
    index: int,
    backend: int | None,
    width: int,
    height: int,
    requested_fps: int,
    fourcc_name: str,
    bufsize: int | None,
    seconds: float,
) -> list[str]:
    """Mierzy realny FPS surowego przechwytywania OpenCV (bez pętli aplikacji)."""
    lines: list[str] = []
    cap = None
    try:
        cap = cv2.VideoCapture(index, backend) if backend is not None else cv2.VideoCapture(index)
        if not cap.isOpened():
            return ["  OPEN FAILED — nie można otworzyć kamery"]
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        set_log: list[str] = []
        set_log.append(f"FOURCC={cap.set(cv2.CAP_PROP_FOURCC, fourcc)}")
        set_log.append(f"W={cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)}")
        set_log.append(f"H={cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)}")
        set_log.append(f"FOURCC2={cap.set(cv2.CAP_PROP_FOURCC, fourcc)}")
        set_log.append(f"FPS={cap.set(cv2.CAP_PROP_FPS, requested_fps)}")
        if bufsize is not None:
            set_log.append(f"BUF={cap.set(cv2.CAP_PROP_BUFFERSIZE, bufsize)}")

        for _ in range(5):
            cap.read()

        actual_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        actual_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        actual_fourcc = _format_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
        prop_fps = cap.get(cv2.CAP_PROP_FPS)
        try:
            actual_buf = cap.get(cv2.CAP_PROP_BUFFERSIZE)
        except Exception:
            actual_buf = None

        control_props = (
            ("exposure", cv2.CAP_PROP_EXPOSURE),
            ("auto_exp", cv2.CAP_PROP_AUTO_EXPOSURE),
            ("gain", cv2.CAP_PROP_GAIN),
            ("wb", cv2.CAP_PROP_WB_TEMPERATURE),
            ("auto_wb", cv2.CAP_PROP_AUTO_WB),
            ("focus", cv2.CAP_PROP_FOCUS),
            ("autofocus", cv2.CAP_PROP_AUTOFOCUS),
            ("brightness", cv2.CAP_PROP_BRIGHTNESS),
        )
        control_parts: list[str] = []
        for name, prop in control_props:
            try:
                value = float(cap.get(prop))
                control_parts.append(f"{name}={value:.2f}")
            except Exception:
                control_parts.append(f"{name}=?")
        lines.append("  set: " + " ".join(set_log))
        buf_text = (
            f"{actual_buf:.0f}" if isinstance(actual_buf, (int, float)) and actual_buf == actual_buf
            else "?"
        )
        lines.append(
            f"  get: {actual_w}x{actual_h} fourcc={actual_fourcc} "
            f"fps_prop={prop_fps:.1f} bufor={buf_text}"
        )
        lines.append("  ctrl: " + ", ".join(control_parts))

        start = time.monotonic()
        frames = 0
        read_errors = 0
        brightness_samples: list[float] = []
        while time.monotonic() - start < seconds:
            ok, frame = cap.read()
            if ok and frame is not None:
                frames += 1
                if frames % 10 == 0:
                    brightness_samples.append(float(frame.mean()))
            else:
                read_errors += 1
                time.sleep(0.005)
        elapsed = time.monotonic() - start
        real_fps = frames / elapsed if elapsed > 0 else 0.0
        brightness = (
            f"{sum(brightness_samples) / len(brightness_samples):.1f}"
            if brightness_samples
            else "?"
        )
        lines.append(
            f"  WYNIK: {real_fps:.1f} FPS ({frames} klatek / {elapsed:.2f} s), "
            f"błędy odczytu: {read_errors}, jasność: {brightness}"
        )
    except Exception as exc:
        lines.append(f"  ERROR: {type(exc).__name__}: {exc}")
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    return lines


def _safe_get(cap, prop) -> float | None:
    try:
        return float(cap.get(prop))
    except Exception:
        return None


def _fmt_float(value) -> str:
    if value is None or not math.isfinite(value):
        return "?"
    return f"{value:.1f}"


def _measure_fps(cap, seconds: float) -> float:
    for _ in range(5):
        cap.read()
    start = time.monotonic()
    frames = 0
    while time.monotonic() - start < seconds:
        ok, frame = cap.read()
        if ok and frame is not None:
            frames += 1
        else:
            time.sleep(0.005)
    elapsed = time.monotonic() - start
    return frames / elapsed if elapsed > 0 else 0.0


def exposure_fps_test(
    index: int,
    backend: int | None,
    width: int,
    height: int,
    requested_fps: int,
    seconds: float,
) -> list[str]:
    """Sprawdza, czy automatyczna ekspozycja nie ogranicza FPS (30 -> 15)."""
    lines: list[str] = []
    cap = None
    orig_auto: float | None = None
    orig_exp: float | None = None
    try:
        cap = (
            cv2.VideoCapture(index, backend)
            if backend is not None
            else cv2.VideoCapture(index)
        )
        if not cap.isOpened():
            return ["  OPEN FAILED — nie można otworzyć kamery"]
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        cap.set(cv2.CAP_PROP_FPS, requested_fps)
        orig_auto = _safe_get(cap, cv2.CAP_PROP_AUTO_EXPOSURE)
        orig_exp = _safe_get(cap, cv2.CAP_PROP_EXPOSURE)
        fps = _measure_fps(cap, seconds)
        lines.append(
            f"  stan wyjściowy (auto): auto_exp={_fmt_float(orig_auto)} "
            f"exposure={_fmt_float(orig_exp)} -> {fps:.1f} FPS"
        )

        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
        time.sleep(0.25)
        fps = _measure_fps(cap, seconds)
        lines.append(
            "  AUTO_EXPOSURE=1 (ręczny): "
            f"auto_exp={_fmt_float(_safe_get(cap, cv2.CAP_PROP_AUTO_EXPOSURE))} "
            f"exposure={_fmt_float(_safe_get(cap, cv2.CAP_PROP_EXPOSURE))} "
            f"-> {fps:.1f} FPS"
        )

        exposures: list[float] = []
        if orig_exp is not None and math.isfinite(orig_exp):
            exposures.append(orig_exp)
        for value in (100.0, 200.0, 300.0):
            if not any(abs(existing - value) < 1.0 for existing in exposures):
                exposures.append(value)
        for value in exposures:
            cap.set(cv2.CAP_PROP_EXPOSURE, float(value))
            time.sleep(0.15)
            fps = _measure_fps(cap, seconds)
            lines.append(
                f"  ręczny exposure={_fmt_float(_safe_get(cap, cv2.CAP_PROP_EXPOSURE))}"
                f" (żądane {value:.0f}) -> {fps:.1f} FPS"
            )
    except Exception as exc:
        lines.append(f"  ERROR: {type(exc).__name__}: {exc}")
    finally:
        if cap is not None:
            try:
                if orig_exp is not None and math.isfinite(orig_exp):
                    cap.set(cv2.CAP_PROP_EXPOSURE, float(orig_exp))
                if orig_auto is not None and math.isfinite(orig_auto):
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, float(orig_auto))
                time.sleep(0.1)
                lines.append(
                    "  przywrócono: "
                    f"auto_exp={_fmt_float(_safe_get(cap, cv2.CAP_PROP_AUTO_EXPOSURE))} "
                    f"exposure={_fmt_float(_safe_get(cap, cv2.CAP_PROP_EXPOSURE))}"
                )
            except Exception:
                pass
            try:
                cap.release()
            except Exception:
                pass
    return lines


def camera_stream_test(
    index: int, width: int, height: int, fps: int, seconds: float
) -> list[str]:
    """Testuje ścieżkę używaną przez aplikację (CameraStream, bez GUI)."""
    if CameraStream is None:
        return ["  Brak modułu CameraStream."]
    stream = CameraStream(index, width=width, height=height, fps=float(fps))
    lines: list[str] = []
    try:
        stream.start()
        deadline = time.monotonic() + 45.0
        snap = stream.snapshot()
        while time.monotonic() < deadline and snap.state == "connecting":
            time.sleep(0.05)
            snap = stream.snapshot()
        if snap.state != "live":
            lines.append(f"  stan={snap.state} błąd={snap.error!r}")
            return lines
        # Poczekaj na ustabilizowanie licznika FPS (średnia w oknie 0,5 s).
        time.sleep(0.7)
        snap0 = stream.snapshot()
        start = time.monotonic()
        time.sleep(seconds)
        snap1 = stream.snapshot()
        elapsed = time.monotonic() - start
        seq_fps = (snap1.seq - snap0.seq) / elapsed if elapsed > 0 else 0.0
        mean = float(snap1.frame.mean()) if snap1.frame is not None else float("nan")
        lines.append(
            f"  backend={snap1.backend_name} {snap1.width}x{snap1.height} "
            f"format={snap1.fourcc or '?'} tryb={snap1.negotiated_fps:.1f} "
            f"FPS_aplikacji={snap1.fps:.1f} seq_fps={seq_fps:.1f} "
            f"jasność={mean:.1f}"
        )
    except Exception as exc:
        lines.append(f"  ERROR: {type(exc).__name__}: {exc}")
    finally:
        try:
            stream.stop()
        except Exception:
            pass
        time.sleep(0.4)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Diagnostyka kamery Camera Lap (zapisuje wynik do pliku)."
    )
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="indeks kamery (domyślnie automatycznie: W90/Xiaomi, jeśli wykryta)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "diagnostyka_kamery.txt",
        help="ścieżka pliku wynikowego",
    )
    parser.add_argument(
        "--seconds", type=float, default=3.0, help="czas każdego pomiaru FPS"
    )
    parser.add_argument(
        "--skip-capture",
        action="store_true",
        help="pomiń testy otwierania kamery (tylko informacje o systemie i trybach)",
    )
    args = parser.parse_args()
    index, selection_reason = _choose_camera_index(args.index)
    seconds = max(0.5, float(args.seconds))

    report = Report(args.output)
    try:
        report.line("CAMERA LAP - DIAGNOSTYKA KAMERY")
        report.line("=" * 60)
        report.line(f"Data             : {datetime.now():%Y-%m-%d %H:%M:%S}")
        report.line(f"System           : {platform.platform()}")
        report.line(f"Python           : {platform.python_version()} ({sys.executable})")
        report.line(f"OpenCV           : {cv2.__version__}")
        report.line(f"CPU              : {_cpu_name()}")
        report.line(f"Rdzenie CPU      : {os.cpu_count()}")
        try:
            report.line(
                "Obciążenie       : "
                + Path("/proc/loadavg").read_text(encoding="utf-8").strip()
            )
        except OSError:
            pass
        report.line(f"Katalog repo     : {ROOT}")
        if sys.platform.startswith("linux"):
            report.line(f"/dev/video*      : {', '.join(_video_devices()) or 'brak'}")
        report.line(f"Indeks kamery    : {index} ({selection_reason})")
        cam_name = _sysfs_camera_name(index)
        if cam_name:
            report.line(f"Nazwa kamery     : {cam_name}")
        report.line("")
        report.line("UWAGA: uruchom bez otwartej aplikacji Camera Lap.")

        write_video_devices(report)
        write_modes(report, index)
        write_controls(report, index)

        if not args.skip_capture:
            backend, backend_label = backend_for_platform()
            report.line("")
            report.line(f"=== TESTY SUROWEGO PRZECHWYTYWANIA (czysty OpenCV, {backend_label}) ===")
            report.line("Każdy test otwiera kamerę od nowa i czyta klatki przez "
                        f"{seconds:.1f} s.")
            report.line("")
            configs = (
                (1280, 720, 30, "MJPG", None),
                (1280, 720, 30, "MJPG", 1),
                (1280, 720, 30, "MJPG", 2),
                (1280, 720, 30, "MJPG", 4),
                (1920, 1080, 30, "MJPG", None),
                (1920, 1080, 30, "MJPG", 1),
                (1920, 1080, 30, "MJPG", 4),
                (640, 480, 30, "MJPG", None),
            )
            for number, (width, height, fps, fourcc, bufsize) in enumerate(configs, 1):
                buf_label = "domyślny" if bufsize is None else str(bufsize)
                report.line(
                    f"[{number}] {width}x{height} {fourcc}@{fps} bufor={buf_label}"
                )
                for line in raw_capture_test(
                    index, backend, width, height, fps, fourcc, bufsize, seconds
                ):
                    report.line(line)
                report.line("")
                time.sleep(0.3)

            if sys.platform.startswith("linux"):
                report.line("=== TEST AUTO/MANUAL EKSPOZYCJI (V4L2, 1280x720 MJPG@30) ===")
                report.line(
                    "Sprawdza, czy automatyczna ekspozycja nie ogranicza FPS "
                    "(typowo 30 -> 15 w słabym świetle)."
                )
                for line in exposure_fps_test(
                    index, backend, 1280, 720, 30, min(seconds, 2.0)
                ):
                    report.line(line)
                report.line("")

            report.line("=== TEST ŚCIEŻKI APLIKACJI (CameraStream, bez GUI) ===")
            report.line("[A] 1280x720 MJPG@30")
            for line in camera_stream_test(index, 1280, 720, 30, seconds):
                report.line(line)
            report.line("")
            report.line("=== TEST ŚCIEŻKI APLIKACJI (CameraStream, 1920x1080) ===")
            report.line("[B] 1920x1080 MJPG@30")
            for line in camera_stream_test(index, 1920, 1080, 30, seconds):
                report.line(line)

        report.line("")
        report.line("=== JAK CZYTAĆ WYNIKI ===")
        report.line("- Jeśli bufor=domyślny/4 daje ~30 FPS, a bufor=1 daje ~15 FPS, "
                    "winny jest CAP_PROP_BUFFERSIZE=1 w aplikacji.")
        report.line("- Jeśli wszystkie testy MJPG dają ~15 FPS przy trybie 30, "
                    "sprawdź światło/autoekspozycję oraz port USB; to ograniczenie "
                    "kamery/sterownika.")
        report.line("- Jeśli surowy test daje ~30 FPS, a CameraStream/aplikacja ~15 FPS, "
                    "problemem jest obciążenie CPU lub pętla aplikacji.")
        report.line("- Jeśli w teście AUTO/MANUAL EKSPOZYCJI tryb ręczny "
                    "(AUTO_EXPOSURE=1) daje ~30 FPS, a automatyczny ~15 FPS, winna "
                    "jest automatyczna ekspozycja w słabym świetle: wyłącz w "
                    "aplikacji Auto ekspozycję i ustaw ręcznie Ekspozycję "
                    "(np. 150-300) albo doświetl scenę.")
        report.line("- Jeśli w sekcji URZĄDZENIA /dev/video* jest inna kamera "
                    "(np. Xiaomi W90) pod innym indeksem, uruchom ponownie: "
                    "'.venv/bin/python diagnostyka_kamery.py --index N "
                    "--output diagnostyka_w90.txt'.")
        report.line("")
        report.line(f"Zapisano wynik: {args.output}")
        report.line("Aby przesłać wynik na drugi laptop:")
        report.line(f"  git add {args.output.name}")
        report.line('  git commit -m "Diagnostyka kamery"')
        report.line("  git push")
    finally:
        report.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
