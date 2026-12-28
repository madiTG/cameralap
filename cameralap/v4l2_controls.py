"""Odkrywanie dostępnych kontrolek V4L2 (Linux) bez dodatkowych pakietów.

OpenCV nie udostępnia listy obsługiwanych właściwości ani ich zakresów.
Na Ubuntu (backend V4L2) możemy je odczytać bezpośrednio z urządzenia
przez ioctl VIDIOC_QUERYCTRL. Dzięki temu suwaki dostają rzeczywiste zakresy,
a opcje nieobsługiwane przez kamerę są od razu wyszarzone - bez wysyłania do
sterownika nieudanych poleceń.

Moduł jest bezpieczny na innych systemach: poza Linuxem zwraca None.
"""

from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass

# Standardowe identyfikatory V4L2 (linux/videodev2.h)
V4L2_CIDS: dict[str, int] = {
    "zoom": 0x009A090D,  # V4L2_CID_ZOOM_ABSOLUTE
    "focus": 0x009A090A,  # V4L2_CID_FOCUS_ABSOLUTE
    "exposure": 0x009A0902,  # V4L2_CID_EXPOSURE_ABSOLUTE
    "gain": 0x00980913,  # V4L2_CID_GAIN
    "wb_temperature": 0x0098091A,  # V4L2_CID_WHITE_BALANCE_TEMPERATURE
    "brightness": 0x00980900,  # V4L2_CID_BRIGHTNESS
    "contrast": 0x00980901,  # V4L2_CID_CONTRAST
    "saturation": 0x00980902,  # V4L2_CID_SATURATION
    "sharpness": 0x0098091B,  # V4L2_CID_SHARPNESS
    "gamma": 0x00980910,  # V4L2_CID_GAMMA
    "auto_exposure": 0x009A0901,  # V4L2_CID_EXPOSURE_AUTO
    "auto_wb": 0x0098090C,  # V4L2_CID_AUTO_WHITE_BALANCE
    "autofocus": 0x009A090C,  # V4L2_CID_FOCUS_AUTO
}

V4L2_CTRL_FLAG_DISABLED = 0x0001
V4L2_CTRL_FLAG_GRABBED = 0x0002
V4L2_CTRL_FLAG_READ_ONLY = 0x0004

# struct v4l2_queryctrl (68 bajtów)
_QUERYCTRL_SIZE = 68
_QUERYCTRL_FORMAT = "=II32siiiiIII"
# _IOWR('V', 36, struct v4l2_queryctrl)
VIDIOC_QUERYCTRL = (3 << 30) | (_QUERYCTRL_SIZE << 16) | (ord("V") << 8) | 36

# struct v4l2_format ma 208 B na 64-bit i 204 B na 32-bit (unia zawiera wskaźniki).
_PTR_SIZE = struct.calcsize("P")
_FORMAT_STRUCT_SIZE = 208 if _PTR_SIZE == 8 else 204
_FORMAT_PAYLOAD_OFFSET = 8 if _PTR_SIZE == 8 else 4
_PARM_STRUCT_SIZE = 204
V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
VIDIOC_G_FMT = (3 << 30) | (_FORMAT_STRUCT_SIZE << 16) | (ord("V") << 8) | 4
VIDIOC_G_PARM = (3 << 30) | (_PARM_STRUCT_SIZE << 16) | (ord("V") << 8) | 21


@dataclass(frozen=True)
class V4L2ControlInfo:
    """Zakres i domyślna wartość kontrolki V4L2."""

    minimum: float
    maximum: float
    step: float
    default: float
    flags: int = 0
    writable: bool = True


@dataclass(frozen=True)
class V4L2FormatInfo:
    """Aktualny format strumienia V4L2 (VIDIOC_G_FMT + VIDIOC_G_PARM)."""

    pixel_format: str
    width: int
    height: int
    fps: float = 0.0
    bytes_per_line: int = 0
    size_image: int = 0


def parse_query_reply(data: bytes) -> V4L2ControlInfo | None:
    """Parsuje odpowiedź VIDIOC_QUERYCTRL; zwraca None dla niepoprawnych danych."""
    if len(data) < _QUERYCTRL_SIZE:
        return None
    try:
        (
            _cid,
            _ctype,
            _name,
            minimum,
            maximum,
            step,
            default_value,
            flags,
            _reserved1,
            _reserved2,
        ) = struct.unpack(_QUERYCTRL_FORMAT, bytes(data[:_QUERYCTRL_SIZE]))
    except struct.error:
        return None
    if maximum < minimum:
        return None
    if step <= 0:
        step = max(1, maximum - minimum) if maximum > minimum else 1
    writable = not (
        flags & (V4L2_CTRL_FLAG_DISABLED | V4L2_CTRL_FLAG_READ_ONLY)
    )
    return V4L2ControlInfo(
        minimum=float(minimum),
        maximum=float(maximum),
        step=float(step),
        default=float(default_value),
        flags=int(flags),
        writable=writable,
    )


def _pixel_format_text(value: int) -> str:
    try:
        raw = int(value).to_bytes(4, "little")
    except (OverflowError, ValueError):
        return ""
    if not all(32 <= byte < 127 for byte in raw):
        return ""
    return raw.decode("ascii").strip()


def parse_format_reply(data: bytes) -> tuple[int, int, str, int, int] | None:
    """Parsuje VIDIOC_G_FMT -> (szerokość, wysokość, fourcc, bytesperline, sizeimage)."""
    if len(data) < _FORMAT_PAYLOAD_OFFSET + 28:
        return None
    try:
        (
            width,
            height,
            pixelformat,
            _field,
            bytesperline,
            sizeimage,
            _colorspace,
        ) = struct.unpack_from("=IIIIIII", bytes(data), _FORMAT_PAYLOAD_OFFSET)
    except struct.error:
        return None
    if width <= 0 or height <= 0:
        return None
    return (
        int(width),
        int(height),
        _pixel_format_text(pixelformat),
        int(bytesperline),
        int(sizeimage),
    )


def parse_parm_fps(data: bytes) -> float:
    """Parsuje VIDIOC_G_PARM -> FPS (0.0, gdy brak danych)."""
    if len(data) < 20:
        return 0.0
    try:
        _type, _capability, _capturemode, numerator, denominator = struct.unpack_from(
            "=IIIII", bytes(data), 0
        )
    except struct.error:
        return 0.0
    if numerator <= 0 or denominator <= 0:
        return 0.0
    fps = denominator / numerator
    if not (0.0 < fps < 1000.0):
        return 0.0
    return float(fps)


def query_device_format(device_path: str) -> V4L2FormatInfo | None:
    """Odczytuje aktualny format i FPS strumienia V4L2 z urządzenia."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import fcntl
    except ImportError:
        return None

    fd = None
    for flags in (os.O_RDWR | os.O_NONBLOCK, os.O_RDONLY | os.O_NONBLOCK):
        try:
            fd = os.open(device_path, flags)
            break
        except OSError:
            continue
    if fd is None:
        return None

    try:
        buf = bytearray(_FORMAT_STRUCT_SIZE)
        struct.pack_into("=I", buf, 0, V4L2_BUF_TYPE_VIDEO_CAPTURE)
        try:
            reply = fcntl.ioctl(fd, VIDIOC_G_FMT, buf, True)
        except OSError:
            return None
        data = (
            reply
            if isinstance(reply, (bytes, bytearray)) and len(reply) >= _FORMAT_STRUCT_SIZE
            else bytes(buf)
        )
        parsed = parse_format_reply(data)
        if parsed is None:
            return None
        width, height, pixel_format, bytes_per_line, size_image = parsed

        fps = 0.0
        try:
            pbuf = bytearray(_PARM_STRUCT_SIZE)
            struct.pack_into("=I", pbuf, 0, V4L2_BUF_TYPE_VIDEO_CAPTURE)
            try:
                preply = fcntl.ioctl(fd, VIDIOC_G_PARM, pbuf, True)
            except OSError:
                preply = None
            pdata = (
                preply
                if isinstance(preply, (bytes, bytearray)) and len(preply) >= _PARM_STRUCT_SIZE
                else bytes(pbuf)
            )
            fps = parse_parm_fps(pdata)
        except Exception:
            fps = 0.0

        return V4L2FormatInfo(
            pixel_format=pixel_format,
            width=width,
            height=height,
            fps=fps,
            bytes_per_line=bytes_per_line,
            size_image=size_image,
        )
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def query_v4l2_format(index: int) -> V4L2FormatInfo | None:
    """Odczytuje format dla kamery o indeksie OpenCV (/dev/videoN)."""
    if not sys.platform.startswith("linux"):
        return None
    return query_device_format(f"/dev/video{int(index)}")


def query_device_controls(device_path: str) -> dict[str, V4L2ControlInfo] | None:
    """Odpytuje kontrolki V4L2 na podanym urządzeniu.

    Zwraca słownik klucz -> V4L2ControlInfo (tylko obsługiwane kontrolki)
    albo None, gdy nie udało się otworzyć urządzenia lub system nie jest Linux.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        import fcntl
    except ImportError:
        return None

    fd = None
    for flags in (os.O_RDWR | os.O_NONBLOCK, os.O_RDONLY | os.O_NONBLOCK):
        try:
            fd = os.open(device_path, flags)
            break
        except OSError:
            continue
    if fd is None:
        return None

    controls: dict[str, V4L2ControlInfo] = {}
    try:
        for key, cid in V4L2_CIDS.items():
            buf = bytearray(_QUERYCTRL_SIZE)
            struct.pack_into("=I", buf, 0, int(cid))
            try:
                reply = fcntl.ioctl(fd, VIDIOC_QUERYCTRL, buf, True)
            except OSError:
                continue
            data = reply if isinstance(reply, (bytes, bytearray)) and len(reply) >= _QUERYCTRL_SIZE else bytes(buf)
            info = parse_query_reply(data)
            if info is not None and info.writable:
                controls[key] = info
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    return controls or None


def query_v4l2_controls(index: int) -> dict[str, V4L2ControlInfo] | None:
    """Odpytuje kontrolki dla kamery o indeksie OpenCV (/dev/videoN)."""
    if not sys.platform.startswith("linux"):
        return None
    return query_device_controls(f"/dev/video{int(index)}")
