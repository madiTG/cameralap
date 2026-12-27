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


@dataclass(frozen=True)
class V4L2ControlInfo:
    """Zakres i domyślna wartość kontrolki V4L2."""

    minimum: float
    maximum: float
    step: float
    default: float
    flags: int = 0
    writable: bool = True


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
