"""Programowo rysowane ikony interfejsu (bez zewnętrznych plików graficznych)."""

from __future__ import annotations

import math
from functools import lru_cache

from PIL import Image, ImageDraw, ImageTk

ICON_NAMES = (
    "flag",
    "car",
    "target",
    "gear",
    "camera",
    "camera_off",
    "refresh",
    "snowflake",
    "play",
    "pause",
    "stop",
    "cross",
    "plus",
    "edit",
    "trash",
    "palette",
    "clock",
)

_DARK_BG = "#0d131c"
_CHECK_LIGHT = "#f8fafc"
_CHECK_DARK = "#0b1017"
_TRANSPARENT = (0, 0, 0, 0)


def _rgba(color: str) -> tuple[int, int, int, int]:
    value = color.strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        return (255, 255, 255, 255)
    try:
        r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return (255, 255, 255, 255)
    return (r, g, b, 255)


def _line(draw: ImageDraw.ImageDraw, points, color, width: int) -> None:
    draw.line(points, fill=color, width=width, joint="curve")
    radius = width / 2.0
    for x, y in (points[0], points[-1]):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def _draw_flag(draw: ImageDraw.ImageDraw, color) -> None:
    # Maszt
    draw.rounded_rectangle((22, 8, 31, 92), radius=4, fill=color)
    # Szachownica 3x3
    x0, y0, cell, cols, rows = 34, 12, 19, 3, 3
    for row in range(rows):
        for col in range(cols):
            x1 = x0 + col * cell
            y1 = y0 + row * cell
            fill = _CHECK_LIGHT if (row + col) % 2 == 0 else _CHECK_DARK
            draw.rectangle((x1, y1, x1 + cell, y1 + cell), fill=fill)
    draw.rectangle(
        (x0, y0, x0 + cols * cell, y0 + rows * cell),
        outline=color,
        width=4,
    )


def _draw_car(draw: ImageDraw.ImageDraw, color) -> None:
    draw.rounded_rectangle((8, 54, 92, 76), radius=10, fill=color)
    draw.polygon([(28, 54), (40, 31), (66, 31), (79, 54)], fill=color)
    draw.polygon([(41, 38), (62, 38), (70, 52), (33, 52)], fill=_DARK_BG)
    for cx in (29, 73):
        draw.ellipse((cx - 13, 66, cx + 13, 92), fill=color)
        draw.ellipse((cx - 5, 74, cx + 5, 84), fill=_DARK_BG)


def _draw_target(draw: ImageDraw.ImageDraw, color) -> None:
    draw.ellipse((16, 16, 84, 84), outline=color, width=9)
    draw.ellipse((37, 37, 63, 63), outline=color, width=8)
    for points in (
        ((50, 4), (50, 27)),
        ((50, 73), (50, 96)),
        ((4, 50), (27, 50)),
        ((73, 50), (96, 50)),
    ):
        draw.line(points, fill=color, width=9)
    draw.ellipse((45, 45, 55, 55), fill=color)


def _draw_gear(draw: ImageDraw.ImageDraw, color) -> None:
    teeth = 8
    points = []
    for index in range(teeth * 2):
        angle = math.pi * 2 * index / (teeth * 2) - math.pi / 2
        radius = 44 if index % 2 == 0 else 33
        points.append((50 + radius * math.cos(angle), 50 + radius * math.sin(angle)))
    draw.polygon(points, fill=color)
    draw.ellipse((32, 32, 68, 68), fill=_DARK_BG)
    draw.ellipse((43, 43, 57, 57), fill=color)


def _draw_camera(draw: ImageDraw.ImageDraw, color) -> None:
    draw.rounded_rectangle((8, 28, 66, 76), radius=9, fill=color)
    draw.polygon([(68, 43), (92, 27), (92, 77), (68, 61)], fill=color)
    draw.ellipse((28, 40, 46, 58), fill=_DARK_BG)


def _draw_camera_off(draw: ImageDraw.ImageDraw, color) -> None:
    _draw_camera(draw, color)
    draw.line((12, 88, 88, 12), fill=_DARK_BG, width=17)
    _line(draw, [(12, 88), (88, 12)], "#f87171", 9)


def _draw_refresh(draw: ImageDraw.ImageDraw, color) -> None:
    draw.arc((18, 18, 82, 82), start=40, end=320, fill=color, width=10)
    angle = math.radians(320)
    px, py = 50 + 32 * math.cos(angle), 50 + 32 * math.sin(angle)
    tx, ty = -math.sin(angle), math.cos(angle)
    nx, ny = -ty, tx
    tip = (px + tx * 16, py + ty * 16)
    base1 = (px + nx * 12, py + ny * 12)
    base2 = (px - nx * 12, py - ny * 12)
    draw.polygon([tip, base1, base2], fill=color)


def _draw_snowflake(draw: ImageDraw.ImageDraw, color) -> None:
    for angle_deg in (0, 60, 120):
        angle = math.radians(angle_deg)
        ux, uy = math.cos(angle), math.sin(angle)
        _line(
            draw,
            [(50 - ux * 42, 50 - uy * 42), (50 + ux * 42, 50 + uy * 42)],
            color,
            8,
        )
        for sign in (-1, 1):
            base_x = 50 + sign * ux * 24
            base_y = 50 + sign * uy * 24
            for delta in (-60, 60):
                branch = math.radians(angle_deg + delta)
                tip_x = base_x + sign * math.cos(branch) * 17
                tip_y = base_y + sign * math.sin(branch) * 17
                _line(draw, [(base_x, base_y), (tip_x, tip_y)], color, 7)


def _draw_play(draw: ImageDraw.ImageDraw, color) -> None:
    draw.polygon([(28, 16), (84, 50), (28, 84)], fill=color)
    _line(draw, [(31, 20), (80, 50), (31, 80)], color, 6)


def _draw_pause(draw: ImageDraw.ImageDraw, color) -> None:
    draw.rounded_rectangle((27, 17, 43, 83), radius=5, fill=color)
    draw.rounded_rectangle((57, 17, 73, 83), radius=5, fill=color)


def _draw_stop(draw: ImageDraw.ImageDraw, color) -> None:
    draw.rounded_rectangle((21, 21, 79, 79), radius=10, fill=color)


def _draw_cross(draw: ImageDraw.ImageDraw, color) -> None:
    _line(draw, [(20, 20), (80, 80)], color, 11)
    _line(draw, [(80, 20), (20, 80)], color, 11)


def _draw_plus(draw: ImageDraw.ImageDraw, color) -> None:
    _line(draw, [(50, 16), (50, 84)], color, 12)
    _line(draw, [(16, 50), (84, 50)], color, 12)


def _draw_edit(draw: ImageDraw.ImageDraw, color) -> None:
    draw.polygon([(18, 84), (26, 60), (66, 20), (82, 36), (42, 76)], fill=color)
    draw.polygon([(62, 24), (78, 40), (70, 48), (54, 32)], fill=_DARK_BG)
    draw.polygon([(18, 84), (23, 68), (32, 77)], fill=_DARK_BG)


def _draw_trash(draw: ImageDraw.ImageDraw, color) -> None:
    draw.rounded_rectangle((40, 10, 60, 26), radius=5, outline=color, width=8)
    draw.rounded_rectangle((18, 22, 82, 32), radius=4, fill=color)
    draw.rounded_rectangle((28, 36, 72, 88), radius=7, fill=color)
    for x in (41, 59):
        draw.line((x, 46, x, 78), fill=_DARK_BG, width=6)


def _draw_palette(draw: ImageDraw.ImageDraw, color) -> None:
    draw.ellipse((12, 20, 86, 88), outline=color, width=8)
    draw.ellipse((27, 35, 43, 51), fill="#ef4444")
    draw.ellipse((45, 27, 61, 43), fill="#22c55e")
    draw.ellipse((64, 39, 80, 55), fill="#3b82f6")
    draw.ellipse((46, 61, 62, 77), fill="#f59e0b")
    draw.ellipse((68, 63, 82, 77), fill=color)


def _draw_clock(draw: ImageDraw.ImageDraw, color) -> None:
    draw.ellipse((14, 18, 86, 90), outline=color, width=9)
    _line(draw, [(50, 54), (50, 31)], color, 8)
    _line(draw, [(50, 54), (67, 63)], color, 8)
    draw.ellipse((44, 48, 56, 60), fill=color)


_DRAWERS = {
    "flag": _draw_flag,
    "car": _draw_car,
    "target": _draw_target,
    "gear": _draw_gear,
    "camera": _draw_camera,
    "camera_off": _draw_camera_off,
    "refresh": _draw_refresh,
    "snowflake": _draw_snowflake,
    "play": _draw_play,
    "pause": _draw_pause,
    "stop": _draw_stop,
    "cross": _draw_cross,
    "plus": _draw_plus,
    "edit": _draw_edit,
    "trash": _draw_trash,
    "palette": _draw_palette,
    "clock": _draw_clock,
}


@lru_cache(maxsize=256)
def render_icon(name: str, size: int = 18, color: str = "#e8eef5") -> Image.Image:
    """Rysuje ikonę w rozdzielczości 100x100 i skaluje do rozmiaru docelowego."""
    if name not in _DRAWERS:
        raise ValueError(f"Nieznana ikona: {name}")
    size = max(8, int(size))
    image = Image.new("RGBA", (100, 100), _TRANSPARENT)
    draw = ImageDraw.Draw(image)
    _DRAWERS[name](draw, _rgba(color))
    return image.resize((size, size), Image.Resampling.LANCZOS)


@lru_cache(maxsize=4)
def render_app_icon(size: int = 64) -> Image.Image:
    """Ikona aplikacji: szachownica na ciemnej, obramowanej plakietce."""
    size = max(16, int(size))
    image = Image.new("RGBA", (100, 100), _TRANSPARENT)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (4, 4, 96, 96),
        radius=22,
        fill=_rgba("#0d131c"),
        outline=_rgba("#ff6b00"),
        width=6,
    )
    _draw_flag(draw, _rgba("#f8fafc"))
    return image.resize((size, size), Image.Resampling.LANCZOS)


class IconSet:
    """Cache ikon Tk powiązany z danym oknem (PhotoImage wymaga roota)."""

    def __init__(self, root) -> None:
        self._root = root
        self._cache: dict[tuple, ImageTk.PhotoImage] = {}
        self._window_icon: ImageTk.PhotoImage | None = None

    def get(self, name: str, size: int = 18, color: str = "#e8eef5") -> ImageTk.PhotoImage:
        key = (name, int(size), str(color))
        photo = self._cache.get(key)
        if photo is None:
            photo = ImageTk.PhotoImage(
                render_icon(name, int(size), str(color)), master=self._root
            )
            self._cache[key] = photo
        return photo

    def window_icon(self, size: int = 64) -> ImageTk.PhotoImage:
        if self._window_icon is None:
            self._window_icon = ImageTk.PhotoImage(
                render_app_icon(int(size)), master=self._root
            )
        return self._window_icon
