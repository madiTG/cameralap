"""Okienkowa aplikacja Camera Lap (Tkinter + OpenCV)."""

from __future__ import annotations

import math
import re
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import font as tkfont
from tkinter import messagebox, simpledialog, ttk

from .camera import (
    CameraSnapshot,
    CameraStream,
    camera_display_name,
    enumerate_cameras,
    format_stream_diagnostics,
)
from .camera_controls import (
    SCALE_SPECS,
    TOGGLE_SPECS,
    CameraControlState,
    decode_toggle,
    format_control_value,
    spec_for_backend,
)
from .colors import ColorTracker, Detection, build_color_sample, suggest_color_name
from .models import (
    CAMERA_RESOLUTIONS,
    RACE_MODE_BEST_LAP,
    RACE_MODE_FIRST_TO_FINISH,
    ActivationZone,
    ColorSample,
    DetectionSettings,
    Profile,
    RaceSettings,
    TimingSettings,
    TrackedObject,
    clamp,
)
from .v4l2_controls import enumerate_v4l2_modes
from .sound import (
    COUNTDOWN_TONE_HZ,
    COUNTDOWN_TONE_MS,
    START_TONE_HZ,
    START_TONE_MS,
    TonePlayer,
)
from .storage import (
    PROFILE_FILENAME,
    SessionLogger,
    StorageError,
    create_session_log_path,
    load_profile,
    profile_path,
    save_profile,
)
from .timing import (
    RACE_MODE_LABELS,
    DirectionLock,
    RaceController,
    RaceOutcome,
    SessionState,
    SessionTimer,
    ZoneCrossingTracker,
    ZoneEntry,
    format_time,
)
from .ui_icons import IconSet

DASH = "--:--.---"
COUNTDOWN_STEP_MS = 1000
START_FLASH_SECONDS = 0.9
CAMERA_FPS_OPTIONS = (15, 25, 30, 50, 60, 90, 120)

# Paleta "racing dark"
BG = "#0d131c"
PANEL_BG = "#151e29"
SURFACE_ALT = "#1b2634"
INPUT_BG = "#0a1018"
TEXT = "#e8eef5"
MUTED = "#8ea0b5"
ACCENT = "#ff6b00"
ACCENT_HOVER = "#ff8533"
DANGER = "#e11d2e"
DANGER_HOVER = "#f43f4f"
CANVAS_BG = "#05080d"
BORDER = "#2a384a"
ROW_EVEN = "#141c27"
ROW_ODD = "#18222f"


def _plural_pl(count: int, one: str, few: str, many: str) -> str:
    """Dobiera polską formę rzeczownika do liczby (1 auto, 2 auta, 5 autek)."""
    if count == 1:
        return one
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return few
    return many


def _display_color_hex(rgb: tuple[int, int, int]) -> str:
    """Rozjaśnia kolor próbki, aby obrys był czytelny na ciemnym wideo."""
    r, g, b = (int(clamp(c, 0, 255)) for c in rgb)
    dominant = max(r, g, b)
    if dominant <= 0:
        return "#f8fafc"
    scale = 235.0 / dominant
    rr = int(min(255, r * scale * 0.85 + 255 * 0.15))
    gg = int(min(255, g * scale * 0.85 + 255 * 0.15))
    bb = int(min(255, b * scale * 0.85 + 255 * 0.15))
    return f"#{rr:02x}{gg:02x}{bb:02x}"


class CameraLapApp:
    """Główna klasa aplikacji."""

    def __init__(self, root: tk.Tk, output_dir: Path | str | None = None) -> None:
        self.root = root
        self.output_dir = Path(output_dir) if output_dir is not None else Path.cwd()
        self.profile_path = profile_path(self.output_dir)

        self._startup_warning: str | None = None
        try:
            loaded = load_profile(self.output_dir)
        except StorageError as exc:
            loaded = None
            self._startup_warning = str(exc)
        self.profile: Profile = loaded if loaded is not None else Profile()

        self.tracker = ColorTracker()
        self.zone_tracker = ZoneCrossingTracker()
        self.timer = SessionTimer(
            self.profile.objects,
            min_lap_time=self.profile.timing.min_lap_time,
            first_lap_grace_time=self.profile.timing.first_lap_grace_time,
        )

        # Stan kamery i podglądu
        self.camera: CameraStream | None = None
        self._camera_index_connected: int | None = None
        self._camera_snapshot = CameraSnapshot(None, 0, "stopped", "", 0.0, 0, 0)
        self._last_camera_state = "stopped"
        self._last_frame_seq = -1
        self._display_frame = None
        self._frozen_frame = None
        self._frozen = False
        self._view: tuple[int, int, int, int, int, int] | None = None
        self._overlay_detections: list[Detection] = []
        self._placeholder_state = (
            "Brak obrazu z kamery",
            "Wybierz kamerę i kliknij „Połącz”.",
        )
        self._photo: ImageTk.PhotoImage | None = None
        self._canvas_size = (0, 0)
        self._camera_info_text = ""

        # Zaznaczanie na podglądzie
        self._selection_mode: tuple | None = None  # ("zone",) lub ("sample", object_id)
        self._drag_start_px: tuple[float, float] | None = None
        self._drag_current_px: tuple[float, float] | None = None

        # Skanowanie kamer
        self._scan_token = 0
        self._scan_in_progress = False
        self._scan_result: dict | None = None

        # Sesja, wyścig i profil
        self.race_controller: RaceController | None = None
        self.logger: SessionLogger | None = None
        self._last_log_path: Path | None = None
        self._last_results_update = 0.0
        self._profile_save_after_id: str | None = None
        self._tick_after_id: str | None = None
        self._scan_poll_after_id: str | None = None
        self._startup_scan_after_id: str | None = None
        self._startup_warning_after_id: str | None = None
        self._profile_error_last: str | None = None
        self._loading_controls = False
        self._closing = False
        self._suppress_crossings_once = False

        # Dźwiękowy starter (5, 4, 3, 2, 1, START)
        self.sound = TonePlayer()
        self._countdown_active = False
        self._countdown_step = 0
        self._countdown_after_id: str | None = None
        self._start_flash_until = 0.0

        # Blokada kierunku przejazdu (ustalana po pierwszym przejściu)
        self.direction_lock = DirectionLock(enabled=False)

        # Parametry kamery (zoom, ekspozycja, balans bieli itd.)
        self._camera_controls_snapshot: dict[str, CameraControlState] = {}
        self._camera_backend_name = ""
        self._camera_controls_signature: tuple | None = None
        self._camera_control_widgets: dict[str, dict] = {}
        self._camera_toggle_vars: dict[str, tk.BooleanVar] = {}
        self._camera_toggle_widgets: dict[str, ttk.Checkbutton] = {}
        self._camera_toggle_states: dict[str, bool] = {
            spec.key: spec.default >= 0.5 for spec in TOGGLE_SPECS
        }
        self._camera_controls_syncing = False
        self._fps_mismatch_warned = False
        self._last_render_time = 0.0
        self._last_ui_update = 0.0

        self._scale_widgets: dict[str, tuple] = {}
        self._icons = IconSet(self.root)

        self._configure_style_and_fonts()
        self._build_ui()
        self._populate_from_profile()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Escape>", self._on_escape)

        if self._startup_warning:
            warning = self._startup_warning
            self._startup_warning_after_id = self.root.after(
                200, lambda: self._show_startup_warning(warning)
            )

        self._startup_scan_after_id = self.root.after(
            120, lambda: self._start_camera_scan(connect_after=True)
        )
        self._tick_after_id = self.root.after(20, self._tick)

    # ------------------------------------------------------------------
    # Wygląd i budowa interfejsu
    # ------------------------------------------------------------------

    def _configure_style_and_fonts(self) -> None:
        self.root.title("Camera Lap - licznik okrążeń RC")
        self.root.geometry("1280x740")
        self.root.minsize(1060, 720)
        self.root.configure(bg=BG)
        try:
            self.root.iconphoto(True, self._icons.window_icon(64))
        except tk.TclError:
            pass

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        family = tkfont.nametofont("TkDefaultFont").cget("family")
        self._font_normal = tkfont.Font(root=self.root, family=family, size=10)
        self._font_bold = tkfont.Font(root=self.root, family=family, size=10, weight="bold")
        self._font_h2 = tkfont.Font(root=self.root, family=family, size=12, weight="bold")
        self._font_brand = tkfont.Font(root=self.root, family=family, size=15, weight="bold")
        self._font_brand_sub = tkfont.Font(root=self.root, family=family, size=8, weight="bold")
        self._font_clock = tkfont.Font(root=self.root, family=family, size=18, weight="bold")
        self._font_results = tkfont.Font(root=self.root, family=family, size=12, weight="bold")
        self._font_results_heading = tkfont.Font(
            root=self.root, family=family, size=10, weight="bold"
        )
        self._countdown_font = tkfont.Font(root=self.root, family=family, size=64, weight="bold")
        self._overlay_font = tkfont.Font(root=self.root, family=family, size=9, weight="bold")
        self._overlay_badge_font = tkfont.Font(root=self.root, family=family, size=10, weight="bold")

        self.root.option_add("*TCombobox*Listbox.background", INPUT_BG)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#2b3d52")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

        # --- Ramki, etykiety, karty ---
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT, font=self._font_normal)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=self._font_normal)
        style.configure("Clock.TLabel", background=BG, foreground="#ff9a52", font=self._font_clock)
        style.configure(
            "Chip.TLabel",
            background="#16212e",
            foreground="#a9bdd2",
            font=self._font_normal,
            padding=(8, 4),
        )
        style.configure(
            "CameraValue.TLabel",
            background=BG,
            foreground="#ffb066",
            font=self._font_bold,
        )
        style.configure(
            "CameraValueMuted.TLabel",
            background=BG,
            foreground=MUTED,
            font=self._font_bold,
        )
        style.configure(
            "TLabelframe", background=BG, relief="solid", borderwidth=1, bordercolor=BORDER
        )
        style.configure(
            "TLabelframe.Label",
            background=BG,
            foreground="#f8fafc",
            font=self._font_bold,
        )

        # --- Przyciski ---
        style.configure(
            "TButton",
            font=self._font_bold,
            padding=(9, 5),
            background=SURFACE_ALT,
            foreground=TEXT,
            bordercolor=BORDER,
            lightcolor=SURFACE_ALT,
            darkcolor=SURFACE_ALT,
            focuscolor=ACCENT,
        )
        style.map(
            "TButton",
            background=[
                ("disabled", "#111923"),
                ("pressed", "#101823"),
                ("active", "#263548"),
            ],
            foreground=[("disabled", "#56677a")],
            bordercolor=[("disabled", "#1c2836"), ("active", ACCENT)],
            lightcolor=[("disabled", "#111923"), ("active", "#263548")],
            darkcolor=[("disabled", "#111923"), ("active", "#263548")],
        )
        style.configure(
            "Accent.TButton",
            font=self._font_bold,
            padding=(11, 5),
            background=ACCENT,
            foreground="#0b1017",
            bordercolor="#ffb27a",
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            focuscolor="#ffffff",
        )
        style.map(
            "Accent.TButton",
            background=[
                ("disabled", "#4a3523"),
                ("pressed", "#c24f00"),
                ("active", ACCENT_HOVER),
            ],
            foreground=[("disabled", "#8f7a66")],
            bordercolor=[("disabled", "#4a3523"), ("active", "#ffd0ad")],
            lightcolor=[("disabled", "#4a3523"), ("active", ACCENT_HOVER)],
            darkcolor=[("disabled", "#4a3523"), ("active", ACCENT_HOVER)],
        )
        style.configure(
            "Danger.TButton",
            font=self._font_bold,
            padding=(11, 5),
            background=DANGER,
            foreground="#ffffff",
            bordercolor="#ff7a86",
            lightcolor=DANGER,
            darkcolor=DANGER,
            focuscolor="#ffffff",
        )
        style.map(
            "Danger.TButton",
            background=[
                ("disabled", "#3c2026"),
                ("pressed", "#a80f1f"),
                ("active", DANGER_HOVER),
            ],
            foreground=[("disabled", "#8a6a70")],
            bordercolor=[("disabled", "#3c2026"), ("active", "#ffb3bb")],
            lightcolor=[("disabled", "#3c2026"), ("active", DANGER_HOVER)],
            darkcolor=[("disabled", "#3c2026"), ("active", DANGER_HOVER)],
        )

        # --- Zakładki ---
        style.configure(
            "TNotebook", background=BG, borderwidth=0, tabmargins=(0, 4, 0, 0)
        )
        style.configure(
            "TNotebook.Tab",
            font=self._font_bold,
            padding=(10, 5),
            background="#101720",
            foreground=MUTED,
            bordercolor=BORDER,
            lightcolor="#101720",
            darkcolor="#101720",
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG), ("active", "#182330"), ("!selected", "#0f161f")],
            foreground=[("selected", "#ffffff"), ("active", TEXT), ("!selected", MUTED)],
            lightcolor=[("selected", BG), ("!selected", "#0f161f")],
            darkcolor=[("selected", BG), ("!selected", "#0f161f")],
            bordercolor=[("selected", "#33475e")],
        )

        # --- Tabele ---
        style.configure(
            "Treeview",
            rowheight=26,
            background=PANEL_BG,
            fieldbackground=PANEL_BG,
            foreground=TEXT,
            font=self._font_normal,
            bordercolor=BORDER,
            lightcolor=PANEL_BG,
            darkcolor=PANEL_BG,
        )
        style.configure(
            "Treeview.Heading",
            font=self._font_bold,
            background="#1d2938",
            foreground="#cbd8e6",
            relief="flat",
            padding=(4, 5),
            bordercolor=BORDER,
            lightcolor="#1d2938",
            darkcolor="#1d2938",
        )
        style.map(
            "Treeview",
            background=[("selected", "#2b3d52")],
            foreground=[("selected", "#ffffff")],
        )
        style.map(
            "Treeview.Heading",
            background=[("active", "#26364a")],
            foreground=[("active", "#ffffff")],
        )
        # Większa, czytelniejsza tabela aktualnych czasów.
        style.configure(
            "Results.Treeview",
            rowheight=36,
            background=PANEL_BG,
            fieldbackground=PANEL_BG,
            foreground=TEXT,
            font=self._font_results,
            bordercolor=BORDER,
            lightcolor=PANEL_BG,
            darkcolor=PANEL_BG,
        )
        style.map(
            "Results.Treeview",
            background=[("selected", "#2b3d52")],
            foreground=[("selected", "#ffffff")],
        )
        style.configure(
            "Results.Treeview.Heading",
            font=self._font_results_heading,
            background="#1d2938",
            foreground="#cbd8e6",
            relief="flat",
            padding=(4, 5),
            bordercolor=BORDER,
            lightcolor="#1d2938",
            darkcolor="#1d2938",
        )
        style.map(
            "Results.Treeview.Heading",
            background=[("active", "#26364a")],
            foreground=[("active", "#ffffff")],
        )

        # --- Suwaki, pola wyboru, pola tekstowe, paski przewijania ---
        style.configure(
            "Horizontal.TScale",
            background=ACCENT,
            troughcolor=INPUT_BG,
            bordercolor=BORDER,
            lightcolor=ACCENT_HOVER,
            darkcolor="#c24f00",
        )
        style.map(
            "Horizontal.TScale",
            background=[("disabled", "#4b5768"), ("active", ACCENT_HOVER)],
            troughcolor=[("disabled", "#0c121a")],
        )
        style.configure(
            "TCheckbutton",
            background=BG,
            foreground=TEXT,
            font=self._font_normal,
            indicatorbackground=INPUT_BG,
            indicatorforeground=ACCENT,
            upperbordercolor="#3a4c61",
            lowerbordercolor="#1a2431",
            padding=(2, 1),
        )
        style.map(
            "TCheckbutton",
            background=[("active", BG)],
            foreground=[("disabled", "#58697c")],
            indicatorbackground=[
                ("disabled", "#0b1119"),
                ("pressed", "#33200f"),
                ("selected", ACCENT),
            ],
            indicatorforeground=[
                ("disabled", "#495566"),
                ("selected", "#0b1017"),
            ],
            upperbordercolor=[
                ("disabled", "#1c2836"),
                ("selected", "#ffb27a"),
                ("active", "#4b637d"),
            ],
            lowerbordercolor=[
                ("disabled", "#111923"),
                ("selected", "#c24f00"),
                ("active", "#2a3b50"),
            ],
        )
        style.configure(
            "TRadiobutton",
            background=BG,
            foreground=TEXT,
            font=self._font_normal,
            indicatorbackground=INPUT_BG,
            indicatorforeground=ACCENT,
            upperbordercolor="#3a4c61",
            lowerbordercolor="#1a2431",
            padding=(2, 1),
        )
        style.map(
            "TRadiobutton",
            background=[("active", BG)],
            foreground=[("disabled", "#58697c")],
            indicatorbackground=[
                ("disabled", "#0b1119"),
                ("pressed", "#33200f"),
                ("selected", ACCENT),
            ],
            indicatorforeground=[
                ("disabled", "#495566"),
                ("selected", "#0b1017"),
            ],
            upperbordercolor=[
                ("disabled", "#1c2836"),
                ("selected", "#ffb27a"),
                ("active", "#4b637d"),
            ],
            lowerbordercolor=[
                ("disabled", "#111923"),
                ("selected", "#c24f00"),
                ("active", "#2a3b50"),
            ],
        )
        style.configure(
            "TCombobox",
            fieldbackground=INPUT_BG,
            background=SURFACE_ALT,
            foreground=TEXT,
            arrowcolor=TEXT,
            bordercolor=BORDER,
            lightcolor=SURFACE_ALT,
            darkcolor=SURFACE_ALT,
            padding=(6, 3),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", INPUT_BG), ("disabled", "#0b1119")],
            foreground=[("readonly", TEXT), ("disabled", MUTED)],
            arrowcolor=[("disabled", "#4f6074")],
            selectbackground=[("readonly", INPUT_BG)],
            selectforeground=[("readonly", TEXT)],
            background=[("active", "#243347"), ("disabled", "#111923")],
            bordercolor=[("focus", ACCENT), ("active", "#3a4f68")],
        )
        style.configure(
            "TSpinbox",
            fieldbackground=INPUT_BG,
            foreground=TEXT,
            arrowcolor=TEXT,
            background=SURFACE_ALT,
            bordercolor=BORDER,
            lightcolor=SURFACE_ALT,
            darkcolor=SURFACE_ALT,
            padding=(4, 2),
        )
        style.map(
            "TSpinbox",
            fieldbackground=[("disabled", "#0b1119")],
            foreground=[("disabled", MUTED)],
            arrowcolor=[("disabled", "#4f6074")],
            background=[("active", "#243347"), ("disabled", "#111923")],
        )
        for orient in ("Vertical", "Horizontal"):
            style.configure(
                f"{orient}.TScrollbar",
                background="#26374b",
                troughcolor=INPUT_BG,
                bordercolor=BG,
                arrowcolor=MUTED,
                lightcolor="#33495f",
                darkcolor="#1a2635",
            )
            style.map(
                f"{orient}.TScrollbar",
                background=[("active", "#38546f")],
                arrowcolor=[("active", "#ffffff")],
            )

    def _build_ui(self) -> None:
        self.session_clock_var = tk.StringVar(value="Czas sesji: 00:00.000")
        self.session_state_var = tk.StringVar(value="Stan: gotowa do startu")
        self.status_var = tk.StringVar(value="Gotowe.")
        self.camera_info_var = tk.StringVar(value="Kamera: nie podłączono")
        self.zone_info_var = tk.StringVar(value="")
        self.direction_info_var = tk.StringVar(value="")
        self.results_summary_var = tk.StringVar(value="")
        self.race_banner_var = tk.StringVar(value="")
        self.file_info_var = tk.StringVar(value=f"Katalog: {self.output_dir}")
        self.camera_controls_status_var = tk.StringVar(
            value="Podłącz kamerę, aby odczytać i regulować parametry."
        )

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        self._build_header()
        self._build_main_area()
        self._build_statusbar()
        self.root.bind_all("<MouseWheel>", self._on_camera_mousewheel)
        self.root.bind_all("<Button-4>", self._on_camera_mousewheel)
        self.root.bind_all("<Button-5>", self._on_camera_mousewheel)

    def _build_header(self) -> None:
        header = ttk.Frame(self.root, padding=(10, 5, 10, 3))
        header.grid(row=0, column=0, sticky="ew")
        for col in range(8):
            header.columnconfigure(col, weight=0)
        header.columnconfigure(6, weight=1)

        # Logo / plakietka wyścigowa
        brand = tk.Frame(header, bg=BG)
        brand.grid(row=0, column=0, sticky="w", padx=(0, 12))
        tk.Label(
            brand,
            image=self._icons.get("flag", 30, "#f1f5f9"),
            bg=BG,
            bd=0,
        ).pack(side="left", padx=(0, 7))
        tk.Label(
            brand,
            text="CAMERA LAP",
            font=self._font_brand,
            bg=BG,
            fg="#f8fafc",
        ).pack(side="left")
        tk.Label(
            brand,
            text="RC TIMING",
            font=self._font_brand_sub,
            bg=ACCENT,
            fg="#0b1017",
            padx=5,
            pady=2,
        ).pack(side="left", padx=(7, 0))

        ttk.Label(header, text="Kamera:").grid(row=0, column=1, sticky="w", padx=(0, 4))

        initial_indices = sorted(set(range(0, 4)) | {int(self.profile.camera_index)})
        self.camera_var = tk.StringVar(
            value=self._camera_label_for(int(self.profile.camera_index))
        )
        self.camera_combo = ttk.Combobox(
            header,
            textvariable=self.camera_var,
            state="readonly",
            width=20,
            values=[self._camera_label_for(i) for i in initial_indices],
        )
        self.camera_combo.grid(row=0, column=2, sticky="w")
        self.camera_combo.bind("<<ComboboxSelected>>", self._on_camera_selected)

        self.refresh_cameras_btn = ttk.Button(
            header,
            text="Odśwież",
            command=self._refresh_cameras_clicked,
            image=self._icons.get("refresh", 16, TEXT),
            compound="left",
        )
        self.refresh_cameras_btn.grid(row=0, column=3, padx=(4, 0))

        self.connect_btn = ttk.Button(
            header,
            text="Połącz",
            command=self._toggle_camera,
            image=self._icons.get("camera", 16, TEXT),
            compound="left",
        )
        self.connect_btn.grid(row=0, column=4, padx=(4, 0))

        self.freeze_btn = ttk.Button(
            header,
            text="Zamroź obraz",
            command=self._toggle_freeze,
            image=self._icons.get("snowflake", 16, "#7dd3fc"),
            compound="left",
        )
        self.freeze_btn.grid(row=0, column=5, padx=(4, 0))

        ttk.Label(
            header,
            text=f"PROFIL  |  {PROFILE_FILENAME}",
            style="Chip.TLabel",
        ).grid(row=0, column=7, sticky="e")

        session_bar = ttk.Frame(header)
        session_bar.grid(row=1, column=0, columnspan=8, sticky="ew", pady=(5, 0))
        session_bar.columnconfigure(3, weight=1)

        self.start_btn = ttk.Button(
            session_bar,
            text="Start sesji",
            style="Accent.TButton",
            command=self._start_session,
            image=self._icons.get("flag", 17, "#0b1017"),
            compound="left",
        )
        self.start_btn.grid(row=0, column=0)

        self.pause_btn = ttk.Button(
            session_bar,
            text="Pauza",
            command=self._toggle_pause,
            image=self._icons.get("pause", 16, "#fbbf24"),
            compound="left",
        )
        self.pause_btn.grid(row=0, column=1, padx=(6, 0))

        self.stop_btn = ttk.Button(
            session_bar,
            text="Zakończ sesję",
            style="Danger.TButton",
            command=self._stop_session,
            image=self._icons.get("flag", 16, "#ffffff"),
            compound="left",
        )
        self.stop_btn.grid(row=0, column=2, padx=(6, 0))

        self.clock_label = ttk.Label(
            session_bar,
            textvariable=self.session_clock_var,
            style="Clock.TLabel",
        )
        self.clock_label.grid(row=0, column=4, sticky="e", padx=(10, 14))

        self.state_label = ttk.Label(
            session_bar,
            textvariable=self.session_state_var,
            font=self._font_bold,
        )
        self.state_label.grid(row=0, column=5, sticky="e")

    def _build_main_area(self) -> None:
        main = ttk.Frame(self.root, padding=(10, 6, 10, 6))
        main.grid(row=1, column=0, sticky="nsew")
        main.rowconfigure(0, weight=1)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0, minsize=600)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            left,
            bg=CANVAS_BG,
            highlightthickness=0,
            bd=0,
            width=760,
            height=460,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Button-3>", self._on_canvas_right_click)

        ttk.Label(
            left,
            textvariable=self.camera_info_var,
            style="Muted.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(5, 0))

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        self._build_results_panel(right)

        self.notebook = ttk.Notebook(right)
        self.notebook.grid(row=1, column=0, sticky="nsew", pady=(8, 0))

        self.tab_objects = ttk.Frame(self.notebook, padding=10)
        self.tab_zone = ttk.Frame(self.notebook, padding=10)
        self.tab_race = ttk.Frame(self.notebook, padding=10)
        self.tab_settings = ttk.Frame(self.notebook, padding=10)
        self.tab_camera = ttk.Frame(self.notebook, padding=(4, 6, 4, 4))
        self.notebook.add(self.tab_objects, text="Autka i kolory")
        self.notebook.add(self.tab_zone, text="Strefa start/meta")
        self.notebook.add(self.tab_race, text="Wyścig")
        self.notebook.add(self.tab_settings, text="Ustawienia")
        self.notebook.add(self.tab_camera, text="Kamera")

        self._tab_icons = {
            self.tab_objects: self._icons.get("car", 16, "#ff9a52"),
            self.tab_zone: self._icons.get("target", 16, "#22d3ee"),
            self.tab_race: self._icons.get("flag", 16, "#f1f5f9"),
            self.tab_settings: self._icons.get("gear", 16, "#9fb3c8"),
            self.tab_camera: self._icons.get("camera", 16, "#ffb066"),
        }
        for tab, icon in self._tab_icons.items():
            self.notebook.tab(tab, image=icon, compound="left")

        self._build_objects_tab()
        self._build_zone_tab()
        self._build_race_tab()
        self._build_settings_tab()
        self._build_camera_tab()

    def _build_results_panel(self, parent: ttk.Frame) -> None:
        results = ttk.LabelFrame(parent, text="Czasy i okrążenia", padding=(8, 6))
        results.grid(row=0, column=0, sticky="ew")
        results.columnconfigure(0, weight=1)

        top_info = ttk.Frame(results)
        top_info.grid(row=0, column=0, sticky="ew")
        top_info.columnconfigure(0, weight=1)
        ttk.Label(
            top_info,
            text="Aktualne czasy i liczba okrążeń",
            style="Muted.TLabel",
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            top_info,
            textvariable=self.results_summary_var,
            style="Muted.TLabel",
        ).grid(row=0, column=1, sticky="e")

        self.race_banner = tk.Label(
            results,
            textvariable=self.race_banner_var,
            anchor="w",
            justify="left",
            padx=8,
            pady=4,
            font=self._font_bold,
            image=self._icons.get("flag", 20, "#f1f5f9"),
            compound="left",
            bg="#16212e",
            fg="#a9bdd2",
            highlightthickness=1,
            highlightbackground="#31445a",
            highlightcolor="#31445a",
            wraplength=505,
        )
        self.race_banner.grid(row=1, column=0, sticky="ew", pady=(5, 0))
        self.race_banner.grid_remove()

        tree_frame = ttk.Frame(results)
        tree_frame.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        tree_frame.columnconfigure(0, weight=1)

        columns = ("car", "laps", "last", "best", "current", "total")
        self.results_tree = ttk.Treeview(
            tree_frame,
            columns=columns,
            show="headings",
            height=3,
            selectmode="none",
            style="Results.Treeview",
        )
        time_width = max(86, self._font_results.measure("00:00.000") + 22)
        lap_width = max(60, self._font_results.measure("20/20") + 20)
        headings = (
            ("car", "Auto", 120, "w", True),
            ("laps", "Okr.", lap_width, "center", False),
            ("last", "Ostatnie", time_width, "center", False),
            ("best", "Najlepsze", time_width, "center", False),
            ("current", "Aktualne", time_width, "center", False),
            ("total", "Łącznie", time_width, "center", False),
        )
        for key, text, width, anchor, stretch in headings:
            self.results_tree.heading(key, text=text, anchor=anchor)
            self.results_tree.column(
                key,
                width=width,
                minwidth=100 if stretch else width,
                anchor=anchor,
                stretch=stretch,
            )
        self.results_tree.tag_configure(
            "even", background=ROW_EVEN, foreground=TEXT, font=self._font_results
        )
        self.results_tree.tag_configure(
            "odd", background=ROW_ODD, foreground=TEXT, font=self._font_results
        )

        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=scroll.set)
        self.results_tree.grid(row=0, column=0, sticky="ew")
        scroll.grid(row=0, column=1, sticky="ns")

    def _build_objects_tab(self) -> None:
        tab = self.tab_objects
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        ttk.Label(
            tab,
            text=(
                "Dodaj autko, a potem zaznacz myszką prostokąt wokół jego kolorowej "
                "naklejki na podglądzie. Jedno autko może mieć kilka kolorów."
            ),
            style="Muted.TLabel",
            wraplength=440,
            justify="left",
        ).grid(row=0, column=0, sticky="ew", pady=(0, 6))

        tree_wrap = ttk.Frame(tab)
        tree_wrap.grid(row=1, column=0, sticky="nsew")
        tree_wrap.columnconfigure(0, weight=1)
        tree_wrap.rowconfigure(0, weight=1)

        self.objects_tree = ttk.Treeview(
            tree_wrap,
            columns=("details",),
            show="tree headings",
            height=4,
            selectmode="browse",
        )
        self.objects_tree.heading("#0", text="Autko / kolor", anchor="w")
        self.objects_tree.heading("details", text="Szczegóły", anchor="w")
        self.objects_tree.column("#0", width=155, minwidth=110, stretch=False)
        self.objects_tree.column("details", width=250, minwidth=150, stretch=True)
        self.objects_tree.tag_configure(
            "car", font=self._font_bold, foreground=TEXT
        )
        self.objects_tree.tag_configure("sample", foreground=MUTED)
        self.objects_tree.bind("<<TreeviewSelect>>", self._on_object_selection_changed)

        obj_scroll = ttk.Scrollbar(
            tree_wrap,
            orient="vertical",
            command=self.objects_tree.yview,
        )
        self.objects_tree.configure(yscrollcommand=obj_scroll.set)
        self.objects_tree.grid(row=0, column=0, sticky="nsew")
        obj_scroll.grid(row=0, column=1, sticky="ns")

        buttons1 = ttk.Frame(tab)
        buttons1.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        buttons1.columnconfigure(0, weight=1)
        buttons1.columnconfigure(1, weight=1)

        self.add_object_btn = ttk.Button(
            buttons1,
            text="Dodaj auto",
            command=self._add_object,
            image=self._icons.get("plus", 15, "#4ade80"),
            compound="left",
        )
        self.add_object_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))

        self.add_color_btn = ttk.Button(
            buttons1,
            text="Dodaj kolor",
            command=self._add_color,
            image=self._icons.get("palette", 16, "#f1f5f9"),
            compound="left",
        )
        self.add_color_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        buttons2 = ttk.Frame(tab)
        buttons2.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        buttons2.columnconfigure(0, weight=1)
        buttons2.columnconfigure(1, weight=1)

        self.rename_object_btn = ttk.Button(
            buttons2,
            text="Zmień nazwę",
            command=self._rename_selected,
            image=self._icons.get("edit", 15, "#7dd3fc"),
            compound="left",
        )
        self.rename_object_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))

        self.remove_object_btn = ttk.Button(
            buttons2,
            text="Usuń zaznaczone",
            command=self._remove_selected,
            image=self._icons.get("trash", 15, "#f87171"),
            compound="left",
        )
        self.remove_object_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        ttk.Label(
            tab,
            text=(
                "Wskazówka: podczas zaznaczania obraz zostanie automatycznie zatrzymany. "
                "Kliknij ponownie „Dodaj kolor”, aby dodać kolejną naklejkę temu samemu autku. "
                "Esc lub prawy przycisk myszy anuluje zaznaczanie."
            ),
            style="Muted.TLabel",
            wraplength=440,
            justify="left",
        ).grid(row=4, column=0, sticky="ew", pady=(8, 0))

    def _build_zone_tab(self) -> None:
        tab = self.tab_zone
        tab.columnconfigure(0, weight=1)

        ttk.Label(
            tab,
            text=(
                "Obszar aktywacji to prostokąt wzdłuż linii start/meta. Okrążenie "
                "zostanie zaliczone, gdy autko wjedzie w ten obszar po wcześniejszym "
                "opuszczeniu go."
            ),
            style="Muted.TLabel",
            wraplength=440,
            justify="left",
        ).grid(row=0, column=0, sticky="ew")

        buttons = ttk.Frame(tab)
        buttons.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)

        self.zone_select_btn = ttk.Button(
            buttons,
            text="Zaznacz strefę",
            command=self._start_zone_selection,
            image=self._icons.get("target", 15, "#22d3ee"),
            compound="left",
        )
        self.zone_select_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))

        self.zone_remove_btn = ttk.Button(
            buttons,
            text="Usuń strefę",
            command=self._remove_zone,
            image=self._icons.get("trash", 15, "#f87171"),
            compound="left",
        )
        self.zone_remove_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        ttk.Label(
            tab,
            textvariable=self.zone_info_var,
            font=self._font_bold,
            wraplength=440,
            justify="left",
        ).grid(row=2, column=0, sticky="ew", pady=(14, 0))

        self.direction_info_label = ttk.Label(
            tab,
            textvariable=self.direction_info_var,
            font=self._font_bold,
            wraplength=440,
            justify="left",
        )
        self.direction_info_label.grid(row=3, column=0, sticky="ew", pady=(8, 0))

        ttk.Label(
            tab,
            text=(
                "Jak zaznaczyć: kliknij „Zaznacz strefę” i przeciągnij prostokąt "
                "wzdłuż linii start/meta. Obraz zatrzyma się automatycznie; wróć "
                "przyciskiem „Wznów obraz”."
            ),
            style="Muted.TLabel",
            wraplength=440,
            justify="left",
        ).grid(row=4, column=0, sticky="ew", pady=(10, 0))

        ttk.Label(
            tab,
            text="Grace period i czułość wykrywania ustawisz w zakładce „Ustawienia”.",
            style="Muted.TLabel",
            wraplength=440,
            justify="left",
        ).grid(row=5, column=0, sticky="ew", pady=(6, 0))

    def _build_race_tab(self) -> None:
        tab = self.tab_race
        tab.columnconfigure(0, weight=1)

        race = self.profile.race.normalized()
        self.race_enabled_var = tk.BooleanVar(value=race.enabled)
        self.race_laps_var = tk.StringVar(value=str(race.laps))
        self.race_mode_var = tk.StringVar(value=race.mode)
        self.starter_enabled_var = tk.BooleanVar(value=race.starter_enabled)
        self.direction_lock_enabled_var = tk.BooleanVar(
            value=race.direction_lock_enabled
        )
        self.race_info_var = tk.StringVar(value="")

        self.race_enabled_check = ttk.Checkbutton(
            tab,
            text="Włącz tryb wyścigu",
            variable=self.race_enabled_var,
            command=self._on_race_enabled_changed,
        )
        self.race_enabled_check.grid(row=0, column=0, sticky="w")

        laps_row = ttk.Frame(tab)
        laps_row.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(laps_row, text="Liczba okrążeń wyścigu:").grid(row=0, column=0, sticky="w")
        self.race_laps_spin = ttk.Spinbox(
            laps_row,
            from_=1,
            to=999,
            increment=1,
            width=6,
            textvariable=self.race_laps_var,
        )
        self.race_laps_spin.grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.race_laps_var.trace_add("write", self._on_race_laps_text_changed)
        self.race_laps_spin.bind("<FocusOut>", self._on_race_laps_focus_out)
        self.race_laps_spin.bind("<Return>", self._on_race_laps_focus_out)

        self.race_mode_first_radio = ttk.Radiobutton(
            tab,
            text="Kto pierwszy",
            value=RACE_MODE_FIRST_TO_FINISH,
            variable=self.race_mode_var,
            command=self._on_race_mode_changed,
        )
        self.race_mode_first_radio.grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Label(
            tab,
            text=(
                "Pierwsze autko, które ukończy dystans, wygrywa. "
                "Sesja kończy się automatycznie."
            ),
            style="Muted.TLabel",
            wraplength=420,
            justify="left",
        ).grid(row=3, column=0, sticky="ew", padx=(22, 0))

        self.race_mode_best_radio = ttk.Radiobutton(
            tab,
            text="Najlepszy czas",
            value=RACE_MODE_BEST_LAP,
            variable=self.race_mode_var,
            command=self._on_race_mode_changed,
        )
        self.race_mode_best_radio.grid(row=4, column=0, sticky="w", pady=(6, 0))
        ttk.Label(
            tab,
            text=(
                "Wszystkie autka kończą dystans. Wygrywa najkrótsze pojedyncze "
                "okrążenie (koniec automatyczny po ukończeniu dystansu)."
            ),
            style="Muted.TLabel",
            wraplength=420,
            justify="left",
        ).grid(row=5, column=0, sticky="ew", padx=(22, 0))

        self.starter_enabled_check = ttk.Checkbutton(
            tab,
            text="Dźwiękowy starter: 5, 4, 3, 2, 1, START",
            variable=self.starter_enabled_var,
            command=self._on_starter_enabled_changed,
        )
        self.starter_enabled_check.grid(row=6, column=0, sticky="w", pady=(2, 0))

        self.direction_lock_check = ttk.Checkbutton(
            tab,
            text="Blokada kierunku przejazdu (auto po 1. przejściu)",
            variable=self.direction_lock_enabled_var,
            command=self._on_direction_lock_enabled_changed,
        )
        self.direction_lock_check.grid(row=7, column=0, sticky="w", pady=(2, 0))

        self.race_info_label = ttk.Label(
            tab,
            textvariable=self.race_info_var,
            font=self._font_bold,
            wraplength=440,
            justify="left",
        )
        self.race_info_label.grid(row=8, column=0, sticky="ew", pady=(2, 0))

    def _race_locked(self) -> bool:
        return self.timer.is_active or self._countdown_active

    def _on_race_enabled_changed(self) -> None:
        if self._race_locked():
            self._sync_race_controls_from_profile()
            return
        self.profile.race.enabled = bool(self.race_enabled_var.get())
        self._on_race_settings_changed()

    def _on_race_mode_changed(self) -> None:
        if self._race_locked():
            self._sync_race_controls_from_profile()
            return
        self.profile.race.mode = self.race_mode_var.get()
        self._on_race_settings_changed()

    def _on_starter_enabled_changed(self) -> None:
        if self._race_locked():
            self._sync_race_controls_from_profile()
            return
        self.profile.race.starter_enabled = bool(self.starter_enabled_var.get())
        self._on_race_settings_changed()

    def _on_direction_lock_enabled_changed(self) -> None:
        if self._race_locked():
            self._sync_race_controls_from_profile()
            return
        self.profile.race.direction_lock_enabled = bool(
            self.direction_lock_enabled_var.get()
        )
        self._on_race_settings_changed()

    def _on_race_laps_text_changed(self, *_args) -> None:
        if self._loading_controls or self._race_locked():
            return
        text = self.race_laps_var.get().strip()
        if not text.isdigit():
            return
        laps = int(text)
        if 1 <= laps <= 999:
            self.profile.race.laps = laps
            self._on_race_settings_changed()

    def _on_race_laps_focus_out(self, _event=None) -> None:
        if self._race_locked():
            return
        self.profile.race = self.profile.race.normalized()
        self._loading_controls = True
        try:
            self.race_laps_var.set(str(self.profile.race.laps))
        finally:
            self._loading_controls = False
        self._on_race_settings_changed()

    def _on_race_settings_changed(self) -> None:
        if self._race_locked():
            self._sync_race_controls_from_profile()
            return
        self.profile.race = self.profile.race.normalized()
        self.race_controller = None
        self._reset_direction_lock()
        self._update_race_info()
        self._update_action_states()
        self._refresh_results_table(force=True)
        self._schedule_profile_save()

    def _sync_race_controls_from_profile(self) -> None:
        race = self.profile.race.normalized()
        self.profile.race = race
        self._loading_controls = True
        try:
            self.race_enabled_var.set(race.enabled)
            self.race_laps_var.set(str(race.laps))
            self.race_mode_var.set(race.mode)
            self.starter_enabled_var.set(race.starter_enabled)
            self.direction_lock_enabled_var.set(race.direction_lock_enabled)
        finally:
            self._loading_controls = False
        self._update_race_info()

    def _update_race_info(self) -> None:
        race = self.profile.race.normalized()
        if race.enabled:
            laps_text = (
                f"{race.laps} "
                f"{_plural_pl(race.laps, 'okrążenie', 'okrążenia', 'okrążeń')}"
            )
            mode_label = RACE_MODE_LABELS.get(race.mode, race.mode)
            self.race_info_var.set(
                f"Aktywny wyścig: {laps_text}, tryb: {mode_label}."
            )
        else:
            self.race_info_var.set(
                "Tryb wyścigu wyłączony - sesja trwa do ręcznego zakończenia."
            )

    def _reset_direction_lock(self) -> None:
        race = self.profile.race.normalized()
        self.direction_lock = DirectionLock(enabled=race.direction_lock_enabled)
        self._update_direction_info()

    def _update_direction_info(self) -> None:
        race = self.profile.race.normalized()
        if not race.direction_lock_enabled:
            self.direction_info_var.set("Kierunek wyścigu: blokada wyłączona")
        elif self.direction_lock.locked:
            self.direction_info_var.set(
                f"Kierunek wyścigu: {self.direction_lock.label} (ustalony automatycznie)"
            )
        else:
            self.direction_info_var.set(
                "Kierunek wyścigu: zostanie ustalony po pierwszym przejściu"
            )

    def _build_settings_tab(self) -> None:
        tab = self.tab_settings
        tab.columnconfigure(0, weight=1)

        sliders = ttk.Frame(tab)
        sliders.grid(row=0, column=0, sticky="ew")
        sliders.columnconfigure(0, weight=1, uniform="settings")
        sliders.columnconfigure(1, weight=1, uniform="settings")

        detection_col = ttk.Frame(sliders)
        detection_col.grid(row=0, column=0, sticky="new", padx=(0, 14))
        detection_col.columnconfigure(0, weight=1)
        timing_col = ttk.Frame(sliders)
        timing_col.grid(row=0, column=1, sticky="new")
        timing_col.columnconfigure(0, weight=1)

        row = 0
        row = self._make_scale(
            detection_col,
            row,
            "hue_tolerance",
            "Tolerancja odcienia HSV (2-40)",
            2,
            40,
            1,
            lambda v: f"{v:.0f}",
        )
        row = self._make_scale(
            detection_col,
            row,
            "sv_margin",
            "Margines nasycenia/jasności (0-100)",
            0,
            100,
            5,
            lambda v: f"{v:.0f}",
        )
        row = self._make_scale(
            detection_col,
            row,
            "min_area_pct",
            "Min. powierzchnia plamki (0.005-1 %)",
            0.005,
            1.0,
            0.005,
            lambda v: f"{v:.3f} %",
        )
        row = self._make_scale(
            detection_col,
            row,
            "max_area_pct",
            "Maks. powierzchnia plamki (2-90 %)",
            2.0,
            90.0,
            1.0,
            lambda v: f"{v:.0f} %",
        )

        row = 0
        row = self._make_scale(
            timing_col,
            row,
            "min_lap_time",
            "Grace między okrążeniami (0-20 s)",
            0.0,
            20.0,
            0.1,
            lambda v: f"{v:.1f} s",
        )
        row = self._make_scale(
            timing_col,
            row,
            "first_lap_grace_time",
            "Grace pierwszego okrążenia (0-30 s)",
            0.0,
            30.0,
            0.1,
            lambda v: f"{v:.1f} s",
        )

        self.reset_settings_btn = ttk.Button(
            tab,
            text="Przywróć domyślne",
            command=self._reset_settings,
            image=self._icons.get("refresh", 15, TEXT),
            compound="left",
        )
        self.reset_settings_btn.grid(row=1, column=0, sticky="w", pady=(4, 0))

    def _make_scale(
        self,
        parent: ttk.Frame,
        row: int,
        key: str,
        title: str,
        low: float,
        high: float,
        step: float,
        fmt,
    ) -> int:
        ttk.Label(parent, text=title).grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        scale = ttk.Scale(parent, from_=low, to=high, orient="horizontal")
        scale.grid(row=row + 1, column=0, sticky="ew")
        value_var = tk.StringVar(value=fmt(low))
        ttk.Label(parent, textvariable=value_var, width=10, anchor="e").grid(
            row=row + 1,
            column=1,
            sticky="e",
            padx=(8, 0),
        )

        def on_change(raw_value: str) -> None:
            if self._loading_controls:
                return
            try:
                raw = float(raw_value)
            except (TypeError, ValueError):
                return
            snapped = low + round((raw - low) / step) * step
            snapped = round(min(high, max(low, snapped)), 6)
            self._apply_setting(key, snapped)
            value_var.set(fmt(snapped))
            self._schedule_profile_save()
            if self._frozen:
                self._redetect_frozen()

        scale.configure(command=on_change)
        self._scale_widgets[key] = (scale, value_var, fmt, low, high, step)
        return row + 2

    # ------------------------------------------------------------------
    # Zakładka "Kamera" - parametry kamery (OpenCV CAP_PROP_*)
    # ------------------------------------------------------------------

    def _build_camera_tab(self) -> None:
        tab = self.tab_camera
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)

        self.camera_canvas = tk.Canvas(tab, bg=BG, highlightthickness=0, bd=0)
        self.camera_scroll = ttk.Scrollbar(
            tab, orient="vertical", command=self.camera_canvas.yview
        )
        self.camera_canvas.configure(yscrollcommand=self.camera_scroll.set)
        self.camera_canvas.grid(row=0, column=0, sticky="nsew")
        self.camera_scroll.grid(row=0, column=1, sticky="ns", padx=(4, 0))

        inner = ttk.Frame(self.camera_canvas, padding=(6, 4, 8, 4))
        self._camera_inner = inner
        window_id = self.camera_canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind(
            "<Configure>",
            lambda _e: self.camera_canvas.configure(
                scrollregion=self.camera_canvas.bbox("all")
            ),
        )
        self.camera_canvas.bind(
            "<Configure>",
            lambda e: self.camera_canvas.itemconfigure(window_id, width=e.width),
        )
        inner.columnconfigure(0, weight=1)
        inner.columnconfigure(1, weight=1)

        fps_bar = ttk.Frame(inner)
        fps_bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 7))
        fps_bar.columnconfigure(4, weight=1)
        ttk.Label(fps_bar, text="FPS kamery:").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        initial_fps = int(self.profile.camera_fps)
        fps_choices = sorted(set(CAMERA_FPS_OPTIONS) | {initial_fps})
        self.camera_fps_var = tk.StringVar(value=f"{initial_fps} FPS")
        self.camera_fps_combo = ttk.Combobox(
            fps_bar,
            textvariable=self.camera_fps_var,
            state="readonly",
            width=8,
            values=[f"{fps} FPS" for fps in fps_choices],
        )
        self.camera_fps_combo.grid(row=0, column=1, sticky="w")
        self.camera_fps_combo.bind(
            "<<ComboboxSelected>>", self._on_camera_fps_selected
        )
        ttk.Label(fps_bar, text="Rozdzielczość:").grid(
            row=0, column=2, sticky="w", padx=(12, 6)
        )
        initial_res = f"{self.profile.camera_width}x{self.profile.camera_height}"
        res_choices = [f"{w}x{h}" for w, h in CAMERA_RESOLUTIONS]
        if initial_res not in res_choices:
            res_choices.insert(0, initial_res)
        self.camera_res_var = tk.StringVar(value=initial_res)
        self.camera_res_combo = ttk.Combobox(
            fps_bar,
            textvariable=self.camera_res_var,
            state="readonly",
            width=10,
            values=res_choices,
        )
        self.camera_res_combo.grid(row=0, column=3, sticky="w")
        self.camera_res_combo.bind(
            "<<ComboboxSelected>>", self._on_camera_resolution_selected
        )
        ttk.Label(
            fps_bar,
            text=(
                "Zmiana FPS lub rozdzielczości ponownie łączy kamerę. "
                "Tryby 60/120 FPS wymagają wsparcia kamery (zwykle MJPG)."
            ),
            style="Muted.TLabel",
            wraplength=520,
            justify="left",
        ).grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))

        self.camera_diag_var = tk.StringVar(value="Diagnostyka: brak danych.")
        ttk.Label(
            inner,
            textvariable=self.camera_diag_var,
            wraplength=530,
            justify="left",
        ).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        toggles_frame = ttk.Frame(inner)
        toggles_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        for index, spec in enumerate(TOGGLE_SPECS):
            var = tk.BooleanVar(value=spec.default >= 0.5)
            self._camera_toggle_vars[spec.key] = var
            check = ttk.Checkbutton(
                toggles_frame,
                text=spec.label,
                variable=var,
                command=lambda key=spec.key: self._on_camera_toggle_changed(key),
            )
            check.grid(row=0, column=index, sticky="w", padx=(0, 14))
            self._camera_toggle_widgets[spec.key] = check
        toggles_frame.columnconfigure(3, weight=1)

        left = ttk.Frame(inner)
        left.grid(row=3, column=0, sticky="nsew", padx=(0, 8))
        right = ttk.Frame(inner)
        right.grid(row=3, column=1, sticky="nsew", padx=(8, 0))
        left.columnconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        spec_by_key = {spec.key: spec for spec in SCALE_SPECS}
        left_keys = ("zoom", "focus", "exposure", "gain", "wb_temperature")
        right_keys = ("brightness", "contrast", "saturation", "sharpness", "gamma")
        for column_frame, keys in ((left, left_keys), (right, right_keys)):
            row = 0
            for key in keys:
                spec = spec_by_key[key]
                cell = ttk.Frame(column_frame)
                cell.grid(row=row, column=0, sticky="ew", pady=(0, 6))
                cell.columnconfigure(0, weight=1)
                label = ttk.Label(cell, text=spec.label)
                label.grid(row=0, column=0, sticky="w")
                value_label = ttk.Label(
                    cell,
                    text="—",
                    style="CameraValueMuted.TLabel",
                    anchor="e",
                )
                value_label.grid(row=0, column=1, sticky="e", padx=(6, 0))
                backend_spec = spec_for_backend(spec, "")
                scale_var = tk.DoubleVar(value=backend_spec.default)
                scale = ttk.Scale(
                    cell,
                    from_=backend_spec.minimum,
                    to=backend_spec.maximum,
                    variable=scale_var,
                    orient="horizontal",
                    command=lambda val, k=key: self._on_camera_scale_moved(k, float(val)),
                )
                scale.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(1, 0))
                scale.bind(
                    "<ButtonPress-1>",
                    lambda _e, k=key: self._on_camera_scale_press(k),
                )
                scale.bind(
                    "<ButtonRelease-1>",
                    lambda _e, k=key: self._on_camera_scale_release(k),
                )
                scale.bind(
                    "<KeyRelease>",
                    lambda _e, k=key: self._on_camera_scale_key_release(k),
                )
                self._camera_control_widgets[key] = {
                    "spec": spec,
                    "scale": scale,
                    "value_var": scale_var,
                    "label": label,
                    "value": value_label,
                    "minimum": backend_spec.minimum,
                    "maximum": backend_spec.maximum,
                    "step": backend_spec.step,
                    "dragging": False,
                }
                row += 1

        bottom = ttk.Frame(inner)
        bottom.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        bottom.columnconfigure(1, weight=1)
        self.camera_read_btn = ttk.Button(
            bottom,
            text="Odczytaj z kamery",
            command=self._on_camera_read_clicked,
            image=self._icons.get("refresh", 15, TEXT),
            compound="left",
        )
        self.camera_read_btn.grid(row=0, column=0, sticky="w")
        ttk.Label(
            bottom,
            textvariable=self.camera_controls_status_var,
            style="Muted.TLabel",
            wraplength=300,
            justify="left",
        ).grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.camera_modes_btn = ttk.Button(
            bottom,
            text="Tryby kamery (V4L2)",
            command=self._show_camera_modes,
            image=self._icons.get("camera", 15, TEXT),
            compound="left",
        )
        self.camera_modes_btn.grid(row=1, column=0, sticky="w", pady=(4, 0))

        ttk.Label(
            inner,
            text=(
                "Dostępność i zakresy zależą od kamery, sterownika i backendu OpenCV. "
                "Suwak zatwierdza wartość po zwolnieniu przycisku myszy; "
                "nieobsługiwane parametry zostaną wyszarzone."
            ),
            style="Muted.TLabel",
            wraplength=530,
            justify="left",
        ).grid(row=5, column=0, columnspan=2, sticky="ew", pady=(8, 0))

        self._reset_camera_controls_panel()

    def _reset_camera_controls_panel(self) -> None:
        self._camera_controls_signature = None
        self._camera_controls_snapshot = {}
        self._camera_backend_name = ""
        for entry in self._camera_control_widgets.values():
            entry["dragging"] = False
            entry["scale"].configure(state="disabled")
            entry["value"].configure(text="—", style="CameraValueMuted.TLabel")
        for check in self._camera_toggle_widgets.values():
            check.configure(state="disabled")
        self.camera_read_btn.configure(state="disabled")
        self.camera_controls_status_var.set(
            "Podłącz kamerę, aby odczytać i regulować parametry."
        )

    def _sync_camera_fps_from_profile(self) -> None:
        if not hasattr(self, "camera_fps_var"):
            return
        fps = int(self.profile.camera_fps)
        values = sorted(set(CAMERA_FPS_OPTIONS) | {fps})
        self.camera_fps_combo["values"] = [f"{item} FPS" for item in values]
        self.camera_fps_var.set(f"{fps} FPS")

    def _camera_fps_from_ui(self) -> int:
        text = self.camera_fps_var.get()
        digits = "".join(ch for ch in text if ch.isdigit())
        if digits:
            return int(digits)
        return int(self.profile.camera_fps)

    def _on_camera_fps_selected(self, _event=None) -> None:
        fps = self._camera_fps_from_ui()
        if not (5 <= fps <= 240):
            fps = 30
            self.camera_fps_var.set("30 FPS")
        if int(self.profile.camera_fps) == fps:
            return
        was_connected = self.camera is not None
        self.profile.camera_fps = fps
        self._schedule_profile_save()
        if was_connected:
            index = (
                self._camera_index_connected
                if self._camera_index_connected is not None
                else self._camera_index_from_ui()
            )
            self.set_status(
                f"Zmiana FPS na {fps} — ponowne łączenie z kamerą {index}...",
                "info",
            )
            self._connect_camera(index)
        else:
            self.set_status(f"Ustawiono {fps} FPS dla kamery.", "info")
        self._update_action_states()

    def _sync_camera_resolution_from_profile(self) -> None:
        if not hasattr(self, "camera_res_var"):
            return
        value = f"{self.profile.camera_width}x{self.profile.camera_height}"
        values = [f"{w}x{h}" for w, h in CAMERA_RESOLUTIONS]
        if value not in values:
            values.insert(0, value)
        self.camera_res_combo["values"] = values
        self.camera_res_var.set(value)

    def _camera_resolution_from_ui(self) -> tuple[int, int]:
        text = self.camera_res_var.get().strip().lower().replace(" ", "")
        for width, height in CAMERA_RESOLUTIONS:
            if text == f"{width}x{height}":
                return width, height
        return int(self.profile.camera_width), int(self.profile.camera_height)

    def _on_camera_resolution_selected(self, _event=None) -> None:
        width, height = self._camera_resolution_from_ui()
        if (int(self.profile.camera_width), int(self.profile.camera_height)) == (
            width,
            height,
        ):
            return
        was_connected = self.camera is not None
        self.profile.camera_width = width
        self.profile.camera_height = height
        self._schedule_profile_save()
        if was_connected:
            index = (
                self._camera_index_connected
                if self._camera_index_connected is not None
                else self._camera_index_from_ui()
            )
            self.set_status(
                f"Zmiana rozdzielczości na {width}x{height} — ponowne łączenie "
                f"z kamerą {index}...",
                "info",
            )
            self._connect_camera(index)
        else:
            self.set_status(
                f"Ustawiono rozdzielczość {width}x{height} dla kamery.", "info"
            )
        self._update_action_states()

    def _show_camera_modes(self) -> None:
        if not sys.platform.startswith("linux"):
            messagebox.showinfo(
                "Tryby kamery",
                "Lista trybów V4L2 jest dostępna tylko na Linuxie (Ubuntu).",
                parent=self.root,
            )
            return
        index = (
            self._camera_index_connected
            if self._camera_index_connected is not None
            else self._camera_index_from_ui()
        )
        modes = enumerate_v4l2_modes(index)
        if not modes:
            messagebox.showinfo(
                "Tryby kamery",
                f"Nie udało się odczytać trybów kamery {index} (/dev/video{index}).\n"
                "Sprawdź, czy kamera jest podłączona i czy urządzenie nie jest zajęte.",
                parent=self.root,
            )
            return
        name = camera_display_name(index)
        title = f"Kamera {index}" + (f" ({name})" if name else "")
        lines = [
            f"{title} (/dev/video{index}) — dostępne tryby V4L2:",
            "",
        ]
        for mode in modes:
            fps_text = (
                ", ".join(f"{fps:g}" for fps in mode.fps) if mode.fps else "?"
            )
            lines.append(
                f"{mode.pixel_format:4s}  {mode.width}x{mode.height}: {fps_text} fps"
            )
        if len(lines) > 42:
            lines = lines[:42] + ["... (lista skrócona)"]
        messagebox.showinfo("Tryby kamery", "\n".join(lines), parent=self.root)

    def _check_camera_fps_mismatch(self, snap: CameraSnapshot) -> None:
        if self._fps_mismatch_warned or snap.fps <= 0.0:
            return
        requested = int(self.profile.camera_fps)
        if requested < 20:
            return
        if snap.fps < requested * 0.8:
            self._fps_mismatch_warned = True
            auto_state = snap.controls.get("auto_exposure")
            auto_on = auto_state is not None and decode_toggle(
                "auto_exposure", auto_state.raw, snap.backend_name
            )
            if snap.backend_name == "V4L2" and auto_on:
                message = (
                    f"Kamera działa z ~{snap.fps:.0f} FPS, mimo żądania {requested} FPS. "
                    "Winna jest autoekspozycja w słabym świetle — wyłącz Auto ekspozycję "
                    "i ustaw Ekspozycję ręcznie (np. 200–300)."
                )
            else:
                message = (
                    f"Kamera działa z ~{snap.fps:.0f} FPS, mimo żądania {requested} FPS. "
                    "Sprawdź tryb kamery lub wybierz niższą wartość FPS."
                )
            self.camera_controls_status_var.set(message)
            self.set_status(message, "warn")

    @staticmethod
    def _camera_controls_signature_for(snap: CameraSnapshot) -> tuple:
        return (
            snap.backend_name,
            tuple(
                (key, state.raw, state.supported)
                for key, state in sorted(snap.controls.items())
            ),
        )

    @staticmethod
    def _round_camera_value(
        value: float, minimum: float, maximum: float, step: float
    ) -> float:
        value = max(minimum, min(maximum, float(value)))
        if step > 0:
            value = minimum + round((value - minimum) / step) * step
            value = max(minimum, min(maximum, value))
        return round(value, 4)

    def _apply_camera_controls_snapshot(
        self,
        controls: dict[str, CameraControlState],
        backend_name: str,
        force: bool = False,
    ) -> None:
        if not self._camera_control_widgets:
            return
        self._camera_backend_name = backend_name or ""
        self._camera_controls_snapshot = dict(controls or {})
        if not self._camera_controls_snapshot:
            self._reset_camera_controls_panel()
            self.camera_controls_status_var.set(
                "Kamera nie udostępnia danych sterowania."
            )
            return

        for spec in TOGGLE_SPECS:
            state = self._camera_controls_snapshot.get(spec.key)
            if state is not None and state.raw is not None:
                auto = decode_toggle(spec.key, state.raw, self._camera_backend_name)
                self._camera_toggle_states[spec.key] = auto
                self._camera_controls_syncing = True
                try:
                    self._camera_toggle_vars[spec.key].set(auto)
                finally:
                    self._camera_controls_syncing = False

        for key, entry in self._camera_control_widgets.items():
            spec = spec_for_backend(entry["spec"], self._camera_backend_name)
            minimum, maximum, step = spec.minimum, spec.maximum, spec.step
            state = self._camera_controls_snapshot.get(key)
            if state is not None:
                if state.minimum is not None and state.maximum is not None:
                    minimum = float(state.minimum)
                    maximum = float(state.maximum)
                if state.step is not None and state.step > 0:
                    step = float(state.step)
            if maximum <= minimum:
                maximum = minimum + max(step, 1.0)
            if state is not None and state.raw is not None:
                if state.raw < minimum:
                    minimum = float(math.floor(state.raw / 10.0) * 10)
                if state.raw > maximum:
                    maximum = float(math.ceil(state.raw / 50.0) * 50)
            if (
                minimum != entry["minimum"]
                or maximum != entry["maximum"]
                or step != entry["step"]
            ):
                entry["minimum"] = minimum
                entry["maximum"] = maximum
                entry["step"] = step
                entry["scale"].configure(from_=minimum, to=maximum)
            if state is not None and state.raw is not None and not entry["dragging"]:
                value = max(minimum, min(maximum, float(state.raw)))
                entry["value_var"].set(value)
        self._update_camera_control_states()

    def _update_camera_control_states(self) -> None:
        snapshot = self._camera_controls_snapshot
        for spec in TOGGLE_SPECS:
            state = snapshot.get(spec.key)
            supported = state is not None and state.supported is not False
            self._camera_toggle_widgets[spec.key].configure(
                state="normal" if supported else "disabled"
            )
        for key, entry in self._camera_control_widgets.items():
            spec = entry["spec"]
            state = snapshot.get(key)
            supported = state is not None and state.supported is not False
            auto_blocked = bool(
                spec.auto_key and self._camera_toggle_states.get(spec.auto_key, False)
            )
            enabled = supported and not auto_blocked
            entry["scale"].configure(state="normal" if enabled else "disabled")
            if not supported:
                entry["value"].configure(
                    text="niedostępne", style="CameraValueMuted.TLabel"
                )
                continue
            if entry["dragging"]:
                continue
            raw = state.raw if state is not None and state.raw is not None else None
            if raw is None:
                entry["value"].configure(text="—", style="CameraValueMuted.TLabel")
                continue
            text = format_control_value(key, raw, self._camera_backend_name)
            entry["value"].configure(
                text=text,
                style="CameraValueMuted.TLabel" if auto_blocked else "CameraValue.TLabel",
            )
        self.camera_read_btn.configure(
            state="normal" if snapshot else "disabled"
        )

    def _sync_camera_controls_from_process(self, snap: CameraSnapshot) -> None:
        if not getattr(self, "camera_read_btn", None):
            return
        if not snap.controls:
            if self._camera_controls_signature != ("__empty__",):
                self._camera_controls_signature = ("__empty__",)
                self._reset_camera_controls_panel()
                self.camera_controls_status_var.set(
                    "Kamera nie udostępnia danych sterowania."
                )
            return
        signature = self._camera_controls_signature_for(snap)
        if signature == self._camera_controls_signature:
            return
        first_sync = self._camera_controls_signature in (None, ("__empty__",))
        self._camera_controls_signature = signature
        self._apply_camera_controls_snapshot(snap.controls, snap.backend_name)
        if first_sync:
            self.camera_controls_status_var.set(
                f"Kamera {self._camera_index_connected} | backend: "
                f"{snap.backend_name or '—'}. Wybierz parametr i przesuń suwak."
            )

    def _sync_camera_controls_from_stream_now(self) -> None:
        stream = self.camera
        if stream is None or not hasattr(stream, "snapshot"):
            return
        try:
            snap = stream.snapshot()
        except Exception:
            return
        if snap.state != "live" or not snap.controls:
            return
        self._camera_controls_signature = self._camera_controls_signature_for(snap)
        self._apply_camera_controls_snapshot(snap.controls, snap.backend_name)

    def _on_camera_scale_moved(self, key: str, value: float) -> None:
        entry = self._camera_control_widgets.get(key)
        if entry is None or not entry["dragging"]:
            return
        rounded = self._round_camera_value(
            value, entry["minimum"], entry["maximum"], entry["step"]
        )
        entry["value"].configure(
            text=format_control_value(key, rounded, self._camera_backend_name),
            style="CameraValue.TLabel",
        )

    def _on_camera_scale_press(self, key: str) -> None:
        entry = self._camera_control_widgets.get(key)
        if entry is not None and not entry["scale"].instate(["disabled"]):
            entry["dragging"] = True

    def _on_camera_scale_release(self, key: str) -> None:
        entry = self._camera_control_widgets.get(key)
        if entry is None or not entry["dragging"]:
            return
        entry["dragging"] = False
        if entry["scale"].instate(["disabled"]):
            return
        value = self._round_camera_value(
            float(entry["scale"].get()),
            entry["minimum"],
            entry["maximum"],
            entry["step"],
        )
        entry["value_var"].set(value)
        self._apply_camera_control_value(key, value)

    def _on_camera_scale_key_release(self, key: str) -> None:
        entry = self._camera_control_widgets.get(key)
        if entry is None or entry["scale"].instate(["disabled"]):
            return
        value = self._round_camera_value(
            float(entry["scale"].get()),
            entry["minimum"],
            entry["maximum"],
            entry["step"],
        )
        self._apply_camera_control_value(key, value)

    def _apply_camera_control_value(self, key: str, value: float) -> bool:
        entry = self._camera_control_widgets.get(key)
        if entry is None:
            return False
        spec = entry["spec"]
        stream = self.camera
        if (
            stream is None
            or not hasattr(stream, "set_control")
            or self._camera_snapshot.state != "live"
        ):
            self.camera_controls_status_var.set("Kamera nie jest gotowa.")
            return False
        ok = bool(stream.set_control(key, float(value)))
        self._sync_camera_controls_from_stream_now()
        if ok:
            state = self._camera_controls_snapshot.get(key)
            if state is not None and state.raw is not None:
                shown = format_control_value(key, state.raw, self._camera_backend_name)
            else:
                shown = format_control_value(key, value, self._camera_backend_name)
            self.camera_controls_status_var.set(f"Ustawiono {spec.label}: {shown}")
            self._log_camera_control_change(spec.label, shown)
        else:
            self.camera_controls_status_var.set(
                f"Kamera nie obsługuje parametru: {spec.label}."
            )
            self.set_status(
                f"Kamera nie obsługuje parametru: {spec.label}.", "warn"
            )
        return ok

    def _on_camera_toggle_changed(self, key: str) -> None:
        if self._camera_controls_syncing:
            return
        var = self._camera_toggle_vars.get(key)
        if var is None:
            return
        spec = next((item for item in TOGGLE_SPECS if item.key == key), None)
        if spec is None:
            return
        enabled = bool(var.get())
        stream = self.camera
        ready = (
            stream is not None
            and hasattr(stream, "set_toggle")
            and self._camera_snapshot.state == "live"
        )
        if not ready:
            self._camera_controls_syncing = True
            try:
                var.set(not enabled)
            finally:
                self._camera_controls_syncing = False
            self.camera_controls_status_var.set("Kamera nie jest gotowa.")
            return
        ok = bool(stream.set_toggle(key, enabled))
        if ok:
            self._camera_toggle_states[key] = enabled
            text = "włączone" if enabled else "wyłączone"
            status_text = f"{spec.label}: {text}"
            if (
                key == "auto_exposure"
                and not enabled
                and self._camera_snapshot.backend_name == "V4L2"
            ):
                status_text = (
                    "Auto ekspozycja: wyłączona (ręczna). Ustaw Ekspozycję "
                    "ok. 200–300, aby zachować 30 FPS i rozjaśnić obraz."
                )
            self.camera_controls_status_var.set(status_text)
            self._log_camera_control_change(spec.label, text)
            self._sync_camera_controls_from_stream_now()
        else:
            self._camera_controls_syncing = True
            try:
                var.set(not enabled)
            finally:
                self._camera_controls_syncing = False
            self.camera_controls_status_var.set(
                f"Kamera nie obsługuje parametru: {spec.label}."
            )
            self.set_status(
                f"Kamera nie obsługuje parametru: {spec.label}.", "warn"
            )
            self._sync_camera_controls_from_stream_now()

    def _on_camera_read_clicked(self) -> None:
        stream = self.camera
        if (
            stream is None
            or not hasattr(stream, "refresh_controls")
            or self._camera_snapshot.state != "live"
        ):
            self.camera_controls_status_var.set("Kamera nie jest gotowa.")
            return
        if bool(stream.refresh_controls()):
            self._sync_camera_controls_from_stream_now()
            self.camera_controls_status_var.set(
                "Odczytano aktualne parametry z kamery."
            )
        else:
            self.camera_controls_status_var.set(
                "Nie udało się odczytać parametrów z kamery."
            )

    def _log_camera_control_change(self, label: str, value_text: str) -> None:
        if self.logger is None:
            return
        try:
            self.logger.log_note(
                datetime.now(),
                self.timer.elapsed(),
                f"KAMERA | {label}: {value_text}",
            )
        except Exception:
            pass

    def _on_camera_mousewheel(self, event) -> str | None:
        try:
            if str(self.notebook.select()) != str(self.tab_camera):
                return None
        except (tk.TclError, AttributeError):
            return None
        canvas = getattr(self, "camera_canvas", None)
        if canvas is None:
            return None
        num = getattr(event, "num", None)
        if num == 4:
            delta = -1
        elif num == 5:
            delta = 1
        else:
            raw_delta = getattr(event, "delta", 0)
            if not raw_delta:
                return None
            delta = -1 if raw_delta > 0 else 1
        canvas.yview_scroll(delta, "units")
        return "break"

    def _build_statusbar(self) -> None:
        status = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        status.grid(row=2, column=0, sticky="ew")
        status.columnconfigure(0, weight=1)

        self.status_label = ttk.Label(
            status,
            textvariable=self.status_var,
            foreground=TEXT,
            anchor="w",
        )
        self.status_label.grid(row=0, column=0, sticky="ew")

        self.mode_cancel_btn = ttk.Button(
            status,
            text="Anuluj zaznaczanie (Esc)",
            command=self._cancel_selection,
            image=self._icons.get("cross", 14, "#fbbf24"),
            compound="left",
        )
        self.mode_cancel_btn.grid(row=0, column=1, sticky="e", padx=(8, 0))
        self.mode_cancel_btn.grid_remove()

        ttk.Label(
            status,
            textvariable=self.file_info_var,
            style="Muted.TLabel",
        ).grid(row=0, column=2, sticky="e", padx=(12, 0))

    # ------------------------------------------------------------------
    # Synchronizacja interfejsu z profilem
    # ------------------------------------------------------------------

    def _populate_from_profile(self) -> None:
        self._sync_scales_from_profile()
        self._sync_race_controls_from_profile()
        self._sync_camera_fps_from_profile()
        self._sync_camera_resolution_from_profile()
        self.timer.min_lap_time = self.profile.timing.min_lap_time
        self.timer.first_lap_grace_time = self.profile.timing.first_lap_grace_time
        self.timer.set_objects(self.profile.objects)
        self._refresh_objects_tree()
        self._rebuild_results_tree()
        self._update_zone_info()
        self._reset_direction_lock()
        self._update_session_labels()
        self._update_action_states()
        self._draw_placeholder(*self._placeholder_state)

    def _show_startup_warning(self, message: str) -> None:
        self._startup_warning_after_id = None
        if self._closing:
            return
        messagebox.showwarning(
            "Profil sesji",
            (
                "Nie udało się wczytać zapisanego profilu. Aplikacja startuje "
                "z pustym profilem.\n\n" + message
            ),
            parent=self.root,
        )

    def _sync_scales_from_profile(self) -> None:
        values = {
            "hue_tolerance": self.profile.detection.hue_tolerance,
            "sv_margin": self.profile.detection.sv_margin,
            "min_area_pct": self.profile.detection.min_area_pct,
            "max_area_pct": self.profile.detection.max_area_pct,
            "min_lap_time": self.profile.timing.min_lap_time,
            "first_lap_grace_time": self.profile.timing.first_lap_grace_time,
        }
        self._loading_controls = True
        try:
            for key, value in values.items():
                scale, value_var, fmt, low, high, _step = self._scale_widgets[key]
                clamped = min(high, max(low, float(value)))
                scale.set(clamped)
                value_var.set(fmt(clamped))
        finally:
            self._loading_controls = False

    def _apply_setting(self, key: str, value: float) -> None:
        detection: DetectionSettings = self.profile.detection
        timing: TimingSettings = self.profile.timing

        if key == "hue_tolerance":
            detection.hue_tolerance = int(round(value))
        elif key == "sv_margin":
            detection.sv_margin = int(round(value))
        elif key == "min_area_pct":
            detection.min_area_pct = round(float(value), 3)
        elif key == "max_area_pct":
            detection.max_area_pct = round(float(value), 1)
        elif key == "min_lap_time":
            timing.min_lap_time = round(float(value), 1)
            self.timer.min_lap_time = timing.min_lap_time
        elif key == "first_lap_grace_time":
            timing.first_lap_grace_time = round(float(value), 1)
            self.timer.first_lap_grace_time = timing.first_lap_grace_time

    def _reset_settings(self) -> None:
        if self.timer.is_active or self._selection_mode is not None:
            return
        self.profile.detection = DetectionSettings()
        self.profile.timing = TimingSettings()
        self.timer.min_lap_time = self.profile.timing.min_lap_time
        self.timer.first_lap_grace_time = self.profile.timing.first_lap_grace_time
        self._sync_scales_from_profile()
        self._schedule_profile_save()
        if self._frozen:
            self._redetect_frozen()
        self.set_status("Przywrócono domyślne ustawienia wykrywania i pomiaru.", "info")

    # ------------------------------------------------------------------
    # Skanowanie i obsługa kamery
    # ------------------------------------------------------------------

    @staticmethod
    def _camera_label_for(index: int) -> str:
        index = int(index)
        name = camera_display_name(index)
        return f"Kamera {index}: {name}" if name else f"Kamera {index}"

    @staticmethod
    def _camera_index_from_label(text: str) -> int | None:
        match = re.search(r"Kamera\s+(\d+)", str(text))
        if match:
            return int(match.group(1))
        digits = "".join(ch for ch in str(text) if ch.isdigit())
        if digits:
            return int(digits)
        return None

    def _camera_index_from_ui(self) -> int:
        parsed = self._camera_index_from_label(self.camera_var.get().strip())
        if parsed is not None:
            return parsed
        return int(self.profile.camera_index)

    def _set_camera_combo_value(self, index: int) -> None:
        index = int(index)
        values = list(self.camera_combo["values"] or ())
        target = None
        for value in values:
            parsed = self._camera_index_from_label(str(value))
            if parsed == index:
                target = str(value)
                break
        if target is None:
            target = self._camera_label_for(index)
            pairs = []
            for value in values:
                parsed = self._camera_index_from_label(str(value))
                pairs.append((parsed if parsed is not None else 0, str(value)))
            pairs.append((index, target))
            pairs.sort(key=lambda item: item[0])
            values = [text for _, text in pairs]
            self.camera_combo["values"] = values
        self.camera_var.set(target)

    def _refresh_cameras_clicked(self) -> None:
        if self.timer.state == SessionState.RUNNING or self._selection_mode is not None:
            return
        self._start_camera_scan(connect_after=False)

    def _start_camera_scan(self, connect_after: bool) -> None:
        if self._closing or self._scan_in_progress:
            return
        self._startup_scan_after_id = None
        self._scan_in_progress = True
        self._scan_result = None
        self._scan_token += 1
        token = self._scan_token
        active = self._camera_index_connected if self.camera is not None else None

        def worker() -> None:
            try:
                found = enumerate_cameras(active_index=active)
            except Exception:
                found = []
            self._scan_result = {
                "token": token,
                "found": found,
                "active": active,
                "connect_after": connect_after,
            }

        threading.Thread(target=worker, name="CameraScan", daemon=True).start()
        if connect_after:
            self.set_status("Szukanie dostępnych kamer...", "info")
        self._update_action_states()
        self._scan_poll_after_id = self.root.after(80, self._poll_camera_scan)

    def _poll_camera_scan(self) -> None:
        if self._closing:
            return
        result = self._scan_result
        if result is None:
            self._scan_poll_after_id = self.root.after(80, self._poll_camera_scan)
            return
        self._scan_poll_after_id = None
        self._scan_result = None
        self._scan_in_progress = False
        if result.get("token") != self._scan_token:
            return
        self._apply_camera_scan(result)

    def _apply_camera_scan(self, result: dict) -> None:
        found = list(result.get("found") or [])
        active = result.get("active")
        connect_after = bool(result.get("connect_after"))
        current_active = self._camera_index_connected if self.camera is not None else None
        saved = int(self.profile.camera_index)

        indices = set(found)
        if active is not None:
            indices.add(int(active))
        if current_active is not None:
            indices.add(int(current_active))
        if not indices:
            indices.update({0, 1, 2, 3})
            if connect_after:
                indices.add(saved)

        if current_active is not None:
            target = int(current_active)
        elif connect_after:
            if saved in found:
                target = saved
            elif found:
                target = int(found[0])
            elif saved in indices:
                target = saved
            else:
                target = min(indices)
        else:
            wanted = self._camera_index_from_ui()
            target = wanted if wanted in indices else min(indices)

        self.camera_combo["values"] = [
            self._camera_label_for(i) for i in sorted(indices)
        ]
        self.camera_var.set(self._camera_label_for(target))
        self._update_action_states()

        if connect_after and self.camera is None and not self.timer.is_active:
            self._connect_camera(target)
        elif not found and self.camera is None:
            self.set_status(
                "Nie wykryto żadnej kamery. Wybierz indeks z listy i kliknij „Połącz”.",
                "warn",
            )

    def _on_camera_selected(self, _event=None) -> None:
        if self.timer.state == SessionState.RUNNING or self._selection_mode is not None:
            return
        index = self._camera_index_from_ui()
        if self.camera is not None and index == self._camera_index_connected:
            return
        self._connect_camera(index)

    def _toggle_camera(self) -> None:
        if self.timer.state == SessionState.RUNNING or self._selection_mode is not None:
            return
        if self.camera is not None:
            self._disconnect_camera("Kamera rozłączona.")
        else:
            self._connect_camera(self._camera_index_from_ui())

    def _connect_camera(self, index: int | None = None) -> None:
        if self.timer.state == SessionState.RUNNING:
            return
        if index is None:
            index = self._camera_index_from_ui()
        index = max(0, int(index))

        if self._selection_mode is not None:
            self._clear_selection_mode()
        self._stop_camera_worker()
        self._frozen = False
        self._frozen_frame = None
        self._display_frame = None
        self._overlay_detections = []
        self._view = None
        self._last_frame_seq = -1
        self._last_camera_state = "connecting"
        self._fps_mismatch_warned = False
        self._last_render_time = 0.0
        self._last_ui_update = 0.0
        fps = int(self.profile.camera_fps)
        width = int(self.profile.camera_width)
        height = int(self.profile.camera_height)
        self._reset_camera_controls_panel()
        self.camera_controls_status_var.set(
            f"Łączenie z kamerą {index} ({width}x{height}, {fps} FPS)..."
        )

        self.profile.camera_index = index
        self._set_camera_combo_value(index)
        self._schedule_profile_save()

        stream = CameraStream(index, width=width, height=height, fps=float(fps))
        self.camera = stream
        self._camera_index_connected = index
        self._camera_snapshot = CameraSnapshot(None, 0, "connecting", "", 0.0, 0, 0)
        stream.start()

        self._draw_placeholder("Łączenie z kamerą...", "Oczekiwanie na obraz z kamery.")
        self.camera_info_var.set(f"Kamera {index}: łączenie...")
        self._camera_info_text = ""
        self.set_status(
            f"Łączenie z kamerą {index} ({width}x{height}, {fps} FPS)...", "info"
        )
        self._update_action_states()

    def _stop_camera_worker(self) -> None:
        stream = self.camera
        self.camera = None
        self._camera_index_connected = None
        if stream is not None:
            stream.stop()

    def _disconnect_camera(self, message: str) -> None:
        keep_frozen = self._frozen and self._frozen_frame is not None
        self._stop_camera_worker()
        self._last_frame_seq = -1
        self._camera_snapshot = CameraSnapshot(None, 0, "stopped", "", 0.0, 0, 0)
        self._last_camera_state = "stopped"
        self._reset_camera_controls_panel()
        if not keep_frozen:
            self._display_frame = None
            self._overlay_detections = []
            self._view = None
            self._draw_placeholder("Kamera rozłączona", "Kliknij „Połącz”, aby wznowić podgląd.")
        self.set_status(message, "info")
        self._update_action_states()
        self._draw_overlays_if_possible()

    def _handle_camera_error(self, message: str) -> None:
        if self._countdown_active:
            self._cancel_countdown(silent=True)
        keep_frozen = self._frozen and self._frozen_frame is not None
        self._stop_camera_worker()
        self._last_frame_seq = -1
        self._camera_snapshot = CameraSnapshot(None, 0, "stopped", "", 0.0, 0, 0)
        self._last_camera_state = "stopped"
        self._reset_camera_controls_panel()
        self.camera_controls_status_var.set(
            "Brak obrazu z kamery — parametry niedostępne."
        )

        auto_paused = False
        if self.timer.state == SessionState.RUNNING:
            self.timer.pause()
            auto_paused = True
            if self.logger is not None:
                self.logger.log_note(
                    datetime.now(),
                    self.timer.elapsed(),
                    "AUTO-PAUZA - utrata obrazu z kamery",
                )

        if not keep_frozen:
            self._display_frame = None
            self._overlay_detections = []
            self._view = None
            self._draw_placeholder("Brak obrazu z kamery", message)

        if auto_paused:
            self.set_status(f"{message} Sesja została automatycznie wstrzymana.", "error")
        elif keep_frozen:
            self.set_status(
                f"{message} Pracujesz na zatrzymanym obrazie - kliknij „Wznów obraz”, aby wrócić do podglądu.",
                "error",
            )
        else:
            self.set_status(message, "error")

        self._update_session_labels()
        self._update_action_states()
        self._refresh_results_table(force=True)
        self._draw_overlays_if_possible()

    def _process_camera(self) -> None:
        stream = self.camera
        if stream is None:
            return
        snap = stream.snapshot()
        self._camera_snapshot = snap

        if snap.state == "error":
            self._handle_camera_error(snap.error or "Wystąpił błąd kamery.")
            return

        if snap.state == "connecting":
            self._last_camera_state = "connecting"
            return

        if snap.state != "live":
            return

        if self._last_camera_state != "live":
            self._last_camera_state = "live"
            if not self._frozen:
                if self.timer.state == SessionState.PAUSED:
                    self.set_status(
                        f"Kamera {self._camera_index_connected} podłączona. "
                        "Kliknij „Wznów”, aby kontynuować sesję.",
                        "ok",
                    )
                elif self.timer.state != SessionState.RUNNING:
                    self.set_status(
                        f"Kamera {self._camera_index_connected} podłączona "
                        f"({snap.width}x{snap.height}).",
                        "ok",
                    )

        self._sync_camera_controls_from_process(snap)
        self._check_camera_fps_mismatch(snap)

        if snap.seq != self._last_frame_seq:
            self._last_frame_seq = snap.seq
            if self._frozen or snap.frame is None:
                return
            self._handle_live_frame(snap.frame)

    # ------------------------------------------------------------------
    # Przetwarzanie klatek, wykrywanie i rysowanie
    # ------------------------------------------------------------------

    def _handle_live_frame(self, frame) -> None:
        self._display_frame = frame
        self._overlay_detections = self.tracker.detect(
            frame,
            self.profile.objects,
            self.profile.detection,
        )

        entries: list[ZoneEntry] = []
        zone = self.profile.zone
        if zone is not None:
            height, width = frame.shape[:2]
            positions = {
                det.object_id: (det.center[0] / float(width), det.center[1] / float(height))
                for det in self._overlay_detections
            }
            entries = self.zone_tracker.update_detailed(positions, zone)

        if self.timer.state == SessionState.RUNNING:
            if self._suppress_crossings_once:
                entries = []
                self._suppress_crossings_once = False
            race_outcome: RaceOutcome | None = None
            for entry in entries:
                object_id = entry.object_id
                if self.race_controller is not None and self.race_controller.is_finished(object_id):
                    # Autko ukończyło już dystans wyścigu - nie licz dalszych okrążeń.
                    continue
                obj = self.profile.get_object(object_id)
                car_name = obj.name if obj is not None else object_id

                was_locked = self.direction_lock.locked
                if not self.direction_lock.check(entry):
                    required = self.direction_lock.label or "ustalony kierunek"
                    detected = entry.label or "nieustalony"
                    if self.logger is not None:
                        self.logger.log_note(
                            datetime.now(),
                            self.timer.elapsed(),
                            f"POMINIĘTO - zły kierunek | AUTO: {car_name} | "
                            f"wymagany: {required} | wykryty: {detected}",
                        )
                    self.set_status(
                        f"{car_name}: pominięto przejazd w złym kierunku "
                        f"(wymagany: {required}, wykryty: {detected}).",
                        "warn",
                    )
                    self._update_direction_info()
                    self._refresh_results_table(force=True)
                    continue

                learned_now = (not was_locked) and self.direction_lock.locked
                if learned_now:
                    self._update_direction_info()
                    if self.logger is not None:
                        self.logger.log_note(
                            datetime.now(),
                            self.timer.elapsed(),
                            f"KIERUNEK WYŚCIGU | {self.direction_lock.label}",
                        )

                record = self.timer.register_crossing(object_id)
                if record is None:
                    stats = self.timer.stats.get(object_id)
                    if (
                        stats is not None
                        and not stats.laps
                        and self.timer.is_first_lap_grace_active()
                    ):
                        elapsed_now = self.timer.elapsed()
                        if self.logger is not None:
                            self.logger.log_note(
                                datetime.now(),
                                elapsed_now,
                                f"POMINIĘTO - grace period pierwszego okrążenia | AUTO: {car_name}",
                            )
                        self.set_status(
                            f"{car_name}: pominięto przejście w grace period "
                            "pierwszego okrążenia.",
                            "info",
                        )
                    continue
                if self.logger is not None:
                    self.logger.log_lap(record, car_name)
                status_text = (
                    f"{car_name}: okrążenie {record.number} - "
                    f"czas {format_time(record.lap_time)}"
                )
                if learned_now:
                    status_text += f" | kierunek: {self.direction_lock.label}"
                self.set_status(status_text, "ok")
                if self.race_controller is not None and self.race_controller.enabled:
                    race_outcome = self.race_controller.on_lap_completed(
                        self.timer, object_id
                    )
                    if race_outcome is not None:
                        self._finish_session(race_outcome=race_outcome)
                        break
                self._refresh_results_table(force=True)

        render_now = time.monotonic()
        if render_now - self._last_render_time >= 0.028:
            self._last_render_time = render_now
            self._render_display()

    def _render_display(self) -> None:
        if self._closing:
            return
        frame = self._display_frame
        if frame is None or frame.size == 0:
            if self._selection_mode is None:
                self._draw_placeholder(*self._placeholder_state)
            return

        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 20 or canvas_h < 20:
            return

        frame_h, frame_w = frame.shape[:2]
        scale = min(canvas_w / float(frame_w), canvas_h / float(frame_h))
        draw_w = max(1, min(canvas_w, int(round(frame_w * scale))))
        draw_h = max(1, min(canvas_h, int(round(frame_h * scale))))
        x0 = (canvas_w - draw_w) // 2
        y0 = (canvas_h - draw_h) // 2

        interpolation = cv2.INTER_AREA if scale < 0.99 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (draw_w, draw_h), interpolation=interpolation)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))

        self.canvas.delete("all")
        self.canvas.create_image(x0, y0, anchor="nw", image=photo, tags=("video",))
        self._photo = photo
        self._view = (x0, y0, draw_w, draw_h, frame_w, frame_h)
        self._draw_overlays()

    def _draw_placeholder(self, title: str, subtitle: str | None = None) -> None:
        self._placeholder_state = (title, subtitle)
        self._photo = None
        self._view = None
        self.canvas.delete("all")
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 20 or canvas_h < 20:
            return
        self.canvas.create_image(
            canvas_w / 2,
            canvas_h / 2 - 78,
            image=self._icons.get("flag", 62, "#7d8ea3"),
        )
        self.canvas.create_text(
            canvas_w / 2,
            canvas_h / 2 - 24,
            text=title,
            anchor="s",
            fill="#e8eef5",
            font=self._font_h2,
            justify="center",
            width=max(240, canvas_w - 60),
        )
        if subtitle:
            self.canvas.create_text(
                canvas_w / 2,
                canvas_h / 2 - 8,
                text=subtitle,
                anchor="n",
                fill="#8ea0b5",
                font=self._font_normal,
                justify="center",
                width=max(220, canvas_w - 80),
            )

    def _norm_to_canvas(self, nx: float, ny: float) -> tuple[float, float]:
        assert self._view is not None
        x0, y0, draw_w, draw_h, _, _ = self._view
        return x0 + nx * draw_w, y0 + ny * draw_h

    def _px_to_canvas(self, px: float, py: float) -> tuple[float, float]:
        assert self._view is not None
        x0, y0, draw_w, draw_h, frame_w, frame_h = self._view
        return (
            x0 + (px / float(frame_w)) * draw_w,
            y0 + (py / float(frame_h)) * draw_h,
        )

    def _draw_label(
        self,
        x: float,
        y: float,
        text: str,
        fg: str,
        bg: str,
        outline: str,
        font: tkfont.Font,
    ) -> float:
        """Rysuje etykietę na canvasie i zwraca jej szerokość."""
        width = font.measure(text) + 12
        height = font.metrics("linespace") + 4
        x = float(x)
        y = float(y)
        if self._view is not None:
            x0, y0, draw_w, _, _, _ = self._view
            x = min(max(x, x0 + 2), max(x0 + 2, x0 + draw_w - width - 2))
            y = max(y, y0 + 2)
        self.canvas.create_rectangle(
            x,
            y,
            x + width,
            y + height,
            fill=bg,
            outline=outline,
            width=1,
            tags=("overlay",),
        )
        self.canvas.create_text(
            x + 6,
            y + 2,
            anchor="nw",
            text=text,
            fill=fg,
            font=font,
            tags=("overlay",),
        )
        return width

    def _draw_overlays(self) -> None:
        if self._view is None:
            return
        self.canvas.delete("overlay")
        x0, y0, draw_w, draw_h, _frame_w, _frame_h = self._view

        # 1. Obszar aktywacji
        if self.profile.zone is not None:
            zone = self.profile.zone.normalized()
            zx1, zy1 = self._norm_to_canvas(zone.x1, zone.y1)
            zx2, zy2 = self._norm_to_canvas(zone.x2, zone.y2)
            self.canvas.create_rectangle(
                zx1,
                zy1,
                zx2,
                zy2,
                outline="#22d3ee",
                width=2,
                dash=(7, 4),
                fill="#22d3ee",
                stipple="gray12",
                tags=("overlay", "zone"),
            )
            label = "START / META"
            label_height = self._overlay_font.metrics("linespace") + 4
            label_y = zy1 - label_height - 3
            if label_y < y0 + 2:
                label_y = min(zy1 + 3, zy2 - label_height - 2)
            self._draw_label(
                zx1,
                label_y,
                label,
                "#a5f3fc",
                "#0b1f29",
                "#22d3ee",
                self._overlay_font,
            )

        # 2. Wykryte autka
        for det in self._overlay_detections:
            bx, by, bw, bh = det.bbox
            cx1, cy1 = self._px_to_canvas(bx, by)
            cx2, cy2 = self._px_to_canvas(bx + bw, by + bh)
            color_hex = _display_color_hex(det.rgb)
            self.canvas.create_rectangle(
                cx1,
                cy1,
                cx2,
                cy2,
                outline=color_hex,
                width=2,
                tags=("overlay", "detection"),
            )
            center_x, center_y = self._px_to_canvas(det.center[0], det.center[1])
            self.canvas.create_oval(
                center_x - 3,
                center_y - 3,
                center_x + 3,
                center_y + 3,
                fill=color_hex,
                outline="#0b0f16",
                tags=("overlay", "detection"),
            )
            label_height = self._overlay_font.metrics("linespace") + 4
            label_y = cy1 - label_height - 3
            if label_y < y0 + 2:
                label_y = min(cy1 + 3, max(y0 + 2, cy2 - label_height - 3))
            self._draw_label(
                cx1,
                label_y,
                det.name,
                "#f8fafc",
                "#0f172a",
                color_hex,
                self._overlay_font,
            )

        # 3. Odznaka zatrzymanego obrazu
        if self._frozen:
            self._draw_label(
                x0 + 8,
                y0 + 8,
                "OBRAZ ZATRZYMANY",
                "#fef9c3",
                "#713f12",
                "#facc15",
                self._overlay_badge_font,
            )

        # 4. Baner aktywnego zaznaczania
        if self._selection_mode is not None:
            if self._selection_mode[0] == "zone":
                banner = "Zaznacz strefę start/meta: przeciągnij prostokąt (Esc = anuluj)"
            else:
                obj = self.profile.get_object(self._selection_mode[1])
                obj_name = obj.name if obj is not None else "autko"
                banner = f"Zaznacz naklekkę autka „{obj_name}” (Esc = anuluj)"
            banner_font = self._overlay_badge_font
            banner_width = banner_font.measure(banner) + 18
            banner_height = banner_font.metrics("linespace") + 8
            banner_x = x0 + max(4, (draw_w - banner_width) // 2)
            banner_y = y0 + 8 + (32 if self._frozen else 0)
            self.canvas.create_rectangle(
                banner_x,
                banner_y,
                banner_x + banner_width,
                banner_y + banner_height,
                fill="#78350f",
                outline="#fbbf24",
                width=1,
                tags=("overlay", "banner"),
            )
            self.canvas.create_text(
                banner_x + 9,
                banner_y + 4,
                anchor="nw",
                text=banner,
                fill="#fef3c7",
                font=banner_font,
                tags=("overlay", "banner"),
            )

        # 5. Nakładka startera: odliczanie 5-4-3-2-1 oraz chwilowy napis START
        countdown_text = ""
        countdown_color = "#fbbf24"
        if self._countdown_active:
            if self._countdown_step > 0:
                countdown_text = str(self._countdown_step)
            else:
                countdown_text = "START"
                countdown_color = "#4ade80"
        elif self._start_flash_until and time.monotonic() < self._start_flash_until:
            countdown_text = "START"
            countdown_color = "#4ade80"

        if countdown_text:
            center_x = x0 + draw_w / 2.0
            center_y = y0 + draw_h / 2.0
            box_width = max(170, self._countdown_font.measure(countdown_text) + 80)
            box_height = self._countdown_font.metrics("linespace") + 36
            self.canvas.create_rectangle(
                center_x - box_width / 2.0,
                center_y - box_height / 2.0,
                center_x + box_width / 2.0,
                center_y + box_height / 2.0,
                fill="#0b1220",
                outline=countdown_color,
                width=4,
                tags=("overlay", "countdown"),
            )
            self.canvas.create_text(
                center_x,
                center_y,
                text=countdown_text,
                fill=countdown_color,
                font=self._countdown_font,
                anchor="center",
                tags=("overlay", "countdown"),
            )

        # 6. Prostokąt aktualnie przeciągany myszką
        if (
            self._selection_mode is not None
            and self._drag_start_px is not None
            and self._drag_current_px is not None
        ):
            sx, sy = self._px_to_canvas(*self._drag_start_px)
            ex, ey = self._px_to_canvas(*self._drag_current_px)
            self.canvas.create_rectangle(
                sx,
                sy,
                ex,
                ey,
                outline="#fbbf24",
                width=2,
                dash=(4, 2),
                fill="#fbbf24",
                stipple="gray25",
                tags=("overlay", "drag"),
            )

    def _draw_overlays_if_possible(self) -> None:
        if self._view is not None:
            self._draw_overlays()

    def _on_canvas_configure(self, event) -> None:
        size = (int(event.width), int(event.height))
        if size == self._canvas_size:
            return
        self._canvas_size = size
        if self._closing:
            return
        if self._display_frame is not None:
            self._render_display()
        else:
            self._draw_placeholder(*self._placeholder_state)

    def _update_camera_info(self) -> None:
        if self.camera is None:
            text = "Kamera: nie podłączono"
        else:
            snap = self._camera_snapshot
            idx = self._camera_index_connected
            if snap.state == "live":
                fps_text = f"{snap.fps:.1f} FPS" if snap.fps > 0 else "-- FPS"
                text = f"Kamera {idx}  |  {snap.width}x{snap.height}  |  {fps_text}"
            elif snap.state == "connecting":
                backend = f" ({snap.backend_name})" if snap.backend_name else ""
                text = f"Kamera {idx}: łączenie{backend}..."
            else:
                text = f"Kamera {idx}: brak obrazu"
        if self._frozen:
            text += "  |  OBRAZ ZATRZYMANY"
        if text != self._camera_info_text:
            self._camera_info_text = text
            self.camera_info_var.set(text)
        if hasattr(self, "camera_diag_var"):
            if self.camera is None:
                diag = "Diagnostyka: kamera niepodłączona."
            else:
                diag = format_stream_diagnostics(
                    self._camera_snapshot, self.profile.camera_fps
                )
            if self.camera_diag_var.get() != diag:
                self.camera_diag_var.set(diag)

    # ------------------------------------------------------------------
    # Zaznaczanie na podglądzie
    # ------------------------------------------------------------------

    def _has_camera_image(self) -> bool:
        return self._display_frame is not None

    def _set_frozen(self, frozen: bool) -> None:
        if frozen:
            if self._display_frame is None:
                return
            self._frozen_frame = self._display_frame.copy()
            self._frozen = True
        else:
            self._frozen = False
            self._frozen_frame = None
            snap = self._camera_snapshot
            camera_live = (
                self.camera is not None
                and snap.state == "live"
                and snap.frame is not None
            )
            if not camera_live:
                self._display_frame = None
                self._overlay_detections = []
                self._view = None
                self._draw_placeholder(
                    "Brak obrazu z kamery",
                    "Połącz kamerę, aby zobaczyć podgląd.",
                )
        self._update_action_states()
        self._draw_overlays_if_possible()

    def _redetect_frozen(self) -> None:
        if not self._frozen or self._frozen_frame is None:
            return
        self._display_frame = self._frozen_frame
        self._overlay_detections = self.tracker.detect(
            self._frozen_frame,
            self.profile.objects,
            self.profile.detection,
        )
        self._render_display()

    def _toggle_freeze(self) -> None:
        if self.timer.is_active or self._selection_mode is not None:
            return
        if not self._frozen:
            if self._display_frame is None:
                return
            self._set_frozen(True)
            self.set_status(
                "Obraz zatrzymany. Możesz zaznaczyć strefę lub dodać kolor autka.",
                "info",
            )
        else:
            self._set_frozen(False)
            self.set_status("Powrót do podglądu na żywo.", "info")

    def _enter_selection_mode(self, mode: tuple, status_text: str) -> bool:
        if not self._has_camera_image():
            messagebox.showinfo(
                "Brak obrazu",
                "Najpierw podłącz kamerę i doczekaj się obrazu na podglądzie.",
                parent=self.root,
            )
            return False
        if not self._frozen:
            self._set_frozen(True)
        self._selection_mode = mode
        self._drag_start_px = None
        self._drag_current_px = None
        self.canvas.configure(cursor="crosshair")
        self.set_status(status_text, "info")
        self._update_action_states()
        self._draw_overlays()
        return True

    def _clear_selection_mode(self) -> None:
        if self._selection_mode is None and self._drag_start_px is None:
            return
        self._selection_mode = None
        self._drag_start_px = None
        self._drag_current_px = None
        try:
            self.canvas.configure(cursor="")
        except tk.TclError:
            pass
        self._update_action_states()
        self._draw_overlays_if_possible()

    def _cancel_selection(self) -> None:
        if self._selection_mode is None:
            return
        mode = self._selection_mode
        self._clear_selection_mode()
        if mode[0] == "sample":
            obj = self.profile.get_object(mode[1])
            if obj is not None and not obj.colors:
                self.set_status(
                    f"Anulowano zaznaczanie. Autko „{obj.name}” czeka na kolor - "
                    "wybierz je na liście i kliknij „Dodaj kolor”.",
                    "warn",
                )
            else:
                self.set_status("Anulowano zaznaczanie koloru.", "info")
        else:
            self.set_status("Anulowano zaznaczanie strefy.", "info")

    def _on_escape(self, _event=None) -> None:
        if self._countdown_active:
            self._cancel_countdown()
            return
        self._cancel_selection()

    def _on_canvas_right_click(self, _event=None) -> None:
        self._cancel_selection()

    def _start_zone_selection(self) -> None:
        if self.timer.is_active or self._selection_mode is not None:
            return
        self._enter_selection_mode(
            ("zone",),
            "Zaznacz strefę start/meta: przeciągnij prostokąt na podglądzie (Esc anuluje).",
        )

    def _start_sample_selection(self, object_id: str) -> None:
        if self.timer.is_active or self._selection_mode is not None:
            return
        obj = self.profile.get_object(object_id)
        if obj is None:
            return
        self._enter_selection_mode(
            ("sample", object_id),
            f"Zaznacz kolorową naklejkę autka „{obj.name}”: "
            "przeciągnij prostokąt na podglądzie (Esc anuluje).",
        )

    def _remove_zone(self) -> None:
        if self.timer.is_active or self._selection_mode is not None:
            return
        if self.profile.zone is None:
            return
        self.profile.zone = None
        self.zone_tracker.reset()
        self._reset_direction_lock()
        self._update_zone_info()
        self._schedule_profile_save()
        self._update_action_states()
        self._draw_overlays_if_possible()
        self.set_status("Usunięto obszar aktywacji.", "info")

    def _update_zone_info(self) -> None:
        zone = self.profile.zone
        if zone is None:
            self.zone_info_var.set("Obszar aktywny: nie zaznaczono")
            return
        zone = zone.normalized()
        self.zone_info_var.set(
            f"Obszar aktywny: x {zone.x1 * 100:.1f}%-{zone.x2 * 100:.1f}%  |  "
            f"y {zone.y1 * 100:.1f}%-{zone.y2 * 100:.1f}%"
        )

    def _canvas_to_frame_px(
        self,
        cx: float,
        cy: float,
        allow_clamp: bool = False,
    ) -> tuple[float, float] | None:
        if self._view is None:
            return None
        x0, y0, draw_w, draw_h, frame_w, frame_h = self._view
        if allow_clamp:
            cx = min(max(cx, x0), x0 + draw_w)
            cy = min(max(cy, y0), y0 + draw_h)
        elif not (x0 <= cx <= x0 + draw_w and y0 <= cy <= y0 + draw_h):
            return None
        fx = (cx - x0) * frame_w / max(1, draw_w)
        fy = (cy - y0) * frame_h / max(1, draw_h)
        return fx, fy

    def _on_canvas_press(self, event) -> None:
        if self._selection_mode is None or self._display_frame is None:
            return
        point = self._canvas_to_frame_px(event.x, event.y, allow_clamp=False)
        if point is None:
            return
        self._drag_start_px = point
        self._drag_current_px = point
        self._draw_overlays()

    def _on_canvas_drag(self, event) -> None:
        if (
            self._selection_mode is None
            or self._drag_start_px is None
            or self._view is None
        ):
            return
        point = self._canvas_to_frame_px(event.x, event.y, allow_clamp=True)
        if point is None:
            return
        self._drag_current_px = point
        self._draw_overlays()

    def _on_canvas_release(self, event) -> None:
        if (
            self._selection_mode is None
            or self._drag_start_px is None
            or self._display_frame is None
        ):
            return
        point = self._canvas_to_frame_px(event.x, event.y, allow_clamp=True)
        if point is None:
            point = self._drag_current_px or self._drag_start_px
        start = self._drag_start_px
        end = point
        self._drag_start_px = None
        self._drag_current_px = None

        x1, x2 = sorted((start[0], end[0]))
        y1, y2 = sorted((start[1], end[1]))

        if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
            self.set_status(
                "Zaznaczenie jest zbyt małe. Przeciągnij większy prostokąt (Esc anuluje).",
                "warn",
            )
            self._draw_overlays()
            return

        mode = self._selection_mode
        if mode[0] == "zone":
            self._finalize_zone(x1, y1, x2, y2)
        elif mode[0] == "sample":
            self._finalize_sample(mode[1], x1, y1, x2, y2)

    def _finalize_zone(self, x1: float, y1: float, x2: float, y2: float) -> None:
        frame = self._display_frame
        if frame is None:
            self._clear_selection_mode()
            return
        frame_h, frame_w = frame.shape[:2]
        zone = ActivationZone(
            x1 / float(frame_w),
            y1 / float(frame_h),
            x2 / float(frame_w),
            y2 / float(frame_h),
        ).normalized()
        if zone.width < 0.005 or zone.height < 0.005:
            self.set_status(
                "Obszar aktywacji jest zbyt mały. Zaznacz większy prostokąt (Esc anuluje).",
                "warn",
            )
            self._draw_overlays()
            return

        self.profile.zone = zone
        self.zone_tracker.reset()
        self._reset_direction_lock()
        self._clear_selection_mode()
        self._update_zone_info()
        self._schedule_profile_save()
        self.set_status(
            "Zapisano obszar aktywacji. Możesz zaznaczyć autka albo wrócić do podglądu.",
            "ok",
        )
        self._update_action_states()
        self._draw_overlays_if_possible()

    def _finalize_sample(
        self,
        object_id: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> None:
        frame = self._display_frame
        obj = self.profile.get_object(object_id)
        if frame is None or obj is None:
            self._clear_selection_mode()
            return

        frame_h, frame_w = frame.shape[:2]
        ix1 = max(0, min(frame_w - 1, int(math.floor(x1))))
        iy1 = max(0, min(frame_h - 1, int(math.floor(y1))))
        ix2 = max(ix1 + 1, min(frame_w, int(math.ceil(x2))))
        iy2 = max(iy1 + 1, min(frame_h, int(math.ceil(y2))))
        roi = frame[iy1:iy2, ix1:ix2]

        try:
            sample: ColorSample = build_color_sample(roi, name="kolor")
        except ValueError as exc:
            messagebox.showwarning(
                "Nieprawidłowa próbka koloru",
                str(exc),
                parent=self.root,
            )
            self.set_status(
                "Próbka odrzucona. Zaznacz ponownie samą kolorową naklejkę (Esc anuluje).",
                "warn",
            )
            self._draw_overlays()
            return

        base_name = suggest_color_name(sample.hue_center)
        existing = {color.name.casefold() for color in obj.colors}
        color_name = base_name
        suffix = 2
        while color_name.casefold() in existing:
            color_name = f"{base_name} {suffix}"
            suffix += 1
        sample.name = color_name
        obj.colors.append(sample)

        self.tracker.reset()
        self._clear_selection_mode()
        self._redetect_frozen()
        self._refresh_objects_tree(select=f"obj:{obj.id}")
        self._schedule_profile_save()
        self.set_status(
            f"Dodano kolor „{color_name}” do autka „{obj.name}”. "
            "Możesz dodać kolejny kolor lub wrócić do podglądu.",
            "ok",
        )
        self._update_action_states()

    # ------------------------------------------------------------------
    # Autka i kolory
    # ------------------------------------------------------------------

    def _selected_object_id(self) -> tuple[str | None, int | None]:
        selection = self.objects_tree.selection()
        if not selection:
            return None, None
        iid = selection[0]
        parts = iid.split(":")
        if len(parts) < 2:
            return None, None
        kind, object_id = parts[0], parts[1]
        if kind == "obj":
            return object_id, None
        if kind == "col":
            try:
                color_index = int(parts[2])
            except (IndexError, ValueError):
                color_index = None
            return object_id, color_index
        return None, None

    def _on_object_selection_changed(self, _event=None) -> None:
        self._update_action_states()

    def _refresh_objects_tree(self, select: str | None = None) -> None:
        if select is None:
            current = self.objects_tree.selection()
            select = current[0] if current else None

        for iid in self.objects_tree.get_children():
            self.objects_tree.delete(iid)
        for obj in self.profile.objects:
            parent_iid = f"obj:{obj.id}"
            if obj.colors:
                color_names = ", ".join(color.name for color in obj.colors)
                count = len(obj.colors)
                summary = (
                    f"{count} {_plural_pl(count, 'kolor', 'kolory', 'kolorów')}: "
                    f"{color_names}"
                )
            else:
                summary = "brak kolorów - użyj „Dodaj kolor”"
            self.objects_tree.insert(
                "",
                "end",
                iid=parent_iid,
                text=obj.name,
                values=(summary,),
                open=True,
                tags=("car",),
            )
            for index, sample in enumerate(obj.colors):
                child_iid = f"col:{obj.id}:{index}"
                details = (
                    f"RGB {sample.rgb[0]}, {sample.rgb[1]}, {sample.rgb[2]}  |  "
                    f"H={sample.hue_center:.0f}"
                )
                self.objects_tree.insert(
                    parent_iid,
                    "end",
                    iid=child_iid,
                    text=sample.name,
                    values=(details,),
                    tags=("sample",),
                )

        if select:
            candidates = [select]
            parts = select.split(":")
            if len(parts) >= 2 and parts[0] == "col":
                candidates.append(f"obj:{parts[1]}")
            for iid in candidates:
                if self.objects_tree.exists(iid):
                    self.objects_tree.selection_set(iid)
                    self.objects_tree.see(iid)
                    break
        self._update_action_states()

    def _next_object_name(self) -> str:
        used = {obj.name.casefold() for obj in self.profile.objects}
        number = 1
        while f"auto {number}" in used:
            number += 1
        return f"Auto {number}"

    def _object_name_taken(self, name: str, exclude_id: str | None = None) -> bool:
        folded = name.casefold()
        return any(
            obj.name.casefold() == folded and obj.id != exclude_id
            for obj in self.profile.objects
        )

    def _add_object(self) -> None:
        if self.timer.is_active or self._selection_mode is not None:
            return
        if not self._has_camera_image():
            messagebox.showinfo(
                "Brak obrazu",
                "Najpierw podłącz kamerę i doczekaj się obrazu na podglądzie.",
                parent=self.root,
            )
            return

        raw_name = simpledialog.askstring(
            "Nowe autko",
            "Podaj nazwę autka:",
            initialvalue=self._next_object_name(),
            parent=self.root,
        )
        if raw_name is None:
            return
        name = raw_name.strip()
        if not name:
            messagebox.showwarning("Nazwa autka", "Nazwa nie może być pusta.", parent=self.root)
            return
        if self._object_name_taken(name):
            messagebox.showwarning(
                "Nazwa autka",
                f"Autko o nazwie „{name}” już istnieje. Wybierz inną nazwę.",
                parent=self.root,
            )
            return

        obj = TrackedObject(name=name)
        self.race_controller = None
        self.profile.objects.append(obj)
        self.tracker.reset()
        self.timer.set_objects(self.profile.objects)
        self._refresh_objects_tree(select=f"obj:{obj.id}")
        self._rebuild_results_tree()
        self._schedule_profile_save()
        self._update_action_states()
        self._start_sample_selection(obj.id)

    def _add_color(self) -> None:
        if self.timer.is_active or self._selection_mode is not None:
            return
        object_id, _ = self._selected_object_id()
        if object_id is None:
            messagebox.showinfo(
                "Dodaj kolor",
                "Najpierw zaznacz autko na liście.",
                parent=self.root,
            )
            return
        self._start_sample_selection(object_id)

    def _rename_selected(self) -> None:
        if self.timer.is_active or self._selection_mode is not None:
            return
        object_id, _ = self._selected_object_id()
        if object_id is None:
            return
        obj = self.profile.get_object(object_id)
        if obj is None:
            return

        raw_name = simpledialog.askstring(
            "Zmień nazwę",
            "Nowa nazwa autka:",
            initialvalue=obj.name,
            parent=self.root,
        )
        if raw_name is None:
            return
        new_name = raw_name.strip()
        if not new_name:
            messagebox.showwarning("Nazwa autka", "Nazwa nie może być pusta.", parent=self.root)
            return
        if self._object_name_taken(new_name, exclude_id=obj.id):
            messagebox.showwarning(
                "Nazwa autka",
                f"Autko o nazwie „{new_name}” już istnieje.",
                parent=self.root,
            )
            return

        obj.name = new_name
        self.race_controller = None
        self.timer.set_objects(self.profile.objects)
        self._refresh_objects_tree(select=f"obj:{obj.id}")
        self._rebuild_results_tree()
        self._schedule_profile_save()
        if self._frozen:
            self._redetect_frozen()
        self.set_status(f"Zmieniono nazwę autka na „{new_name}”.", "info")

    def _remove_selected(self) -> None:
        if self.timer.is_active or self._selection_mode is not None:
            return
        object_id, color_index = self._selected_object_id()
        if object_id is None:
            return
        obj = self.profile.get_object(object_id)
        if obj is None:
            return

        if color_index is not None and not (0 <= color_index < len(obj.colors)):
            self._refresh_objects_tree(select=f"obj:{obj.id}")
            return

        object_kept = True
        if color_index is not None:
            sample = obj.colors[color_index]
            if len(obj.colors) == 1:
                if not messagebox.askyesno(
                    "Usuń autko",
                    f"„{sample.name}” to ostatni kolor autka „{obj.name}”.\n"
                    "Usunąć całe autko?",
                    parent=self.root,
                ):
                    return
                self.profile.objects = [o for o in self.profile.objects if o.id != obj.id]
                self.zone_tracker.forget(obj.id)
                message = f"Usunięto autko „{obj.name}”."
                object_kept = False
            else:
                if not messagebox.askyesno(
                    "Usuń kolor",
                    f"Usunąć kolor „{sample.name}” z autka „{obj.name}”?",
                    parent=self.root,
                ):
                    return
                del obj.colors[color_index]
                message = f"Usunięto kolor „{sample.name}” z autka „{obj.name}”."
        else:
            if not messagebox.askyesno(
                "Usuń autko",
                f"Usunąć autko „{obj.name}” wraz z jego kolorami?",
                parent=self.root,
            ):
                return
            self.profile.objects = [o for o in self.profile.objects if o.id != obj.id]
            self.zone_tracker.forget(obj.id)
            message = f"Usunięto autko „{obj.name}”."
            object_kept = False

        self.race_controller = None
        self.tracker.reset()
        self.timer.set_objects(self.profile.objects)
        self._refresh_objects_tree(select=f"obj:{obj.id}" if object_kept else None)
        self._rebuild_results_tree()
        self._schedule_profile_save()
        self._update_action_states()
        if self._frozen:
            self._redetect_frozen()
        else:
            self._draw_overlays_if_possible()
        self.set_status(message, "info")

    # ------------------------------------------------------------------
    # Sesja i pomiar czasu
    # ------------------------------------------------------------------

    def _start_session(self) -> None:
        if self.timer.is_active or self._countdown_active:
            return
        if self._selection_mode is not None:
            self._clear_selection_mode()

        snap = self._camera_snapshot
        if self.camera is None or snap.state != "live" or snap.frame is None:
            messagebox.showwarning(
                "Brak obrazu z kamery",
                "Najpierw podłącz kamerę i doczekaj się obrazu na podglądzie.",
                parent=self.root,
            )
            return
        if self.profile.zone is None:
            messagebox.showwarning(
                "Brak obszaru aktywacji",
                "Zaznacz obszar start/meta w zakładce „Strefa start/meta”.",
                parent=self.root,
            )
            return
        if not self.profile.objects:
            messagebox.showwarning(
                "Brak autek",
                "Dodaj przynajmniej jedno autko i jego kolor w zakładce „Autka i kolory”.",
                parent=self.root,
            )
            return
        for obj in self.profile.objects:
            if not obj.colors:
                messagebox.showwarning(
                    "Brak koloru autka",
                    f"Autko „{obj.name}” nie ma zdefiniowanego koloru.\n"
                    "Dodaj kolor albo usuń autko przed rozpoczęciem sesji.",
                    parent=self.root,
                )
                return

        if self._frozen:
            self._set_frozen(False)

        race_settings = self.profile.race.normalized()
        self.profile.race = race_settings
        self._reset_direction_lock()
        if race_settings.starter_enabled:
            self._begin_countdown()
        else:
            self._begin_timed_session(used_starter=False)

    def _begin_countdown(self) -> None:
        """Rozpoczyna odliczanie 5, 4, 3, 2, 1, START (dźwięk + nakładka)."""
        self._cancel_after_callback("_countdown_after_id")
        self._countdown_active = True
        self._countdown_step = 5
        self._start_flash_until = 0.0
        self._play_starter_tone(COUNTDOWN_TONE_HZ, COUNTDOWN_TONE_MS)
        self.set_status(
            "Start za 5... (przycisk „Anuluj start” przerywa odliczanie).",
            "info",
        )
        self._update_session_labels()
        self._update_action_states()
        self._refresh_results_table(force=True)
        self._draw_overlays_if_possible()
        self._countdown_after_id = self.root.after(
            COUNTDOWN_STEP_MS, self._countdown_tick
        )

    def _countdown_tick(self) -> None:
        self._countdown_after_id = None
        if not self._countdown_active or self._closing:
            return
        self._countdown_step -= 1
        if self._countdown_step >= 1:
            self._play_starter_tone(COUNTDOWN_TONE_HZ, COUNTDOWN_TONE_MS)
            self.set_status(
                f"Start za {self._countdown_step}... "
                "(przycisk „Anuluj start” przerywa odliczanie).",
                "info",
            )
            self._update_session_labels()
            self._draw_overlays_if_possible()
            self._countdown_after_id = self.root.after(
                COUNTDOWN_STEP_MS, self._countdown_tick
            )
            return

        # START - od tego momentu działa zegar pomiaru.
        self._countdown_active = False
        self._countdown_step = 0
        self._start_flash_until = time.monotonic() + START_FLASH_SECONDS
        self._play_starter_tone(START_TONE_HZ, START_TONE_MS)
        self._draw_overlays_if_possible()
        self._begin_timed_session(used_starter=True)
        if not self.timer.is_active:
            self._start_flash_until = 0.0
            self._draw_overlays_if_possible()
            self.set_status(
                "Nie udało się rozpocząć sesji - sprawdź kamerę i katalog zapisu.",
                "error",
            )
        self._update_session_labels()
        self._update_action_states()

    def _cancel_countdown(self, silent: bool = False) -> None:
        if not self._countdown_active and self._countdown_after_id is None:
            return
        self._countdown_active = False
        self._countdown_step = 0
        self._cancel_after_callback("_countdown_after_id")
        self._start_flash_until = 0.0
        self._draw_overlays_if_possible()
        self._update_session_labels()
        self._update_action_states()
        self._refresh_results_table(force=True)
        if not silent:
            self.set_status(
                "Odliczanie anulowane. Możesz poprawić ustawienia i rozpocząć ponownie.",
                "info",
            )

    def _play_starter_tone(self, frequency: int, duration_ms: int) -> None:
        try:
            played = self.sound.play(frequency, duration_ms)
        except Exception:
            played = False
        if not played:
            try:
                self.root.bell()
            except tk.TclError:
                pass

    def _begin_timed_session(self, used_starter: bool = False) -> None:
        """Tworzy raport i rozpoczyna właściwy pomiar czasu."""
        snap = self._camera_snapshot
        if self.camera is None or snap.state != "live" or snap.frame is None:
            messagebox.showwarning(
                "Brak obrazu z kamery",
                "Nie można rozpocząć sesji bez obrazu z kamery. Podłącz kamerę.",
                parent=self.root,
            )
            return

        race_settings = self.profile.race.normalized()
        self.profile.race = race_settings
        self.timer.set_objects(self.profile.objects)
        self.timer.min_lap_time = self.profile.timing.min_lap_time
        self.timer.first_lap_grace_time = self.profile.timing.first_lap_grace_time
        self.zone_tracker.reset()
        self._reset_direction_lock()
        self._suppress_crossings_once = True

        started_wall = datetime.now()
        log_path = create_session_log_path(self.output_dir, started_wall)
        try:
            logger = SessionLogger(
                log_path,
                self.profile,
                self.profile_path,
                self.profile.camera_index,
                started_wall,
            )
        except StorageError as exc:
            messagebox.showerror("Nie można zapisać sesji", str(exc), parent=self.root)
            return

        self.race_controller = (
            RaceController(self.profile.objects, race_settings)
            if race_settings.enabled
            else None
        )
        self.timer.start(started_wall)
        logger.log_note(started_wall, 0.0, "START SESJI")
        if used_starter:
            logger.log_note(started_wall, 0.0, "STARTER | 5-4-3-2-1 | START")
        if self.race_controller is not None:
            mode_label = RACE_MODE_LABELS.get(race_settings.mode, race_settings.mode)
            logger.log_note(
                started_wall,
                0.0,
                f"WYŚCIG | {race_settings.laps} okr. | tryb: {mode_label}",
            )
        self.logger = logger
        self._last_log_path = log_path
        self._set_file_info(log_path)

        self._rebuild_results_tree()
        self._update_session_labels()
        self._update_action_states()
        self._save_profile_now()
        prefix = "START! " if used_starter else ""
        if self.race_controller is not None:
            mode_label = RACE_MODE_LABELS.get(race_settings.mode, race_settings.mode)
            self.set_status(
                f"{prefix}Wyścig rozpoczęty ({race_settings.laps} okr., {mode_label}). "
                f"Raport: {log_path.name}",
                "ok",
            )
        else:
            self.set_status(
                f"{prefix}Sesja rozpoczęta. Raport: {log_path.name}",
                "ok",
            )

    def _toggle_pause(self) -> None:
        if self._countdown_active:
            return
        if self.timer.state == SessionState.RUNNING:
            self.timer.pause()
            if self.logger is not None:
                self.logger.log_note(datetime.now(), self.timer.elapsed(), "PAUZA")
            self.set_status("Sesja wstrzymana.", "info")
        elif self.timer.state == SessionState.PAUSED:
            snap = self._camera_snapshot
            if self.camera is None or snap.state != "live" or snap.frame is None:
                messagebox.showwarning(
                    "Brak obrazu z kamery",
                    "Nie można wznowić sesji bez obrazu z kamery. Podłącz kamerę.",
                    parent=self.root,
                )
                return
            self.timer.resume()
            if self.logger is not None:
                self.logger.log_note(datetime.now(), self.timer.elapsed(), "WZNOWIENIE")
            self.set_status("Sesja wznowiona.", "ok")
        else:
            return

        self._update_session_labels()
        self._update_action_states()
        self._refresh_results_table(force=True)

    def _stop_session(self) -> None:
        if self._countdown_active:
            self._cancel_countdown()
            return
        if not self.timer.is_active:
            return
        race_active = self.race_controller is not None and self.race_controller.enabled
        question = (
            "Zakończyć bieżący wyścig i zapisać raport z podsumowaniem?"
            if race_active
            else "Zakończyć bieżącą sesję i zapisać raport z podsumowaniem?"
        )
        if not messagebox.askyesno(
            "Zakończenie wyścigu" if race_active else "Zakończenie sesji",
            question,
            parent=self.root,
        ):
            return
        self._finish_session()

    def _finish_session(self, race_outcome: RaceOutcome | None = None) -> None:
        if not self.timer.is_active:
            return
        end_wall = datetime.now()
        total = self.timer.stop(end_wall)
        self._suppress_crossings_once = False

        outcome = race_outcome
        if (
            outcome is None
            and self.race_controller is not None
            and self.race_controller.enabled
        ):
            outcome = self.race_controller.outcome or self.race_controller.finish_manually(
                self.timer
            )
            self.race_controller.outcome = outcome

        if self.logger is not None:
            self.logger.log_note(
                end_wall,
                total,
                f"ZAKOŃCZENIE SESJI | Czas sesji: {format_time(total)}",
            )
            if outcome is not None:
                kind = "automatyczny" if outcome.auto else "ręczny"
                self.logger.log_note(
                    end_wall,
                    total,
                    f"KONIEC WYŚCIGU ({kind}) | {outcome.message}",
                )
            self.logger.write_summary(self.timer, end_wall, race_outcome=outcome)
            self.logger.close()
            self.logger = None

        self._update_session_labels()
        self._update_action_states()
        self._refresh_results_table(force=True)
        if outcome is not None:
            kind = "ok" if outcome.completed else "warn"
            if self._last_log_path is not None:
                self._set_file_info(self._last_log_path)
                self.set_status(
                    f"{outcome.message} Raport: {self._last_log_path.name}",
                    kind,
                )
            else:
                self.set_status(outcome.message, kind)
        elif self._last_log_path is not None:
            self._set_file_info(self._last_log_path)
            self.set_status(
                f"Sesja zakończona. Zapisano raport: {self._last_log_path.name}",
                "ok",
            )
        else:
            self.set_status("Sesja zakończona.", "ok")

    def _update_session_labels(self) -> None:
        if self._countdown_active:
            self.session_clock_var.set("Czas sesji: 00:00.000")
            if self._countdown_step > 0:
                self.session_state_var.set(f"Stan: start za {self._countdown_step}...")
            else:
                self.session_state_var.set("Stan: start!")
            self.state_label.configure(foreground="#fbbf24")
            self.pause_btn.configure(text="Pauza")
            return

        state = self.timer.state
        elapsed = 0.0 if state == SessionState.IDLE else self.timer.elapsed()
        self.session_clock_var.set(f"Czas sesji: {format_time(elapsed)}")

        if state == SessionState.IDLE:
            self.session_state_var.set("Stan: gotowa do startu")
            color = MUTED
        elif state == SessionState.RUNNING:
            self.session_state_var.set("Stan: pomiar")
            color = "#4ade80"
        elif state == SessionState.PAUSED:
            self.session_state_var.set("Stan: pauza")
            color = "#fbbf24"
        else:
            self.session_state_var.set("Stan: zakończona")
            color = MUTED

        self.state_label.configure(foreground=color)
        paused = state == SessionState.PAUSED
        self.pause_btn.configure(
            text="Wznów" if paused else "Pauza",
            image=self._icons.get("play" if paused else "pause", 16, "#fbbf24"),
        )

    def _style_race_banner(self, bg: str, fg: str, border: str) -> None:
        self.race_banner.configure(
            bg=bg, fg=fg, highlightbackground=border, highlightcolor=border
        )

    def _race_target_for_table(self) -> int | None:
        if self.race_controller is not None and self.race_controller.enabled:
            return self.race_controller.target_laps
        race = self.profile.race.normalized()
        if race.enabled and self.timer.state in (
            SessionState.IDLE,
            SessionState.RUNNING,
            SessionState.PAUSED,
        ):
            return race.laps
        return None

    def _update_race_banner(self) -> None:
        if not hasattr(self, "race_banner"):
            return
        state = self.timer.state
        controller = self.race_controller
        race = self.profile.race.normalized()

        if self._countdown_active:
            if controller is not None and controller.enabled:
                target_laps, mode = controller.target_laps, controller.mode
            elif race.enabled:
                target_laps, mode = race.laps, race.mode
            else:
                self.race_banner.grid_remove()
                return
            mode_label = RACE_MODE_LABELS.get(mode, mode)
            self.race_banner_var.set(f"Wyścig: {target_laps} okr. | {mode_label}")
            self._style_race_banner("#16212e", "#a9bdd2", "#31445a")
            self.race_banner.grid()
            return

        if controller is not None and controller.enabled:
            if controller.outcome is not None:
                outcome = controller.outcome
                self.race_banner_var.set(outcome.message)
                if outcome.completed:
                    self._style_race_banner("#35290b", "#fde68a", "#b8860b")
                else:
                    self._style_race_banner("#1a2431", "#a9bdd2", "#3a4a5e")
                self.race_banner.grid()
                return

            mode_label = RACE_MODE_LABELS.get(controller.mode, controller.mode)
            leader = controller.leader_summary(self.timer)
            text = (
                f"Wyścig: {controller.target_laps} okr. | {mode_label} | {leader}"
            )
            if state == SessionState.PAUSED:
                text += " (pauza)"
                self._style_race_banner("#30260c", "#fbbf24", "#a16207")
            else:
                self._style_race_banner("#0d2a33", "#67e8f9", "#155e6b")
            self.race_banner_var.set(text)
            self.race_banner.grid()
            return

        if race.enabled and state == SessionState.IDLE:
            mode_label = RACE_MODE_LABELS.get(race.mode, race.mode)
            self.race_banner_var.set(f"Wyścig: {race.laps} okr. | {mode_label}")
            self._style_race_banner("#16212e", "#a9bdd2", "#31445a")
            self.race_banner.grid()
            return

        self.race_banner.grid_remove()

    def _rebuild_results_tree(self) -> None:
        for iid in self.results_tree.get_children():
            self.results_tree.delete(iid)
        target_laps = self._race_target_for_table()
        for index, obj in enumerate(self.profile.objects):
            tag = "even" if index % 2 == 0 else "odd"
            lap_text = f"0/{target_laps}" if target_laps is not None else "0"
            self.results_tree.insert(
                "",
                "end",
                iid=f"res_{obj.id}",
                values=(obj.name, lap_text, DASH, DASH, DASH, DASH),
                tags=(tag,),
            )
        count = len(self.profile.objects)
        if count == 0:
            self.results_summary_var.set("brak autek")
        else:
            self.results_summary_var.set(
                f"{count} {_plural_pl(count, 'autko', 'autka', 'autek')}"
            )
        self._last_results_update = 0.0
        self._refresh_results_table(force=True)

    def _refresh_results_table(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_results_update) < 0.08:
            return
        self._last_results_update = now

        target_laps = self._race_target_for_table()
        snapshots = {snap.object_id: snap for snap in self.timer.snapshot()}
        for index, obj in enumerate(self.profile.objects):
            iid = f"res_{obj.id}"
            if not self.results_tree.exists(iid):
                continue
            snap = snapshots.get(obj.id)
            if snap is None:
                lap_text = f"0/{target_laps}" if target_laps is not None else "0"
                values = (obj.name, lap_text, DASH, DASH, DASH, DASH)
            else:
                lap_text = (
                    f"{snap.lap_count}/{target_laps}"
                    if target_laps is not None
                    else str(snap.lap_count)
                )
                race_finished = (
                    self.race_controller is not None
                    and self.race_controller.is_finished(obj.id)
                )
                current_text = (
                    DASH
                    if race_finished or snap.current_lap is None
                    else format_time(snap.current_lap)
                )
                values = (
                    snap.name,
                    lap_text,
                    format_time(snap.last_lap),
                    format_time(snap.best_lap),
                    current_text,
                    format_time(snap.total_time),
                )
            current = self.results_tree.item(iid, "values")
            if tuple(str(value) for value in current) != tuple(str(value) for value in values):
                self.results_tree.item(iid, values=values)

        self._update_race_banner()

    # ------------------------------------------------------------------
    # Stany kontrolek, pasek statusu, zapis profilu
    # ------------------------------------------------------------------

    def _update_action_states(self) -> None:
        if not hasattr(self, "start_btn"):
            return

        state = self.timer.state
        running = state == SessionState.RUNNING
        active = self.timer.is_active
        countdown = self._countdown_active
        busy = active or countdown
        selecting = self._selection_mode is not None
        scanning = self._scan_in_progress
        has_frame = self._display_frame is not None
        connected = self.camera is not None

        can_camera = (not running) and (not selecting) and (not countdown)
        camera_enabled = can_camera and (not scanning)
        self.camera_combo.configure(state="readonly" if camera_enabled else "disabled")
        if hasattr(self, "camera_fps_combo"):
            self.camera_fps_combo.configure(
                state="readonly" if camera_enabled else "disabled"
            )
        if hasattr(self, "camera_res_combo"):
            self.camera_res_combo.configure(
                state="readonly" if camera_enabled else "disabled"
            )
        self.refresh_cameras_btn.configure(state="normal" if camera_enabled else "disabled")
        self.connect_btn.configure(
            text="Rozłącz" if connected else "Połącz",
            image=self._icons.get(
                "camera_off" if connected else "camera",
                16,
                "#f87171" if connected else "#4ade80",
            ),
        )
        self.connect_btn.configure(state="normal" if can_camera else "disabled")

        self.freeze_btn.configure(
            text="Wznów obraz" if self._frozen else "Zamroź obraz",
            image=self._icons.get(
                "play" if self._frozen else "snowflake", 16, "#7dd3fc"
            ),
        )
        can_freeze = (not busy) and (not selecting) and (self._frozen or has_frame)
        self.freeze_btn.configure(state="normal" if can_freeze else "disabled")

        self.start_btn.configure(state="disabled" if busy else "normal")
        self.pause_btn.configure(state="normal" if active else "disabled")
        self.pause_btn.configure(
            text="Wznów" if state == SessionState.PAUSED else "Pauza",
            image=self._icons.get(
                "play" if state == SessionState.PAUSED else "pause", 16, "#fbbf24"
            ),
        )
        self.stop_btn.configure(state="normal" if busy else "disabled")
        self.stop_btn.configure(
            text="Anuluj start" if countdown else "Zakończ sesję",
            image=self._icons.get("cross" if countdown else "flag", 16, "#ffffff"),
        )

        edit_ok = (not busy) and (not selecting)
        object_id, _ = self._selected_object_id()
        has_selection = object_id is not None and self.profile.get_object(object_id) is not None

        self.add_object_btn.configure(
            state="normal" if edit_ok and has_frame else "disabled"
        )
        self.add_color_btn.configure(
            state="normal" if edit_ok and has_selection and has_frame else "disabled"
        )
        self.rename_object_btn.configure(
            state="normal" if edit_ok and has_selection else "disabled"
        )
        self.remove_object_btn.configure(
            state="normal" if edit_ok and has_selection else "disabled"
        )

        self.zone_select_btn.configure(
            state="normal" if edit_ok and has_frame else "disabled"
        )
        self.zone_remove_btn.configure(
            state="normal" if edit_ok and self.profile.zone is not None else "disabled"
        )

        scale_state = ["!disabled"] if edit_ok else ["disabled"]
        for scale, *_rest in self._scale_widgets.values():
            scale.state(scale_state)
        self.reset_settings_btn.configure(state="normal" if edit_ok else "disabled")

        if hasattr(self, "race_enabled_check"):
            race_enabled = self.profile.race.normalized().enabled
            self.race_enabled_check.configure(state="normal" if edit_ok else "disabled")
            race_detail_state = "normal" if edit_ok and race_enabled else "disabled"
            self.race_laps_spin.configure(state=race_detail_state)
            self.race_mode_first_radio.configure(state=race_detail_state)
            self.race_mode_best_radio.configure(state=race_detail_state)
            self.starter_enabled_check.configure(
                state="normal" if edit_ok else "disabled"
            )
            self.direction_lock_check.configure(
                state="normal" if edit_ok else "disabled"
            )

        if selecting:
            self.mode_cancel_btn.grid()
        else:
            self.mode_cancel_btn.grid_remove()

    def set_status(self, text: str, kind: str = "info") -> None:
        colors = {
            "info": TEXT,
            "ok": "#4ade80",
            "warn": "#fbbf24",
            "error": "#f87171",
        }
        try:
            self.status_var.set(text)
            self.status_label.configure(foreground=colors.get(kind, TEXT))
        except tk.TclError:
            pass

    def _set_file_info(self, path: Path | None) -> None:
        if path is None:
            self.file_info_var.set(f"Katalog: {self.output_dir}")
        else:
            self.file_info_var.set(f"Plik sesji: {path.name}  |  {self.output_dir}")

    def _schedule_profile_save(self) -> None:
        if self._closing:
            return
        if self._profile_save_after_id is not None:
            try:
                self.root.after_cancel(self._profile_save_after_id)
            except tk.TclError:
                pass
        self._profile_save_after_id = self.root.after(350, self._save_profile_now)

    def _save_profile_now(self) -> None:
        self._profile_save_after_id = None
        if self._closing:
            # Zapis przy zamykaniu nadal musi się udać; błędy są tylko wypisywane.
            try:
                save_profile(self.profile, self.output_dir)
            except StorageError as exc:
                print(f"[CameraLap] {exc}")
            return
        try:
            save_profile(self.profile, self.output_dir)
        except StorageError as exc:
            message = str(exc)
            if message != self._profile_error_last:
                self._profile_error_last = message
                self.set_status(message, "error")
                messagebox.showwarning("Zapis profilu", message, parent=self.root)

    def _tick_interval_ms(self) -> int:
        """Dobiera częstotliwość pętli do FPS kamery (dla 60+ Hz)."""
        if (
            self.camera is None
            or self._camera_snapshot.state != "live"
            or self._last_camera_state != "live"
            or self._frozen
        ):
            return 20
        requested = float(self.profile.camera_fps)
        measured = self._camera_snapshot.fps
        target = measured if measured > 1.0 else requested
        if target <= 35.0:
            return 20
        return max(6, int(1000.0 / (target * 1.1)))

    def _tick(self) -> None:
        self._tick_after_id = None
        if self._closing:
            return
        try:
            now = time.monotonic()
            self._process_camera()
            if self._start_flash_until and now >= self._start_flash_until:
                self._start_flash_until = 0.0
                self._draw_overlays_if_possible()
            # Przy 90-120 fps wykrywanie idzie co klatkę, a UI odświeżamy ~33 Hz.
            if now - self._last_ui_update >= 0.03:
                self._last_ui_update = now
                self._update_session_labels()
                self._refresh_results_table()
                self._update_camera_info()
        except tk.TclError:
            if self._closing:
                return
            traceback.print_exc()
        except Exception as exc:
            traceback.print_exc()
            self.set_status(f"Nieoczekiwany błąd: {exc}", "error")
        finally:
            if not self._closing:
                self._tick_after_id = self.root.after(self._tick_interval_ms(), self._tick)

    def _cancel_after_callback(self, attribute: str) -> None:
        after_id = getattr(self, attribute, None)
        if after_id is not None:
            try:
                self.root.after_cancel(after_id)
            except tk.TclError:
                pass
            setattr(self, attribute, None)

    def _on_close(self) -> None:
        if self._closing:
            return
        if self._countdown_active:
            self._cancel_countdown(silent=True)
        if self.timer.is_active:
            if not messagebox.askyesno(
                "Zamknięcie programu",
                "Trwa sesja. Zakończyć ją, zapisać raport i zamknąć program?",
                parent=self.root,
            ):
                return
            try:
                self._finish_session()
            except Exception:
                traceback.print_exc()

        self._closing = True
        for attribute in (
            "_profile_save_after_id",
            "_tick_after_id",
            "_scan_poll_after_id",
            "_startup_scan_after_id",
            "_startup_warning_after_id",
            "_countdown_after_id",
        ):
            self._cancel_after_callback(attribute)

        self._save_profile_now()
        if self.logger is not None:
            self.logger.close()
            self.logger = None
        self._stop_camera_worker()
        try:
            self.sound.close()
        except Exception:
            pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main() -> None:
    """Punkt wejścia aplikacji."""
    root = tk.Tk()
    CameraLapApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
