"""Simple real-time GUI FaceSwap Video Player."""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

from engine import QualityMode, RealtimeSwapEngine, SourceFaceInfo, SwapSettings
from media_player import (
    MciAudioPlayer,
    RealtimePlayerController,
    VideoMetadata,
    extract_audio_to_temp_wav,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("faceswap_player")

BG_ROOT = "#0f1117"
BG_PANEL = "#171a23"
BG_SURFACE = "#212634"
BG_SURFACE_HOVER = "#2c3346"
BORDER_COLOR = "#293042"
ACCENT = "#3b82f6"
ACCENT_HOVER = "#2563eb"
SUCCESS = "#10b981"
WARNING = "#f59e0b"
DANGER = "#ef4444"
TEXT_PRIMARY = "#f1f5f9"
TEXT_MUTED = "#94a3b8"


def _enable_windows_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _format_time(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


class SeekBarCanvas(tk.Canvas):
    """Smooth, click-and-drag seek bar without standard tk.Scale flicker."""

    def __init__(
        self,
        parent: tk.Widget,
        on_seek: Any,
        on_scrub_start: Any = None,
        on_scrub_end: Any = None,
    ) -> None:
        super().__init__(
            parent,
            height=22,
            bg=BG_PANEL,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self._on_seek = on_seek
        self._on_scrub_start = on_scrub_start
        self._on_scrub_end = on_scrub_end
        self._duration = 0.0
        self._position = 0.0
        self._dragging = False
        self._enabled = False

        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<ButtonPress-1>", self._handle_press)
        self.bind("<B1-Motion>", self._handle_drag)
        self.bind("<ButtonRelease-1>", self._handle_release)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self.configure(cursor="hand2" if self._enabled else "arrow")
        self._redraw()

    def set_state(self, position_s: float, duration_s: float) -> None:
        if self._dragging:
            return
        self._duration = max(0.0, float(duration_s))
        self._position = max(0.0, min(float(position_s), self._duration))
        self._redraw()

    def _x_to_time(self, x: float) -> float:
        w = max(1, self.winfo_width())
        pad = 10.0
        usable = max(1.0, w - 2.0 * pad)
        frac = max(0.0, min(1.0, (x - pad) / usable))
        return frac * self._duration

    def _handle_press(self, event: tk.Event[Any]) -> None:
        if not self._enabled or self._duration <= 0.0:
            return
        self._dragging = True
        if self._on_scrub_start:
            self._on_scrub_start()
        t = self._x_to_time(event.x)
        self._position = t
        self._redraw()
        self._on_seek(t)

    def _handle_drag(self, event: tk.Event[Any]) -> None:
        if not self._dragging or not self._enabled or self._duration <= 0.0:
            return
        t = self._x_to_time(event.x)
        self._position = t
        self._redraw()
        self._on_seek(t)

    def _handle_release(self, event: tk.Event[Any]) -> None:
        if not self._dragging:
            return
        t = self._x_to_time(event.x)
        self._position = t
        self._dragging = False
        self._redraw()
        self._on_seek(t)
        if self._on_scrub_end:
            self._on_scrub_end()

    def _redraw(self) -> None:
        self.delete("all")
        w = max(20, self.winfo_width())
        h = max(16, self.winfo_height())
        cy = h / 2.0
        pad = 10.0
        usable = max(1.0, w - 2.0 * pad)

        track_color = "#2d3548" if self._enabled else "#1e2330"
        self.create_line(pad, cy, w - pad, cy, fill=track_color, width=5, capstyle=tk.ROUND)

        if self._enabled and self._duration > 0.0:
            frac = max(0.0, min(1.0, self._position / self._duration))
            kx = pad + frac * usable
            self.create_line(pad, cy, kx, cy, fill=ACCENT, width=5, capstyle=tk.ROUND)
            r = 7 if self._dragging else 6
            self.create_oval(
                kx - r, cy - r, kx + r, cy + r, fill="#ffffff", outline=ACCENT, width=2
            )


class FaceswapPlayerApp:
    """Clean desktop real-time face-swap video player."""

    QUALITY_LABELS: dict[str, QualityMode] = {
        "Fast Live (256px)": "fast",
        "Balanced Live (256px + Mask)": "balanced",
        "Occlusion + Detail (256px)": "hq",
        "Classic 128px (InSwapper)": "fast_128",
    }

    def __init__(
        self,
        root: tk.Tk,
        *,
        initial_video: str | None = None,
        initial_face: str | None = None,
        headless_test: bool = False,
    ) -> None:
        self.root = root
        self.headless_test = headless_test
        self.root.title("Real-Time FaceSwap Video Player")
        self.root.geometry("1180x760")
        self.root.minsize(880, 580)
        self.root.configure(bg=BG_ROOT)

        self._temp_dir = Path(tempfile.mkdtemp(prefix="rfs_player_"))
        self._snapshots_dir = Path(__file__).resolve().parent / "snapshots"

        self.engine = RealtimeSwapEngine()
        self.controller = RealtimePlayerController(self.engine)
        self.audio = MciAudioPlayer()

        self._settings = SwapSettings()
        self._source_faces: list[SourceFaceInfo] = []
        self._source_idx = 0
        self._source_thumb_photo: ImageTk.PhotoImage | None = None
        self._video_photo: ImageTk.PhotoImage | None = None
        self._canvas_img_id: int | None = None

        self._meta: VideoMetadata | None = None
        self._last_packet_seq = 0
        self._last_loop_seq = 0
        self._last_ended = False
        self._last_source_gen = 0
        self._last_audio_sync_wall = 0.0
        self._pending_audio_lock = threading.Lock()
        self._pending_audio_result: tuple[int, Path | None] | None = None

        self._compare_holding = False
        self._was_playing_before_scrub = False
        self._fullscreen = False
        self._tuning_visible = True
        self._toast_after_id: str | None = None
        self._closing = False

        # Tk Variables
        self._quality_var = tk.StringVar(value="Balanced Live (256px + Mask)")
        self._speed_var = tk.StringVar(value="1.0x")
        self._blend_var = tk.DoubleVar(value=100.0)
        self._smooth_var = tk.DoubleVar(value=65.0)
        self._color_match_var = tk.BooleanVar(value=True)
        self._all_faces_var = tk.BooleanVar(value=False)
        self._restore_var = tk.BooleanVar(value=False)
        self._mirror_var = tk.BooleanVar(value=False)
        self._loop_var = tk.BooleanVar(value=True)
        self._live_sync_var = tk.BooleanVar(value=True)
        self._detect_n_var = tk.StringVar(value="2f")
        self._volume_var = tk.IntVar(value=100)
        self._muted_var = tk.BooleanVar(value=False)

        self._configure_styles()
        self._build_ui()
        self._bind_shortcuts()

        self.controller.start()
        self._start_warmup()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(12, self._ui_tick)

        if initial_face:
            self.root.after(80, lambda: self.load_source_face_path(initial_face))
        if initial_video:
            self.root.after(150, lambda: self.open_video_path(initial_video))

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG_PANEL)
        style.configure("Dark.TFrame", background=BG_ROOT)
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_SURFACE,
            background=BG_SURFACE,
            foreground=TEXT_PRIMARY,
            arrowcolor=TEXT_PRIMARY,
            bordercolor=BORDER_COLOR,
            lightcolor=BORDER_COLOR,
            darkcolor=BORDER_COLOR,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_SURFACE)],
            selectbackground=[("readonly", BG_SURFACE)],
            selectforeground=[("readonly", TEXT_PRIMARY)],
        )
        style.configure(
            "Dark.Horizontal.TScale",
            background=BG_PANEL,
            troughcolor=BG_SURFACE,
            sliderrelief="flat",
        )

    def _btn(
        self,
        parent: tk.Widget,
        text: str,
        command: Any,
        *,
        bg: str = BG_SURFACE,
        fg: str = TEXT_PRIMARY,
        hover_bg: str = BG_SURFACE_HOVER,
        padx: int = 12,
        pady: int = 6,
        font: tuple[str, int, str] = ("Segoe UI", 9, "bold"),
    ) -> tk.Button:
        b = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover_bg,
            activeforeground=fg,
            relief=tk.FLAT,
            bd=0,
            padx=padx,
            pady=pady,
            font=font,
            cursor="hand2",
            highlightthickness=0,
            takefocus=0,
        )
        return b

    def _build_ui(self) -> None:
        # ── Top Toolbar ────────────────────────────────────────────────────────
        top = tk.Frame(self.root, bg=BG_PANEL, height=60, pady=8, padx=12)
        top.pack(fill=tk.X, side=tk.TOP)
        tk.Frame(self.root, bg=BORDER_COLOR, height=1).pack(fill=tk.X, side=tk.TOP)

        # Source Face Section
        face_box = tk.Frame(top, bg=BG_PANEL)
        face_box.pack(side=tk.LEFT, padx=(0, 12))

        self._face_thumb_label = tk.Label(
            face_box,
            text="FACE",
            width=5,
            height=2,
            bg=BG_SURFACE,
            fg=TEXT_MUTED,
            font=("Segoe UI", 7, "bold"),
            cursor="hand2",
        )
        self._face_thumb_label.pack(side=tk.LEFT, padx=(0, 8))
        self._face_thumb_label.bind("<Button-1>", lambda _e: self.choose_source_face())

        self._choose_face_btn = self._btn(
            face_box, "Choose Face", self.choose_source_face, bg=BG_SURFACE
        )
        self._choose_face_btn.pack(side=tk.LEFT)

        self._prev_face_btn = self._btn(
            face_box, "<", lambda: self._cycle_source_face(-1), padx=6, pady=6
        )
        self._face_idx_lbl = tk.Label(
            face_box, text="", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 8)
        )
        self._next_face_btn = self._btn(
            face_box, ">", lambda: self._cycle_source_face(1), padx=6, pady=6
        )

        # Divider
        tk.Frame(top, bg=BORDER_COLOR, width=1, height=34).pack(side=tk.LEFT, padx=8)

        # Media Source Buttons
        media_box = tk.Frame(top, bg=BG_PANEL)
        media_box.pack(side=tk.LEFT)

        self._open_video_btn = self._btn(
            media_box, "Open Video", self.choose_video_file, bg=ACCENT, hover_bg=ACCENT_HOVER
        )
        self._open_video_btn.pack(side=tk.LEFT, padx=(0, 6))

        self._webcam_btn = self._btn(media_box, "Live Webcam", self.toggle_webcam)
        self._webcam_btn.pack(side=tk.LEFT, padx=(0, 6))

        self._file_name_lbl = tk.Label(
            media_box,
            text="No video loaded",
            bg=BG_PANEL,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
            anchor="w",
            width=22,
        )
        self._file_name_lbl.pack(side=tk.LEFT, padx=(6, 0))

        # Right side: Quality, Swap Toggle, Compare, Tune
        right_top = tk.Frame(top, bg=BG_PANEL)
        right_top.pack(side=tk.RIGHT)

        self._quality_combo = ttk.Combobox(
            right_top,
            textvariable=self._quality_var,
            values=list(self.QUALITY_LABELS.keys()),
            state="readonly",
            width=26,
            style="Dark.TCombobox",
            font=("Segoe UI", 9),
            takefocus=False,
        )
        self._quality_combo.pack(side=tk.LEFT, padx=(0, 8))
        self._quality_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: (self._sync_settings(), self._canvas.focus_set()),
        )

        self._swap_toggle_btn = self._btn(
            right_top, "Swap: ON", self.toggle_swap_enabled, bg=SUCCESS, hover_bg="#059669"
        )
        self._swap_toggle_btn.pack(side=tk.LEFT, padx=(0, 6))

        self._compare_btn = self._btn(
            right_top, "Hold: Original", lambda: None, bg=BG_SURFACE
        )
        self._compare_btn.pack(side=tk.LEFT, padx=(0, 6))
        self._compare_btn.bind("<ButtonPress-1>", self._on_compare_press)
        self._compare_btn.bind("<ButtonRelease-1>", self._on_compare_release)

        self._tune_toggle_btn = self._btn(
            right_top, "Tune", self.toggle_tuning_bar, bg=BG_SURFACE
        )
        self._tune_toggle_btn.pack(side=tk.LEFT)

        # ── Main Video Viewport ────────────────────────────────────────────────
        self._stage = tk.Frame(self.root, bg="#07080c")
        self._stage.pack(fill=tk.BOTH, expand=True)

        self._canvas = tk.Canvas(
            self._stage, bg="#07080c", highlightthickness=0, bd=0, takefocus=1
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)
        self._canvas.bind("<Configure>", lambda _e: self._redraw_last_frame())
        self._canvas.bind("<Button-1>", lambda _e: self._canvas.focus_set())
        self._canvas.bind("<Double-Button-1>", lambda _e: self.toggle_fullscreen())

        # Empty-state overlay card
        self._empty_card = tk.Frame(
            self._stage, bg=BG_PANEL, padx=32, pady=28, highlightbackground=BORDER_COLOR, highlightthickness=1
        )
        tk.Label(
            self._empty_card,
            text="Real-Time FaceSwap Video Player",
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 16, "bold"),
        ).pack(pady=(0, 8))
        tk.Label(
            self._empty_card,
            text="1. Choose a Source Face photo   •   2. Open any Video (or Webcam) to swap live during playback",
            bg=BG_PANEL,
            fg=TEXT_MUTED,
            font=("Segoe UI", 10),
        ).pack(pady=(0, 18))

        empty_btns = tk.Frame(self._empty_card, bg=BG_PANEL)
        empty_btns.pack()
        self._btn(
            empty_btns,
            "1. Choose Source Face",
            self.choose_source_face,
            bg=BG_SURFACE,
            padx=16,
            pady=9,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=6)
        self._btn(
            empty_btns,
            "2. Open Video File",
            self.choose_video_file,
            bg=ACCENT,
            hover_bg=ACCENT_HOVER,
            padx=16,
            pady=9,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=6)
        self._btn(
            empty_btns,
            "Or Start Webcam",
            self.toggle_webcam,
            bg=BG_SURFACE,
            padx=16,
            pady=9,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=6)
        self._empty_card.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        # Floating status HUD pill (top-left of video canvas)
        self._hud_lbl = tk.Label(
            self._stage,
            text="GPU READY • Pick a face & video",
            bg="#111521",
            fg=TEXT_PRIMARY,
            font=("Consolas", 9, "bold"),
            padx=10,
            pady=4,
        )
        self._hud_lbl.place(x=12, y=10)

        # Toast pill
        self._toast_lbl = tk.Label(
            self._stage,
            text="",
            bg="#1f2937",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
        )

        # ── Bottom Area (Tuning Strip + Timeline + Transport) ──────────────────
        self._bottom_wrap = tk.Frame(self.root, bg=BG_PANEL)
        self._bottom_wrap.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Frame(self._bottom_wrap, bg=BORDER_COLOR, height=1).pack(fill=tk.X)

        # Slim Tuning Strip
        self._tuning_bar = tk.Frame(self._bottom_wrap, bg="#13161f", padx=12, pady=6)
        self._tuning_bar.pack(fill=tk.X)

        tk.Label(self._tuning_bar, text="Blend", bg="#13161f", fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Scale(
            self._tuning_bar,
            from_=0,
            to=100,
            variable=self._blend_var,
            command=lambda _v: self._sync_settings(),
            length=95,
            style="Dark.Horizontal.TScale",
            takefocus=False,
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(self._tuning_bar, text="Smooth", bg="#13161f", fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Scale(
            self._tuning_bar,
            from_=0,
            to=95,
            variable=self._smooth_var,
            command=lambda _v: self._sync_settings(),
            length=85,
            style="Dark.Horizontal.TScale",
            takefocus=False,
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(self._tuning_bar, text="Detect", bg="#13161f", fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        detect_cb = ttk.Combobox(
            self._tuning_bar,
            textvariable=self._detect_n_var,
            values=["1f", "2f", "3f"],
            state="readonly",
            width=4,
            style="Dark.TCombobox",
            font=("Segoe UI", 8),
            takefocus=False,
        )
        detect_cb.pack(side=tk.LEFT, padx=(0, 12))
        detect_cb.bind(
            "<<ComboboxSelected>>",
            lambda _e: (self._sync_settings(), self._canvas.focus_set()),
        )

        for text, var in (
            ("Color Match", self._color_match_var),
            ("All Faces", self._all_faces_var),
            ("HD Restore", self._restore_var),
            ("Mirror", self._mirror_var),
            ("Live Audio Sync", self._live_sync_var),
        ):
            cb = tk.Checkbutton(
                self._tuning_bar,
                text=text,
                variable=var,
                command=self._sync_settings,
                bg="#13161f",
                fg=TEXT_PRIMARY,
                selectcolor=BG_SURFACE,
                activebackground="#13161f",
                activeforeground=TEXT_PRIMARY,
                font=("Segoe UI", 8),
                bd=0,
                highlightthickness=0,
                cursor="hand2",
                takefocus=0,
            )
            cb.pack(side=tk.LEFT, padx=(0, 10))

        self._tuning_divider = tk.Frame(self._bottom_wrap, bg=BORDER_COLOR, height=1)
        self._tuning_divider.pack(fill=tk.X)

        # Seek Timeline Row
        seek_row = tk.Frame(self._bottom_wrap, bg=BG_PANEL, padx=12, pady=4)
        seek_row.pack(fill=tk.X)

        self._cur_time_lbl = tk.Label(
            seek_row, text="00:00", bg=BG_PANEL, fg=TEXT_MUTED, font=("Consolas", 9), width=7, anchor="w"
        )
        self._cur_time_lbl.pack(side=tk.LEFT)

        self._seek_bar = SeekBarCanvas(
            seek_row,
            on_seek=self._on_seek_bar,
            on_scrub_start=self._on_scrub_start,
            on_scrub_end=self._on_scrub_end,
        )
        self._seek_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

        self._dur_time_lbl = tk.Label(
            seek_row, text="00:00", bg=BG_PANEL, fg=TEXT_MUTED, font=("Consolas", 9), width=7, anchor="e"
        )
        self._dur_time_lbl.pack(side=tk.RIGHT)

        # Transport Row
        transport = tk.Frame(self._bottom_wrap, bg=BG_PANEL, padx=12, pady=8)
        transport.pack(fill=tk.X)

        left_tr = tk.Frame(transport, bg=BG_PANEL)
        left_tr.pack(side=tk.LEFT)

        self._play_btn = self._btn(
            left_tr, "Play", self.toggle_play, bg=ACCENT, hover_bg=ACCENT_HOVER, padx=16
        )
        self._play_btn.pack(side=tk.LEFT, padx=(0, 6))

        self._stop_btn = self._btn(left_tr, "Stop", self.stop_playback)
        self._stop_btn.pack(side=tk.LEFT, padx=(0, 6))

        self._btn(left_tr, "-5s", lambda: self.seek_relative(-5.0), padx=10).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self._btn(left_tr, "+5s", lambda: self.seek_relative(5.0), padx=10).pack(
            side=tk.LEFT, padx=(0, 8)
        )

        self._loop_btn = self._btn(left_tr, "Loop: ON", self.toggle_loop)
        self._loop_btn.pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(left_tr, text="Speed", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        speed_cb = ttk.Combobox(
            left_tr,
            textvariable=self._speed_var,
            values=["0.5x", "0.75x", "1.0x", "1.25x", "1.5x", "2.0x"],
            state="readonly",
            width=6,
            style="Dark.TCombobox",
            font=("Segoe UI", 9),
            takefocus=False,
        )
        speed_cb.pack(side=tk.LEFT)
        speed_cb.bind(
            "<<ComboboxSelected>>",
            lambda _e: (self._on_speed_change(), self._canvas.focus_set()),
        )

        right_tr = tk.Frame(transport, bg=BG_PANEL)
        right_tr.pack(side=tk.RIGHT)

        self._mute_btn = self._btn(right_tr, "Mute: OFF", self.toggle_mute, padx=10)
        self._mute_btn.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Scale(
            right_tr,
            from_=0,
            to=100,
            variable=self._volume_var,
            command=lambda _v: self._on_volume_change(),
            length=85,
            style="Dark.Horizontal.TScale",
            takefocus=False,
        ).pack(side=tk.LEFT, padx=(0, 12))

        self._btn(right_tr, "Snapshot", self.save_snapshot, padx=10).pack(side=tk.LEFT, padx=(0, 6))
        self._fs_btn = self._btn(right_tr, "Fullscreen", self.toggle_fullscreen, padx=10)
        self._fs_btn.pack(side=tk.LEFT)
        self._canvas.focus_set()

    def _bind_shortcuts(self) -> None:
        def _space(_e: tk.Event[Any]) -> str:
            self.toggle_play()
            return "break"

        self.root.bind("<space>", _space)
        self.root.bind("<Left>", lambda _e: self.seek_relative(-5.0))
        self.root.bind("<Right>", lambda _e: self.seek_relative(5.0))
        self.root.bind("<Key-m>", lambda _e: self.toggle_mute())
        self.root.bind("<Key-M>", lambda _e: self.toggle_mute())
        self.root.bind("<Key-s>", lambda _e: self.toggle_swap_enabled())
        self.root.bind("<Key-S>", lambda _e: self.toggle_swap_enabled())
        self.root.bind("<Key-f>", lambda _e: self.toggle_fullscreen())
        self.root.bind("<Key-F>", lambda _e: self.toggle_fullscreen())
        self.root.bind("<Escape>", lambda _e: self._exit_fullscreen())
        self.root.bind("<Control-o>", lambda _e: self.choose_video_file())

    def _start_warmup(self) -> None:
        def _warm() -> None:
            try:
                ep = self.engine.warmup(self._settings.quality_mode)
                if not self._closing:
                    self.root.after(
                        0,
                        lambda: self._hud_lbl.configure(
                            text=f"READY ({ep.replace('ExecutionProvider', '')}) • Pick face & video"
                        )
                        if self._meta is None
                        else None,
                    )
            except Exception as exc:
                logger.warning("Warmup failed: %s", exc)

        threading.Thread(target=_warm, name="engine-warmup", daemon=True).start()

    def _show_toast(self, message: str, duration_ms: int = 2400) -> None:
        if self._toast_after_id is not None:
            try:
                self.root.after_cancel(self._toast_after_id)
            except Exception:
                pass
        self._toast_lbl.configure(text=message)
        self._toast_lbl.place(relx=0.5, rely=0.92, anchor=tk.CENTER)
        self._toast_lbl.lift()
        self._toast_after_id = self.root.after(duration_ms, self._toast_lbl.place_forget)

    # ── Source Face Selection ──────────────────────────────────────────────────
    def choose_source_face(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose Source Face Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.webp *.bmp"),
                ("All Files", "*.*"),
            ],
        )
        if path:
            self.load_source_face_path(path)

    def load_source_face_path(self, path: str) -> None:
        self._hud_lbl.configure(text="Analyzing source face...")
        self.root.update_idletasks()

        def _worker() -> None:
            try:
                faces = self.engine.load_source_image(path)
                self.root.after(0, lambda: self._on_source_faces_loaded(faces, path))
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("Source Face Error", str(exc)))

        threading.Thread(target=_worker, name="load-source-face", daemon=True).start()

    def _on_source_faces_loaded(self, faces: list[SourceFaceInfo], path: str) -> None:
        self._source_faces = faces
        self._source_idx = 0
        self._update_face_thumbnail()
        self.controller.request_reprocess()
        self._show_toast(f"Loaded face from {Path(path).name} ({len(faces)} detected)")

    def _cycle_source_face(self, delta: int) -> None:
        if len(self._source_faces) <= 1:
            return
        self._source_idx = (self._source_idx + delta) % len(self._source_faces)
        self.engine.select_source_index(self._source_idx)
        self._update_face_thumbnail()
        self.controller.request_reprocess()

    def _update_face_thumbnail(self) -> None:
        if not self._source_faces:
            return
        info = self._source_faces[self._source_idx]
        pil = Image.fromarray(info.thumbnail_rgb).resize((42, 42), Image.Resampling.BILINEAR)
        self._source_thumb_photo = ImageTk.PhotoImage(pil)
        self._face_thumb_label.configure(
            image=self._source_thumb_photo, text="", width=42, height=42
        )
        if len(self._source_faces) > 1:
            self._prev_face_btn.pack(side=tk.LEFT, padx=(6, 2))
            self._face_idx_lbl.configure(text=f"{self._source_idx + 1}/{len(self._source_faces)}")
            self._face_idx_lbl.pack(side=tk.LEFT, padx=2)
            self._next_face_btn.pack(side=tk.LEFT, padx=(2, 0))
        else:
            self._prev_face_btn.pack_forget()
            self._face_idx_lbl.pack_forget()
            self._next_face_btn.pack_forget()

    # ── Video / Webcam Loading ─────────────────────────────────────────────────
    def choose_video_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Open Video File",
            filetypes=[
                ("Video Files", "*.mp4 *.mkv *.mov *.avi *.webm *.wmv *.m4v *.ts *.gif"),
                ("All Files", "*.*"),
            ],
        )
        if path:
            self.open_video_path(path)

    def open_video_path(self, path: str) -> None:
        try:
            self.audio.close()
            meta = self.controller.open_video(path, autoplay=True)
        except Exception as exc:
            messagebox.showerror("Video Open Error", str(exc))
            return

        self._meta = meta
        self._empty_card.place_forget()
        self._file_name_lbl.configure(text=Path(meta.path).name, fg=TEXT_PRIMARY)
        self._webcam_btn.configure(text="Live Webcam", bg=BG_SURFACE)
        self._seek_bar.set_enabled(True)
        self._dur_time_lbl.configure(text=_format_time(meta.duration_s))
        self._play_btn.configure(text="Pause")
        self._last_ended = False
        self._last_loop_seq = 0
        self._last_source_gen = self.controller.get_state_snapshot()["source_gen"]

        if meta.has_audio:
            self._start_audio_extraction(meta.path, self._last_source_gen)
        if not self.engine.has_source():
            self._show_toast("Video playing — choose a Source Face to start swapping!")

    def _start_audio_extraction(self, video_path: str, source_gen: int) -> None:
        with self._pending_audio_lock:
            self._pending_audio_result = None

        def _extract() -> None:
            wav = extract_audio_to_temp_wav(
                video_path,
                self._temp_dir,
                cancel_check=lambda: self._closing
                or self.controller.get_state_snapshot()["source_gen"] != source_gen,
            )
            with self._pending_audio_lock:
                self._pending_audio_result = (source_gen, wav)

        threading.Thread(target=_extract, name="extract-audio", daemon=True).start()

    def toggle_webcam(self) -> None:
        if self._meta is not None and self._meta.kind == "webcam":
            self.stop_playback()
            self.controller.close_source()
            self._meta = None
            self._canvas.delete("all")
            self._canvas_img_id = None
            self._empty_card.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
            self._empty_card.lift()
            self._webcam_btn.configure(text="Live Webcam", bg=BG_SURFACE)
            self._file_name_lbl.configure(text="No video loaded", fg=TEXT_MUTED)
            self._hud_lbl.configure(text="GPU READY • Pick face & video", fg=TEXT_PRIMARY)
            self._seek_bar.set_enabled(False)
            self._seek_bar.set_state(0.0, 0.0)
            self._cur_time_lbl.configure(text="00:00")
            self._dur_time_lbl.configure(text="00:00")
            return

        try:
            self.audio.close()
            meta = self.controller.open_webcam(0)
        except Exception as exc:
            messagebox.showerror("Webcam Error", str(exc))
            return

        self._meta = meta
        self._empty_card.place_forget()
        self._webcam_btn.configure(text="Stop Webcam", bg=DANGER)
        self._file_name_lbl.configure(text=f"Webcam ({meta.width}x{meta.height})", fg=TEXT_PRIMARY)
        self._seek_bar.set_enabled(False)
        self._seek_bar.set_state(0.0, 0.0)
        self._cur_time_lbl.configure(text="LIVE")
        self._dur_time_lbl.configure(text="LIVE")
        self._play_btn.configure(text="Pause")

    # ── Transport & Controls ───────────────────────────────────────────────────
    def toggle_play(self) -> None:
        snap = self.controller.get_state_snapshot()
        if snap["source_kind"] == "none":
            return
        want_play = not snap["playing"]
        self.controller.set_playing(want_play)
        if want_play:
            self._play_btn.configure(text="Pause")
            if self.audio.loaded:
                t_ms = (0.0 if snap["ended"] else snap["media_time_s"]) * 1000.0
                self.audio.play_from(t_ms)
        else:
            self._play_btn.configure(text="Play")
            if self.audio.loaded:
                self.audio.pause()

    def stop_playback(self) -> None:
        snap = self.controller.get_state_snapshot()
        if snap["source_kind"] == "none":
            return
        self.controller.set_playing(False)
        if snap["source_kind"] == "video":
            self.controller.seek(0.0)
            self._seek_bar.set_state(0.0, snap["duration_s"])
            self._cur_time_lbl.configure(text="00:00")
        self.audio.stop()
        self._play_btn.configure(text="Play")

    def seek_relative(self, delta_s: float) -> None:
        snap = self.controller.get_state_snapshot()
        if snap["source_kind"] != "video":
            return
        target = snap["media_time_s"] + delta_s
        actual = self.controller.seek(target)
        self._seek_bar.set_state(actual, snap["duration_s"])
        self._cur_time_lbl.configure(text=_format_time(actual))
        if snap["playing"] and self.audio.loaded:
            self.audio.play_from(actual * 1000.0)
        elif self.audio.loaded:
            self.audio.stop()

    def _on_scrub_start(self) -> None:
        snap = self.controller.get_state_snapshot()
        self._was_playing_before_scrub = bool(snap["playing"])
        if self._was_playing_before_scrub:
            self.controller.set_playing(False)
            if self.audio.loaded:
                self.audio.pause()

    def _on_seek_bar(self, time_s: float) -> None:
        actual = self.controller.seek(time_s)
        self._cur_time_lbl.configure(text=_format_time(actual))

    def _on_scrub_end(self) -> None:
        snap = self.controller.get_state_snapshot()
        if self._was_playing_before_scrub:
            self.controller.set_playing(True)
            self._play_btn.configure(text="Pause")
            if self.audio.loaded:
                self.audio.play_from(snap["media_time_s"] * 1000.0)

    def toggle_loop(self) -> None:
        val = not self._loop_var.get()
        self._loop_var.set(val)
        self.controller.set_loop(val)
        self._loop_btn.configure(text=f"Loop: {'ON' if val else 'OFF'}")

    def _on_speed_change(self) -> None:
        raw = self._speed_var.get().replace("x", "").strip()
        try:
            spd = float(raw)
        except ValueError:
            spd = 1.0
        self.controller.set_speed(spd)
        self.audio.set_speed(spd)

    def toggle_mute(self) -> None:
        val = not self._muted_var.get()
        self._muted_var.set(val)
        self._mute_btn.configure(text="Muted" if val else "Mute: OFF")
        self.audio.set_volume(self._volume_var.get(), val)

    def _on_volume_change(self) -> None:
        self.audio.set_volume(self._volume_var.get(), self._muted_var.get())

    def toggle_swap_enabled(self) -> None:
        self._settings.enabled = not self._settings.enabled
        self._update_swap_button_visual()
        self._sync_settings()

    def _on_compare_press(self, _event: tk.Event[Any]) -> None:
        self._compare_holding = True
        self._sync_settings()

    def _on_compare_release(self, _event: tk.Event[Any]) -> None:
        self._compare_holding = False
        self._sync_settings()

    def _update_swap_button_visual(self) -> None:
        if self._settings.enabled:
            self._swap_toggle_btn.configure(text="Swap: ON", bg=SUCCESS, activebackground="#059669")
        else:
            self._swap_toggle_btn.configure(text="Swap: OFF", bg=BG_SURFACE, activebackground=BG_SURFACE_HOVER)

    def toggle_tuning_bar(self) -> None:
        self._tuning_visible = not self._tuning_visible
        if self._tuning_visible:
            self._tuning_bar.pack(fill=tk.X, before=self._tuning_divider)
        else:
            self._tuning_bar.pack_forget()

    def toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        self.root.attributes("-fullscreen", self._fullscreen)
        self._fs_btn.configure(text="Exit Full" if self._fullscreen else "Fullscreen")

    def _exit_fullscreen(self) -> None:
        if self._fullscreen:
            self.toggle_fullscreen()

    def _sync_settings(self) -> None:
        q_label = self._quality_var.get()
        q_mode = self.QUALITY_LABELS.get(q_label, "balanced")
        detect_txt = self._detect_n_var.get().replace("f", "").strip()
        try:
            detect_n = max(1, min(4, int(detect_txt)))
        except ValueError:
            detect_n = 1

        effective_enabled = False if self._compare_holding else self._settings.enabled
        cfg = SwapSettings(
            enabled=effective_enabled,
            quality_mode=q_mode,
            swap_strength=float(self._blend_var.get()) / 100.0,
            color_match=bool(self._color_match_var.get()),
            target_mode="all" if self._all_faces_var.get() else "largest",
            detect_every_n=detect_n,
            tracking_smoothing=float(self._smooth_var.get()) / 100.0,
            face_thresh=0.42,
            restore_enabled=bool(self._restore_var.get()),
            restore_strength=0.45,
            mirror=bool(self._mirror_var.get()),
        )
        self.controller.set_live_sync(bool(self._live_sync_var.get()))
        self.controller.update_settings(cfg)

    def save_snapshot(self) -> None:
        bgr = self.controller.current_full_res_bgr()
        if bgr is None:
            self._show_toast("No frame to save yet.")
            return
        self._snapshots_dir.mkdir(parents=True, exist_ok=True)
        fname = f"swap_{time.strftime('%Y%m%d_%H%M%S')}.png"
        out_path = self._snapshots_dir / fname
        ok, buf = cv2.imencode(".png", bgr)
        if ok:
            out_path.write_bytes(buf.tobytes())
            self._show_toast(f"Saved {fname}")

    # ── UI Render & Audio Sync Tick ────────────────────────────────────────────
    def _paint_bgr_frame(self, frame_bgr: np.ndarray) -> None:
        cw = max(2, self._canvas.winfo_width())
        ch = max(2, self._canvas.winfo_height())
        fh, fw = frame_bgr.shape[:2]
        scale = min(float(cw) / float(fw), float(ch) / float(fh))
        nw = max(1, int(round(fw * scale)))
        nh = max(1, int(round(fh * scale)))

        interp = cv2.INTER_AREA if scale < 0.95 else cv2.INTER_LINEAR
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=interp)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self._video_photo = ImageTk.PhotoImage(pil_img)

        cx = cw // 2
        cy = ch // 2
        if self._canvas_img_id is None:
            self._canvas_img_id = self._canvas.create_image(
                cx, cy, image=self._video_photo, anchor=tk.CENTER
            )
        else:
            self._canvas.coords(self._canvas_img_id, cx, cy)
            self._canvas.itemconfigure(self._canvas_img_id, image=self._video_photo)

    def _redraw_last_frame(self) -> None:
        bgr = self.controller.current_full_res_bgr()
        if bgr is not None:
            self._paint_bgr_frame(bgr)

    def _ui_tick(self) -> None:
        if self._closing:
            return

        # Check async audio extraction completion on main thread
        pending_wav: tuple[int, Path | None] | None = None
        with self._pending_audio_lock:
            if self._pending_audio_result is not None:
                pending_wav = self._pending_audio_result
                self._pending_audio_result = None

        snap = self.controller.get_state_snapshot()
        if pending_wav is not None:
            gen, wav_path = pending_wav
            if gen == snap["source_gen"] and wav_path is not None:
                if self.audio.load_wav(wav_path):
                    self.audio.set_volume(self._volume_var.get(), self._muted_var.get())
                    self._on_speed_change()
                    if snap["playing"]:
                        self.audio.play_from(snap["media_time_s"] * 1000.0)

        # Handle loop wrap or natural end
        if snap["source_gen"] == self._last_source_gen:
            if snap["loop_seq"] != self._last_loop_seq:
                self._last_loop_seq = snap["loop_seq"]
                if self.audio.loaded and snap["playing"]:
                    self.audio.play_from(0.0)
            if snap["ended"] and not self._last_ended:
                self._last_ended = True
                self._play_btn.configure(text="Play")
                if self.audio.loaded:
                    self.audio.stop()
            elif not snap["ended"]:
                self._last_ended = False

        # Gentle A/V drift guard while playing
        now_wall = time.perf_counter()
        if (
            snap["playing"]
            and snap["source_kind"] == "video"
            and self.audio.loaded
            and (now_wall - self._last_audio_sync_wall) >= 0.85
        ):
            self._last_audio_sync_wall = now_wall
            aud_ms = self.audio.position_ms()
            if aud_ms is not None:
                drift_s = abs((aud_ms / 1000.0) - snap["media_time_s"])
                if drift_s > 0.35:
                    self.audio.play_from(snap["media_time_s"] * 1000.0)

        # Paint newest frame
        pkt = self.controller.poll_latest_packet(self._last_packet_seq)
        if pkt is not None:
            self._last_packet_seq = pkt.seq
            self._paint_bgr_frame(pkt.frame_bgr)

            if snap["source_kind"] == "video":
                self._seek_bar.set_state(pkt.media_time_s, snap["duration_s"])
                self._cur_time_lbl.configure(text=_format_time(pkt.media_time_s))

            ep_short = pkt.provider.replace("ExecutionProvider", "")
            if self._compare_holding:
                badge = f"COMPARE ORIGINAL • {pkt.playback_fps:4.1f} FPS • {ep_short}"
                fg = WARNING
            elif pkt.swapped_active:
                badge = (
                    f"LIVE SWAP ({pkt.faces_swapped} face) • "
                    f"{pkt.playback_fps:4.1f} FPS • {pkt.infer_ms:4.1f} ms • {ep_short}"
                )
                fg = SUCCESS
            else:
                mode_tag = "ORIGINAL" if not self._settings.enabled else "NO SOURCE FACE"
                badge = f"{mode_tag} • {pkt.playback_fps:4.1f} FPS • {ep_short}"
                fg = TEXT_MUTED
            self._hud_lbl.configure(text=badge, fg=fg)

        self.root.after(10, self._ui_tick)

    def on_close(self) -> None:
        self._closing = True
        try:
            self.audio.close()
        except Exception:
            pass
        try:
            self.controller.shutdown()
        except Exception:
            pass
        try:
            for item in self._temp_dir.glob("*"):
                item.unlink(missing_ok=True)
            self._temp_dir.rmdir()
        except Exception:
            pass
        self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real-Time FaceSwap Video Player")
    parser.add_argument("--video", type=str, default=None, help="Initial video file to play")
    parser.add_argument("--face", type=str, default=None, help="Initial source face image")
    args = parser.parse_args(argv)

    _enable_windows_dpi_awareness()
    root = tk.Tk()
    FaceswapPlayerApp(root, initial_video=args.video, initial_face=args.face)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
