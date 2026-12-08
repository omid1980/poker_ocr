"""GUI-based calibration workflow."""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from tkinter import font as tkfont
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image, ImageTk  # type: ignore

from .calibration import (
    CalibrationResult,
    build_default_target_list,
    capture_single_frame,
    parse_target_tokens,
    save_layout,
)
from .config import AppConfig, RegionConfig
from .layouts import load_device_layout


DISPLAY_MAX_WIDTH = 4096
DISPLAY_MAX_HEIGHT = 3072
AUTO_REFRESH_MS = 1000
FONT_SCALE = 1.8
ZOOM_CHOICES = ("0.5x", "0.75x", "1.0x", "1.25x", "1.5x", "2.0x", "2.5x", "3.0x")
DEFAULT_ZOOM_CHOICE = "2.0x"
MIN_ZOOM_SCALE = 0.5
MAX_ZOOM_SCALE = 3.0


@dataclass(slots=True)
class Target:
    name: str
    kind: str | None


class CalibrationGUI:
    """Tkinter-based calibration tooling."""

    def __init__(self, config: AppConfig, targets: Sequence[str] | None = None) -> None:
        if not config.capture.device_id:
            raise ValueError("Calibration GUI requires --device-id.")

        self.config = config
        self.device_id = config.capture.device_id
        self.target_tokens = list(targets) if targets else []

        self.root = tk.Tk()
        self.root.title(f"Poker OCR Calibration - {self.device_id}")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._apply_font_scaling()
        self.list_font = tkfont.Font(size=max(int(11 * FONT_SCALE), 16))

        self.player_count_var = tk.IntVar(value=8)
        self.hero_known_var = tk.BooleanVar(value=True)
        self.hero_seat_var = tk.IntVar(value=1)
        self.auto_refresh_var = tk.BooleanVar(value=False)
        self.selection_enabled_var = tk.BooleanVar(value=True)
        self.zoom_choice_var = tk.StringVar(value=DEFAULT_ZOOM_CHOICE)
        self.layout_path: Path | None = config.layout_path
        self.layout_name_var = tk.StringVar(value=config.layout_name or "")
        self._suppress_layout_name_trace = False
        self.layout_name_var.trace_add("write", self._on_layout_name_change)
        self.zoom_choice_var.trace_add("write", self._on_zoom_choice_change)
        self.loaded_layout_path: Path | None = config.layout_path
        if self.layout_path and not self.layout_name_var.get():
            self._suppress_layout_name_trace = True
            self.layout_name_var.set(self.layout_path.stem)
        self.config.layout_path = self.layout_path
        self.config.layout_name = self.layout_name_var.get().strip() or None

        self.frame_image: np.ndarray | None = None
        self.display_image = None  # PhotoImage
        self.display_scale: float = 1.0
        self.selection_start: tuple[int, int] | None = None
        self.selection_rect_id: int | None = None
        self.selection_box: tuple[int, int, int, int] | None = None
        self.canvas_image_id: int | None = None
        self.copied_region_box: tuple[int, int, int, int] | None = None
        self._selection_drag_mode: str | None = None
        self._selection_move_origin: tuple[int, int] | None = None
        self._selection_box_initial: tuple[int, int, int, int] | None = None

        self.targets: List[Target] = []
        self.pending_targets: List[Target] = []
        self.current_target: Target | None = None
        self.saved_regions: Dict[str, RegionConfig] = {}
        self.saved_result: CalibrationResult | None = None
        self.saved_list_names: List[str] = []

        self._build_ui()
        self._load_existing_layout()
        self._rebuild_targets()
        self._schedule_auto_refresh()

    # UI construction -----------------------------------------------------

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=8)
        container.pack(fill=tk.BOTH, expand=True)

        # Canvas for frame preview.
        self.canvas = tk.Canvas(container, width=1430, height=1170, bg="#202020")
        self.canvas.grid(row=0, column=0, rowspan=6, sticky="nsew", padx=(0, 8))
        self.canvas.bind("<Button-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Enter>", lambda _: self.canvas.focus_set())
        self.canvas.bind("<Control-c>", self._on_copy_shortcut)
        self.canvas.bind("<Control-v>", self._on_paste_shortcut)
        self.canvas.bind("<KeyPress-Up>", lambda event: self._on_nudge_shortcut(0, -1, event))
        self.canvas.bind("<KeyPress-Down>", lambda event: self._on_nudge_shortcut(0, 1, event))
        self.canvas.bind("<KeyPress-Left>", lambda event: self._on_nudge_shortcut(-1, 0, event))
        self.canvas.bind("<KeyPress-Right>", lambda event: self._on_nudge_shortcut(1, 0, event))
        self.canvas.bind("<Shift-KeyPress-Up>", lambda event: self._on_nudge_shortcut(0, -10, event))
        self.canvas.bind("<Shift-KeyPress-Down>", lambda event: self._on_nudge_shortcut(0, 10, event))
        self.canvas.bind("<Shift-KeyPress-Left>", lambda event: self._on_nudge_shortcut(-10, 0, event))
        self.canvas.bind("<Shift-KeyPress-Right>", lambda event: self._on_nudge_shortcut(10, 0, event))
        self.canvas.focus_set()

        # Control panel.
        control = ttk.Frame(container)
        control.grid(row=0, column=1, sticky="nsew")

        ttk.Label(control, text="Table seats (2-10):").grid(row=0, column=0, sticky="w")
        seat_spin = ttk.Spinbox(control, from_=2, to=10, textvariable=self.player_count_var, width=5)
        seat_spin.grid(row=0, column=1, sticky="w")
        seat_spin.bind("<FocusOut>", lambda _: self._rebuild_targets())
        seat_spin.bind("<Return>", lambda _: self._rebuild_targets())

        ttk.Checkbutton(
            control,
            text="Hero seat known",
            variable=self.hero_known_var,
            command=self._on_hero_known_toggle,
        ).grid(row=1, column=0, columnspan=2, sticky="w")

        ttk.Label(control, text="Hero seat:").grid(row=2, column=0, sticky="w")
        self.hero_spin = ttk.Spinbox(control, from_=1, to=10, textvariable=self.hero_seat_var, width=5)
        self.hero_spin.grid(row=2, column=1, sticky="w")
        self.hero_spin.bind("<FocusOut>", lambda _: self._rebuild_targets())
        self.hero_spin.bind("<Return>", lambda _: self._rebuild_targets())

        ttk.Label(control, text="Layout name:").grid(row=3, column=0, sticky="w")
        layout_name_frame = ttk.Frame(control)
        layout_name_frame.grid(row=3, column=1, sticky="ew")
        self.layout_name_entry = ttk.Entry(layout_name_frame, textvariable=self.layout_name_var)
        self.layout_name_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(layout_name_frame, text="Clear", command=self.clear_layout_selection).pack(side=tk.RIGHT, padx=(4, 0))

        ttk.Button(control, text="Load Layout...", command=self.browse_layout).grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        self.layout_info_label = ttk.Label(control, text=self._current_layout_label(), foreground="#555555")
        self.layout_info_label.grid(row=5, column=0, columnspan=2, sticky="w", pady=(0, 4))

        ttk.Checkbutton(
            control,
            text="Auto refresh frame",
            variable=self.auto_refresh_var,
        ).grid(row=6, column=0, columnspan=2, sticky="w")

        ttk.Checkbutton(
            control,
            text="Enable selection",
            variable=self.selection_enabled_var,
        ).grid(row=7, column=0, columnspan=2, sticky="w")

        ttk.Label(control, text="Zoom:").grid(row=8, column=0, sticky="w")
        self.zoom_combo = ttk.Combobox(
            control,
            textvariable=self.zoom_choice_var,
            values=ZOOM_CHOICES,
            state="readonly",
            width=6,
        )
        self.zoom_combo.grid(row=8, column=1, sticky="ew")
        if DEFAULT_ZOOM_CHOICE in ZOOM_CHOICES:
            self.zoom_combo.current(ZOOM_CHOICES.index(DEFAULT_ZOOM_CHOICE))

        ttk.Button(control, text="Capture Frame", command=self.capture_frame).grid(row=9, column=0, columnspan=2, pady=(4, 4), sticky="ew")
        ttk.Button(control, text="Reload Layout", command=self.reload_layout).grid(row=10, column=0, columnspan=2, pady=(0, 8), sticky="ew")

        ttk.Label(control, text="Pending regions:").grid(row=11, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.pending_list = tk.Listbox(control, height=10, font=self.list_font)
        self.pending_list.grid(row=12, column=0, columnspan=2, sticky="nsew")
        self.pending_list.bind("<<ListboxSelect>>", self._on_select_from_list)

        ttk.Label(control, text="Region name:").grid(row=13, column=0, sticky="w", pady=(8, 0))
        self.name_var = tk.StringVar()
        ttk.Entry(control, textvariable=self.name_var).grid(row=13, column=1, sticky="ew")

        ttk.Label(control, text="Kind:").grid(row=14, column=0, sticky="w")
        self.kind_var = tk.StringVar()
        ttk.Entry(control, textvariable=self.kind_var).grid(row=14, column=1, sticky="ew")

        copy_frame = ttk.Frame(control)
        copy_frame.grid(row=15, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        ttk.Button(copy_frame, text="Copy Selection", command=self.copy_selection).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        ttk.Button(copy_frame, text="Paste Selection", command=self.paste_selection).pack(side=tk.LEFT, expand=True, fill=tk.X)

        ttk.Button(control, text="Save Selection", command=self.save_selection).grid(row=16, column=0, columnspan=2, sticky="ew", pady=(4, 2))
        ttk.Button(control, text="Save Layout & Exit", command=self.finalize).grid(row=17, column=0, columnspan=2, sticky="ew", pady=(12, 0))

        ttk.Label(control, text="Saved regions:").grid(row=18, column=0, columnspan=2, sticky="w", pady=(12, 0))
        self.saved_list = tk.Listbox(control, height=10, font=self.list_font)
        self.saved_list.grid(row=19, column=0, columnspan=2, sticky="nsew")
        self.saved_list.bind("<<ListboxSelect>>", self._on_saved_select)
        ttk.Button(control, text="Re-select Saved Region", command=self.reset_saved_region).grid(row=20, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        container.columnconfigure(0, weight=3)
        container.columnconfigure(1, weight=2)
        container.rowconfigure(5, weight=1)
        control.columnconfigure(1, weight=1)
        control.rowconfigure(12, weight=1)
        control.rowconfigure(19, weight=1)

        self._update_layout_info()
        self._on_hero_known_toggle()

    def _apply_font_scaling(self) -> None:
        try:
            current_scaling = float(self.root.tk.call("tk", "scaling"))
            target_scaling = max(current_scaling, FONT_SCALE)
            if target_scaling != current_scaling:
                self.root.tk.call("tk", "scaling", target_scaling)
        except tk.TclError:
            pass

        base_fonts = (
            "TkDefaultFont",
            "TkMenuFont",
            "TkTextFont",
            "TkFixedFont",
            "TkHeadingFont",
            "TkTooltipFont",
        )
        for name in base_fonts:
            try:
                font_obj = tkfont.nametofont(name)
            except tk.TclError:
                continue
            new_size = max(int(font_obj.cget("size") * FONT_SCALE), 16)
            font_obj.configure(size=new_size)

    # Data loading --------------------------------------------------------

    def _load_existing_layout(self, overwrite: bool = False) -> None:
        layout = load_device_layout(
            self.device_id,
            layout_name=self.config.layout_name,
            layout_path=self.config.layout_path,
        )
        if overwrite:
            self.saved_regions.clear()
        if not layout:
            if overwrite:
                self.loaded_layout_path = None
                self._refresh_saved_list()
                self._update_layout_info()
            return
        if layout.reference_resolution:
            self.config.capture.reference_resolution = layout.reference_resolution
        self.loaded_layout_path = layout.source
        max_seat = 0
        for name, region in layout.regions.items():
            self.saved_regions[name] = region
            match = re.match(r"seat(\d+)_", name)
            if match:
                max_seat = max(max_seat, int(match.group(1)))
        if max_seat:
            self.player_count_var.set(min(max(max_seat, 2), 10))
            if self.hero_seat_var.get() > max_seat:
                self.hero_seat_var.set(max_seat)
        self._refresh_saved_list()
        self._update_layout_info()

    def reload_layout(self) -> None:
        self.config.layout_name = self.layout_name_var.get().strip() or None
        self.config.layout_path = self.layout_path
        self._load_existing_layout(overwrite=True)
        self._rebuild_targets()
        if self.frame_image is not None:
            self._render_frame()
        self._update_layout_info()

    def _rebuild_targets(self) -> None:
        count = max(min(self.player_count_var.get(), 10), 2)
        self.player_count_var.set(count)
        hero = self.hero_seat_var.get() if self.hero_known_var.get() else 0
        if hero and (hero < 1 or hero > count):
            hero = 1
            self.hero_seat_var.set(hero)

        if self.target_tokens:
            targets = parse_target_tokens(self.target_tokens)
        else:
            targets = build_default_target_list(self.saved_regions, count, hero or None)

        self.targets = [Target(name=t[0], kind=t[1]) for t in targets]
        self.pending_targets = [target for target in self.targets if target.name not in self.saved_regions]
        self._update_pending_list()
        self._advance_to_next()

    # Frame capture -------------------------------------------------------

    def capture_frame(self) -> None:
        try:
            frame = capture_single_frame(self.config.capture)
        except RuntimeError as exc:
            messagebox.showerror("Capture Error", str(exc), parent=self.root)
            return
        self.frame_image = frame
        self._render_frame()

    def _render_frame(self) -> None:
        if self.frame_image is None:
            return
        frame = self.frame_image
        height, width = frame.shape[:2]
        zoom_factor = self._current_zoom_factor()
        max_scale = min(DISPLAY_MAX_WIDTH / width, DISPLAY_MAX_HEIGHT / height)
        if max_scale <= 0:
            scale = 1.0
        else:
            scale = min(max_scale, zoom_factor)
        display_width = max(int(round(width * scale)), 1)
        display_height = max(int(round(height * scale)), 1)
        pil_frame = Image.fromarray(frame)
        if display_width != width or display_height != height:
            resample = Image.Resampling.BILINEAR if scale < 1.0 else Image.Resampling.BICUBIC
            display = pil_frame.resize(
                (display_width, display_height),
                resample,
            )
        else:
            display = pil_frame
        self.display_scale = scale
        self.display_image = ImageTk.PhotoImage(display)
        self.canvas.config(width=display_width, height=display_height)
        if self.canvas_image_id is not None:
            self.canvas.delete(self.canvas_image_id)
        self.canvas_image_id = self.canvas.create_image(0, 0, image=self.display_image, anchor=tk.NW)
        self._redraw_saved_regions()

    def _current_layout_label(self) -> str:
        if self.layout_path:
            return f"Layout file: {self.layout_path.name}"
        if self.loaded_layout_path:
            return f"Layout file: {self.loaded_layout_path.name}"
        if self.config.layout_name:
            return f"Layout name: {self.config.layout_name}"
        return "Layout: default"

    def _update_layout_info(self) -> None:
        if hasattr(self, "layout_info_label"):
            self.layout_info_label.config(text=self._current_layout_label())

    def _on_layout_name_change(self, *_: object) -> None:
        if getattr(self, "_suppress_layout_name_trace", False):
            self._suppress_layout_name_trace = False
            return
        name = self.layout_name_var.get().strip()
        if name:
            self.config.layout_name = name
            self.layout_path = None
            self.config.layout_path = None
        else:
            self.config.layout_name = None
        self._update_layout_info()

    def browse_layout(self) -> None:
        initial_dir = self._default_layout_dir()
        path_str = filedialog.askopenfilename(
            title="Select layout JSON",
            filetypes=[("Layout JSON", "*.json"), ("All files", "*.*")],
            initialdir=initial_dir,
        )
        if not path_str:
            return
        path = Path(path_str)
        self.layout_path = path
        self.config.layout_path = path
        self.loaded_layout_path = path
        self._suppress_layout_name_trace = True
        self.layout_name_var.set(path.stem)
        self.config.layout_name = self.layout_name_var.get().strip() or None
        self._update_layout_info()
        self.reload_layout()

    def clear_layout_selection(self) -> None:
        self.layout_path = None
        self.config.layout_path = None
        self.loaded_layout_path = None
        self.layout_name_var.set("")
        self.config.layout_name = None
        self.reload_layout()

    def _default_layout_dir(self) -> str:
        path = Path("config/layouts").expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def _on_zoom_choice_change(self, *_: object) -> None:
        if self.selection_rect_id is not None:
            self.canvas.delete(self.selection_rect_id)
            self.selection_rect_id = None
        self.selection_box = None
        if self.frame_image is None:
            return
        self._render_frame()

    def _current_zoom_factor(self) -> float:
        raw_value = self.zoom_choice_var.get().strip().lower().replace("\u00d7", "x")
        if not raw_value:
            raw_value = DEFAULT_ZOOM_CHOICE.lower()
        if raw_value.endswith("x"):
            raw_value = raw_value[:-1]
        try:
            factor = float(raw_value)
        except ValueError:
            default_value = DEFAULT_ZOOM_CHOICE.lower().rstrip("x")
            factor = float(default_value or "1.0")
        return max(min(factor, MAX_ZOOM_SCALE), MIN_ZOOM_SCALE)

    # Selection handling --------------------------------------------------

    def _canvas_dimensions(self) -> tuple[int, int]:
        if self.display_image is not None:
            return self.display_image.width(), self.display_image.height()
        return self.canvas.winfo_width(), self.canvas.winfo_height()

    def _set_selection_box(
        self,
        left: float,
        top: float,
        right: float,
        bottom: float,
        *,
        draw: bool = True,
    ) -> None:
        width, height = self._canvas_dimensions()
        width = max(width, 1)
        height = max(height, 1)
        left = max(0, min(int(round(left)), width - 1))
        top = max(0, min(int(round(top)), height - 1))
        right = max(0, min(int(round(right)), width))
        bottom = max(0, min(int(round(bottom)), height))
        if right <= left:
            right = min(left + 1, width)
        if bottom <= top:
            bottom = min(top + 1, height)
        self.selection_box = (left, top, right, bottom)
        if not draw:
            return
        if self.selection_rect_id is None:
            self.selection_rect_id = self.canvas.create_rectangle(left, top, right, bottom, outline="#00ff00", width=2)
        else:
            self.canvas.coords(self.selection_rect_id, left, top, right, bottom)

    def _point_in_selection(self, x: int, y: int) -> bool:
        if self.selection_box is None:
            return False
        left, top, right, bottom = self.selection_box
        return left <= x <= right and top <= y <= bottom

    def _compute_region_box_from_selection(self) -> tuple[int, int, int, int] | None:
        if self.selection_box is None:
            return None
        scale = self.display_scale or 1.0
        if scale <= 0:
            scale = 1.0
        factor = 1.0 / scale
        left, top, right, bottom = self.selection_box
        x = int(round(left * factor))
        y = int(round(top * factor))
        w = int(round((right - left) * factor))
        h = int(round((bottom - top) * factor))
        if w <= 0 or h <= 0:
            return None
        return x, y, w, h

    def _nudge_selection(self, dx: int, dy: int) -> bool:
        if self.selection_box is None:
            return False
        left, top, right, bottom = self.selection_box
        self._set_selection_box(left + dx, top + dy, right + dx, bottom + dy, draw=True)
        return True

    def _on_copy_shortcut(self, event: object) -> str | None:
        if self.root.focus_get() not in (self.canvas, None):
            return None
        self.copy_selection()
        return "break"

    def _on_paste_shortcut(self, event: object) -> str | None:
        if self.root.focus_get() not in (self.canvas, None):
            return None
        self.paste_selection()
        return "break"

    def _on_nudge_shortcut(self, dx: int, dy: int, event: object) -> str | None:
        if self.root.focus_get() != self.canvas:
            return None
        if self._nudge_selection(dx, dy):
            return "break"
        return None

    def _on_canvas_press(self, event) -> None:
        if not self.selection_enabled_var.get() or self.display_image is None:
            return
        self.canvas.focus_set()
        if self.selection_box and self._point_in_selection(event.x, event.y):
            self._selection_drag_mode = "move"
            self._selection_move_origin = (event.x, event.y)
            self._selection_box_initial = self.selection_box
            return
        self._selection_drag_mode = "new"
        self.selection_start = (event.x, event.y)
        if self.selection_rect_id is not None:
            self.canvas.delete(self.selection_rect_id)
            self.selection_rect_id = None
        self.selection_box = None

    def _on_canvas_drag(self, event) -> None:
        if not self.selection_enabled_var.get() or self.selection_start is None:
            if self._selection_drag_mode == "move" and self.selection_box is not None and self._selection_box_initial is not None and self._selection_move_origin is not None:
                dx = event.x - self._selection_move_origin[0]
                dy = event.y - self._selection_move_origin[1]
                left, top, right, bottom = self._selection_box_initial
                self._set_selection_box(left + dx, top + dy, right + dx, bottom + dy)
            return
        if self._selection_drag_mode != "new":
            return
        x0, y0 = self.selection_start
        x1, y1 = event.x, event.y
        left = min(x0, x1)
        top = min(y0, y1)
        right = max(x0, x1)
        bottom = max(y0, y1)
        self._set_selection_box(left, top, right, bottom, draw=True)

    def _on_canvas_release(self, event) -> None:
        if not self.selection_enabled_var.get():
            return
        if self._selection_drag_mode == "move":
            self._selection_drag_mode = None
            self._selection_move_origin = None
            self._selection_box_initial = None
            return
        if self.selection_start is None:
            return
        x0, y0 = self.selection_start
        x1, y1 = event.x, event.y
        self.selection_start = None
        self._selection_drag_mode = None
        if abs(x1 - x0) < 3 or abs(y1 - y0) < 3:
            messagebox.showinfo("Selection", "Drag to define a rectangle.", parent=self.root)
            return
        left = min(x0, x1)
        top = min(y0, y1)
        right = max(x0, x1)
        bottom = max(y0, y1)
        self._set_selection_box(left, top, right, bottom, draw=True)

    # Target management ---------------------------------------------------

    def _advance_to_next(self) -> None:
        if not self.pending_targets:
            self.current_target = None
            self.name_var.set("")
            self.kind_var.set("")
            return
        target = self.pending_targets[0]
        self.current_target = target
        self.name_var.set(target.name)
        self.kind_var.set(target.kind or "")
        if self.selection_rect_id is not None:
            self.canvas.delete(self.selection_rect_id)
            self.selection_rect_id = None
        self.selection_box = None
        if self.pending_list.size() > 0:
            self.pending_list.selection_clear(0, tk.END)
            self.pending_list.selection_set(0)

    def _on_select_from_list(self, event) -> None:
        if not self.pending_list.curselection():
            return
        idx = self.pending_list.curselection()[0]
        if idx >= len(self.pending_targets):
            return
        target = self.pending_targets[idx]
        self.current_target = target
        self.name_var.set(target.name)
        self.kind_var.set(target.kind or "")

    def copy_selection(self) -> None:
        region_box = self._compute_region_box_from_selection()
        if region_box is None:
            messagebox.showinfo("Calibration", "Draw a valid selection before copying.", parent=self.root)
            return
        self.copied_region_box = region_box

    def paste_selection(self) -> None:
        if self.frame_image is None:
            messagebox.showwarning("Calibration", "Capture a frame first.", parent=self.root)
            return
        if self.copied_region_box is None:
            messagebox.showinfo("Calibration", "Copy a selection first (Ctrl+C).", parent=self.root)
            return
        scale = self.display_scale or 1.0
        if scale <= 0:
            scale = 1.0
        x, y, w, h = self.copied_region_box
        left = x * scale
        top = y * scale
        right = (x + w) * scale
        bottom = (y + h) * scale
        self._set_selection_box(left, top, right, bottom, draw=True)

    def save_selection(self) -> None:
        if self.frame_image is None:
            messagebox.showwarning("Calibration", "Capture a frame first.", parent=self.root)
            return
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Calibration", "Region name cannot be empty.", parent=self.root)
            return
        kind = self.kind_var.get().strip() or "generic"
        region_box = self._compute_region_box_from_selection()
        if region_box is None:
            messagebox.showinfo("Calibration", "Draw a rectangle on the frame.", parent=self.root)
            return
        x, y, w, h = region_box
        existing = self.saved_regions.get(name)
        preprocessing = dict(existing.preprocessing) if existing else {}
        region = RegionConfig(
            name=name,
            box=(x, y, w, h),
            kind=kind,
            preprocessing=preprocessing,
        )
        self.saved_regions[name] = region
        self._refresh_saved_list()
        if self.current_target and self.current_target in self.pending_targets:
            self.pending_targets.remove(self.current_target)
            self._update_pending_list()
        self._advance_to_next()

    def finalize(self) -> None:
        if not self.saved_regions:
            messagebox.showwarning("Calibration", "No regions saved yet.", parent=self.root)
            return
        reference_resolution = (
            self.config.capture.reference_resolution
            if self.config.capture.reference_resolution
            else (self.frame_image.shape[1], self.frame_image.shape[0]) if self.frame_image is not None else (0, 0)
        )
        if reference_resolution == (0, 0):
            messagebox.showerror("Calibration", "Capture a frame before saving.", parent=self.root)
            return
        output_path = self._save_layout(reference_resolution)
        messagebox.showinfo("Calibration", f"Layout saved to {output_path}", parent=self.root)
        self.root.quit()

    # Helpers -------------------------------------------------------------

    def _refresh_saved_list(self) -> None:
        self.saved_list.delete(0, tk.END)
        self.saved_list_names = []
        for name, region in sorted(self.saved_regions.items()):
            self.saved_list.insert(tk.END, f"{name}: {region.box} ({region.kind})")
            self.saved_list_names.append(name)
        self._redraw_saved_regions()

    def _update_pending_list(self) -> None:
        self.pending_list.delete(0, tk.END)
        for target in self.pending_targets:
            label = f"{target.name}"
            if target.kind:
                label += f" ({target.kind})"
            self.pending_list.insert(tk.END, label)

    def _on_hero_known_toggle(self) -> None:
        state = "normal" if self.hero_known_var.get() else "disabled"
        self.hero_spin.config(state=state)
        self._rebuild_targets()

    def _redraw_saved_regions(self) -> None:
        if self.frame_image is None or self.display_image is None:
            return
        self.canvas.delete("saved-box")
        scale = self.display_scale or 1.0
        for region in self.saved_regions.values():
            x, y, w, h = region.box
            left = int(round(x * scale))
            top = int(round(y * scale))
            right = int(round((x + w) * scale))
            bottom = int(round((y + h) * scale))
            self.canvas.create_rectangle(left, top, right, bottom, outline="#ffaa00", width=1, tags="saved-box")

    def _schedule_auto_refresh(self) -> None:
        if self.auto_refresh_var.get():
            self.capture_frame()
        self.root.after(AUTO_REFRESH_MS, self._schedule_auto_refresh)

    def _on_saved_select(self, event) -> None:
        if not self.saved_list.curselection():
            return
        idx = self.saved_list.curselection()[0]
        if idx >= len(self.saved_list_names):
            return
        name = self.saved_list_names[idx]
        region = self.saved_regions.get(name)
        if not region:
            return
        self.name_var.set(name)
        self.kind_var.set(region.kind)
        self.current_target = Target(name=name, kind=region.kind)
        if self.selection_rect_id is not None:
            self.canvas.delete(self.selection_rect_id)
            self.selection_rect_id = None
        self.selection_box = None

    def reset_saved_region(self) -> None:
        if not self.saved_list.curselection():
            messagebox.showinfo("Calibration", "Select a saved region to re-select.", parent=self.root)
            return
        idx = self.saved_list.curselection()[0]
        if idx >= len(self.saved_list_names):
            return
        name = self.saved_list_names[idx]
        region = self.saved_regions.pop(name, None)
        if region is None:
            return
        self._refresh_saved_list()
        if not any(target.name == name for target in self.pending_targets):
            self.pending_targets.insert(0, Target(name=name, kind=region.kind))
        self._update_pending_list()
        if self.pending_targets:
            self.pending_list.selection_clear(0, tk.END)
            self.pending_list.selection_set(0)
            self.current_target = self.pending_targets[0]
        else:
            self.current_target = Target(name=name, kind=region.kind)
        self.name_var.set(name)
        self.kind_var.set(region.kind)
        if self.selection_rect_id is not None:
            self.canvas.delete(self.selection_rect_id)
            self.selection_rect_id = None
        self.selection_box = None

    def _save_layout(self, reference_resolution: tuple[int, int]) -> Path:
        self.config.layout_name = self.layout_name_var.get().strip() or None
        self.config.layout_path = self.layout_path
        path = save_layout(
            device_id=self.device_id,
            regions=self.saved_regions,
            reference_resolution=reference_resolution,
            layout_name=self.config.layout_name,
            layout_path=self.config.layout_path,
        )
        self.config.regions = self.saved_regions
        self.config.capture.reference_resolution = reference_resolution
        self.saved_result = CalibrationResult(
            regions=self.saved_regions,
            reference_resolution=reference_resolution,
            output_path=path,
        )
        self.loaded_layout_path = path
        self._update_layout_info()
        return path

    def _on_close(self) -> None:
        if messagebox.askokcancel("Quit Calibration", "Exit without saving?"):
            self.root.quit()

    # Public API ----------------------------------------------------------

    def run(self) -> CalibrationResult | None:
        try:
            self.capture_frame()
        except RuntimeError:
            pass
        self.root.mainloop()
        if self.saved_result:
            return self.saved_result
        if not self.saved_regions:
            return None
        reference_resolution = self.config.capture.reference_resolution
        if not reference_resolution and self.frame_image is not None:
            reference_resolution = (self.frame_image.shape[1], self.frame_image.shape[0])
        if not reference_resolution:
            return None
        output_path = self._save_layout(reference_resolution)
        return self.saved_result


def run_calibration_gui(config: AppConfig, targets: Sequence[str] | None = None) -> CalibrationResult | None:
    gui = CalibrationGUI(config=config, targets=targets)
    return gui.run()
