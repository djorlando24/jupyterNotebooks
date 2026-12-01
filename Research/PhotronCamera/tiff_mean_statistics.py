#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
    Temporal Mean and Standard Deviation from TIFF movie
    
    @author Daniel Duke <daniel.duke@monash.edu>
    @copyright (c) 2026 Monash University
    @license GPL-3.0+
    @version 0.0.1
    @date 02/12/2026

    Multiphase Flow Lab
    Department of Mechanical and Aerospace Engineering
    Monash University, Australia

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.

    Version history:
        02/12/2026 - First version.
"""

     
import argparse
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, ScalarFormatter
from matplotlib.widgets import RectangleSelector
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import tifffile


PERCEPTUALLY_UNIFORM_CMAPS = [
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",
]


class TiffStackAnalyzerApp(tk.Tk):
    def __init__(self, initial_file: str | None = None):
        super().__init__()
        self.title("TIFF Stack Intensity Analyzer (uint16)")
        self.geometry("1260x760")
        self.minsize(1020, 620)

        # Data & loading state
        self.is_loading: bool = False
        self.mean_img: np.ndarray | None = None
        self.std_img: np.ndarray | None = None
        self.filepath: str | None = None
        self.n_frames: int = 0

        # ROI normalization state (canonical unflipped pixel bounds: r0, r1, c0, c1)
        self.roi_bounds: tuple[int, int, int, int] | None = None
        self.norm_factor: float | None = None
        self.roi_status_var = tk.StringVar(value="Off (drag on Mean)")

        # View state
        self.flip_h = False
        self.flip_v = False
        self.invert_mean_var = tk.BooleanVar(value=False)
        self.cmap_var = tk.StringVar(value="viridis")
        self.use_mm_var = tk.BooleanVar(value=False)
        self.px_per_mm_var = tk.StringVar(value="10.0")

        # Colorbar limit state (auto-scaling enabled by default)
        self.mean_auto_var = tk.BooleanVar(value=True)
        self.mean_min_var = tk.StringVar(value="")
        self.mean_max_var = tk.StringVar(value="")

        self.std_auto_var = tk.BooleanVar(value=True)
        self.std_min_var = tk.StringVar(value="")
        self.std_max_var = tk.StringVar(value="")

        # Matplotlib artists & widgets
        self.im_mean = None
        self.im_std = None
        self.cbar_mean = None
        self.cbar_std = None
        self.roi_selector: RectangleSelector | None = None

        self._build_ui()

        if initial_file:
            self.after(50, self._load_file, initial_file)

    def _build_ui(self):
        # --- Primary Control Bar ---
        ctrl_frame = ttk.Frame(self, padding=(10, 8, 10, 4))
        ctrl_frame.pack(side=tk.TOP, fill=tk.X)

        self.btn_open = ttk.Button(
            ctrl_frame, text="Open TIFF Stack...", command=self._on_open_file
        )
        self.btn_open.pack(side=tk.LEFT, padx=(0, 10))

        # Colormap selector
        ttk.Label(ctrl_frame, text="Colormap:").pack(side=tk.LEFT, padx=(0, 4))
        cmap_combo = ttk.Combobox(
            ctrl_frame,
            textvariable=self.cmap_var,
            values=PERCEPTUALLY_UNIFORM_CMAPS,
            state="readonly",
            width=10,
        )
        cmap_combo.pack(side=tk.LEFT, padx=(0, 10))
        cmap_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_display())

        # Flip buttons & Mean color scale inversion
        self.btn_flip_h = ttk.Button(
            ctrl_frame, text="Flip Horizontal", command=self._toggle_flip_h, state=tk.DISABLED
        )
        self.btn_flip_h.pack(side=tk.LEFT, padx=2)

        self.btn_flip_v = ttk.Button(
            ctrl_frame, text="Flip Vertical", command=self._toggle_flip_v, state=tk.DISABLED
        )
        self.btn_flip_v.pack(side=tk.LEFT, padx=(2, 10))

        self.chk_invert_mean = ttk.Checkbutton(
            ctrl_frame,
            text="Invert Mean",
            variable=self.invert_mean_var,
            command=self._on_invert_mean_toggle,
            state=tk.DISABLED,
        )
        self.chk_invert_mean.pack(side=tk.LEFT, padx=(0, 12))

        # Spatial scaling controls
        chk_mm = ttk.Checkbutton(
            ctrl_frame,
            text="Scale axes to mm",
            variable=self.use_mm_var,
            command=self._on_scale_change,
        )
        chk_mm.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Label(ctrl_frame, text="px/mm:").pack(side=tk.LEFT, padx=(0, 3))
        entry_scale = ttk.Entry(ctrl_frame, textvariable=self.px_per_mm_var, width=8)
        entry_scale.pack(side=tk.LEFT, padx=(0, 4))
        entry_scale.bind("<Return>", lambda _e: self._on_scale_change())

        btn_apply_scale = ttk.Button(
            ctrl_frame, text="Apply", width=6, command=self._on_scale_change
        )
        btn_apply_scale.pack(side=tk.LEFT, padx=(0, 10))

        # Save button
        self.btn_save = ttk.Button(
            ctrl_frame,
            text="Save False-Color Images...",
            command=self._on_save_images,
            state=tk.DISABLED,
        )
        self.btn_save.pack(side=tk.RIGHT)

        # --- Secondary Control Bar: Colorbar Clipping & ROI Normalization ---
        clim_frame = ttk.Frame(self, padding=(10, 2, 10, 6))
        clim_frame.pack(side=tk.TOP, fill=tk.X)

        # Mean colorbar limits
        ttk.Label(clim_frame, text="Mean Limits:").pack(side=tk.LEFT, padx=(0, 4))
        self.chk_mean_auto = ttk.Checkbutton(
            clim_frame,
            text="Auto",
            variable=self.mean_auto_var,
            command=self._on_clim_auto_toggle,
            state=tk.DISABLED,
        )
        self.chk_mean_auto.pack(side=tk.LEFT, padx=(0, 4))

        ttk.Label(clim_frame, text="Min:").pack(side=tk.LEFT, padx=(0, 2))
        self.entry_mean_min = ttk.Entry(
            clim_frame, textvariable=self.mean_min_var, width=8, state=tk.DISABLED
        )
        self.entry_mean_min.pack(side=tk.LEFT, padx=(0, 4))
        self.entry_mean_min.bind("<Return>", lambda _e: self._update_display())

        ttk.Label(clim_frame, text="Max:").pack(side=tk.LEFT, padx=(0, 2))
        self.entry_mean_max = ttk.Entry(
            clim_frame, textvariable=self.mean_max_var, width=8, state=tk.DISABLED
        )
        self.entry_mean_max.pack(side=tk.LEFT, padx=(0, 12))
        self.entry_mean_max.bind("<Return>", lambda _e: self._update_display())

        # Std Dev colorbar limits
        ttk.Label(clim_frame, text="Std Dev Limits:").pack(side=tk.LEFT, padx=(0, 4))
        self.chk_std_auto = ttk.Checkbutton(
            clim_frame,
            text="Auto",
            variable=self.std_auto_var,
            command=self._on_clim_auto_toggle,
            state=tk.DISABLED,
        )
        self.chk_std_auto.pack(side=tk.LEFT, padx=(0, 4))

        ttk.Label(clim_frame, text="Min:").pack(side=tk.LEFT, padx=(0, 2))
        self.entry_std_min = ttk.Entry(
            clim_frame, textvariable=self.std_min_var, width=8, state=tk.DISABLED
        )
        self.entry_std_min.pack(side=tk.LEFT, padx=(0, 4))
        self.entry_std_min.bind("<Return>", lambda _e: self._update_display())

        ttk.Label(clim_frame, text="Max:").pack(side=tk.LEFT, padx=(0, 2))
        self.entry_std_max = ttk.Entry(
            clim_frame, textvariable=self.std_max_var, width=8, state=tk.DISABLED
        )
        self.entry_std_max.pack(side=tk.LEFT, padx=(0, 6))
        self.entry_std_max.bind("<Return>", lambda _e: self._update_display())

        self.btn_apply_clim = ttk.Button(
            clim_frame,
            text="Apply Limits",
            command=self._update_display,
            state=tk.DISABLED,
        )
        self.btn_apply_clim.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Separator(clim_frame, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=6, pady=2
        )

        # ROI Normalization controls
        ttk.Label(clim_frame, text="ROI Norm:").pack(side=tk.LEFT, padx=(4, 4))
        ttk.Label(
            clim_frame, textvariable=self.roi_status_var, width=18
        ).pack(side=tk.LEFT, padx=(0, 4))

        self.btn_reset_norm = ttk.Button(
            clim_frame,
            text="Reset Norm",
            command=self._reset_normalization,
            state=tk.DISABLED,
        )
        self.btn_reset_norm.pack(side=tk.LEFT)

        # --- Matplotlib Figure Area ---
        fig_frame = ttk.Frame(self)
        fig_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(0, 4))

        self.fig = Figure(figsize=(11, 5.5), dpi=100)
        self.ax_mean = self.fig.add_subplot(1, 2, 1)
        self.ax_std = self.fig.add_subplot(1, 2, 2)

        self.ax_mean.set_title("Temporal Mean Intensity")
        self.ax_std.set_title("Temporal Standard Deviation")
        self.fig.tight_layout(pad=2.5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=fig_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, fig_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)

        # --- Bottom Status & Progress Bar ---
        status_frame = ttk.Frame(self, padding=(10, 4))
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)

        self.status_var = tk.StringVar(value="Ready. Open a uint16 TIFF stack to begin.")
        ttk.Label(status_frame, textvariable=self.status_var).pack(side=tk.LEFT)

        self.progress = ttk.Progressbar(
            status_frame, orient=tk.HORIZONTAL, length=240, mode="determinate"
        )
        self.progress.pack(side=tk.RIGHT)

    # --- File Loading & Streaming Statistics ---
    def _on_open_file(self):
        if self.is_loading:
            return

        path = filedialog.askopenfilename(
            title="Select uint16 TIFF Image Stack",
            filetypes=[
                ("TIFF files", "*.tif *.tiff *.btf"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self._load_file(path)

    def _load_file(self, path: str):
        if self.is_loading:
            return

        if not os.path.isfile(path):
            messagebox.showerror("File Not Found", f"TIFF file does not exist:\n{path}")
            return

        self.is_loading = True
        self._set_controls_enabled(False)
        self.progress["value"] = 0
        self.status_var.set(f"Loading {os.path.basename(path)}...")

        worker = threading.Thread(
            target=self._compute_stack_stats, args=(path,), daemon=True
        )
        worker.start()

    def _compute_stack_stats(self, path: str):
        try:
            with tifffile.TiffFile(path) as tif:
                series = tif.series[0]
                if series.dtype != np.uint16:
                    raise ValueError(
                        f"Expected uint16 image stack, but found dtype '{series.dtype}'."
                    )

                pages = series.pages
                n_frames = len(pages)
                if n_frames == 0:
                    raise ValueError("The selected TIFF file contains no image frames.")

                first_frame = pages[0].asarray()
                if first_frame.ndim != 2:
                    raise ValueError(
                        f"Expected 2D frames per page, got shape {first_frame.shape}."
                    )

                # Welford's online algorithm in float64 for memory-safe exact variance
                mean = np.zeros(first_frame.shape, dtype=np.float64)
                m2 = np.zeros(first_frame.shape, dtype=np.float64)

                update_interval = max(1, n_frames // 100)

                for idx, page in enumerate(pages, start=1):
                    frame = page.asarray().astype(np.float64)
                    delta = frame - mean
                    mean += delta / idx
                    delta2 = frame - mean
                    m2 += delta * delta2

                    if idx % update_interval == 0 or idx == n_frames:
                        pct = (idx / n_frames) * 100.0
                        self.after(0, self._update_progress, pct, idx, n_frames)

                std = (
                    np.sqrt(m2 / (n_frames - 1))
                    if n_frames > 1
                    else np.zeros_like(mean)
                )

            self.after(0, self._on_stats_ready, path, mean, std, n_frames)

        except Exception as exc:
            self.after(0, self._on_load_error, str(exc))

    def _update_progress(self, pct: float, current: int, total: int):
        self.progress["value"] = pct
        self.status_var.set(f"Processing frame {current} / {total}...")

    def _on_load_error(self, message: str):
        self.is_loading = False
        self.progress["value"] = 0
        self.status_var.set("Error loading file.")
        self._set_controls_enabled(self.mean_img is not None)
        messagebox.showerror("TIFF Load Error", message)

    def _on_stats_ready(
        self, path: str, mean: np.ndarray, std: np.ndarray, n_frames: int
    ):
        self.is_loading = False
        self.filepath = path
        self.mean_img = mean
        self.std_img = std
        self.n_frames = n_frames
        self.flip_h = False
        self.flip_v = False

        # Reset ROI normalization & colorbar scaling on new file load
        self.roi_bounds = None
        self.norm_factor = None
        self.roi_status_var.set("Off (drag on Mean)")
        self.mean_auto_var.set(True)
        self.std_auto_var.set(True)

        self._init_plots()
        self._set_controls_enabled(True)
        self._update_display()

        h, w = mean.shape
        self.status_var.set(
            f"Loaded: {os.path.basename(path)} | {n_frames} frames | {w} × {h} px | uint16"
        )

    # --- ROI Selection & Normalization ---
    def _on_roi_selected(self, eclick, erelease):
        if self.mean_img is None:
            return
        if eclick.xdata is None or erelease.xdata is None:
            return
        if eclick.ydata is None or erelease.ydata is None:
            return

        h, w = self.mean_img.shape
        x_min_data = min(eclick.xdata, erelease.xdata)
        x_max_data = max(eclick.xdata, erelease.xdata)
        y_min_data = min(eclick.ydata, erelease.ydata)
        y_max_data = max(eclick.ydata, erelease.ydata)

        if self.use_mm_var.get():
            scale = float(self.px_per_mm_var.get())
            x0_px, x1_px = x_min_data * scale, x_max_data * scale
            y0_px, y1_px = y_min_data * scale, y_max_data * scale
        else:
            x0_px, x1_px = x_min_data, x_max_data
            y0_px, y1_px = y_min_data, y_max_data

        disp_c0 = int(np.clip(np.floor(x0_px), 0, w - 1))
        disp_c1 = int(np.clip(np.ceil(x1_px), disp_c0 + 1, w))
        disp_r0 = int(np.clip(np.floor(y0_px), 0, h - 1))
        disp_r1 = int(np.clip(np.ceil(y1_px), disp_r0 + 1, h))

        # Convert displayed pixel indices back to canonical unflipped array coordinates
        canon_c0, canon_c1 = (w - disp_c1, w - disp_c0) if self.flip_h else (disp_c0, disp_c1)
        canon_r0, canon_r1 = (h - disp_r1, h - disp_r0) if self.flip_v else (disp_r0, disp_r1)

        roi_mean = float(np.mean(self.mean_img[canon_r0:canon_r1, canon_c0:canon_c1]))
        if not np.isfinite(roi_mean) or abs(roi_mean) < 1e-12:
            messagebox.showwarning(
                "Invalid ROI Average",
                "The selected region has an average intensity of zero and cannot be used for normalization.",
            )
            self._sync_roi_selector_extents()
            return

        self.roi_bounds = (canon_r0, canon_r1, canon_c0, canon_c1)
        self.norm_factor = roi_mean
        self.roi_status_var.set(f"/ {roi_mean:.4g} ADU")
        self.btn_reset_norm.config(state=tk.NORMAL)

        # Auto-scale colorbar limits to match the newly normalized intensity range
        self.mean_auto_var.set(True)
        self.std_auto_var.set(True)
        self._sync_clim_entry_states()
        self._sync_roi_selector_extents()
        self._update_display()

    def _reset_normalization(self):
        if self.mean_img is None:
            return

        self.roi_bounds = None
        self.norm_factor = None
        self.roi_status_var.set("Off (drag on Mean)")
        self.btn_reset_norm.config(state=tk.DISABLED)

        if self.roi_selector is not None:
            self.roi_selector.set_visible(False)

        self.mean_auto_var.set(True)
        self.std_auto_var.set(True)
        self._sync_clim_entry_states()
        self._update_display()

    def _sync_roi_selector_extents(self):
        if self.roi_selector is None or self.mean_img is None:
            return
        if self.roi_bounds is None:
            self.roi_selector.set_visible(False)
            return

        h, w = self.mean_img.shape
        canon_r0, canon_r1, canon_c0, canon_c1 = self.roi_bounds
        disp_c0, disp_c1 = (w - canon_c1, w - canon_c0) if self.flip_h else (canon_c0, canon_c1)
        disp_r0, disp_r1 = (h - canon_r1, h - canon_r0) if self.flip_v else (canon_r0, canon_r1)

        inv_scale = (1.0 / float(self.px_per_mm_var.get())) if self.use_mm_var.get() else 1.0
        self.roi_selector.extents = (
            disp_c0 * inv_scale,
            disp_c1 * inv_scale,
            disp_r0 * inv_scale,
            disp_r1 * inv_scale,
        )
        self.roi_selector.set_visible(True)

    # --- Visualization, Colorbar Limits & Transformations ---
    def _get_processed_images(self) -> tuple[np.ndarray, np.ndarray]:
        mean_disp = self.mean_img
        std_disp = self.std_img

        if self.norm_factor is not None:
            mean_disp = mean_disp / self.norm_factor
            std_disp = std_disp / self.norm_factor

        if self.flip_h:
            mean_disp = np.fliplr(mean_disp)
            std_disp = np.fliplr(std_disp)
        if self.flip_v:
            mean_disp = np.flipud(mean_disp)
            std_disp = np.flipud(std_disp)

        return mean_disp, std_disp

    def _get_cmaps(self) -> tuple[str, str]:
        base_cmap = self.cmap_var.get()
        mean_cmap = f"{base_cmap}_r" if self.invert_mean_var.get() else base_cmap
        return mean_cmap, base_cmap

    @staticmethod
    def _make_inverted_clim_formatter(vmin: float, vmax: float) -> FuncFormatter:
        span = abs(vmax - vmin)
        tol = 1e-12 * max(1.0, span)

        def _fmt(val: float, _pos: int | None = None) -> str:
            recalculated = vmax - val
            if abs(recalculated) < tol:
                recalculated = 0.0
            return f"{recalculated:.6g}"

        return FuncFormatter(_fmt)

    def _apply_mean_colorbar_style(self, cbar, clim: tuple[float, float], inverted: bool):
        if cbar.ax.yaxis_inverted() != inverted:
            cbar.ax.invert_yaxis()
        if inverted:
            cbar.ax.yaxis.set_major_formatter(
                self._make_inverted_clim_formatter(clim[0], clim[1])
            )
        else:
            cbar.ax.yaxis.set_major_formatter(ScalarFormatter())

    def _get_plot_titles(self) -> tuple[str, str]:
        unit = "Normalized" if self.norm_factor is not None else "ADU"
        inv_tag = "Inverted Scale, " if self.invert_mean_var.get() else ""
        mean_title = f"Temporal Mean Intensity ({inv_tag}{unit})"
        std_title = f"Temporal Standard Deviation ({unit})"
        return mean_title, std_title

    def _get_extent_and_labels(self) -> tuple[list[float], str, str]:
        h, w = self.mean_img.shape
        if self.use_mm_var.get():
            px_per_mm = float(self.px_per_mm_var.get())
            extent = [0.0, w / px_per_mm, h / px_per_mm, 0.0]
            return extent, "X (mm)", "Y (mm)"
        return [0.0, float(w), float(h), 0.0], "X (pixels)", "Y (pixels)"

    def _resolve_clim(
        self,
        data: np.ndarray,
        auto_var: tk.BooleanVar,
        min_var: tk.StringVar,
        max_var: tk.StringVar,
        label: str,
    ) -> tuple[float, float] | None:
        data_min = float(np.min(data))
        data_max = float(np.max(data))

        if auto_var.get():
            min_var.set(f"{data_min:.4g}")
            max_var.set(f"{data_max:.4g}")
            return data_min, data_max

        min_str = min_var.get().strip()
        max_str = max_var.get().strip()

        try:
            vmin = float(min_str) if min_str else data_min
            vmax = float(max_str) if max_str else data_max
            if not (np.isfinite(vmin) and np.isfinite(vmax)):
                raise ValueError("Limits must be finite numbers.")
            if vmin >= vmax:
                raise ValueError("Min limit must be strictly less than Max limit.")
        except ValueError as exc:
            messagebox.showerror(
                f"Invalid {label} Colorbar Limits",
                f"Could not apply {label} limits:\n{exc}",
            )
            return None

        return vmin, vmax

    def _on_clim_auto_toggle(self):
        self._sync_clim_entry_states()
        self._update_display()

    def _on_invert_mean_toggle(self):
        # Preserve any user-selected custom colorbar limits; only invert the color scale & ticks
        self._update_display()

    def _sync_clim_entry_states(self):
        has_data = (self.mean_img is not None) and (not self.is_loading)
        mean_state = tk.NORMAL if (has_data and not self.mean_auto_var.get()) else tk.DISABLED
        std_state = tk.NORMAL if (has_data and not self.std_auto_var.get()) else tk.DISABLED
        self.entry_mean_min.config(state=mean_state)
        self.entry_mean_max.config(state=mean_state)
        self.entry_std_min.config(state=std_state)
        self.entry_std_max.config(state=std_state)

    def _init_plots(self):
        self.fig.clear()
        self.ax_mean = self.fig.add_subplot(1, 2, 1)
        self.ax_std = self.fig.add_subplot(1, 2, 2)

        mean_cmap, std_cmap = self._get_cmaps()
        mean_disp, std_disp = self._get_processed_images()
        mean_title, std_title = self._get_plot_titles()

        # Attach divider colorbars so colorbar height always matches image axes height
        self.im_mean = self.ax_mean.imshow(mean_disp, cmap=mean_cmap, aspect="equal")
        self.ax_mean.set_title(mean_title)
        mean_divider = make_axes_locatable(self.ax_mean)
        cax_mean = mean_divider.append_axes("right", size="5%", pad=0.08)
        self.cbar_mean = self.fig.colorbar(self.im_mean, cax=cax_mean)
        mean_clim = (float(np.min(mean_disp)), float(np.max(mean_disp)))
        self._apply_mean_colorbar_style(
            self.cbar_mean, mean_clim, self.invert_mean_var.get()
        )

        self.im_std = self.ax_std.imshow(std_disp, cmap=std_cmap, aspect="equal")
        self.ax_std.set_title(std_title)
        std_divider = make_axes_locatable(self.ax_std)
        cax_std = std_divider.append_axes("right", size="5%", pad=0.08)
        self.cbar_std = self.fig.colorbar(self.im_std, cax=cax_std)

        # Interactive ROI selector on the Mean axes
        self.roi_selector = RectangleSelector(
            self.ax_mean,
            self._on_roi_selected,
            useblit=True,
            button=[1],
            minspanx=2,
            minspany=2,
            spancoords="pixels",
            interactive=True,
            props=dict(
                facecolor="cyan",
                edgecolor="white",
                alpha=0.22,
                fill=True,
                linewidth=1.5,
            ),
        )
        self.roi_selector.set_visible(False)

    def _update_display(self):
        if self.mean_img is None or self.std_img is None:
            return

        mean_disp, std_disp = self._get_processed_images()

        mean_clim = self._resolve_clim(
            mean_disp, self.mean_auto_var, self.mean_min_var, self.mean_max_var, "Mean"
        )
        std_clim = self._resolve_clim(
            std_disp, self.std_auto_var, self.std_min_var, self.std_max_var, "Std Dev"
        )
        if mean_clim is None or std_clim is None:
            return

        mean_cmap, std_cmap = self._get_cmaps()
        extent, xlabel, ylabel = self._get_extent_and_labels()
        mean_title, std_title = self._get_plot_titles()

        for ax, im, data, clim, cmap_name, title in (
            (self.ax_mean, self.im_mean, mean_disp, mean_clim, mean_cmap, mean_title),
            (self.ax_std, self.im_std, std_disp, std_clim, std_cmap, std_title),
        ):
            im.set_data(data)
            im.set_cmap(cmap_name)
            im.set_extent(extent)
            im.set_clim(vmin=clim[0], vmax=clim[1])
            ax.set_title(title)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

        self._apply_mean_colorbar_style(
            self.cbar_mean, mean_clim, self.invert_mean_var.get()
        )

        self._sync_roi_selector_extents()
        self.fig.tight_layout(pad=2.5)
        self.canvas.draw_idle()

    def _toggle_flip_h(self):
        self.flip_h = not self.flip_h
        self._update_display()

    def _toggle_flip_v(self):
        self.flip_v = not self.flip_v
        self._update_display()

    def _on_scale_change(self):
        if self.use_mm_var.get():
            try:
                val = float(self.px_per_mm_var.get())
                if not np.isfinite(val) or val <= 0:
                    raise ValueError
            except ValueError:
                messagebox.showerror(
                    "Invalid Scaling Constant",
                    "Please enter a positive number for pixels per mm.",
                )
                self.use_mm_var.set(False)
                return

        self._update_display()

    # --- Saving Results ---
    def _on_save_images(self):
        if self.mean_img is None or self.std_img is None:
            return

        mean_disp, std_disp = self._get_processed_images()

        mean_clim = self._resolve_clim(
            mean_disp, self.mean_auto_var, self.mean_min_var, self.mean_max_var, "Mean"
        )
        std_clim = self._resolve_clim(
            std_disp, self.std_auto_var, self.std_min_var, self.std_max_var, "Std Dev"
        )
        if mean_clim is None or std_clim is None:
            return

        default_stem = (
            os.path.splitext(os.path.basename(self.filepath))[0]
            if self.filepath
            else "tiff_stats"
        )
        base_path = filedialog.asksaveasfilename(
            title="Save False-Color Images (saves _mean and _std)",
            initialfile=f"{default_stem}.png",
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("TIFF Image", "*.tif"),
                ("PDF Document", "*.pdf"),
            ],
        )
        if not base_path:
            return

        stem, ext = os.path.splitext(base_path)
        if not ext:
            ext = ".png"

        mean_path = f"{stem}_mean{ext}"
        std_path = f"{stem}_std{ext}"

        extent, xlabel, ylabel = self._get_extent_and_labels()
        mean_title, std_title = self._get_plot_titles()
        mean_cmap, std_cmap = self._get_cmaps()

        try:
            for data, clim, cmap_name, invert_cbar, title, out_file in (
                (mean_disp, mean_clim, mean_cmap, self.invert_mean_var.get(), mean_title, mean_path),
                (std_disp, std_clim, std_cmap, False, std_title, std_path),
            ):
                export_fig = Figure(figsize=(6.5, 5.5), dpi=300)
                ax = export_fig.add_subplot(1, 1, 1)
                im = ax.imshow(
                    data,
                    cmap=cmap_name,
                    extent=extent,
                    vmin=clim[0],
                    vmax=clim[1],
                    aspect="equal",
                )
                ax.set_title(title)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)

                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.08)
                cbar = export_fig.colorbar(im, cax=cax)
                if invert_cbar:
                    self._apply_mean_colorbar_style(cbar, clim, inverted=True)

                export_fig.tight_layout()
                export_fig.savefig(out_file, dpi=300, bbox_inches="tight")

            self.status_var.set(
                f"Saved: {os.path.basename(mean_path)} & {os.path.basename(std_path)}"
            )
            messagebox.showinfo(
                "Images Saved",
                f"Saved false-color images:\n• {mean_path}\n• {std_path}",
            )
        except Exception as exc:
            messagebox.showerror("Save Error", f"Failed to save images:\n{exc}")

    def _set_controls_enabled(self, enabled: bool):
        state = tk.NORMAL if enabled else tk.DISABLED
        self.btn_open.config(state=tk.DISABLED if self.is_loading else tk.NORMAL)
        self.btn_flip_h.config(state=state)
        self.btn_flip_v.config(state=state)
        self.chk_invert_mean.config(state=state)
        self.btn_save.config(state=state)
        self.chk_mean_auto.config(state=state)
        self.chk_std_auto.config(state=state)
        self.btn_apply_clim.config(state=state)
        self.btn_reset_norm.config(
            state=tk.NORMAL if (enabled and self.norm_factor is not None) else tk.DISABLED
        )
        if enabled:
            self._sync_clim_entry_states()
        else:
            self.entry_mean_min.config(state=tk.DISABLED)
            self.entry_mean_max.config(state=tk.DISABLED)
            self.entry_std_min.config(state=tk.DISABLED)
            self.entry_std_max.config(state=tk.DISABLED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze temporal mean and standard deviation of a uint16 TIFF stack."
    )
    parser.add_argument(
        "filepath",
        nargs="?",
        default=None,
        help="Optional path to a uint16 TIFF image stack to load on startup.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = TiffStackAnalyzerApp(initial_file=args.filepath)
    app.mainloop()
