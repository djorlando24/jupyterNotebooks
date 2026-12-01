#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
    Interactive GUI for inspecting spatially averaged Welch PSD spectra and
    integrating spectral power over user-selected frequency bands into (X, Y) heatmaps.
    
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

if __name__ == '__main__':
    

from __future__ import annotations

import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import Colormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector, SpanSelector
import numpy as np

# Ensure welch_reader.py in the same directory can be imported regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from welch_reader import load_welch_hdf5


PERCEPTUALLY_UNIFORM_CMAPS = ("viridis", "inferno", "magma", "plasma", "cividis")
REF_REMOVAL_MODES = ("Subtract", "Divide")


def _integrate_trapz(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Integrate y along x using trapezoidal rule (compatible with NumPy 1.x and 2.x)."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x=x, axis=axis)
    return np.trapz(y, x=x, axis=axis)


def _disconnect_changed_callbacks(mappable) -> None:
    """Safely disconnect all 'changed' callbacks attached to a Matplotlib ScalarMappable."""
    cb_reg = getattr(mappable, "callbacks", None)
    if cb_reg is None:
        return
    for cid in list(cb_reg.callbacks.get("changed", {}).keys()):
        cb_reg.disconnect(cid)


class WelchPSDBandViewer(tk.Tk):
    """Two-panel GUI for interactive frequency-band integration of (Y, X, F) Welch PSD data."""

    def __init__(self, initial_h5_path: str | Path | None = None) -> None:
        super().__init__()
        self.title("Welch PSD Frequency-Band Spatial Viewer")
        self.geometry("1380x730")
        self.minsize(1120, 560)

        # Data state
        self.h5_path: Path | None = None
        self.freqs: np.ndarray | None = None          # Physical frequencies in Hz
        self.psd: np.ndarray | None = None            # Shape (Y, X, F)
        self.mean_psd: np.ndarray | None = None       # Spatially averaged PSD, shape (F,)
        self.metadata: dict = {}
        self.freq_unit: str = "Hz"
        self.psd_unit: str = ""
        self.power_unit: str = ""

        # Current selected band stored in physical frequency units (Hz)
        self.f_low: float = 0.0
        self.f_high: float = 0.0

        # Reference region removal state (Subtract or Divide)
        self.ref_enabled_var = tk.BooleanVar(value=False)
        self.ref_mode_var = tk.StringVar(value="Subtract")
        self.ref_region_label_var = tk.StringVar(value="Ref: none")
        self.ref_bounds_px: tuple[int, int, int, int] | None = None  # (y0, y1, x0, x1) inclusive
        self.ref_psd: np.ndarray | None = None        # Spatially averaged PSD in ref region, (F,)
        self._selecting_ref: bool = False

        # Strouhal scaling state: St = f * st_factor
        self.st_enabled_var = tk.BooleanVar(value=False)
        self.st_factor_var = tk.StringVar(value="1.0")
        self.st_factor: float = 1.0

        # Spatial scaling state: distance_mm = pixels / px_per_mm
        self.mm_enabled_var = tk.BooleanVar(value=False)
        self.px_per_mm_var = tk.StringVar(value="1.0")
        self.px_per_mm: float = 1.0

        # Heatmap orientation state
        self.flip_h: bool = False
        self.flip_v: bool = False

        # Band & color scale Tk variables
        self.band_min_label_var = tk.StringVar(value="Band Min (Hz):")
        self.band_max_label_var = tk.StringVar(value="Band Max (Hz):")
        self.fmin_var = tk.StringVar(value="")
        self.fmax_var = tk.StringVar(value="")

        self.cmap_var = tk.StringVar(value="viridis")
        self.log_cbar_var = tk.BooleanVar(value=False)
        self.auto_clim_var = tk.BooleanVar(value=True)
        self.cmin_var = tk.StringVar(value="")
        self.cmax_var = tk.StringVar(value="")

        self.status_var = tk.StringVar(value="Open a Welch PSD HDF5 file to begin.")
        self._syncing_cax: bool = False
        self._current_extend: str = "neither"

        self._build_ui()

        if initial_h5_path is not None:
            self.load_file(Path(initial_h5_path))
        else:
            self.after(150, self._open_file_dialog)

    def _build_ui(self) -> None:
        # --- Top control area (3 compact, grouped rows) ---
        top_container = ttk.Frame(self, padding=(10, 6))
        top_container.pack(side=tk.TOP, fill=tk.X)

        # Row 1: File I/O, Frequency Band, Strouhal Conversion, Save
        row1 = ttk.Frame(top_container)
        row1.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))

        ttk.Button(row1, text="Open HDF5...", command=self._open_file_dialog).pack(
            side=tk.LEFT, padx=(0, 10)
        )

        ttk.Label(row1, textvariable=self.band_min_label_var).pack(side=tk.LEFT)
        fmin_entry = ttk.Entry(row1, textvariable=self.fmin_var, width=10)
        fmin_entry.pack(side=tk.LEFT, padx=(4, 8))
        fmin_entry.bind("<Return>", lambda _e: self._apply_manual_band())

        ttk.Label(row1, textvariable=self.band_max_label_var).pack(side=tk.LEFT)
        fmax_entry = ttk.Entry(row1, textvariable=self.fmax_var, width=10)
        fmax_entry.pack(side=tk.LEFT, padx=(4, 6))
        fmax_entry.bind("<Return>", lambda _e: self._apply_manual_band())

        ttk.Button(row1, text="Apply Band", command=self._apply_manual_band).pack(
            side=tk.LEFT, padx=(0, 10)
        )

        ttk.Separator(row1, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        ttk.Checkbutton(
            row1,
            text="Strouhal (St)",
            variable=self.st_enabled_var,
            command=self._on_strouhal_toggled,
        ).pack(side=tk.LEFT, padx=(4, 6))

        ttk.Label(row1, text="Scale Factor (L/U):").pack(side=tk.LEFT)
        st_entry = ttk.Entry(row1, textvariable=self.st_factor_var, width=10)
        st_entry.pack(side=tk.LEFT, padx=(4, 6))
        st_entry.bind("<Return>", lambda _e: self._apply_strouhal_factor())

        ttk.Button(row1, text="Apply Factor", command=self._apply_strouhal_factor).pack(
            side=tk.LEFT, padx=(0, 10)
        )

        ttk.Button(row1, text="Save Graphs...", command=self._save_graphs).pack(
            side=tk.RIGHT
        )

        # Row 2: Spatial Orientation, Spatial Scaling (px/mm -> mm), & Reference Region Removal
        row2 = ttk.Frame(top_container)
        row2.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))

        self.flip_h_btn = ttk.Button(
            row2, text="Flip H", width=8, command=self._toggle_flip_h
        )
        self.flip_h_btn.pack(side=tk.LEFT, padx=(0, 4))

        self.flip_v_btn = ttk.Button(
            row2, text="Flip V", width=8, command=self._toggle_flip_v
        )
        self.flip_v_btn.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Separator(row2, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5)

        ttk.Checkbutton(
            row2,
            text="Rescale Axes to mm",
            variable=self.mm_enabled_var,
            command=self._on_spatial_scale_toggled,
        ).pack(side=tk.LEFT, padx=(4, 6))

        ttk.Label(row2, text="Scale (px/mm):").pack(side=tk.LEFT)
        mm_entry = ttk.Entry(row2, textvariable=self.px_per_mm_var, width=7)
        mm_entry.pack(side=tk.LEFT, padx=(4, 4))
        mm_entry.bind("<Return>", lambda _e: self._apply_spatial_scale())

        ttk.Button(row2, text="Apply Scale", command=self._apply_spatial_scale).pack(
            side=tk.LEFT, padx=(0, 6)
        )

        ttk.Separator(row2, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5)

        ttk.Checkbutton(
            row2,
            text="Remove Ref:",
            variable=self.ref_enabled_var,
            command=self._on_ref_toggled,
        ).pack(side=tk.LEFT, padx=(4, 4))

        ref_mode_box = ttk.Combobox(
            row2,
            textvariable=self.ref_mode_var,
            values=REF_REMOVAL_MODES,
            state="readonly",
            width=8,
        )
        ref_mode_box.pack(side=tk.LEFT, padx=(0, 6))
        ref_mode_box.bind("<<ComboboxSelected>>", lambda _e: self._on_ref_mode_changed())

        self.select_ref_btn = ttk.Button(
            row2, text="Select Ref Region", command=self._toggle_select_ref_mode
        )
        self.select_ref_btn.pack(side=tk.LEFT, padx=(0, 4))

        ttk.Button(row2, text="Clear", width=5, command=self._clear_ref_region).pack(
            side=tk.LEFT, padx=(0, 6)
        )

        ttk.Label(row2, textvariable=self.ref_region_label_var).pack(side=tk.LEFT)

        # Row 3: Colormap & Color Scale Clipping
        row3 = ttk.Frame(top_container)
        row3.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(row3, text="Colormap:").pack(side=tk.LEFT)
        cmap_box = ttk.Combobox(
            row3,
            textvariable=self.cmap_var,
            values=PERCEPTUALLY_UNIFORM_CMAPS,
            state="readonly",
            width=10,
        )
        cmap_box.pack(side=tk.LEFT, padx=(4, 10))
        cmap_box.bind("<<ComboboxSelected>>", lambda _e: self._on_style_changed())

        ttk.Checkbutton(
            row3,
            text="Log Color Scale",
            variable=self.log_cbar_var,
            command=self._on_style_changed,
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Separator(row3, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        ttk.Checkbutton(
            row3,
            text="Auto Color Scale",
            variable=self.auto_clim_var,
            command=self._on_auto_clim_toggled,
        ).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(row3, text="Color Min:").pack(side=tk.LEFT)
        cmin_entry = ttk.Entry(row3, textvariable=self.cmin_var, width=11)
        cmin_entry.pack(side=tk.LEFT, padx=(4, 8))
        cmin_entry.bind("<Return>", lambda _e: self._apply_manual_clim())

        ttk.Label(row3, text="Color Max:").pack(side=tk.LEFT)
        cmax_entry = ttk.Entry(row3, textvariable=self.cmax_var, width=11)
        cmax_entry.pack(side=tk.LEFT, padx=(4, 6))
        cmax_entry.bind("<Return>", lambda _e: self._apply_manual_clim())

        ttk.Button(row3, text="Clip Scale", command=self._apply_manual_clim).pack(
            side=tk.LEFT
        )

        # --- Matplotlib Figure with 2 side-by-side panels + dedicated colorbar axes ---
        self.fig = Figure(figsize=(12.5, 5.5), dpi=100)
        self.fig.subplots_adjust(left=0.07, right=0.89, top=0.87, bottom=0.12, wspace=0.25)

        self.ax_spec = self.fig.add_subplot(1, 2, 1)
        self.ax_map = self.fig.add_subplot(1, 2, 2)
        self.cax = self.fig.add_axes([0.902, 0.12, 0.016, 0.75])
        self.cax.set_visible(False)

        self.ax_spec.set_title(
            "Spatially Averaged Power Spectral Density\n(Drag mouse horizontally to select band)"
        )
        self.ax_spec.set_xlabel("Frequency (Hz)")
        self.ax_spec.set_ylabel("Mean PSD")
        self.ax_spec.grid(True, which="both", linestyle="--", alpha=0.35)

        self.ax_map.set_title("Band-Integrated Spectral Power\n ")
        self.ax_map.set_xlabel("X (px)")
        self.ax_map.set_ylabel("Y (px)")

        # Persistent double-stroked rectangle patches showing the active reference region
        self.ref_patch_bg = Rectangle(
            (0.0, 0.0), 1.0, 1.0, fill=False, edgecolor="black", linewidth=2.2, zorder=8
        )
        self.ref_patch_fg = Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            fill=False,
            edgecolor="cyan",
            linewidth=1.4,
            linestyle="--",
            zorder=9,
        )
        self.ref_patch_bg.set_visible(False)
        self.ref_patch_fg.set_visible(False)
        self.ax_map.add_patch(self.ref_patch_bg)
        self.ax_map.add_patch(self.ref_patch_fg)

        self.spec_line = None
        self.heatmap_im = None
        self.cbar = None

        canvas_frame = ttk.Frame(self)
        canvas_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("draw_event", self._sync_colorbar_position)
        self.canvas.mpl_connect("resize_event", self._sync_colorbar_position)

        # Navigation toolbar (zoom/pan) + status bar
        bottom_frame = ttk.Frame(self)
        bottom_frame.pack(side=tk.BOTTOM, fill=tk.X)

        self.toolbar = NavigationToolbar2Tk(self.canvas, bottom_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.LEFT, padx=6)

        ttk.Label(bottom_frame, textvariable=self.status_var, anchor=tk.E).pack(
            side=tk.RIGHT, padx=10
        )

        # Interactive horizontal band selector on the spectrum axes
        self.span_selector = self._create_span_selector()

        # Interactive rectangular reference-region selector on the heatmap axes (inactive until toggled)
        self.rect_selector = self._create_rect_selector()
        self.rect_selector.set_active(False)

    def _create_span_selector(self) -> SpanSelector:
        return SpanSelector(
            self.ax_spec,
            onselect=self._on_span_select,
            direction="horizontal",
            useblit=True,
            props=dict(alpha=0.25, facecolor="tab:orange", edgecolor="tab:orange"),
            interactive=True,
            onmove_callback=self._on_span_select,
        )

    def _create_rect_selector(self) -> RectangleSelector:
        style = dict(facecolor="cyan", edgecolor="cyan", alpha=0.2, linewidth=1.5)
        try:
            return RectangleSelector(
                self.ax_map,
                self._on_ref_rect_select,
                useblit=True,
                button=[1],
                minspanx=0,
                minspany=0,
                spancoords="data",
                interactive=False,
                props=style,
            )
        except TypeError:
            return RectangleSelector(
                self.ax_map,
                self._on_ref_rect_select,
                useblit=True,
                button=[1],
                minspanx=0,
                minspany=0,
                spancoords="data",
                interactive=False,
                rectprops=style,
            )

    def _get_colormap(self) -> Colormap:
        """Return a copy of the selected colormap with NaN/masked pixels set to its lowest color."""
        name = self.cmap_var.get()
        try:
            cmap = matplotlib.colormaps[name].copy()
        except Exception:
            cmap = matplotlib.cm.get_cmap(name).copy()
        cmap.set_bad(cmap(0.0))
        return cmap

    def _sync_colorbar_position(self, _event=None) -> None:
        """Keep the colorbar axes matched to the exact rendered height of the heatmap."""
        if self._syncing_cax or not self.cax.get_visible():
            return
        pos = self.ax_map.get_position()
        target = [pos.x1 + 0.012, pos.y0, 0.016, pos.height]
        cur = self.cax.get_position().bounds
        if any(abs(a - b) > 1e-4 for a, b in zip(cur, target)):
            self._syncing_cax = True
            try:
                self.cax.set_position(target)
                self.canvas.draw_idle()
            finally:
                self._syncing_cax = False

    # --- Reference Region Selection & Removal (Subtract / Divide) ---

    def _set_select_ref_mode(self, active: bool) -> None:
        self._selecting_ref = active
        if active:
            if self.toolbar.mode == "pan/zoom":
                self.toolbar.pan()
            elif self.toolbar.mode == "zoom rect":
                self.toolbar.zoom()
            self.rect_selector.set_active(True)
            self.select_ref_btn.config(text="Cancel Select")
            self.status_var.set(
                "Drag a rectangle on the heat map to select the reference region..."
            )
        else:
            self.rect_selector.set_active(False)
            self.select_ref_btn.config(text="Select Ref Region")

    def _toggle_select_ref_mode(self) -> None:
        if self.psd is None:
            messagebox.showinfo("No Data", "Load an HDF5 dataset first.")
            return
        new_state = not self._selecting_ref
        self._set_select_ref_mode(new_state)
        if not new_state:
            self._update_status_bar()

    def _on_ref_rect_select(self, eclick, erelease) -> None:
        if self.psd is None or eclick.xdata is None or erelease.xdata is None:
            return
        if eclick.ydata is None or erelease.ydata is None:
            return

        ny, nx = self.psd.shape[:2]
        s = self._spatial_scale()

        x_min, x_max = sorted((float(eclick.xdata), float(erelease.xdata)))
        y_min, y_max = sorted((float(eclick.ydata), float(erelease.ydata)))

        x0 = int(np.clip(np.floor(x_min * s + 0.5), 0, nx - 1))
        x1 = int(np.clip(np.ceil(x_max * s - 0.5), 0, nx - 1))
        if x1 < x0:
            x1 = x0

        y0 = int(np.clip(np.floor(y_min * s + 0.5), 0, ny - 1))
        y1 = int(np.clip(np.ceil(y_max * s - 0.5), 0, ny - 1))
        if y1 < y0:
            y1 = y0

        self.ref_bounds_px = (y0, y1, x0, x1)
        ref_patch_data = self.psd[y0 : y1 + 1, x0 : x1 + 1, :]
        self.ref_psd = np.nanmean(ref_patch_data, axis=(0, 1), dtype=np.float64)

        self._set_select_ref_mode(False)
        self.ref_enabled_var.set(True)
        self.ref_region_label_var.set(f"Ref: X[{x0}:{x1 + 1}], Y[{y0}:{y1 + 1}]")
        self._update_ref_patch()

        self._plot_spectrum()
        self._update_band(self.f_low, self.f_high)

    def _on_ref_toggled(self) -> None:
        if self.psd is None:
            self.ref_enabled_var.set(False)
            return

        if self.ref_enabled_var.get() and self.ref_bounds_px is None:
            self.ref_enabled_var.set(False)
            self._set_select_ref_mode(True)
            return

        self._update_ref_patch()
        self._plot_spectrum()
        self._update_band(self.f_low, self.f_high)

    def _on_ref_mode_changed(self) -> None:
        if self.psd is None:
            return
        if self.ref_bounds_px is None:
            self._set_select_ref_mode(True)
            return

        self.ref_enabled_var.set(True)
        self._update_ref_patch()
        self._plot_spectrum()
        self._update_band(self.f_low, self.f_high)

    def _clear_ref_region(self) -> None:
        self._set_select_ref_mode(False)
        self.ref_bounds_px = None
        self.ref_psd = None
        self.ref_enabled_var.set(False)
        self.ref_region_label_var.set("Ref: none")
        self._update_ref_patch()

        if self.freqs is not None and self.psd is not None:
            self._plot_spectrum()
            self._update_band(self.f_low, self.f_high)

    def _update_ref_patch(self) -> None:
        show = bool(self.ref_enabled_var.get() and self.ref_bounds_px is not None)
        self.ref_patch_bg.set_visible(show)
        self.ref_patch_fg.set_visible(show)
        if not show or self.ref_bounds_px is None:
            return

        y0, y1, x0, x1 = self.ref_bounds_px
        s = self._spatial_scale()
        left = (x0 - 0.5) / s
        top = (y0 - 0.5) / s
        width = (x1 - x0 + 1) / s
        height = (y1 - y0 + 1) / s

        for patch in (self.ref_patch_bg, self.ref_patch_fg):
            patch.set_xy((left, top))
            patch.set_width(width)
            patch.set_height(height)

    def _is_ref_active(self) -> bool:
        return bool(self.ref_enabled_var.get() and self.ref_psd is not None)

    def _ref_mode(self) -> str:
        return self.ref_mode_var.get()

    # --- Strouhal Scaling Helpers ---

    def _active_scale(self) -> float:
        return self.st_factor if self.st_enabled_var.get() else 1.0

    def _active_freq_unit(self) -> str:
        return "St" if self.st_enabled_var.get() else self.freq_unit

    def _parse_strouhal_factor(self, show_error: bool = True) -> float | None:
        try:
            val = float(self.st_factor_var.get())
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError("Scale factor must be positive.")
            return val
        except ValueError:
            if show_error:
                messagebox.showwarning(
                    "Invalid Scale Factor",
                    "Strouhal scaling factor (L/U) must be a positive number.",
                )
            self.st_factor_var.set(f"{self.st_factor:g}")
            return None

    def _on_strouhal_toggled(self) -> None:
        if self.st_enabled_var.get():
            factor = self._parse_strouhal_factor(show_error=True)
            if factor is None:
                self.st_enabled_var.set(False)
                return
            self.st_factor = factor

        self._update_unit_labels()
        if self.freqs is not None and self.psd is not None:
            self._plot_spectrum()
            self._update_band(self.f_low, self.f_high)

    def _apply_strouhal_factor(self) -> None:
        factor = self._parse_strouhal_factor(show_error=True)
        if factor is None:
            return
        self.st_factor = factor
        self.st_factor_var.set(f"{factor:g}")

        if self.st_enabled_var.get() and self.freqs is not None and self.psd is not None:
            self._plot_spectrum()
            self._update_band(self.f_low, self.f_high)

    def _update_unit_labels(self) -> None:
        if self.st_enabled_var.get():
            self.band_min_label_var.set("Band Min (St):")
            self.band_max_label_var.set("Band Max (St):")
        else:
            self.band_min_label_var.set(f"Band Min ({self.freq_unit}):")
            self.band_max_label_var.set(f"Band Max ({self.freq_unit}):")

    # --- Spatial Scaling (px -> mm) & Heatmap Flip Controls ---

    def _spatial_scale(self) -> float:
        return self.px_per_mm if self.mm_enabled_var.get() else 1.0

    def _spatial_unit(self) -> str:
        return "mm" if self.mm_enabled_var.get() else "px"

    def _parse_px_per_mm(self, show_error: bool = True) -> float | None:
        try:
            val = float(self.px_per_mm_var.get())
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError("Scale must be positive.")
            return val
        except ValueError:
            if show_error:
                messagebox.showwarning(
                    "Invalid Spatial Scale",
                    "Spatial scaling factor (px/mm) must be a positive number.",
                )
            self.px_per_mm_var.set(f"{self.px_per_mm:g}")
            return None

    def _on_spatial_scale_toggled(self) -> None:
        if self.mm_enabled_var.get():
            scale = self._parse_px_per_mm(show_error=True)
            if scale is None:
                self.mm_enabled_var.set(False)
                return
            self.px_per_mm = scale

        if self.psd is not None:
            self._apply_spatial_axes()
            self._update_ref_patch()
            self._update_status_bar()
            self.canvas.draw_idle()

    def _apply_spatial_scale(self) -> None:
        scale = self._parse_px_per_mm(show_error=True)
        if scale is None:
            return
        self.px_per_mm = scale
        self.px_per_mm_var.set(f"{scale:g}")

        if self.mm_enabled_var.get() and self.psd is not None:
            self._apply_spatial_axes()
            self._update_ref_patch()
            self._update_status_bar()
            self.canvas.draw_idle()

    def _toggle_flip_h(self) -> None:
        self.flip_h = not self.flip_h
        self.flip_h_btn.config(text="Flip H ✓" if self.flip_h else "Flip H")
        if self.psd is not None:
            self._apply_spatial_axes()
            self.canvas.draw_idle()

    def _toggle_flip_v(self) -> None:
        self.flip_v = not self.flip_v
        self.flip_v_btn.config(text="Flip V ✓" if self.flip_v else "Flip V")
        if self.psd is not None:
            self._apply_spatial_axes()
            self.canvas.draw_idle()

    def _compute_image_extent(self) -> tuple[float, float, float, float]:
        """Compute (left, right, bottom, top) image extent in active spatial units (px or mm)."""
        assert self.psd is not None
        ny, nx = self.psd.shape[:2]
        s = self._spatial_scale()
        x0, x1 = -0.5 / s, (nx - 0.5) / s
        y0, y1 = -0.5 / s, (ny - 0.5) / s
        return (x0, x1, y1, y0)

    def _apply_spatial_axes(self) -> None:
        if self.psd is None:
            return
        x0, x1, y1, y0 = self._compute_image_extent()
        if self.heatmap_im is not None:
            self.heatmap_im.set_extent((x0, x1, y1, y0))

        self.ax_map.set_xlim((x1, x0) if self.flip_h else (x0, x1))
        self.ax_map.set_ylim((y0, y1) if self.flip_v else (y1, y0))

        unit = self._spatial_unit()
        self.ax_map.set_xlabel(f"X ({unit})")
        self.ax_map.set_ylabel(f"Y ({unit})")

    # --- File Loading & Spectrum Plotting ---

    def _open_file_dialog(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Welch PSD HDF5 File",
            filetypes=[("HDF5 files", "*.h5 *.hdf5"), ("All files", "*.*")],
        )
        if file_path:
            self.load_file(Path(file_path))

    def load_file(self, h5_path: Path) -> None:
        try:
            freqs, psd, metadata = load_welch_hdf5(h5_path)
        except Exception as exc:
            messagebox.showerror("Load Error", f"Could not load HDF5 file:\n{exc}")
            return

        if psd.ndim != 3:
            messagebox.showerror(
                "Invalid Shape",
                f"Expected 3D PSD array (Y, X, Frequency), got shape {psd.shape}.",
            )
            return

        self.h5_path = h5_path
        self.freqs = np.asarray(freqs, dtype=np.float64)
        self.psd = psd
        self.metadata = metadata

        # Reset any previous reference region selection
        self._set_select_ref_mode(False)
        self.ref_bounds_px = None
        self.ref_psd = None
        self.ref_enabled_var.set(False)
        self.ref_region_label_var.set("Ref: none")
        self._update_ref_patch()

        # Spatially average across (Y, X) in float64 to avoid precision loss
        self.mean_psd = np.nanmean(self.psd, axis=(0, 1), dtype=np.float64)

        # Extract units from HDF5 attributes if available
        self.freq_unit = str(metadata.get("freqs_attrs", {}).get("units", "Hz"))
        self.psd_unit = str(metadata.get("psd_attrs", {}).get("units", ""))
        self.power_unit = (
            f"({self.psd_unit})·{self.freq_unit}" if self.psd_unit else "Integrated Power"
        )
        self._update_unit_labels()

        # Initialize default frequency band (10% to 35% of available frequency range)
        n_f = len(self.freqs)
        f_init_low = float(self.freqs[min(n_f - 1, max(0, n_f // 10))])
        f_init_high = float(self.freqs[min(n_f - 1, max(1, (35 * n_f) // 100))])
        if f_init_high <= f_init_low:
            f_init_low, f_init_high = float(self.freqs[0]), float(self.freqs[-1])

        self.f_low = f_init_low
        self.f_high = f_init_high

        self._plot_spectrum()
        self._update_band(f_init_low, f_init_high)

    def _plot_spectrum(self) -> None:
        if self.freqs is None or self.mean_psd is None or self.h5_path is None:
            return

        scale = self._active_scale()
        disp_freqs = self.freqs * scale
        ref_active = self._is_ref_active()
        ref_mode = self._ref_mode()

        if ref_active and self.ref_psd is not None:
            if ref_mode == "Divide":
                valid_ref = np.isfinite(self.ref_psd) & (self.ref_psd > 0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    active_psd = np.where(valid_ref, self.mean_psd / self.ref_psd, np.nan)
            else:
                active_psd = self.mean_psd - self.ref_psd
        else:
            active_psd = self.mean_psd

        positive_mask = np.isfinite(active_psd) & (active_psd > 0)

        # Clamp NaN and non-positive values (including negative bins when Subtract Ref is active)
        # to the lowest y-axis value so no gaps appear on the log-scaled spectrum
        if np.any(positive_mask):
            min_pos = float(np.min(active_psd[positive_mask]))
            max_pos = float(np.max(active_psd[positive_mask]))
            ymin = min_pos * 0.7
            ymax = max_pos * 1.5
            if ymax <= ymin:
                ymax = ymin * 10.0
            plot_psd = np.where(positive_mask, active_psd, ymin)
        else:
            ymin, ymax = 1e-12, 1.0
            plot_psd = np.full_like(active_psd, ymin, dtype=np.float64)

        if self.spec_line is None:
            (self.spec_line,) = self.ax_spec.semilogy(
                disp_freqs, plot_psd, color="navy", linewidth=1.2
            )
        else:
            self.spec_line.set_data(disp_freqs, plot_psd)

        self.ax_spec.set_ylim(ymin, ymax)
        self.ax_spec.set_xlim(float(disp_freqs[0]), float(disp_freqs[-1]))

        if self.st_enabled_var.get():
            self.ax_spec.set_xlabel(f"Strouhal Number, St (scale = {self.st_factor:g})")
        else:
            self.ax_spec.set_xlabel(f"Frequency ({self.freq_unit})")

        base_ylabel = (
            f"Spatially Averaged PSD ({self.psd_unit})"
            if self.psd_unit
            else "Spatially Averaged PSD"
        )
        if ref_active:
            if ref_mode == "Divide":
                self.ax_spec.set_ylabel("Normalized PSD (S / S_ref)")
                title_tag = " [Ref Divided]"
            else:
                self.ax_spec.set_ylabel(f"Δ {base_ylabel}")
                title_tag = " [Ref Subtracted]"
        else:
            self.ax_spec.set_ylabel(base_ylabel)
            title_tag = ""

        self.ax_spec.set_title(
            f"Spatially Averaged PSD — {self.h5_path.name}{title_tag}\n"
            "(Drag mouse horizontally to select band)"
        )
        self._set_span_extents(self.f_low * scale, self.f_high * scale)

    def _set_span_extents(self, disp_low: float, disp_high: float) -> None:
        try:
            self.span_selector.extents = (disp_low, disp_high)
        except Exception:
            pass

    # --- Band Selection & Integration ---

    def _on_span_select(self, vmin: float, vmax: float) -> None:
        if self.freqs is None or self.psd is None:
            return
        scale = self._active_scale()
        f_low, f_high = sorted((float(vmin) / scale, float(vmax) / scale))
        f_low = max(f_low, float(self.freqs[0]))
        f_high = min(f_high, float(self.freqs[-1]))
        if f_high <= f_low:
            return
        self._update_band(f_low, f_high)

    def _apply_manual_band(self) -> None:
        if self.freqs is None:
            return
        try:
            val_low = float(self.fmin_var.get())
            val_high = float(self.fmax_var.get())
        except ValueError:
            unit = self._active_freq_unit()
            messagebox.showwarning("Invalid Input", f"Please enter numeric band limits in {unit}.")
            return

        scale = self._active_scale()
        f_low, f_high = sorted((val_low / scale, val_high / scale))
        f_low = max(f_low, float(self.freqs[0]))
        f_high = min(f_high, float(self.freqs[-1]))
        if f_high <= f_low:
            messagebox.showwarning("Invalid Range", "Max band value must exceed Min band value.")
            return

        self._set_span_extents(f_low * scale, f_high * scale)
        self._update_band(f_low, f_high)

    def _integrate_band(self, f_low: float, f_high: float) -> tuple[np.ndarray, int]:
        """Integrate PSD(Y, X, F) (with reference spectrum subtracted or divided if active)."""
        assert self.freqs is not None and self.psd is not None

        i0 = int(np.searchsorted(self.freqs, f_low, side="left"))
        i1 = int(np.searchsorted(self.freqs, f_high, side="right"))

        ref_active = self._is_ref_active()
        ref_mode = self._ref_mode()

        if i1 - i0 >= 2:
            f_sub = self.freqs[i0:i1]
            psd_sub = np.asarray(self.psd[:, :, i0:i1], dtype=np.float64)

            if ref_active and self.ref_psd is not None:
                ref_sub = self.ref_psd[i0:i1]
                if ref_mode == "Divide":
                    valid_ref = np.isfinite(ref_sub) & (ref_sub > 0)
                    n_valid = int(np.count_nonzero(valid_ref))
                    if n_valid >= 2:
                        with np.errstate(divide="ignore", invalid="ignore"):
                            norm_sub = psd_sub[:, :, valid_ref] / ref_sub[valid_ref]
                        band_power = _integrate_trapz(norm_sub, f_sub[valid_ref], axis=-1)
                    elif n_valid == 1:
                        df = float(np.median(np.diff(self.freqs)))
                        idx_v = int(np.flatnonzero(valid_ref)[0])
                        band_power = (psd_sub[:, :, idx_v] / float(ref_sub[idx_v])) * df
                    else:
                        band_power = np.full(self.psd.shape[:2], np.nan, dtype=np.float64)
                else:
                    band_power = _integrate_trapz(psd_sub, f_sub, axis=-1)
                    ref_power = float(_integrate_trapz(ref_sub, f_sub, axis=-1))
                    band_power = band_power - ref_power
            else:
                band_power = _integrate_trapz(psd_sub, f_sub, axis=-1)

            return band_power, i1 - i0

        df = float(np.median(np.diff(self.freqs))) if len(self.freqs) > 1 else 1.0
        idx = min(max(i0, 0), len(self.freqs) - 1)
        band_power = np.asarray(self.psd[:, :, idx], dtype=np.float64) * df
        if ref_active and self.ref_psd is not None:
            ref_val = float(self.ref_psd[idx])
            if ref_mode == "Divide":
                if np.isfinite(ref_val) and ref_val > 0:
                    band_power = band_power / ref_val
                else:
                    band_power = np.full(self.psd.shape[:2], np.nan, dtype=np.float64)
            else:
                band_power = band_power - ref_val * df
        return band_power, 1

    # --- Color Scale Clipping & Heatmap Update ---

    def _on_auto_clim_toggled(self) -> None:
        if self.freqs is not None and self.psd is not None:
            self._update_band(self.f_low, self.f_high)

    def _apply_manual_clim(self) -> None:
        if self.freqs is None or self.psd is None:
            return
        self.auto_clim_var.set(False)
        self._update_band(self.f_low, self.f_high)

    def _build_norm_and_extend(self, data: np.ndarray) -> tuple[Normalize | None, str]:
        """Build linear/log normalization and determine colorbar extend arrow mode."""
        finite = data[np.isfinite(data)]
        is_log = self.log_cbar_var.get()

        # Compute natural data bounds first
        if finite.size == 0:
            auto_vmin, auto_vmax = (1e-3, 1.0) if is_log else (0.0, 1.0)
        elif is_log:
            pos = finite[finite > 0]
            if pos.size > 0:
                auto_vmin = float(np.min(pos))
                auto_vmax = float(np.max(pos))
                if auto_vmax <= auto_vmin:
                    auto_vmax = auto_vmin * 10.0
            else:
                auto_vmin, auto_vmax = 1e-3, 1.0
        else:
            auto_vmin = float(np.min(finite))
            auto_vmax = float(np.max(finite))
            if auto_vmax <= auto_vmin:
                auto_vmax = auto_vmin + 1e-12

        if self.auto_clim_var.get():
            vmin, vmax = auto_vmin, auto_vmax
            self.cmin_var.set(f"{vmin:.4g}")
            self.cmax_var.set(f"{vmax:.4g}")
            extend = "neither"
        else:
            cmin_str = self.cmin_var.get().strip()
            cmax_str = self.cmax_var.get().strip()
            try:
                vmin = float(cmin_str) if cmin_str else auto_vmin
                vmax = float(cmax_str) if cmax_str else auto_vmax
            except ValueError:
                messagebox.showwarning(
                    "Invalid Color Bounds",
                    "Color Min and Color Max must be numeric values.",
                )
                return None, "neither"

            if not (np.isfinite(vmin) and np.isfinite(vmax)) or vmax <= vmin:
                messagebox.showwarning(
                    "Invalid Color Bounds",
                    "Color Max must be strictly greater than Color Min.",
                )
                return None, "neither"

            if is_log and vmin <= 0:
                messagebox.showwarning(
                    "Invalid Log Color Bounds",
                    "Color Min must be > 0 when Log Color Scale is enabled.",
                )
                return None, "neither"

            span = max(auto_vmax - auto_vmin, 1e-30)
            tol = 1e-4 * span
            clip_low = bool(cmin_str) and (vmin > auto_vmin + tol)
            clip_high = bool(cmax_str) and (vmax < auto_vmax - tol)

            if clip_low and clip_high:
                extend = "both"
            elif clip_low:
                extend = "min"
            elif clip_high:
                extend = "max"
            else:
                extend = "neither"

        norm = LogNorm(vmin=vmin, vmax=vmax) if is_log else Normalize(vmin=vmin, vmax=vmax)
        return norm, extend

    def _update_band(self, f_low: float, f_high: float) -> None:
        if self.freqs is None or self.psd is None:
            return

        self.f_low = f_low
        self.f_high = f_high

        scale = self._active_scale()
        disp_low = f_low * scale
        disp_high = f_high * scale
        self.fmin_var.set(f"{disp_low:.4g}")
        self.fmax_var.set(f"{disp_high:.4g}")

        band_power, n_bins = self._integrate_band(f_low, f_high)
        norm, extend = self._build_norm_and_extend(band_power)
        if norm is None:
            return

        cmap = self._get_colormap()
        ref_active = self._is_ref_active()
        ref_mode = self._ref_mode()

        if ref_active:
            if ref_mode == "Divide":
                cbar_label = f"Normalized Power ({self.freq_unit})"
                ref_tag = " [Ref Divided]"
            else:
                cbar_label = f"Δ {self.power_unit}"
                ref_tag = " [Ref Subtracted]"
        else:
            cbar_label = self.power_unit
            ref_tag = ""

        if self.heatmap_im is None or self.cbar is None:
            self.cax.set_visible(True)
            self.heatmap_im = self.ax_map.imshow(
                band_power,
                origin="upper",
                aspect="equal",
                cmap=cmap,
                norm=norm,
                extent=self._compute_image_extent(),
                interpolation="nearest",
            )
            self._apply_spatial_axes()
            self.cbar = self.fig.colorbar(self.heatmap_im, cax=self.cax, extend=extend)
            self._current_extend = extend
            self.cbar.set_label(cbar_label)
        elif extend != self._current_extend:
            # Disconnect stale colorbar observer and recreate colorbar with the new extend arrows
            _disconnect_changed_callbacks(self.heatmap_im)
            self.cax.cla()
            self.heatmap_im.set_data(band_power)
            self.heatmap_im.set_cmap(cmap)
            self.heatmap_im.set_norm(norm)
            self.cbar = self.fig.colorbar(self.heatmap_im, cax=self.cax, extend=extend)
            self._current_extend = extend
            self.cbar.set_label(cbar_label)
            self._apply_spatial_axes()
        else:
            # set_cmap / set_norm automatically notify self.cbar.update_normal via callback
            self.heatmap_im.set_data(band_power)
            self.heatmap_im.set_cmap(cmap)
            self.heatmap_im.set_norm(norm)
            self.cbar.set_label(cbar_label)
            self._apply_spatial_axes()

        bw_disp = disp_high - disp_low
        if self.st_enabled_var.get():
            self.ax_map.set_title(
                f"Integrated Band Power St ∈ [{disp_low:.3g}, {disp_high:.3g}]{ref_tag}\n"
                f"(ΔSt = {bw_disp:.3g}, {n_bins} bins)"
            )
        else:
            self.ax_map.set_title(
                f"Integrated Band Power [{disp_low:.2f}, {disp_high:.2f}] {self.freq_unit}{ref_tag}\n"
                f"(Δf = {bw_disp:.2f} {self.freq_unit}, {n_bins} bins)"
            )

        if not self._selecting_ref:
            self._update_status_bar()
        self.canvas.draw_idle()

    def _update_status_bar(self) -> None:
        if self.psd is None:
            return
        ny, nx, nf = self.psd.shape
        scale = self._active_scale()
        disp_low = self.f_low * scale
        disp_high = self.f_high * scale
        unit_label = self._active_freq_unit()

        if self.mm_enabled_var.get():
            w_mm = nx / self.px_per_mm
            h_mm = ny / self.px_per_mm
            grid_str = f"Grid: {nx}×{ny} px ({w_mm:.2f}×{h_mm:.2f} mm)"
        else:
            grid_str = f"Grid: {nx}×{ny} px"

        ref_str = f" | Ref: {self._ref_mode()}" if self._is_ref_active() else ""
        self.status_var.set(
            f"{grid_str} | Bins: {nf} | Selected: {disp_low:.3g}–{disp_high:.3g} {unit_label}{ref_str}"
        )

    def _on_style_changed(self) -> None:
        if self.freqs is not None and self.psd is not None:
            self._update_band(self.f_low, self.f_high)

    def _save_graphs(self) -> None:
        if self.h5_path is None:
            messagebox.showinfo("Nothing to Save", "Load an HDF5 dataset first.")
            return

        if self.st_enabled_var.get():
            band_tag = f"St_{self.f_low * self.st_factor:.3g}-{self.f_high * self.st_factor:.3g}"
        else:
            band_tag = f"{self.f_low:.1f}-{self.f_high:.1f}Hz"

        if self._is_ref_active():
            ref_suffix = "_refdiv" if self._ref_mode() == "Divide" else "_refsub"
        else:
            ref_suffix = ""

        default_name = f"{self.h5_path.stem}_{band_tag}{ref_suffix}.png"
        out_path = filedialog.asksaveasfilename(
            title="Save Graphs as Image",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[
                ("PNG image", "*.png"),
                ("PDF document", "*.pdf"),
                ("SVG vector graphic", "*.svg"),
                ("TIFF image", "*.tif *.tiff"),
            ],
        )
        if not out_path:
            return

        try:
            self.fig.savefig(out_path, dpi=300, bbox_inches="tight")
            self.status_var.set(f"Saved graphs to {Path(out_path).name}")
        except Exception as exc:
            messagebox.showerror("Save Error", f"Could not save figure:\n{exc}")


def main() -> None:
    initial_file = sys.argv[1] if len(sys.argv) > 1 else None
    app = WelchPSDBandViewer(initial_h5_path=initial_file)
    app.mainloop()


if __name__ == "__main__":
    main()
