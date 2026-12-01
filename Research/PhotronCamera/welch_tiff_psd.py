#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
    Compute per-pixel Welch power spectra from a uint16 TIFF stack using threads.
    
    @author Daniel Duke <daniel.duke@monash.edu>
    @copyright (c) 2026 Monash University
    @license GPL-3.0+
    @version 0.0.1
    @date 01/12/2026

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
        01/12/2026 - First version.
"""


from termcolor import cprint

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET

import h5py
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy import signal
import tifffile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parallel Welch power spectrum analysis for a uint16 TIFF stack."
    )
    parser.add_argument(
        "input_tiff",
        type=Path,
        help="Path to the input uint16 TIFF image stack (shape: T x Y x X).",
    )
    parser.add_argument(
        "--cihx",
        type=Path,
        default=None,
        help="Optional path to a Photron .cihx file to set the sampling frequency from its frame rate.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("welch_psd.h5"),
        help="Output path for the float32 HDF5 file (default: welch_psd.h5).",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Disable gzip chunk compression on the HDF5 /psd dataset for maximum write speed.",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=None,
        help="Sampling frequency in Hz (overrides --cihx frame rate if both are provided; defaults to 1.0 Hz).",
    )
    parser.add_argument(
        "--nperseg",
        type=int,
        default=512,
        help="Welch window length in frames/samples (default: 512).",
    )
    parser.add_argument(
        "--noverlap",
        type=int,
        default=None,
        help="Number of overlapping samples between segments (default: nperseg // 2).",
    )
    parser.add_argument(
        "--nfft",
        type=int,
        default=None,
        help="FFT length if zero-padding is desired (default: nperseg).",
    )
    parser.add_argument(
        "--window",
        type=str,
        default="hann",
        help="Window function name passed to scipy.signal.welch (default: hann).",
    )
    parser.add_argument(
        "--scaling",
        type=str,
        choices=["density", "spectrum"],
        default="density",
        help="PSD scaling mode: 'density' (V^2/Hz) or 'spectrum' (V^2) (default: density).",
    )
    parser.add_argument(
        "--axis",
        type=str,
        choices=["x", "y"],
        default="x",
        help="Spatial axis along which to render the waterfall plot (default: x).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of parallel worker threads (default: logical CPU count).",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=32,
        help="Number of image rows assigned per thread view and HDF5 chunk (default: 32).",
    )
    parser.add_argument(
        "--tile-pixels",
        type=int,
        default=65536,
        help="Max pixels processed per internal Welch call to bound worker RAM (default: 65536).",
    )
    return parser.parse_args()


def parse_cihx_framerate(cihx_path: Path) -> float:
    """Extract the recording frame rate (Hz) from a Photron .cihx metadata file."""
    if not cihx_path.is_file():
        raise FileNotFoundError(f"CIHX file not found: {cihx_path}")

    raw_bytes = cihx_path.read_bytes()

    start_idx = raw_bytes.find(b"<cih>")
    end_idx = raw_bytes.rfind(b"</cih>")

    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        xml_text = raw_bytes[start_idx : end_idx + len(b"</cih>")].decode(
            "utf-8", errors="replace"
        )
        root = ET.fromstring(xml_text)
        for elem in root.iter():
            local_name = elem.tag.split("}")[-1]
            if local_name in ("recordRate", "frameRate") and elem.text:
                fps = float(elem.text.strip())
                if fps > 0:
                    return fps

    text = raw_bytes.decode("utf-8", errors="replace")
    match = re.search(
        r"(?:Record\s*Rate|Frame\s*Rate)\s*(?:\(fps\))?\s*:\s*([0-9]+(?:\.[0-9]+)?)",
        text,
        re.IGNORECASE,
    )
    if match:
        fps = float(match.group(1))
        if fps > 0:
            return fps

    raise ValueError(f"Could not find a valid frame rate in '{cihx_path}'.")


def resolve_sampling_frequency(args: argparse.Namespace) -> tuple[float, str]:
    """Determine sampling frequency and its provenance from --cihx or --fs."""
    if args.cihx is not None:
        cihx_fps = parse_cihx_framerate(args.cihx)
        if args.fs is not None:
            print(
                f"Using explicit --fs={args.fs} Hz "
                f"(overriding {cihx_fps} Hz from '{args.cihx}')"
            )
            return args.fs, "cli"
        print(f"Using frame rate from '{args.cihx}': {cihx_fps} Hz")
        return cihx_fps, "cihx"

    if args.fs is not None:
        return args.fs, "cli"
    return 1.0, "default"


def load_tiff_stack(path: Path) -> np.ndarray:
    """Open a uint16 TIFF stack via memory-mapping when possible, else read into RAM."""
    if not path.is_file():
        raise FileNotFoundError(f"TIFF file not found: {path}")

    try:
        stack = tifffile.memmap(path, mode="r")
    except Exception:
        cprint("Warning: falling back to imread",'red')
        stack = tifffile.imread(path)

    if stack.ndim != 3:
        raise ValueError(
            f"Expected a 3D TIFF image stack (frames, height, width), got shape {stack.shape}."
        )
    if stack.dtype != np.uint16:
        raise ValueError(f"Expected uint16 TIFF data, got {stack.dtype}.")

    return stack


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as MM:SS or HH:MM:SS."""
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def render_progress_bar(
    completed: int,
    total: int,
    start_perf: float,
    bar_width: int = 30,
) -> None:
    """Render an in-place terminal progress bar with ETA and estimated finish clock time."""
    fraction = min(max(completed / total, 0.0), 1.0) if total > 0 else 1.0
    filled = int(round(bar_width * fraction))
    bar = "#" * filled + "-" * (bar_width - filled)
    percent = fraction * 100.0

    elapsed = max(time.perf_counter() - start_perf, 1e-9)
    if completed <= 0:
        eta_str = "--:--"
        finish_str = "--:--:--"
    elif completed >= total:
        eta_str = "00:00"
        finish_str = datetime.now().strftime("%H:%M:%S")
    else:
        rate = completed / elapsed
        remaining_sec = (total - completed) / rate
        eta_str = format_duration(remaining_sec)
        finish_time = datetime.now() + timedelta(seconds=remaining_sec)
        finish_str = finish_time.strftime("%H:%M:%S")

    line = (
        f"\r[{bar}] {percent:5.1f}% ({completed}/{total} rows) | "
        f"ETA: {eta_str} | Finish: {finish_str}   "
    )
    sys.stdout.write(line)
    sys.stdout.flush()


def write_hdf5_metadata(
    h5f: h5py.File,
    args: argparse.Namespace,
    stack: np.ndarray,
    fs: float,
    fs_source: str,
    noverlap: int,
    nfft: int,
) -> None:
    """Write provenance and scipy.signal.welch arguments as HDF5 attributes."""
    h5f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    h5f.attrs["input_tiff"] = str(args.input_tiff.resolve())
    h5f.attrs["input_shape"] = np.asarray(stack.shape, dtype=np.int64)
    h5f.attrs["input_dtype"] = str(stack.dtype)
    h5f.attrs["cihx_file"] = str(args.cihx.resolve()) if args.cihx is not None else ""
    h5f.attrs["fs_source"] = fs_source

    welch_grp = h5f.create_group("welch_params")
    welch_grp.attrs["fs"] = float(fs)
    welch_grp.attrs["window"] = args.window
    welch_grp.attrs["nperseg"] = int(args.nperseg)
    welch_grp.attrs["noverlap"] = int(noverlap)
    welch_grp.attrs["nfft"] = int(nfft)
    welch_grp.attrs["detrend"] = "constant"
    welch_grp.attrs["scaling"] = args.scaling
    welch_grp.attrs["return_onesided"] = True
    welch_grp.attrs["average"] = "mean"
    welch_grp.attrs["axis"] = 0


def process_row_view(
    stack_view: np.ndarray,
    y_start: int,
    y_end: int,
    psd_dataset: h5py.Dataset,
    h5_lock: threading.Lock,
    fs: float,
    window_f32: np.ndarray,
    nperseg: int,
    noverlap: int,
    nfft: int,
    scaling: str,
    tile_pixels: int,
) -> int:
    """Compute Welch PSD on a zero-copy row view and write the block to the HDF5 dataset."""
    _, n_rows, width = stack_view.shape
    n_freqs = psd_dataset.shape[2]
    cols_per_tile = max(1, tile_pixels // max(1, n_rows))
    chunk_psd = np.empty((n_rows, width, n_freqs), dtype=np.float32)

    for x0 in range(0, width, cols_per_tile):
        x1 = min(x0 + cols_per_tile, width)
        tile = np.asarray(stack_view[:, :, x0:x1], dtype=np.float32)

        _, psd_tile = signal.welch(
            tile,
            fs=fs,
            window=window_f32,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            detrend="constant",
            scaling=scaling,
            axis=0,
        )

        chunk_psd[:, x0:x1, :] = np.moveaxis(psd_tile, 0, -1)

    with h5_lock:
        psd_dataset[y_start:y_end, :, :] = chunk_psd

    return n_rows


def compute_parallel_welch_hdf5(
    stack: np.ndarray,
    h5f: h5py.File,
    args: argparse.Namespace,
    fs: float,
    fs_source: str,
) -> tuple[np.ndarray, h5py.Dataset]:
    """Compute per-pixel Welch spectra in parallel and stream chunks directly into HDF5."""
    _, height, width = stack.shape

    noverlap = args.noverlap if args.noverlap is not None else args.nperseg // 2
    nfft = args.nfft if args.nfft is not None else args.nperseg
    window_f32 = signal.get_window(args.window, args.nperseg).astype(np.float32)

    probe = np.asarray(stack[:, 0, 0], dtype=np.float32)
    freqs, _ = signal.welch(
        probe,
        fs=fs,
        window=window_f32,
        nperseg=args.nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend="constant",
        scaling=args.scaling,
    )
    freqs = freqs.astype(np.float32)

    write_hdf5_metadata(
        h5f=h5f,
        args=args,
        stack=stack,
        fs=fs,
        fs_source=fs_source,
        noverlap=noverlap,
        nfft=nfft,
    )

    freqs_ds = h5f.create_dataset("freqs", data=freqs, dtype=np.float32)
    freqs_ds.attrs["units"] = "Hz"
    freqs_ds.attrs["description"] = "Frequency axis values corresponding to /psd axis 2"

    chunk_shape = (min(args.chunk_rows, height), width, len(freqs))
    compression = None if args.no_compress else "gzip"
    compression_opts = None if args.no_compress else 4

    psd_ds = h5f.create_dataset(
        "psd",
        shape=(height, width, len(freqs)),
        dtype=np.float32,
        chunks=chunk_shape,
        compression=compression,
        compression_opts=compression_opts,
    )
    psd_ds.attrs["units"] = (
        "counts^2/Hz" if args.scaling == "density" else "counts^2"
    )
    psd_ds.attrs["axes"] = "y, x, frequency"
    psd_ds.attrs["description"] = "Per-pixel Welch power spectrum"

    row_slices = [
        (y, min(y + args.chunk_rows, height), stack[:, y : min(y + args.chunk_rows, height), :])
        for y in range(0, height, args.chunk_rows)
    ]

    h5_lock = threading.Lock()
    completed_rows = 0
    start_perf = time.perf_counter()
    render_progress_bar(completed_rows, height, start_perf)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                process_row_view,
                in_view,
                y0,
                y1,
                psd_ds,
                h5_lock,
                fs,
                window_f32,
                args.nperseg,
                noverlap,
                nfft,
                args.scaling,
                args.tile_pixels,
            )
            for y0, y1, in_view in row_slices
        ]
        for future in as_completed(futures):
            completed_rows += future.result()
            render_progress_bar(completed_rows, height, start_perf)

    h5f.flush()
    sys.stdout.write("\n")
    sys.stdout.flush()

    return freqs, psd_ds


def plot_results(
    freqs: np.ndarray,
    psd_ds: h5py.Dataset,
    waterfall_axis: str,
    scaling: str,
    chunk_rows: int,
) -> None:
    """Display log-log mean PSD and spatial waterfall plot via chunk-aligned HDF5 reads."""
    height, width, _ = psd_ds.shape
    start_bin = int(np.searchsorted(freqs, 0.0, side="right"))
    f_pos = freqs[start_bin:]
    n_f = len(f_pos)
    unit_label = "PSD [counts²/Hz]" if scaling == "density" else "Power [counts²]"

    if waterfall_axis == "x":
        sum_x = np.zeros((width, n_f), dtype=np.float64)
        for y0 in range(0, height, chunk_rows):
            y1 = min(y0 + chunk_rows, height)
            block = psd_ds[y0:y1, :, start_bin:]
            sum_x += block.sum(axis=0, dtype=np.float64)
        mean_psd = (sum_x.sum(axis=0) / (height * width)).astype(np.float32)
        axis_psd = (sum_x / height).astype(np.float32)
        axis_title = "X"
    else:
        axis_psd = np.empty((height, n_f), dtype=np.float32)
        sum_f = np.zeros(n_f, dtype=np.float64)
        for y0 in range(0, height, chunk_rows):
            y1 = min(y0 + chunk_rows, height)
            block = psd_ds[y0:y1, :, start_bin:]
            row_sums = block.sum(axis=1, dtype=np.float64)
            sum_f += row_sums.sum(axis=0)
            axis_psd[y0:y1] = (row_sums / width).astype(np.float32)
        mean_psd = (sum_f / (height * width)).astype(np.float32)
        axis_title = "Y"

    fig, (ax_avg, ax_wf) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    ax_avg.loglog(f_pos, mean_psd, color="#1f77b4", linewidth=1.6)
    ax_avg.set_title("Mean Power Spectrum (All Pixels)")
    ax_avg.set_xlabel("Frequency [Hz]")
    ax_avg.set_ylabel(unit_label)
    ax_avg.grid(True, which="both", linestyle="--", alpha=0.4)

    log_f = np.log10(f_pos)
    log_psd = np.log10(np.maximum(axis_psd, 1e-30))
    n_lines = log_psd.shape[0]

    p_low, p_high = np.percentile(log_psd, [2, 98])
    span = max(float(p_high - p_low), 1e-6)
    ridge_scale = max(n_lines * 0.12, 1.0)
    norm_ridges = ((log_psd - p_low) / span) * ridge_scale

    segments = [
        np.column_stack((log_f, idx + norm_ridges[idx])) for idx in range(n_lines)
    ]
    lc = LineCollection(
        segments,
        cmap="viridis",
        array=np.arange(n_lines, dtype=np.float32),
        linewidths=0.65,
        alpha=0.85,
    )
    ax_wf.add_collection(lc)
    ax_wf.set_xlim(log_f[0], log_f[-1])
    #ax_wf.set_ylim(0, n_lines + ridge_scale)
    ax_wf.set_yscale('log')
    ax_wf.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{10**val:g}"))
    ax_wf.set_title(f"Waterfall Power Spectrum Along {axis_title}-Axis")
    ax_wf.set_xlabel("Frequency [Hz]")
    ax_wf.set_ylabel(f"{axis_title} Pixel Index (+ Normalized log10 PSD Offset)")
    ax_wf.grid(True, linestyle="--", alpha=0.3)

    cbar = fig.colorbar(lc, ax=ax_wf, pad=0.02)
    cbar.set_label(f"{axis_title} Pixel Coordinate")

    plt.show()


def main() -> None:
    args = parse_args()
    fs, fs_source = resolve_sampling_frequency(args)
    stack = load_tiff_stack(args.input_tiff)
    cprint(f"Loaded TIFF stack with shape {stack.shape} ({stack.dtype})",'green')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as h5f:
        cprint("Calculating spectra",'green')
        freqs, psd_ds = compute_parallel_welch_hdf5(
            stack=stack,
            h5f=h5f,
            args=args,
            fs=fs,
            fs_source=fs_source,
        )
        cprint(f"Saved float32 spectra {psd_ds.shape} and metadata to '{args.output}'",'green')

        plot_results(
            freqs=freqs,
            psd_ds=psd_ds,
            waterfall_axis=args.axis,
            scaling=args.scaling,
            chunk_rows=args.chunk_rows,
        )


if __name__ == "__main__":
    main()
    cprint('Done. Close all windows to exit','yellow')
