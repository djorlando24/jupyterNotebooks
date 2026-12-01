#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
    Program to read, crop, average, remove background and export frames from Photron CIHX/MRAW files.
    The output is a 16bit uncompressed TIFF stack. 
    
    @author Daniel Duke <daniel.duke@monash.edu>
    @copyright (c) 2026 Monash University
    @license GPL-3.0+
    @version 0.0.3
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
        30/11/2026 - First version.
        30/11/2026 - Added full stack reading with cropping, temporal averaging, and CLI args.
        30/11/2026 - Added 16-bit uncompressed ImageJ TIFF stack export.
        01/12/2026 - Added background subtraction and division.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tifffile
import sys
import time
from termcolor import cprint


def parse_cihx(cihx_path: str | Path) -> dict:
    """
    Parses a Photron .cihx file to extract image dimensions, bit depth,
    and byte ordering.
    """
    with open(cihx_path, "rb") as f:
        raw_bytes = f.read()

    # CIHX files contain plain text/binary headers before the <cih> XML block
    start_idx = raw_bytes.find(b"<cih>")
    end_idx = raw_bytes.find(b"</cih>")
    if start_idx == -1 or end_idx == -1:
        raise ValueError("Valid <cih> XML block not found in the CIHX file.")

    xml_str = raw_bytes[start_idx : end_idx + len(b"</cih>")].decode(
        "utf-8", errors="ignore"
    )
    root = ET.fromstring(xml_str)

    def get_tag_value(tag_name: str, default=None):
        elem = root.find(f".//{tag_name}")
        return elem.text.strip() if elem is not None and elem.text else default

    width = int(get_tag_value("width"))
    height = int(get_tag_value("height"))
    total_frames = get_tag_value("totalFrame")

    # colorBit is total bits per pixel (e.g., 12 or 16 for monochrome, 36 or 48 for RGB)
    color_bit = int(get_tag_value("colorInfo/bit", 16))
    # effectiveBit is the actual sensor ADC depth (e.g., 10, 12, or 16)
    effective_bit = int(get_tag_value("effectiveBit/depth", color_bit))

    color_type = get_tag_value("colorType", "Mono")
    endian = get_tag_value("endian", "Little")
    effective_bit_side = get_tag_value("effectiveBit/side", "Lower")

    return {
        "width": width,
        "height": height,
        "total_frames": int(total_frames) if total_frames is not None else None,
        "color_bit": color_bit,
        "effective_bit": effective_bit,
        "color_type": color_type,
        "endian": endian,
        "effective_bit_side": effective_bit_side,
    }


def unpack_12bit_packed(raw_bytes: bytes, total_pixels: int, endian: str) -> np.ndarray:
    """
    Unpacks 12-bit packed MRAW data (2 pixels per 3 bytes) into uint16 values.
    """
    data = np.frombuffer(raw_bytes, dtype=np.uint8)
    # Reshape into groups of 3 bytes
    b0 = data[0::3].astype(np.uint16)
    b1 = data[1::3].astype(np.uint16)
    b2 = data[2::3].astype(np.uint16)

    if endian.lower() == "little":
        p0 = (b0 << 4) | (b1 >> 4)
        p1 = ((b1 & 0x0F) << 8) | b2
    else:
        p0 = b0 | ((b1 & 0x0F) << 8)
        p1 = (b1 >> 4) | (b2 << 4)

    unpacked = np.empty(total_pixels, dtype=np.uint16)
    unpacked[0::2] = p0
    unpacked[1::2] = p1
    return unpacked


def _decode_frame_bytes(raw_frame: bytes, meta: dict) -> np.ndarray:
    """
    Decodes a single frame's raw byte buffer into a shaped numpy array.
    """
    width = meta["width"]
    height = meta["height"]
    color_bit = meta["color_bit"]
    effective_bit = meta["effective_bit"]
    endian = meta["endian"]
    is_rgb = meta["color_type"].lower() == "color"

    channels = 3 if is_rgb else 1
    total_elements = width * height * channels
    bits_per_element = color_bit // channels

    if bits_per_element == 12:
        frame = unpack_12bit_packed(raw_frame, total_elements, endian)
    elif bits_per_element == 16:
        dtype = ">u2" if endian.lower() == "big" else "<u2"
        frame = np.frombuffer(raw_frame, dtype=dtype)
        # If effective bits are stored in the upper bits (MSB-aligned), shift down
        if meta["effective_bit_side"].lower() == "upper" and effective_bit < 16:
            frame = frame >> (16 - effective_bit)
    elif bits_per_element == 8:
        frame = np.frombuffer(raw_frame, dtype=np.uint8)
    else:
        raise NotImplementedError(f"Unsupported bit depth per channel: {bits_per_element}")

    if is_rgb:
        return frame.reshape((height, width, 3))
    return frame.reshape((height, width))


def read_first_mraw_frame(mraw_path: str | Path, meta: dict) -> np.ndarray:
    """
    Reads and decodes the first frame of an MRAW file at its true bit depth.
    """
    width = meta["width"]
    height = meta["height"]
    color_bit = meta["color_bit"]
    is_rgb = meta["color_type"].lower() == "color"

    channels = 3 if is_rgb else 1
    total_elements = width * height * channels
    bits_per_element = color_bit // channels
    frame_bytes_len = (total_elements * bits_per_element) // 8

    with open(mraw_path, "rb") as f:
        raw_frame = f.read(frame_bytes_len)

    if len(raw_frame) < frame_bytes_len:
        raise IOError("MRAW file is smaller than expected for a single frame.")

    return _decode_frame_bytes(raw_frame, meta)


def _print_progress(current: int, total: int, start_time: float, bar_width: int = 40) -> None:
    """
    Renders an in-place terminal progress bar using standard library I/O.
    """
    fraction = current / total
    filled = int(bar_width * fraction)
    bar = "#" * filled + "-" * (bar_width - filled)
    elapsed = time.perf_counter() - start_time
    fps = current / elapsed if elapsed > 0 else 0.0

    sys.stdout.write(
        f"\rReading frames: [{bar}] {current}/{total} ({fraction * 100:5.1f}%) | {fps:6.1f} fps"
    )
    if current >= total:
        sys.stdout.write("\n")
    sys.stdout.flush()


def read_mraw_stack(
    mraw_path: str | Path,
    meta: dict,
    crop: tuple[int, int, int, int] | None = None,
    max_frames: int | None = None,
    show_progress: bool = True,
    start_frame: int = 0,
) -> np.ndarray:
    """
    Reads frames from an MRAW file into memory, optionally skipping initial frames,
    capping at an end frame, and cropping each frame to (x0, y0, x1, y1).

    Args:
        mraw_path: Path to the .mraw binary file.
        meta: Metadata dictionary returned by parse_cihx().
        crop: Optional tuple (x0, y0, x1, y1) in pixel coordinates.
        max_frames: Optional exclusive stop frame index. If less than the total
            frames in the file, reading stops at this frame.
        show_progress: Whether to display a text progress bar in the terminal.
        start_frame: Zero-based index of the first frame to load (default: 0).

    Returns:
        NumPy array of shape (N, H_crop, W_crop) or (N, H_crop, W_crop, 3).
    """
    if start_frame < 0:
        raise ValueError(f"start_frame must be non-negative, got {start_frame}.")

    width = meta["width"]
    height = meta["height"]
    color_bit = meta["color_bit"]
    is_rgb = meta["color_type"].lower() == "color"

    if crop is not None:
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(
                f"Invalid crop region {crop} for image dimensions ({width}x{height})."
            )
    else:
        x0, y0, x1, y1 = 0, 0, width, height

    channels = 3 if is_rgb else 1
    total_elements = width * height * channels
    bits_per_element = color_bit // channels
    frame_bytes_len = (total_elements * bits_per_element) // 8

    file_size = Path(mraw_path).stat().st_size
    total_frames = file_size // frame_bytes_len

    if total_frames == 0:
        raise IOError("MRAW file is smaller than a single frame.")

    if meta.get("total_frames") and meta["total_frames"] != total_frames:
        print(
            f"Warning: CIHX reports {meta['total_frames']} frames, "
            f"but file size contains {total_frames} complete frames."
        )

    end_frame = total_frames
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError(f"max_frames must be at least 1, got {max_frames}.")
        if max_frames < total_frames:
            end_frame = max_frames

    if start_frame >= end_frame:
        raise ValueError(
            f"start_frame ({start_frame}) must be less than end frame ({end_frame})."
        )

    num_frames = end_frame - start_frame
    if start_frame > 0 or end_frame < total_frames:
        print(
            f"Loading frames {start_frame} to {end_frame - 1} "
            f"({num_frames} of {total_frames} frames in file)."
        )

    out_dtype = np.uint8 if bits_per_element == 8 else np.uint16
    crop_h, crop_w = y1 - y0, x1 - x0
    out_shape = (num_frames, crop_h, crop_w, 3) if is_rgb else (num_frames, crop_h, crop_w)

    # Pre-allocate cropped array to save memory when reading large stacks
    stack = np.empty(out_shape, dtype=out_dtype)

    # Throttle terminal updates to ~100 steps so stdout I/O never slows down disk reads
    update_step = max(1, num_frames // 100)
    start_time = time.perf_counter()

    with open(mraw_path, "rb") as f:
        if start_frame > 0:
            f.seek(start_frame * frame_bytes_len)

        for i in range(num_frames):
            raw_frame = f.read(frame_bytes_len)
            frame = _decode_frame_bytes(raw_frame, meta)
            stack[i] = frame[y0:y1, x0:x1]

            if show_progress and ((i + 1) % update_step == 0 or (i + 1) == num_frames):
                _print_progress(i + 1, num_frames, start_time)

    return stack


def compute_mean_frame(frames: np.ndarray) -> np.ndarray:
    """
    Calculates the pixel-wise temporal average across all frames in the stack.

    Args:
        frames: 3D (N, H, W) or 4D (N, H, W, C) array of image frames.

    Returns:
        2D (H, W) or 3D (H, W, C) float64 array containing the mean ADU values.
    """
    return np.mean(frames, axis=0, dtype=np.float64)


def save_tiff_stack(
    frames: np.ndarray,
    output_path: str | Path,
    meta: dict | None = None,
) -> None:
    """
    Saves the loaded image stack as a 16-bit uncompressed TIFF stack compatible
    with ImageJ / Fiji.

    Args:
        frames: 3D (T, H, W) monochrome or 4D (T, H, W, 3) RGB array.
        output_path: Destination .tif / .tiff file path.
        meta: Optional metadata dictionary from parse_cihx() to set ImageJ
              display contrast bounds [0, 2^effective_bit - 1].
    """
    stack_u16 = np.ascontiguousarray(frames, dtype=np.uint16)
    output_path = Path(output_path)

    # ImageJ expects explicit axis order: TYX for grayscale, TYXS for RGB
    axes = "TYXS" if stack_u16.ndim == 4 else "TYX"
    ij_metadata = {"axes": axes}

    if meta is not None and "effective_bit" in meta:
        ij_metadata["min"] = 0.0
        ij_metadata["max"] = float((2 ** meta["effective_bit"]) - 1)

    # Standard TIFF files are limited to 4 GB; use BigTIFF automatically if larger
    use_bigtiff = stack_u16.nbytes >= 3_900_000_000

    tifffile.imwrite(
        output_path,
        stack_u16,
        compression=None,
        imagej=not use_bigtiff,
        bigtiff=use_bigtiff,
        metadata=ij_metadata,
    )


def display_scientific_frame(
    frame: np.ndarray,
    meta: dict,
    cmap: str = "viridis",
    title_prefix: str = "Photron Frame",
):
    """
    Displays the image scaled strictly to its true sensor dynamic range [0, 2^bit - 1]
    using a perceptually uniform colormap.
    """
    effective_bit = meta["effective_bit"]
    max_adu = (2**effective_bit) - 1  # True sensor ceiling (e.g., 4095 for 12-bit)
    h, w = frame.shape[:2]

    fig, ax = plt.subplots(figsize=(10, 7))

    if frame.ndim == 3:
        # Normalize RGB channels by true sensor bit depth for accurate display
        normalized_rgb = np.clip(frame.astype(np.float32) / max_adu, 0.0, 1.0)
        ax.imshow(normalized_rgb)
        ax.set_title(f"{title_prefix} RGB ({w}x{h}, {effective_bit}-bit per channel)")
    else:
        # vmin=0 and vmax=max_adu prevents auto-stretching and preserves true bit depth
        im = ax.imshow(frame, cmap=cmap, vmin=0, vmax=max_adu, interpolation="nearest")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(f"Intensity (ADU, {effective_bit}-bit: 0–{max_adu})")
        ax.set_title(f"{title_prefix} Monochrome ({w}x{h}, {effective_bit}-bit)")

    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    plt.tight_layout()
    
    plt.pause(.1) # required for rendering on some OSes
    plt.draw() # show plot and keep processing in background
    plt.pause(.1)

def subtract_background(
    frames: np.ndarray,
    background: np.ndarray,
    offset: int | None = None,
    show_progress: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Performs pixel-wise subtraction of a reference background frame from all
    frames in the stack, adding a constant offset so all output values remain
    valid 16-bit unsigned integers [0, 65535].

    Args:
        frames: 3D (N, H, W) or 4D (N, H, W, C) array of image frames.
        background: 2D (H, W) or 3D (H, W, C) reference frame (e.g., from
                    compute_mean_frame() or a dark/reference frame).
        offset: Optional manual positive integer offset to add after subtraction.
                If None, automatically computes the minimum offset required so
                the lowest subtracted pixel value is >= 0.

    Returns:
        Tuple of (subtracted_stack, applied_offset):
            - subtracted_stack: uint16 array with the same shape as `frames`.
            - applied_offset: The integer offset added to prevent underflow.
    """
    if frames.shape[1:] != background.shape:
        raise ValueError(
            f"Spatial/channel dimensions mismatch: frames {frames.shape[1:]} "
            f"vs background {background.shape}."
        )

    # Convert reference frame to signed 32-bit integer (rounding if float mean frame)
    bg_i32 = np.rint(background).astype(np.int32)

    if offset is None:
        # Find the global minimum difference across the stack without allocating
        # a full float64/int32 copy of the entire stack at once
        min_diff = 0
        for i in range(frames.shape[0]):
            frame_min = int((frames[i].astype(np.int32) - bg_i32).min())
            if frame_min < min_diff:
                min_diff = frame_min
        applied_offset = -min_diff if min_diff < 0 else 0
    else:
        if offset < 0:
            raise ValueError("Offset must be non-negative.")
        applied_offset = int(offset)

    # Check whether the maximum resulting value would exceed uint16 ceiling (65535)
    max_val = int(frames.max()) - int(bg_i32.min()) + applied_offset
    if max_val > 65535:
        print(
            f"Warning: Background subtraction with offset {applied_offset} produces "
            f"values up to {max_val}, which will be clipped to 65535."
        )

    out = np.empty(frames.shape, dtype=np.uint16)

    # Throttle terminal updates to ~100 steps
    update_step = max(1, frames.shape[0] // 100)
    start_time = time.perf_counter()

    # Process frame-by-frame to keep peak memory overhead minimal
    for i in range(frames.shape[0]):
        diff = frames[i].astype(np.int32) - bg_i32 + applied_offset
        np.clip(diff, 0, 65535, out=diff)
        out[i] = diff.astype(np.uint16)
        
        if show_progress and ((i + 1) % update_step == 0 or (i + 1) == frames.shape[0]):
            _print_progress(i + 1, frames.shape[0], start_time)

    return out, applied_offset


def divide_background(
    frames: np.ndarray,
    background: np.ndarray,
    scale: float = 4095.0,
    offset: float = 0.0,
    zero_div_value: float = 0.0,
    show_progress: bool = True,
) -> np.ndarray:
    """
    Performs pixel-wise division (flat-field / transmission normalization) of a
    reference background frame from all frames in the stack, followed by a linear
    intensity transformation (scaled = (frame / background) * scale + offset)
    and conversion to 16-bit unsigned integers [0, 65535].

    Args:
        frames: 3D (N, H, W) or 4D (N, H, W, C) array of image frames.
        background: 2D (H, W) or 3D (H, W, C) reference frame (e.g., flat-field
                    or unattenuated illumination frame).
        scale: Multiplicative gain factor applied to the normalized ratio
               (e.g., 4095.0 for 12-bit ceiling or 32768.0 for centered gain).
        offset: Additive offset applied after scaling (default 0.0).
        zero_div_value: Fallback ratio assigned where background <= 0 to prevent
                        division-by-zero / Inf / NaN values (default 0.0).

    Returns:
        uint16 array with the same shape as `frames`.
    """
    if frames.shape[1:] != background.shape:
        raise ValueError(
            f"Spatial/channel dimensions mismatch: frames {frames.shape[1:]} "
            f"vs background {background.shape}."
        )

    bg_f32 = background.astype(np.float32)
    valid_mask = bg_f32 > 0.0

    if not np.all(valid_mask):
        zero_count = int(np.size(valid_mask) - np.count_nonzero(valid_mask))
        print(
            f"Warning: Background frame contains {zero_count} zero/negative pixel(s); "
            f"division output at those pixels set to {zero_div_value}."
        )

    # Precompute reciprocal where background > 0 for fast frame-by-frame multiplication
    inv_bg = np.zeros_like(bg_f32, dtype=np.float32)
    inv_bg[valid_mask] = 1.0 / bg_f32[valid_mask]

    out = np.empty(frames.shape, dtype=np.uint16)
    scale_f32 = np.float32(scale)
    offset_f32 = np.float32(offset)
    fallback_val = np.float32(zero_div_value * scale + offset)

    clipped_high = False
    
    # Throttle terminal updates to ~100 steps
    update_step = max(1, frames.shape[0] // 100)
    start_time = time.perf_counter()

    # Process frame-by-frame to keep peak memory overhead minimal
    for i in range(frames.shape[0]):
        ratio = frames[i].astype(np.float32) * inv_bg
        transformed = ratio * scale_f32 + offset_f32

        if not np.all(valid_mask):
            transformed = np.where(valid_mask, transformed, fallback_val)

        if not clipped_high and np.any(transformed > 65535.0):
            clipped_high = True

        np.rint(transformed, out=transformed)
        np.clip(transformed, 0.0, 65535.0, out=transformed)
        out[i] = transformed.astype(np.uint16)
        
        if show_progress and ((i + 1) % update_step == 0 or (i + 1) == frames.shape[0]):
            _print_progress(i + 1, frames.shape[0], start_time)


    if clipped_high:
        print(
            f"Warning: Scaled values exceeded 65535 (scale={scale}, offset={offset}) "
            f"and were clipped to the uint16 ceiling."
        )

    return out

############################################################################################################
############################################################################################################

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Read, crop, average, remove background and export frames from Photron CIHX/MRAW files."
    )
    parser.add_argument(
        "background",
        type=str,
        help="Path and base filename to background (without .cihx/.mraw extension)",
    )
    parser.add_argument(
        "experiment",
        type=str,
        help="Path and base filename to experiment (without .cihx/.mraw extension)",
    )
    parser.add_argument(
        "--crop",
        type=int,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=None,
        help="Optional crop bounding box in pixels: X0 Y0 X1 Y1",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Start reading the MRAW file at a specific frame (default 0).",
    )
    parser.add_argument(
        "--nframes",
        type=int,
        default=None,
        help="Optionally limit the number of experiment frames processed",
    )
    parser.add_argument(
        "--norm",
        choices=["subtract", "divide", "divide1", "divide2", "divide3", "none"],
        default="none",
        help="Background removal and normalization method"
    )
    parser.add_argument(
        "--offset",
        type=float,
        help="background removal offset",
        default=None
    )
    parser.add_argument(
        "--scale",
        type=float,
        help="background division scaling",
        default=None
    )
    parser.add_argument(
        "--save-tiff",
        type=str,
        default=None,
        metavar="OUTPUT_TIFF",
        help="Optional output path to save the processed experiment stack as a 16-bit uncompressed ImageJ TIFF",
    )
    args = parser.parse_args()

    # Check valid args combination
    if (args.background is not None) and (args.norm == "divide") and (args.scale is None):
        raise ValueError("Specify --norm divide1 , divide2, divide3 or add --scale and --offset flags")


    # Begin processing.
    plt.ion()
    
    ### Load and average the Background
    if args.background is not None:
        cprint("Reading background:",'green')
        cihx_file = Path(f"{args.background}.cihx")
        mraw_file = Path(f"{args.background}.mraw")

        metadata = parse_cihx(cihx_file)
        print("\tParsed Metadata:", metadata)

        crop_box = tuple(args.crop) if args.crop is not None else None
        bkgndStack = read_mraw_stack(mraw_file, metadata, crop=crop_box)
        print(
            f"\tLoaded Stack | Shape: {bkgndStack.shape} | Dtype: {bkgndStack.dtype} | "
            f"\tMemory: {bkgndStack.nbytes / 1e6:.2f} MB"
        )

        mean_bkgnd = compute_mean_frame(bkgndStack)
        print(
            f"\tMean Frame   | Shape: {mean_bkgnd.shape} | Dtype: {mean_bkgnd.dtype} | "
            f"\tMin/Max ADU: {mean_bkgnd.min():.2f}/{mean_bkgnd.max():.2f}"
        )
        del bkgndStack # clear stack to save RAM.

        display_scientific_frame(
            mean_bkgnd, metadata, cmap="viridis", title_prefix="Temporal Mean of Background"
        )
    
    
    ### Load the Experiment Movie
    cprint("\nReading experiment:",'green')
    cihx_file = Path(f"{args.experiment}.cihx")
    mraw_file = Path(f"{args.experiment}.mraw")

    metadata = parse_cihx(cihx_file)
    print("Parsed Metadata:", metadata)

    crop_box = tuple(args.crop) if args.crop is not None else None
    stack = read_mraw_stack(mraw_file, metadata, crop=crop_box, max_frames=args.nframes, start_frame=args.start_frame)
    print(
        f"\tLoaded Stack | Shape: {stack.shape} | Dtype: {stack.dtype} | "
        f"\tMemory: {stack.nbytes / 1e6:.2f} MB"
    )
    
    display_scientific_frame(
        stack[stack.shape[0]//2,...], metadata, cmap="viridis", title_prefix="Sample frame from experiment"
    )
    
    ### Remove the mean background from the movie
    if (args.background is not None) and (args.norm != "none"):
        
        offset=args.offset
        scale=args.scale
        
        if args.norm == "subtract":
            cprint("\nBackground subtraction",'green')
            bg_sub_stack, offset = subtract_background(stack, mean_bkgnd, offset=args.offset)
            print("\toffset = %s" % offset)
            
        elif "divide" in args.norm:
            cprint("\nBackground division",'green')
            if args.norm=="divide1":
                print("\tBeer-Lambert / Schlieren / Shadowgraphy transmission normalization:")
                print("\tMaps I/I_0 = 1.0 (unattenuated background) -> 4095 ADU, I/I_0 = 0.0 -> 0 ADU")
                scale=4095.0; offset=0.0
                
            elif args.norm=="divide2":
                print("\tFull 16-bit dynamic range utilization with headroom for bright refraction/caustics:")
                print("\tMaps I/I_0 = 1.0 -> 32768 ADU (allows up to 2x intensity spikes before saturating 65535")
                scale=32768.0; offset=0.0
                
            elif args.norm=="divide3":
                print("\tCentered around mid-gray (32768) for small intensity fluctuations around unity:")
                print("\tMaps (I/I_0 - 1.0) * 10000 + 32768  =>  scale=10000.0, offset=22768.0")
                scale=10000.0; offset=22768.

            elif args.scale is not None:
                print("\tCustom scaling: %s, %s" % (offset, scale))
                
            else:
                raise ValueError("Specify --norm divide1 , divide2, divide3 or add --scale and --offset flags")
            
            bg_sub_stack = divide_background(stack, mean_bkgnd, scale, offset)
            
        # replace stack with bg_sub_stack
        
        del stack
        stack=bg_sub_stack
        
        display_scientific_frame(stack[stack.shape[0]//2,...], metadata, cmap="viridis", title_prefix="Sample frame after background %s, offset=%i, scale=%s" % (args.norm, offset, scale))
    
        
    
    # Save the result to an ImageJ-compatible TIFF file.
    if args.save_tiff is not None:
        if args.norm != "none": cprint("\nSaving unmodified experiment data:",'green')
        else: cprint("\nSaving experiment with background %s" % args.norm,'green')
        save_tiff_stack(bg_sub_stack, args.save_tiff, metadata)
        print(f"Saved 16-bit uncompressed TIFF stack to: {args.save_tiff}")

    cprint("\nDone. Close any open windows to exit.",'yellow')
    
    # hold matplotlib windows
    plt.ioff()
    plt.show()
