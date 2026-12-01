#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
    Program to show the first frame of an MRAW file and make sure it is valid.
    
    @author Daniel Duke <daniel.duke@monash.edu>
    @copyright (c) 2026 Monash University
    @license GPL-3.0+
    @version 0.0.1
    @date 30/11/2026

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
        DD/MM/2026 - First version.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import sys
import matplotlib.pyplot as plt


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


def read_first_mraw_frame(mraw_path: str | Path, meta: dict) -> np.ndarray:
    """
    Reads and decodes the first frame of an MRAW file at its true bit depth.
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
    frame_bytes_len = (total_elements * bits_per_element) // 8

    with open(mraw_path, "rb") as f:
        raw_frame = f.read(frame_bytes_len)

    if len(raw_frame) < frame_bytes_len:
        raise IOError("MRAW file is smaller than expected for a single frame.")

    # Handle 12-bit packed format vs 8-bit/16-bit byte-aligned formats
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


def display_scientific_frame(frame: np.ndarray, meta: dict, cmap: str = "viridis"):
    """
    Displays the image scaled strictly to its true sensor dynamic range [0, 2^bit - 1]
    using a perceptually uniform colormap.
    """
    effective_bit = meta["effective_bit"]
    max_adu = (2**effective_bit) - 1  # True sensor ceiling (e.g., 4095 for 12-bit)

    fig, ax = plt.subplots(figsize=(10, 7))

    if frame.ndim == 3:
        # Normalize RGB channels by true sensor bit depth for accurate display
        normalized_rgb = np.clip(frame.astype(np.float32) / max_adu, 0.0, 1.0)
        ax.imshow(normalized_rgb)
        ax.set_title(f"Photron RGB Frame ({effective_bit}-bit per channel)")
    else:
        # vmin=0 and vmax=max_adu prevents auto-stretching and preserves true bit depth
        im = ax.imshow(frame, cmap=cmap, vmin=0, vmax=max_adu, interpolation="nearest")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(f"Intensity (ADU, {effective_bit}-bit: 0–{max_adu})")
        ax.set_title(
            f"Photron Monochrome Frame ({meta['width']}x{meta['height']}, {effective_bit}-bit)"
        )

    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    
    if len(sys.argv)<2:
        print("Specify path and name of .chix/.mraw on command line")
        exit(0)
    
    cihx_file = Path("%s.cihx" % sys.argv[1])
    mraw_file = Path("%s.mraw" % sys.argv[1])

    metadata = parse_cihx(cihx_file)
    print("Parsed Metadata:", metadata)

    first_frame = read_first_mraw_frame(mraw_file, metadata)
    print(
        f"Loaded Frame | Shape: {first_frame.shape} | Dtype: {first_frame.dtype} | "
        f"Min/Max ADU: {first_frame.min()}/{first_frame.max()}"
    )

    # Options for perceptually uniform colormaps: 'viridis', 'plasma', 'inferno', 'magma', 'cividis'
    display_scientific_frame(first_frame, metadata, cmap="viridis")
