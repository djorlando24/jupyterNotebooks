#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
    Stream-join 3D uint16 TIFF stacks with compression, voxel metadata, and progress bar.
    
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


import argparse
from dataclasses import dataclass
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import tifffile
from termcolor import cprint


@dataclass
class VoxelMetadata:
    resolution: tuple[tuple[int, int] | float, tuple[int, int] | float] | None = None
    resolution_unit: int | None = None
    z_spacing: float | None = None
    unit: str | None = None


class ProgressBar:
    """Lightweight terminal progress bar requiring no external packages."""

    def __init__(self, total: int, width: int = 30) -> None:
        self.total = max(total, 1)
        self.width = width
        self.is_tty = sys.stdout.isatty()
        self._last_len = 0

    def update(self, current: int, label: str = "") -> None:
        if not self.is_tty:
            return
        ratio = min(max(current / self.total, 0.0), 1.0)
        filled = int(self.width * ratio)
        bar = "#" * filled + "-" * (self.width - filled)
        suffix = f" | {label}" if label else ""
        line = f"\r[{bar}] {ratio * 100:5.1f}% ({current}/{self.total}){suffix}"
        padded = line.ljust(self._last_len)
        self._last_len = len(line)
        sys.stdout.write(padded)
        sys.stdout.flush()

    def finish(self) -> None:
        if self.is_tty and self._last_len > 0:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._last_len = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream-concatenate 3D uint16 TIFF stacks along the first axis."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input TIFF stack paths (joined in the order provided).",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Output TIFF file path.",
    )
    parser.add_argument(
        "-c",
        "--compression",
        type=str.lower,
        choices=["none", "zstd", "lzw", "zlib", "packbits"],
        default="none",
        help="Lossless compression codec (default: none).",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite the output file without asking for confirmation.",
    )
    return parser.parse_args()


def check_output_destination(
    inputs: list[Path], output_path: Path, force: bool = False
) -> None:
    """Prevent overwriting an input file in place and confirm before overwriting existing output."""
    resolved_output = output_path.resolve()
    for input_path in inputs:
        if input_path.resolve() == resolved_output:
            sys.exit(
                f"Error: Output file '{output_path}' cannot be the same as input file '{input_path}'."
            )

    if output_path.is_dir():
        sys.exit(f"Error: Output path '{output_path}' is an existing directory.")

    if output_path.exists() and not force:
        try:
            reply = (
                input(f"Output file '{output_path}' already exists. Overwrite? [y/N]: ")
                .strip()
                .lower()
            )
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit("Aborted: existing output file was not overwritten.")

        if reply not in ("y", "yes"):
            sys.exit("Aborted: existing output file was not overwritten.")


def extract_voxel_metadata(tif: tifffile.TiffFile) -> VoxelMetadata:
    """Read XY resolution tags and Z-spacing metadata from the first TIFF stack."""
    meta = VoxelMetadata()
    first_page = tif.pages[0]

    x_res_tag = first_page.tags.get("XResolution")
    y_res_tag = first_page.tags.get("YResolution")
    res_unit_tag = first_page.tags.get("ResolutionUnit")

    if x_res_tag is not None and y_res_tag is not None:
        meta.resolution = (x_res_tag.value, y_res_tag.value)
        meta.resolution_unit = int(res_unit_tag.value) if res_unit_tag is not None else 2

    if tif.imagej_metadata:
        spacing = tif.imagej_metadata.get("spacing")
        if spacing is not None:
            meta.z_spacing = float(spacing)
        unit = tif.imagej_metadata.get("unit")
        if unit is not None:
            meta.unit = str(unit)

    if tif.ome_metadata and (meta.z_spacing is None or meta.resolution is None):
        try:
            root = ET.fromstring(tif.ome_metadata)
            pixels = root.find(".//{*}Pixels")
            if pixels is not None:
                if meta.z_spacing is None and "PhysicalSizeZ" in pixels.attrib:
                    meta.z_spacing = float(pixels.attrib["PhysicalSizeZ"])
                if meta.unit is None and "PhysicalSizeZUnit" in pixels.attrib:
                    meta.unit = pixels.attrib["PhysicalSizeZUnit"]

                if (
                    meta.resolution is None
                    and "PhysicalSizeX" in pixels.attrib
                    and "PhysicalSizeY" in pixels.attrib
                ):
                    phys_x = float(pixels.attrib["PhysicalSizeX"])
                    phys_y = float(pixels.attrib["PhysicalSizeY"])
                    phys_unit = pixels.attrib.get("PhysicalSizeXUnit", "µm")
                    if phys_x > 0 and phys_y > 0 and phys_unit in ("µm", "um", "micron"):
                        meta.resolution = (10000.0 / phys_x, 10000.0 / phys_y)
                        meta.resolution_unit = 3
        except ET.ParseError:
            pass

    return meta


def validate_and_inspect(paths: list[Path]) -> tuple[tuple[int, int], int, VoxelMetadata]:
    """Validate headers across all inputs and extract metadata from the first file."""
    expected_hw: tuple[int, int] | None = None
    total_slices = 0
    voxel_meta = VoxelMetadata()

    for path in paths:
        if not path.is_file():
            sys.exit(f"Error: File not found: '{path}'")

        with tifffile.TiffFile(path) as tif:
            if not tif.series:
                sys.exit(f"Error: '{path}' contains no readable image series.")

            series = tif.series[0]

            if series.ndim != 3:
                sys.exit(
                    f"Error: '{path}' has {series.ndim} dimensions (shape {series.shape}); "
                    "expected a 3D array."
                )

            if series.dtype != np.uint16:
                sys.exit(
                    f"Error: '{path}' has dtype {series.dtype}; expected uint16."
                )

            current_hw = (series.shape[1], series.shape[2])
            if expected_hw is None:
                expected_hw = current_hw
                voxel_meta = extract_voxel_metadata(tif)
            elif current_hw != expected_hw:
                sys.exit(
                    f"Error: Dimension mismatch in '{path}'. "
                    f"Expected height={expected_hw[0]}, width={expected_hw[1]}, "
                    f"but got height={current_hw[0]}, width={current_hw[1]}."
                )

            total_slices += series.shape[0]

    assert expected_hw is not None
    return expected_hw, total_slices, voxel_meta


def build_imagej_description(total_slices: int, meta: VoxelMetadata) -> str | None:
    """Format an ImageJ-compatible description header when Z-spacing or unit exists."""
    if meta.z_spacing is None and meta.unit is None:
        return None

    lines = [
        "ImageJ=1.53c",
        f"images={total_slices}",
        f"slices={total_slices}",
    ]
    if meta.z_spacing is not None:
        lines.append(f"spacing={meta.z_spacing}")
    if meta.unit is not None:
        lines.append(f"unit={meta.unit}")
    return "\n".join(lines) + "\n"


def stream_concatenate(
    paths: list[Path],
    output_path: Path,
    expected_hw: tuple[int, int],
    total_slices: int,
    compression: str | None,
    meta: VoxelMetadata,
) -> None:
    """Stream slices to disk with compression, voxel tags, and live progress."""
    height, width = expected_hw
    uncompressed_bytes = total_slices * height * width * np.dtype(np.uint16).itemsize
    four_gib = 4 * (1024**3)
    use_bigtiff = uncompressed_bytes >= int(four_gib * 0.95)

    description = build_imagej_description(total_slices, meta)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    progress = ProgressBar(total_slices)
    slice_index = 0

    try:
        with tifffile.TiffWriter(output_path, bigtiff=use_bigtiff, contiguous=True) as writer:
            for path in paths:
                with tifffile.TiffFile(path) as tif:
                    series = tif.series[0]
                    if len(series.pages) == series.shape[0]:
                        for page in series.pages:
                            writer.write(
                                page.asarray(),
                                compression=compression,
                                resolution=meta.resolution,
                                resolutionunit=meta.resolution_unit,
                                contiguous=True,
                                description=description if slice_index == 0 else None,
                            )
                            slice_index += 1
                            progress.update(slice_index, path.name)
                    else:
                        data = series.asarray(out="memmap")
                        for i in range(data.shape[0]):
                            writer.write(
                                data[i],
                                compression=compression,
                                resolution=meta.resolution,
                                resolutionunit=meta.resolution_unit,
                                contiguous=True,
                                description=description if slice_index == 0 else None,
                            )
                            slice_index += 1
                            progress.update(slice_index, path.name)
        progress.finish()
    except Exception:
        progress.finish()
        output_path.unlink(missing_ok=True)
        raise


def main() -> None:
    args = parse_args()
    check_output_destination(args.inputs, args.output, force=args.force)

    compression = None if args.compression == "none" else args.compression
    expected_hw, total_slices, voxel_meta = validate_and_inspect(args.inputs)
    stream_concatenate(
        args.inputs,
        args.output,
        expected_hw,
        total_slices,
        compression,
        voxel_meta,
    )

    final_shape = (total_slices, expected_hw[0], expected_hw[1])
    codec_label = compression.upper() if compression else "none"
    print(
        f"Joined {len(args.inputs)} stacks into shape {final_shape} "
        f"(compression={codec_label}) -> '{args.output}'"
    )
    if voxel_meta.resolution or voxel_meta.z_spacing is not None:
        print(
            f"Preserved metadata: resolution={voxel_meta.resolution}, "
            f"unit_code={voxel_meta.resolution_unit}, "
            f"z_spacing={voxel_meta.z_spacing} {voxel_meta.unit or ''}".strip()
        )


if __name__ == "__main__":
    cprint("Streaming TIFF files...",'green')
    main()
    cprint("\nDone.",'yellow')
