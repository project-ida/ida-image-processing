"""Bounded-memory reader for the ida-jpeg-tiles-v1 interchange contract."""
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image

SCHEMA = "ida-jpeg-tiles-v1"
COLUMNS = "Index PosIndex Z_layer Z_offset_um Z_base_um Z_um Label GridRow GridCol X_um Y_um X_rel_um Y_rel_um Z_rel_um TileWidth_um TileHeight_um TileWidth_px TileHeight_px PixelSizeX_um PixelSizeY_um File FocusScore SourceZLayer Derived Sequence TargetX_um TargetY_um TargetZ_um".split()


def jpeg_manifest_metadata(root, df):
    """Never silently interpret an advertised or partial JPEG dataset as NDTiff."""
    path = Path(root) / "scan.json"
    metadata = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    if not isinstance(metadata, dict):
        raise ValueError("scan.json must contain an object")
    if "File" in df.columns or metadata.get("export_schema") == SCHEMA or metadata.get("export_format") == "jpeg":
        if metadata.get("export_schema") != SCHEMA or "File" not in df.columns:
            raise ValueError("JPEG input requires ida-jpeg-tiles-v1 and a File column")
        return metadata
    return None


class JpegTileDataset:
    strict_reads = True

    def __init__(self, root, df=None, metadata=None, *, allow_missing_focus_scores=False,
                 validate_images=True):
        self.root = Path(root).resolve()
        self.df = pd.read_csv(self.root / "summary_table.csv") if df is None else df.copy()
        metadata = jpeg_manifest_metadata(self.root, self.df) if metadata is None else metadata
        if not metadata or metadata.get("export_schema") != SCHEMA or metadata.get("status") != "complete":
            raise ValueError("JPEG scan must use ida-jpeg-tiles-v1 and have status complete")
        offsets = metadata.get("physical_z_offsets_um")
        if (not isinstance(offsets, list) or not offsets or len(offsets) % 2 == 0
                or any(type(value) not in (int, float) for value in offsets)):
            raise ValueError("physical_z_offsets_um must contain a positive odd number of numeric offsets")
        offsets = np.asarray(offsets, dtype=float)
        physical_count = len(offsets)
        if not np.isfinite(offsets).all():
            raise ValueError("Physical Z offsets must be finite")
        if physical_count == 1:
            expected_offsets = np.array([0.0])
        else:
            if not (np.diff(offsets) > 0).all():
                raise ValueError("Physical Z offsets must be strictly increasing")
            middle = physical_count // 2
            step = offsets[middle + 1] - offsets[middle]
            expected_offsets = np.arange(-middle, middle + 1) * step
        if not np.allclose(offsets, expected_offsets, rtol=1e-9, atol=1e-8):
            raise ValueError("Physical Z offsets must be symmetric around zero and equally spaced")
        self.layers = metadata.get("exported_z_layers")
        # A physical-only scan must explicitly declare that exact layer list.
        allowed_layers = [list(range(physical_count))]
        if physical_count > 1:
            allowed_layers.append(list(range(physical_count + 1)))
        if (not isinstance(self.layers, list)
                or any(type(z) is not int for z in self.layers)
                or self.layers not in allowed_layers):
            raise ValueError(f"exported_z_layers must declare physical layers and optionally derived Z{physical_count}")
        df = self.df
        missing = set(COLUMNS) - set(df.columns)
        if missing or df.empty:
            raise ValueError(f"Empty JPEG manifest or missing columns: {sorted(missing)}")
        for col in set(COLUMNS) - {"Label", "File"}:
            df[col] = pd.to_numeric(df[col], errors="raise")
            valid = np.isfinite(df[col])
            if col == "FocusScore" and allow_missing_focus_scores:
                valid |= df[col].isna()
            if not valid.all():
                raise ValueError(f"Non-finite {col}")
        self.missing_focus_scores = int(df.FocusScore.isna().sum())
        self.unvalidated_best_focus_selections = 0
        self.skipped_source_score_comparisons = 0
        for col in "Index PosIndex Z_layer GridRow GridCol TileWidth_px TileHeight_px SourceZLayer Derived Sequence".split():
            if ((df[col] < 0) | (df[col] != np.floor(df[col]))).any():
                raise ValueError(f"{col} must contain nonnegative integers")
        if df.duplicated(["PosIndex", "Z_layer"]).any() or df.Index.duplicated().any():
            raise ValueError("Duplicate JPEG key or Index")
        for col in "PixelSizeX_um PixelSizeY_um TileWidth_px TileHeight_px TileWidth_um TileHeight_um".split():
            if (df[col] <= 0).any() or not np.allclose(df[col], df[col].iloc[0], rtol=1e-9, atol=0):
                raise ValueError(f"Invalid or inconsistent {col}")
        if not np.allclose(df.PixelSizeX_um, df.PixelSizeY_um, rtol=1e-9, atol=0):
            raise ValueError("Anisotropic calibration is unsupported for JPEG viewer workflow")
        for axis in ("Width", "Height"):
            px = "X" if axis == "Width" else "Y"
            if not np.allclose(df[f"Tile{axis}_um"], df[f"Tile{axis}_px"] * df[f"PixelSize{px}_um"], rtol=1e-9, atol=0):
                raise ValueError(f"Tile{axis}_um does not match calibration")
        ncols, nrows = int(df.GridCol.max()) + 1, int(df.GridRow.max()) + 1
        plan = metadata.get("plan", {})
        for key, expected in (("ncols", ncols), ("nrows", nrows), ("cols", ncols), ("rows", nrows)):
            if key in plan and plan[key] != expected:
                raise ValueError(f"scan.json plan.{key} disagrees with manifest")
        if len(df) != ncols * nrows * len(self.layers):
            raise ValueError("Incomplete rectangular grid or missing layer")
        if set(df.Z_layer) != set(self.layers) or not (df.PosIndex == df.GridRow * ncols + df.GridCol).all():
            raise ValueError("Layer declaration or row-major PosIndex mismatch")
        if not (df.Index == df.PosIndex * len(self.layers) + df.Z_layer).all():
            raise ValueError("Index does not match PosIndex and Z_layer")
        if (df[["X_rel_um", "Y_rel_um"]] < 0).any().any():
            raise ValueError("Negative planned offsets")
        for col, grid in (("X_rel_um", "GridCol"), ("Y_rel_um", "GridRow")):
            coords = df.groupby(grid)[col]
            if (coords.nunique() != 1).any():
                raise ValueError(f"Inconsistent geometry: {col}")
            values = coords.first().sort_index().to_numpy()
            if values[0] != 0 or (len(values) > 1 and (np.diff(values).min() <= 0 or not np.allclose(np.diff(values), np.diff(values)[0]))):
                raise ValueError(f"Invalid nominal grid spacing: {col}")
        if not np.allclose(df.Z_rel_um, df.Z_um - df.Z_base_um, atol=1e-8, rtol=1e-9):
            raise ValueError("Z_rel_um does not match readback offset")
        for pos, rows in df.groupby("PosIndex"):
            if set(rows.Z_layer) != set(self.layers) or rows.Sequence.nunique() != 1:
                raise ValueError(f"Incomplete layers or inconsistent Sequence at {pos}")
            physical = rows[rows.Z_layer < physical_count]
            if not (physical.Derived == 0).all() or not (physical.SourceZLayer == physical.Z_layer).all():
                raise ValueError("Invalid physical source metadata")
            if not np.allclose(physical.Z_offset_um, [offsets[int(z)] for z in physical.Z_layer]):
                raise ValueError("Physical offset disagrees with scan.json")
            if physical_count in self.layers:
                derived = rows[rows.Z_layer == physical_count].iloc[0]
                source = physical[physical.Z_layer == derived.SourceZLayer]
                if derived.Derived != 1 or source.empty:
                    raise ValueError("Invalid derived source")
                copy_cols = "Z_offset_um Z_base_um Z_um Z_rel_um X_um Y_um TargetX_um TargetY_um TargetZ_um FocusScore".split()
                if pd.isna(derived.FocusScore) or pd.isna(source.iloc[0].FocusScore):
                    copy_cols.remove("FocusScore")
                    self.skipped_source_score_comparisons += 1
                if not np.allclose(derived[copy_cols].to_numpy(dtype=float), source.iloc[0][copy_cols].to_numpy(dtype=float), rtol=1e-9, atol=1e-8):
                    raise ValueError("Derived metadata differs from its source")
                if physical.FocusScore.isna().any():
                    self.unvalidated_best_focus_selections += 1
                    continue
                winner = physical.assign(distance=physical.Z_offset_um.abs()).sort_values(["FocusScore", "distance", "Z_layer"], ascending=[False, True, True]).iloc[0]
                if derived.SourceZLayer != winner.Z_layer:
                    raise ValueError("Derived source is not the best-focus winner")
        if sorted(df.groupby("PosIndex").Sequence.first()) != list(range(nrows*ncols)):
            raise ValueError("Sequence must enumerate XY visits")
        # Older v1 scans omit some counts; validate every current export count present.
        counts = dict(row_count=len(df), exported_row_count=len(df), planned_images=len(df),
                      images_written=len(df), tiles_written=nrows*ncols,
                      planned_physical_frames=nrows*ncols*physical_count,
                      physical_frames=nrows*ncols*physical_count)
        for key, expected in counts.items():
            if key in metadata and metadata[key] != expected:
                raise ValueError(f"scan.json {key} disagrees with manifest")
        self.axes = {"time": [0], "channel": [0], "position": sorted(df.PosIndex.unique()), "z": self.layers}
        self.paths = {}
        self.image_modes = {}
        self.size = (int(df.TileWidth_px.iloc[0]), int(df.TileHeight_px.iloc[0]))
        for row in df.itertuples(index=False):
            path = self._path(row.File)
            self.paths[(int(row.PosIndex), int(row.Z_layer))] = path
            # Full decode once in preflight, retaining only one tile at a time.
            if validate_images:
                self._read(path)
        if self.missing_focus_scores:
            print("[WARNING: JPEG RECOVERY] Original focus scores are missing: "
                  f"{self.missing_focus_scores} of {len(df)} FocusScore values unavailable; "
                  f"{self.unvalidated_best_focus_selections} best-focus selections could not be "
                  "independently validated; "
                  f"{self.skipped_source_score_comparisons} derived/source score comparisons skipped. "
                  "Using the already exported images; no replacement scores were fabricated.")

    def _path(self, value):
        if not isinstance(value, str) or not value or not value.isascii() or "\\" in value or ":" in value:
            raise ValueError(f"Unsafe JPEG File: {value!r}")
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe JPEG File: {value!r}")
        resolved = (self.root / path).resolve()
        if not resolved.is_relative_to(self.root) or not resolved.is_file():
            raise ValueError(f"Missing JPEG or path escapes dataset: {value}")
        return resolved

    def _read(self, path, *, decode=True):
        try:
            if not path.resolve().is_relative_to(self.root):
                raise ValueError("Path escapes dataset")
            with Image.open(path) as im:
                if im.format != "JPEG" or im.mode not in ("L", "RGB") or im.size != self.size:
                    raise ValueError(f"Expected L/RGB JPEG with dimensions {self.size}")
                self.image_modes[path] = im.mode
                return np.array(im) if decode else None
        except Exception as exc:
            raise ValueError(f"Unreadable JPEG {path}: {exc}") from exc

    def has_image(self, *, position, z, time=0, channel=0):
        return time == channel == 0 and (position, z) in self.paths

    def read_image(self, *, position, z, time=0, channel=0):
        if not self.has_image(position=position, z=z, time=time, channel=channel):
            raise ValueError(f"Missing JPEG position={position}, z={z}")
        return self._read(self.paths[(position, z)])

    def validate_config(self, width, height):
        path = self.root / "config.txt"
        config = dict(line.strip().split("=", 1) for line in path.read_text(encoding="utf-8-sig").splitlines() if "=" in line and not line.lstrip().startswith("#"))
        expected = dict(um_per_px=float(self.df.PixelSizeX_um.iloc[0]), scale=1, rotation=0, shift_x_px=0, shift_y_px=0, total_width_px=width, total_height_px=height)
        for key, value in expected.items():
            if key not in config or not math.isclose(float(config[key]), value, rel_tol=1e-9, abs_tol=0):
                raise ValueError(f"config.txt {key} must be {value}; file was not overwritten")

    @property
    def canvas_size(self):
        return tuple(math.ceil(float((self.df[f"{axis}_rel_um"] + self.df[f"Tile{size}_um"]).max())
                               / float(self.df[f"PixelSize{axis}_um"].iloc[0]))
                     for axis, size in (("X", "Width"), ("Y", "Height")))

    def layer_channel(self, z):
        """Available after image preflight; inspect every tile's JPEG mode."""
        return "rgb" if any(self.image_modes[path] == "RGB"
                            for (pos, layer), path in self.paths.items() if layer == z) else "gray"

    def validate_image_headers(self):
        """Collect modes/dimensions without duplicating the stitcher's full decode."""
        for path in self.paths.values():
            self._read(path, decode=False)
