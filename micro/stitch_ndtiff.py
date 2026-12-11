#!/usr/bin/env python3
import os, math, json, argparse, shutil, tempfile
from pathlib import Path

# enable libvips progress + set workers BEFORE importing pyvips
os.environ.setdefault("VIPS_CONCURRENCY", "2")
os.environ.setdefault("VIPS_PROGRESS",   "1")

import numpy as np
import pandas as pd
import pyvips
from tqdm import tqdm
try:
    from .jpeg_tile_dataset import JpegTileDataset, jpeg_manifest_metadata
except ImportError:
    from jpeg_tile_dataset import JpegTileDataset, jpeg_manifest_metadata


def pos_index(row, slices):
    """Only evaluate the historical Index fallback when PosIndex is absent."""
    if hasattr(row, "PosIndex"):
        return int(row.PosIndex)
    return int(row.Index) // slices


# ---------- helpers ----------
def must_have_columns(df: pd.DataFrame) -> pd.DataFrame:
    need = ["X_rel_um", "Y_rel_um"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"summary_table.csv missing required columns: {miss}")
    if "Z_layer" not in df.columns:
        df = df.copy()
        df["Z_layer"] = 0
    return df

def parse_px_um_from_affine(summary) -> tuple[float, float] | tuple[None, None]:
    """
    Try to read µm/px from Micro-Manager-style metadata:
      summary['UserData']['AffineTransform']['scalar'] == "ax_bx_by_dy"
    Returns (px_x_um, px_y_um) or (None, None) on failure.
    """
    try:
        affine = summary["UserData"]["AffineTransform"]["scalar"]
        ax, _bx, _by, dy = map(float, str(affine).split("_"))
        return abs(ax), abs(dy)
    except Exception:
        return None, None

def load_sidecar_summary_metadata(ndpath: Path) -> dict | None:
    """
    Load summary_metadata.json from the dataset directory if present.
    Returns the parsed dict, or None if the file is missing/unusable.
    """
    sidecar_path = ndpath / "summary_metadata.json"
    if not sidecar_path.exists():
        return None
    try:
        with sidecar_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        print(f"[warn] {sidecar_path} is not a JSON object; ignoring sidecar metadata.")
    except Exception as e:
        print(f"[warn] Could not read {sidecar_path}: {e}")
    return None

def resolve_px_um(summary, ndpath: Path, arg_px_x_um, arg_px_y_um) -> tuple[float, float]:
    """
    Resolve pixel size (µm/px) from metadata or CLI args.
    Preference order:
      1. internal NDTiff summary metadata
      2. ndpath/summary_metadata.json
      3. CLI overrides, if both provided
    On failure, print the requested message and exit(1).
    """
    px_x_um, px_y_um = parse_px_um_from_affine(summary)

    if px_x_um is None or px_y_um is None:
        sidecar_summary = load_sidecar_summary_metadata(ndpath)
        if sidecar_summary is not None:
            px_x_um, px_y_um = parse_px_um_from_affine(sidecar_summary)
            if px_x_um is not None and px_y_um is not None:
                print(f"[info] Using px size from {ndpath / 'summary_metadata.json'}")

    # If internal + sidecar metadata missing/invalid, prefer CLI values
    if px_x_um is None or px_y_um is None:
        if arg_px_x_um is not None and arg_px_y_um is not None:
            return float(arg_px_x_um), float(arg_px_y_um)
        # Required failure message
        print("px_x_um and/or px_y_um information not found in the metadata. "
              "If you know this information, we can proceed by you entering it as parameters "
              "--px_x_um and --px_y_um")
        raise SystemExit(1)

    # If metadata present but user provided overrides, honor overrides if both given
    if arg_px_x_um is not None and arg_px_y_um is not None:
        return float(arg_px_x_um), float(arg_px_y_um)

    return px_x_um, px_y_um

def load_tile_pos_z(images, pos_index: int, z_layer: int) -> np.ndarray:
    """
    Original loader (kept to not drop anything).
    """
    a = images[pos_index, 0, 0, z_layer]
    try: a = a.compute()
    except Exception: pass
    a = np.asarray(a)
    while a.ndim > 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    elif a.shape[-1] == 4:
        a = a[..., :3]
    return a

def tile_to_vips(a: np.ndarray):
    if a.dtype == np.uint16:
        fmt, bg = "ushort", 65535
    else:
        a = a.astype(np.uint8, copy=False)
        fmt, bg = "uchar", 255
    h, w, c = a.shape
    im = pyvips.Image.new_from_memory(np.ascontiguousarray(a).data, w, h, c, fmt)
    return im.copy(interpretation="srgb"), fmt, bg

def replicate(img: pyvips.Image, n: int) -> pyvips.Image:
    return pyvips.Image.bandjoin([img] * n)

_mask_cache: dict[tuple[int,int,int], pyvips.Image] = {}

def feather_mask_vips(w: int, h: int, fpx: int) -> pyvips.Image:
    """Hann ramp 0..1 (float) where interior=1, edges→0 over fpx px."""
    if fpx <= 0:
        return pyvips.Image.black(w, h).bandor(1).cast("float")  # ones
    key = (w, h, fpx)
    wm = _mask_cache.get(key)
    if wm is not None:
        return wm
    xy = pyvips.Image.xyz(w, h)
    X, Y = xy[0].cast("float"), xy[1].cast("float")
    dx = (X < (w - 1 - X)).ifthenelse(X, (w - 1 - X))
    dy = (Y < (h - 1 - Y)).ifthenelse(Y, (h - 1 - Y))
    d  = (dx < dy).ifthenelse(dx, dy)
    r  = d / float(fpx)
    r1 = (r > 1).ifthenelse(1, r)  # clamp to [0,1]
    wm = (0.5 * (1 - (r1 * math.pi).cos())).cast("float")  # 0..1
    _mask_cache[key] = wm
    return wm


def _similarity_with_optional_background(
    img: pyvips.Image,
    *,
    scale: float | None = None,
    angle: float | None = None,
    background=None,
) -> pyvips.Image:
    """
    Wrapper around libvips similarity() that optionally sets a background.
    Falls back if the installed libvips/pyvips doesn't support the keyword.
    """
    kwargs: dict[str, object] = {}
    if scale is not None:
        kwargs["scale"] = scale
    if angle is not None:
        kwargs["angle"] = angle
    if background is not None:
        kwargs["background"] = background
    try:
        return img.similarity(**kwargs)
    except TypeError:
        kwargs.pop("background", None)
        return img.similarity(**kwargs)


def scale_canvas_if_needed(img: pyvips.Image, scale: float, background=None) -> pyvips.Image:
    """
    Uniformly scale the stitched image by 'scale'.

    Matches stitch_h5data.py behavior: use vips similarity() for arbitrary factors.
    """
    scale = float(scale or 1.0)
    if abs(scale - 1.0) < 1e-6:
        return img
    print(f"Scaling canvas: factor {scale:.6f} (similarity)")
    return _similarity_with_optional_background(img, scale=scale, background=background)


def flip_canvas_if_needed(img: pyvips.Image, flip_x: bool) -> pyvips.Image:
    """
    Flip the stitched image left/right before any rotation is applied.
    """
    if not flip_x:
        return img
    print("Flipping canvas: left/right")
    return img.flip("horizontal")


def rotate_canvas_if_needed(img: pyvips.Image, angle_deg: float, background=None) -> pyvips.Image:
    """
    Rotate the stitched image by angle_deg CCW.

    Matches stitch_h5data.py behavior:
    - For multiples of 90° use fast integer rotations.
    - For arbitrary angles use similarity() (resampling).
    """
    angle_deg = float(angle_deg or 0.0)
    if abs(angle_deg) < 1e-6:
        return img

    # normalize into [0, 360)
    angle_norm = angle_deg % 360.0

    # snap exact multiples of 90°
    if abs(angle_norm - 90.0) < 1e-6:
        print("Rotating canvas: 90° CCW")
        return img.rot90()
    if abs(angle_norm - 180.0) < 1e-6:
        print("Rotating canvas: 180°")
        return img.rot180()
    if abs(angle_norm - 270.0) < 1e-6:
        print("Rotating canvas: 270° CCW")
        return img.rot270()

    # arbitrary angle – keep the sign the user asked for
    print(f"Rotating canvas: {angle_deg:.6f}° CCW (similarity)")
    return _similarity_with_optional_background(img, angle=angle_deg, background=background)

# ---- robust helpers ----
def expected_tile_px(df_row, um_per_px_x, um_per_px_y):
    """Return expected (w,h) in px if TileWidth_um/TileHeight_um exist, else None."""
    tw = getattr(df_row, "TileWidth_um", None)
    th = getattr(df_row, "TileHeight_um", None)
    if pd.isna(tw) or pd.isna(th):
        return None
    try:
        w = int(round(float(tw) / um_per_px_x))
        h = int(round(float(th) / um_per_px_y))
        return (max(1, w), max(1, h))
    except Exception:
        return None

def load_tile_pos_z_safe(ds, pos_index: int, z_layer: int, single_band: bool, band_idx: int | None, exp_wh=None):
    """
    Robust loader:
      - reads one frame using its acquisition coordinates
      - normalizes to either 3-band RGB or 1-band grayscale
      - validates against expected tile size if provided
      - returns np.ndarray (H,W,C) for RGB or (H,W) for grayscale;
        or None if missing or unreadable
    """
    try:
        coords = dict(
            position=pos_index,
            time=next(iter(ds.axes["time"])),
            channel=next(iter(ds.axes["channel"])),
            z=z_layer
        )

        if not ds.has_image(**coords):
            if getattr(ds, "strict_reads", False):
                raise ValueError(f"Missing JPEG position={pos_index}, z={z_layer}")
            print(f"[warn] Missing image: position {pos_index}, Z-layer {z_layer}")
            return None

        a = np.asarray(ds.read_image(**coords))

        while a.ndim > 3 and a.shape[0] == 1:
            a = a[0]

        if a.ndim == 2:
            if single_band:
                pass  # keep (H,W)
            else:
                a = np.repeat(a[..., None], 3, axis=2)
        else:
            if a.shape[-1] == 4:
                a = a[..., :3]
            if single_band:
                if a.shape[-1] >= 3:
                    if band_idx is None:
                        from PIL import Image
                        a = np.array(Image.fromarray(a).convert("L"))
                    else:
                        a = a[..., band_idx]  # legacy r/g/b extraction
                else:
                    return None

        if exp_wh is not None:
            aw = a.shape[1]
            ah = a.shape[0]
            tol = 0 if getattr(ds, "strict_reads", False) else 5
            if not (abs(aw - exp_wh[0]) <= tol and abs(ah - exp_wh[1]) <= tol):
                if getattr(ds, "strict_reads", False):
                    raise ValueError(f"JPEG dimensions changed at position {pos_index}, z={z_layer}")
                return None

        return a

    except Exception:
        if getattr(ds, "strict_reads", False):
            raise
        return None


def write_preview_from_tiff(tiff_path, prev_path, max_side):
    """Make a preview from the smallest stored TIFF level large enough for it."""
    preview = pyvips.Image.tiffload(str(tiff_path), page=0, access="random")
    n_pages = int(preview.get("n-pages")) if preview.get_typeof("n-pages") else 1
    page = 0

    for candidate_page in range(1, n_pages):
        if max(preview.width, preview.height) <= max_side:
            break
        candidate = pyvips.Image.tiffload(
            str(tiff_path), page=candidate_page, access="random"
        )
        if (candidate.width > preview.width or candidate.height > preview.height
                or (candidate.width, candidate.height) == (preview.width, preview.height)):
            break  # A same-sized page is not a reduced pyramid level.
        if max(candidate.width, candidate.height) < max_side:
            break
        if candidate.format != preview.format or candidate.bands != preview.bands:
            raise ValueError("TIFF pyramid levels have inconsistent pixel formats or bands")
        preview, page = candidate, candidate_page

    print(f"[info] Preview source: TIFF page {page}, "
          f"{preview.width}×{preview.height}", flush=True)
    if page == 0 and max(preview.width, preview.height) > max_side:
        print("[info] No suitable reduced TIFF level; resizing the full-resolution image.",
              flush=True)

    # The stitcher uses display-range RGB values, including in float TIFFs.
    # Restore that interpretation after loading, without changing pixel values.
    preview = preview.copy(interpretation="b-w" if preview.bands == 1 else "srgb")
    scale = min(1.0, max_side / max(preview.width, preview.height))
    if scale < 1.0:
        preview = preview.resize(scale)
    preview.pngsave(str(prev_path), compression=6)
    print(f"✅ Preview PNG:   {prev_path}")


def save_stitched_layer(mosaic, tiff_path, prev_path, args, single_band, bgval, bg_rgb, SCALE):
    # Save pyramidal BigTIFF and preview (same operations for both backends).
    save_im = mosaic
    try:
        save_im = save_im.copy(interpretation="b-w" if single_band else "srgb")
    except Exception:
        pass

    bg = bgval if single_band else bg_rgb
    save_im = flip_canvas_if_needed(save_im, args.flip_x)
    save_im = scale_canvas_if_needed(save_im, SCALE, background=bg)
    save_im = rotate_canvas_if_needed(save_im, args.rotate, background=bg)

    if getattr(args, "jpeg_expected_size", None) is not None:
        if (save_im.width, save_im.height) != args.jpeg_expected_size:
            raise ValueError("JPEG mosaic dimensions disagree with config.txt")
        save_im = save_im.cast("uchar")
    save_im.tiffsave(
        str(tiff_path),
        tile=True,
        compression="lzw",
        bigtiff=True,
        pyramid=args.pyramid,
        predictor=True,
    )
    print(f"✅ BigTIFF written: {tiff_path}")

    write_preview_from_tiff(tiff_path, prev_path, args.preview_max)


def compose_disk_backed(ds, dfz, z, S, W, H, fmt, single_band, band_idx,
                        px_x_um, px_y_um, bgval, bg_rgb, raw_path):
    """Compose an integer canvas on disk, then expose it as a lazy VIPS image."""
    dtype = np.dtype(np.uint16 if fmt == "ushort" else np.uint8)
    bands = 1 if single_band else 3
    shape = (H, W) if single_band else (H, W, bands)
    interpretation = "b-w" if single_band else "srgb"
    required = W * H * bands * dtype.itemsize
    free = shutil.disk_usage(raw_path.parent).free
    print(f"[info] Disk-backed canvas: {raw_path} ({required / 1024**3:.2f} GiB; "
          f"{free / 1024**3:.2f} GiB free)", flush=True)
    if free < required:
        raise OSError(f"Insufficient free space for temporary canvas: {raw_path}")

    # Allocate and initialise the file by writing bounded chunks. This also
    # detects disk-full errors before modifying a memory-mapped file.
    chunk_pixels = min(required // dtype.itemsize, (64 * 1024**2) // dtype.itemsize)
    chunk = np.full(chunk_pixels, bgval, dtype=dtype).tobytes()
    remaining = required
    with raw_path.open("wb") as f, tqdm(total=required, desc=f"Z{z} init canvas",
                                        unit="B", unit_scale=True, unit_divisor=1024) as progress:
        while remaining:
            n = min(remaining, len(chunk))
            if f.write(chunk[:n]) != n:
                raise OSError(f"Short write while initialising {raw_path}")
            remaining -= n
            progress.update(n)
        f.flush()
        os.fsync(f.fileno())
    del chunk

    # Later images overwrite earlier ones, just like VIPS insert(expand=False).
    canvas = np.memmap(raw_path, dtype=dtype, mode="r+", shape=shape)
    bad_tiles = 0
    written = 0
    try:
        for r in tqdm(dfz.itertuples(index=False), total=len(dfz), desc=f"Z{z} compose"):
            pos = pos_index(r, S)
            x0 = int(round(float(r.X_rel_um) / px_x_um))
            y0 = int(round(float(r.Y_rel_um) / px_y_um))

            exp = expected_tile_px(r, px_x_um, px_y_um)
            a = load_tile_pos_z_safe(ds, pos, z, single_band, band_idx, exp_wh=exp)
            if a is None:
                bad_tiles += 1
                continue
            a = a.astype(dtype, copy=False)

            if single_band and a.ndim == 3 and a.shape[-1] == 1:
                a = a[..., 0]
            elif not single_band and a.ndim == 2:
                a = a[..., None]  # broadcast a single band to RGB on assignment
            if (single_band and a.ndim != 2) or (
                not single_band and (a.ndim != 3 or a.shape[-1] not in (1, 3))
            ):
                raise ValueError(f"Unexpected tile shape at position {pos}, Z{z}: {a.shape}")

            h, w = a.shape[:2]
            # Clip at the fixed canvas boundaries, including negative offsets.
            left, top = max(0, x0), max(0, y0)
            right, bottom = min(W, x0 + w), min(H, y0 + h)
            if left < right and top < bottom:
                canvas[top:bottom, left:right] = a[top-y0:bottom-y0, left-x0:right-x0]
            del a
            written += 1
            if written % 128 == 0:
                canvas.flush()
        canvas.flush()
    finally:
        del canvas

    # Preserve the old VIPS arithmetic/insert output format, which can be
    # floating point even when the input tiles are integers. The DZI generator
    # selects its contrast-normalisation algorithm based on that format.
    output_fmt = fmt
    if not getattr(ds, "strict_reads", False):
        bg = bgval if single_band else bg_rgb
        probe = pyvips.Image.black(1, 1, bands=bands).cast(fmt).copy(interpretation=interpretation)
        output_fmt = (probe + bg).insert(probe, 0, 0).format
    mosaic = pyvips.Image.rawload(str(raw_path), W, H, bands,
                                 format=fmt, interpretation=interpretation)
    if mosaic.format != output_fmt:
        mosaic = mosaic.cast(output_fmt)
    print(f"[info] Temporary canvas format: {fmt}; output mosaic format: {output_fmt}")
    return mosaic, bad_tiles


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Stitch NDTIFF tiles to pyramidal BigTIFF per Z layer (optional feather).")
    ap.add_argument("ndtiff_folder", help="Path to the NDTIFF dataset directory")
    # Default output directory: <dataset>/stitched
    ap.add_argument("--out-dir", default=None, help="Output directory (default: <dataset>/stitched)")
    ap.add_argument("--scale", type=float, default=0.5, help="Master scale factor (1.0 = full-res)")
    ap.add_argument("--flip-x", action=argparse.BooleanOptionalAction, default=False,
                    help="Flip the final stitched image left/right before rotation.")
    ap.add_argument("--rotate", type=float, default=0.0, help="Optional rotation in degrees (CCW) applied to the final stitched image.")
    ap.add_argument("--feather-px", type=int, default=0, help="Feather width in pixels (0 = no feather)")
    ap.add_argument("--stitch-backend", choices=["disk", "memory"], default="disk",
                    help="Non-feathered stitching backend (default: disk; memory retains the legacy implementation)")
    ap.add_argument("--background", choices=["white","black"], default="white")
    ap.add_argument("--pyramid", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--preview-max", type=int, default=1600)
    ap.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--vips-workers", type=int, default=2)
    # Channel selection: full RGB (default) or single r/g/b band (grayscale)
    ap.add_argument(
        "--channel",
        choices=["auto", "gray", "rgb", "r", "g", "b"],
        default="rgb",
        help="RGB (default), luminance gray, JPEG per-layer auto, or legacy r/g/b extraction",
    )
    # NEW: optional pixel size overrides (µm/px)
    ap.add_argument("--px_x_um", type=float, default=None, help="Override pixel size along X in µm/px")
    ap.add_argument("--px_y_um", type=float, default=None, help="Override pixel size along Y in µm/px")

    ap.add_argument("--allow-missing-focus-scores", action="store_true",
                    help="JPEG recovery only: allow missing FocusScore values and warn about unverifiable best-focus selections")
    args = ap.parse_args()

    os.environ["VIPS_CONCURRENCY"] = str(args.vips_workers)

    ndpath = Path(args.ndtiff_folder)
    if not ndpath.is_dir():
        raise SystemExit(f"Folder not found: {ndpath}")

    csv_path = ndpath / "summary_table.csv"
    if not csv_path.exists():
        raise SystemExit(f"Missing file: {csv_path}")

    # Default out dir: <dataset>/stitched
    out_dir = Path(args.out_dir) if args.out_dir else (ndpath / "stitched")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Base name for outputs: dataset folder name
    base_name = ndpath.name

    df = pd.read_csv(csv_path)
    jpeg_metadata = jpeg_manifest_metadata(ndpath, df)
    if jpeg_metadata is not None:
        if (args.scale != 1.0 or args.flip_x or args.rotate != 0 or args.feather_px != 0
                or args.px_x_um is not None or args.px_y_um is not None):
            raise ValueError("JPEG v1 requires --scale 1.0, no flip, rotation, feather or calibration overrides")
        ds = JpegTileDataset(ndpath, df, jpeg_metadata,
                             allow_missing_focus_scores=args.allow_missing_focus_scores)
        df = ds.df.sort_values(["PosIndex", "Z_layer"])
        images, summary = None, {"Slices": len(ds.layers)}
        # Refuse partial reuse; every layer in a run must come from the same input.
        expected_tiffs = {f"{base_name}_Z{z}.tif" for z in ds.layers}
        if any(p.name not in expected_tiffs for p in out_dir.glob(f"{base_name}_Z*.tif")):
            raise ValueError("Output contains stale JPEG layers; choose a fresh output directory")
        if any(out_dir.glob("*.dzi")) or any(out_dir.glob("*_files")):
            raise ValueError("Output contains DZI artifacts; choose a fresh output directory for a consistent rerun")
        if any(out_dir.glob(f"{base_name}_Z*.tif")) and not args.overwrite:
            raise ValueError("JPEG output exists; use a fresh output directory or --overwrite")
        print("[info] JPEG processing needs 1 byte/pixel (gray) or 3 bytes/pixel (RGB) scratch plus UInt8 BigTIFFs and DZI tiles.")
    else:
        if args.channel == "auto":
            raise ValueError("--channel auto is supported for JPEG datasets only")
        from ndstorage import Dataset
        df = must_have_columns(df)
        ds = Dataset(str(ndpath))
        images = ds.as_array()
        summary = ds.summary_metadata

    # --- resolve pixel size (with graceful fallback to CLI & user message) ---
    cols = ["PixelSizeX_um", "PixelSizeY_um"]

    cli_override = (
        args.px_x_um is not None
        and args.px_y_um is not None
    )

    if (
        not cli_override
        and all(c in df.columns for c in cols)
        and not df[cols].isna().all().all()
    ):
        values = df[cols].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or (values <= 0).any()
            or not np.allclose(values, values[0], rtol=1e-6, atol=0)
        ):
            raise ValueError(
                "Invalid or inconsistent CSV pixel calibration."
            )

        px_x_um, px_y_um = map(float, values[0])
        print("[info] Using pixel calibration from summary_table.csv")

    else:
        px_x_um, px_y_um = resolve_px_um(
            summary, ndpath, args.px_x_um, args.px_y_um
        )
    um_to_px_x = lambda um: um / px_x_um
    um_to_px_y = lambda um: um / px_y_um

    # Z layers (prefer summary)
    try:
        S = int(summary.get("Slices") or (images.shape[3] if images.ndim >= 4 else 1))
    except Exception:
        S = int(df["Z_layer"].max()) + 1

    # Canvas (native), then scale
    x_max_um = float((df["X_rel_um"] + df.get("TileWidth_um", 0)).max())
    y_max_um = float((df["Y_rel_um"] + df.get("TileHeight_um", 0)).max())
    Wn = int(math.ceil(um_to_px_x(x_max_um)))
    Hn = int(math.ceil(um_to_px_y(y_max_um)))
    SCALE = float(args.scale)
    W = max(1, int(Wn))
    H = max(1, int(Hn))
    if jpeg_metadata is not None:
        ds.validate_config(W, H)
        args.jpeg_expected_size = (W, H)
    print(f"Canvas (native): {Wn}×{Hn}  |  scale={SCALE}  flip_x={args.flip_x}  rotate={args.rotate}")

    bgval = 255 if args.background.lower() == "white" else 0
    bg_rgb = [bgval, bgval, bgval]

    # Optional: cap VIPS cache a bit (keeps memory predictable)
    try:
        pyvips.cache_set_max_mem(1_000_000_000)  # ~1 GB
    except Exception:
        pass

    # (Optional) space info
    try:
        tmp_dir = Path(os.environ.get("VIPS_TMPDIR") or os.environ.get("TMP") or os.environ.get("TEMP") or ".")
        _, _, out_free = shutil.disk_usage(out_dir)
        _, _, tmp_free = shutil.disk_usage(tmp_dir)
        print(f"[info] Free space -> out: {out_free/1024**3:.1f} GB, tmp: {tmp_free/1024**3:.1f} GB (TMP={tmp_dir})")
    except Exception:
        pass

    for z in range(S):
        channel = ds.layer_channel(z) if args.channel == "auto" else args.channel
        single_band = channel != "rgb"
        band_idx = {"r": 0, "g": 1, "b": 2}.get(channel)
        print(f"[info] Z{z}: selected channel={channel}")
        dfz = df[df["Z_layer"] == z]
        if dfz.empty:
            print(f"[warn] no rows for Z={z}; skipping.")
            continue

        tiff_path = out_dir / f"{base_name}_Z{z}.tif"
        prev_path = out_dir / f"{base_name}_Z{z}_preview.png"

        if tiff_path.exists() and not args.overwrite:
            print(f"[skip] {tiff_path} exists.")
            if not prev_path.exists():
                try:
                    write_preview_from_tiff(tiff_path, prev_path, args.preview_max)
                except Exception as e:
                    print(f"[warn] cannot create preview from existing TIFF: {e}")
            continue

        # Probe bit depth from the first *valid* tile of this Z
        fmt = "uchar"  # default
        probe_done = False
        for r_probe in dfz.itertuples(index=False):
            pos_probe = pos_index(r_probe, S)
            exp = expected_tile_px(r_probe, px_x_um, px_y_um)
            a_probe = load_tile_pos_z_safe(ds, pos_probe, z, single_band, band_idx, exp_wh=exp)
            if a_probe is None:
                continue
            fmt = "ushort" if a_probe.dtype == np.uint16 else "uchar"
            probe_done = True
            break
        if not probe_done:
            print(f"[warn] Z{z}: no readable tiles found; skipping this layer.")
            continue

        print(
            f"\n=== Z{z}: composing {len(dfz)} tiles on {W}×{H} "
            f"(feather={args.feather_px}px, scale={SCALE}, flip_x={args.flip_x}, rotate={args.rotate}, channel={'gray' if single_band else 'rgb'}) ==="
        )

        bad_tiles = 0

        if args.feather_px > 0:
            # weighted accumulation (float), then normalize
            acc  = pyvips.Image.black(W, H, bands=(1 if single_band else 3)).cast("float")
            wacc = pyvips.Image.black(W, H).cast("float")

            for r in tqdm(dfz.itertuples(index=False), total=len(dfz), desc=f"Z{z} compose"):
                pos = pos_index(r, S)
                x0  = int(round(um_to_px_x(float(r.X_rel_um))))
                y0  = int(round(um_to_px_y(float(r.Y_rel_um))))

                exp = expected_tile_px(r, px_x_um, px_y_um)
                a   = load_tile_pos_z_safe(ds, pos, z, single_band, band_idx, exp_wh=exp)
                if a is None:
                    bad_tiles += 1
                    continue

                # numpy -> vips
                if fmt == "ushort":
                    if a.dtype != np.uint16:
                        a = a.astype(np.uint16, copy=False)
                else:
                    if a.dtype != np.uint8:
                        a = a.astype(np.uint8, copy=False)

                if single_band and a.ndim == 2:
                    h, w = a.shape
                    t = pyvips.Image.new_from_memory(np.ascontiguousarray(a).data, w, h, 1, fmt).copy(interpretation="b-w")
                else:
                    if a.ndim == 2:
                        a = np.repeat(a[..., None], 3, axis=2)
                    h, w, c = a.shape
                    t = pyvips.Image.new_from_memory(np.ascontiguousarray(a).data, w, h, c, fmt).copy(interpretation="srgb")

                feather_px = int(args.feather_px)
                if abs(SCALE - 1.0) > 1e-6 and feather_px > 0:
                    feather_px = max(1, int(round(feather_px / SCALE)))
                wm = feather_mask_vips(t.width, t.height, feather_px)
                if single_band:
                    acc  = acc.insert(t * wm, x0, y0)
                else:
                    acc  = acc.insert(t * replicate(wm, 3), x0, y0)
                wacc = wacc.insert(wm, x0, y0)

            eps = 1e-6
            if single_band:
                outf = (acc / (wacc + eps)).cast(fmt)
                bgim = (pyvips.Image.black(W, H) + bgval).cast(fmt)
                mosaic = (wacc > 0).ifthenelse(outf, bgim).copy(interpretation="b-w")
            else:
                w3   = replicate(wacc + eps, 3)
                outf = (acc / w3).cast(fmt)
                bgim = (pyvips.Image.black(W, H, bands=3) + bg_rgb).cast(fmt)
                mosaic = (wacc > 0).ifthenelse(outf, bgim).copy(interpretation="srgb")

        elif args.stitch_backend == "disk":
            # Keep scratch data on the acquisition filesystem. Disable the
            # VIPS operation cache for this layer so it cannot retain the raw
            # file mapping after the temporary directory is removed.
            cache_max = pyvips.cache_get_max()
            pyvips.cache_set_max(0)
            try:
                with tempfile.TemporaryDirectory(prefix=f".stitching_Z{z}_", dir=ndpath) as workdir:
                    raw_path = Path(workdir) / "canvas.raw"
                    mosaic, bad_tiles = compose_disk_backed(
                        ds, dfz, z, S, W, H, fmt, single_band, band_idx,
                        px_x_um, px_y_um, bgval, bg_rgb, raw_path
                    )
                    try:
                        if bad_tiles:
                            print(f"[warn] Z{z}: skipped {bad_tiles} tile(s) due to size/header/read issues.")
                        save_stitched_layer(mosaic, tiff_path, prev_path, args,
                                            single_band, bgval, bg_rgb, SCALE)
                    finally:
                        del mosaic
                print(f"[info] Removed temporary canvas for Z{z}.")
            finally:
                pyvips.cache_set_max(cache_max)
            continue

        else:
            # simple fast insert (legacy in-memory backend)
            if single_band:
                mosaic = (pyvips.Image.black(W, H).cast(fmt)
                          .copy(interpretation="b-w")) + bgval
            else:
                mosaic = (pyvips.Image.black(W, H, bands=3).cast(fmt)
                          .copy(interpretation="srgb")) + bg_rgb

            if jpeg_metadata is not None:
                mosaic = mosaic.cast("uchar")

            for r in tqdm(dfz.itertuples(index=False), total=len(dfz), desc=f"Z{z} compose"):
                pos = pos_index(r, S)
                x0  = int(round(um_to_px_x(float(r.X_rel_um))))
                y0  = int(round(um_to_px_y(float(r.Y_rel_um))))

                exp = expected_tile_px(r, px_x_um, px_y_um)
                a   = load_tile_pos_z_safe(ds, pos, z, single_band, band_idx, exp_wh=exp)
                if a is None:
                    bad_tiles += 1
                    continue

                # numpy -> vips
                if fmt == "ushort":
                    if a.dtype != np.uint16:
                        a = a.astype(np.uint16, copy=False)
                else:
                    if a.dtype != np.uint8:
                        a = a.astype(np.uint8, copy=False)

                if single_band and a.ndim == 2:
                    h, w = a.shape
                    t = pyvips.Image.new_from_memory(np.ascontiguousarray(a).data, w, h, 1, fmt).copy(interpretation="b-w")
                else:
                    if a.ndim == 2:
                        a = np.repeat(a[..., None], 3, axis=2)
                    h, w, c = a.shape
                    t = pyvips.Image.new_from_memory(np.ascontiguousarray(a).data, w, h, c, fmt).copy(interpretation="srgb")

                mosaic = mosaic.insert(t, x0, y0)

        if bad_tiles:
            print(f"[warn] Z{z}: skipped {bad_tiles} tile(s) due to size/header/read issues.")

        save_stitched_layer(mosaic, tiff_path, prev_path, args,
                            single_band, bgval, bg_rgb, SCALE)

    print("All done.")

if __name__ == "__main__":
    main()
