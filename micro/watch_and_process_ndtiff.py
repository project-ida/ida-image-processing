#!/usr/bin/env python3

import os
import sys
import time
import argparse
import subprocess
import re
from pathlib import Path
from datetime import datetime
from typing import Iterable, Optional
import json
import math
import shutil
import uuid
import xml.etree.ElementTree as ET
try:
    from .jpeg_tile_dataset import JpegTileDataset, SCHEMA
    from .viewer_metadata import build_dataset_metadata
except ImportError:
    from jpeg_tile_dataset import JpegTileDataset, SCHEMA
    from viewer_metadata import build_dataset_metadata
import traceback
import signal

# ---------- fixed config ----------
POLL_SECONDS   = 60                      # check once per minute
GRACE_AFTER_FINISH_SECONDS = 5           # wait after is_finished() before processing
INDEX_NAME     = "NDTiff.index"          # identifies a dataset root
TRIGGER_NAME   = "ready_to_process.txt"   # when this file is present, the processing starts

# Logs:
LOG_NAME       = "auto_process.log"           # Real run
LOG_NAME_DRY   = "auto_process.dryrun.log"    # Dry-run only
WRITE_MASTER_LOG = True                       # also keep one global log in BASE_DIR
# ----------------------------------

# filled from CLI:
BASE_DIR: Path
SCALE: str
CHANNEL: str
MASTER_LOG_PATH: Path
DZI_DEST: Optional[Path]
DRY_RUN: bool = False   # global dry-run flag
STOP_REQUESTED = False


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    log_master("Shutdown requested; finishing the active dataset before exiting.")


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_master(msg: str) -> None:
    line = f"[{ts()}] {msg}\n"
    print(line, end="")
    if WRITE_MASTER_LOG:
        try:
            with MASTER_LOG_PATH.open("a", encoding="utf-8") as output:
                output.write(line)
        except Exception:
            pass


def log_ds(ds_dir: Path, msg: str, dry_run: bool = False) -> None:
    """
    Per-dataset log.
    - Real run:  auto_process.log
    - Dry-run:   auto_process.dryrun.log
    """
    log_filename = LOG_NAME_DRY if dry_run else LOG_NAME
    line = f"[{ts()}][{ds_dir.name}] {msg}\n"
    print(line, end="")
    try:
        with (ds_dir / log_filename).open("a", encoding="utf-8") as output:
            output.write(line)
    except Exception:
        pass
    if WRITE_MASTER_LOG:
        try:
            with MASTER_LOG_PATH.open("a", encoding="utf-8") as output:
                output.write(line)
        except Exception:
            pass


def list_candidate_datasets_recursive(base: Path, dry_run: bool = False) -> Iterable[Path]:
    """
    Yield dataset roots that contain TRIGGER_NAME (ready_to_process.txt).

    - Normal mode: skip if auto_process.log exists
    - Dry-run mode: skip if EITHER auto_process.log OR auto_process.dryrun.log exists
    - If TRIGGER_NAME contains a line like "number_of_files=<N>", only yield once at least
      N .tif files exist in that same directory.
    """
    if not base.exists():
        return

    for root, dirs, files in os.walk(base):
        if TRIGGER_NAME not in files:
            continue

        # Log rules (skip already-processed datasets)
        # Real run: only check real log
        if not dry_run:
            if LOG_NAME in files:
                continue
        # Dry-run: skip if ANY log exists
        else:
            if LOG_NAME in files or LOG_NAME_DRY in files:
                continue

        ds_dir = Path(root)
        trigger_path = ds_dir / TRIGGER_NAME

        # If trigger file is empty: existence triggers immediately.
        # If it contains "number_of_files=<N>": wait until at least N files exist.
        try:
            trigger_text = trigger_path.read_text(encoding="utf-8")
        except Exception:
            # If we can't read it (e.g., syncing/incomplete), retry next poll.
            continue

        if trigger_text.strip() != "":
            expected: Optional[int] = None
            for line in trigger_text.splitlines():
                if not re.match(r"^\s*number_of_files\s*=", line, re.IGNORECASE):
                    continue
                value = line.split("=", 1)[1].split("#", 1)[0].strip()
                if value == "":
                    # Key present but value missing; treat as "not ready yet".
                    expected = -1
                    break
                try:
                    expected = int(value)
                except ValueError:
                    expected = -1
                break

            if expected is not None:
                if expected < 0:
                    continue
                if expected > 0:
                    present_tifs = sum(1 for f in files if f.lower().endswith((".tif", ".tiff")))
                    if present_tifs < expected:
                        continue

        yield ds_dir


def _parse_numeric_expr(expr: str) -> float:
    """
    Parse a numeric value or simple arithmetic expression safely.

    Supports examples like:
        1.0
        -3.5
        -90+1.45
        0.5-0.1
        1*1.007
        (1-0.002)*1.01

    Only digits, +, -, *, /, decimal points, e/E, parentheses, and spaces
    are allowed. Uses eval() with builtins disabled.
    """
    expr = expr.strip()
    # first try direct float
    try:
        return float(expr)
    except ValueError:
        allowed = set("0123456789.+-eE*/() ")
        if not expr or any(ch not in allowed for ch in expr):
            raise ValueError(f"Unsupported numeric expression: {expr!r}")
        val = eval(expr, {"__builtins__": None}, {})
        return float(val)


def _parse_bool(value: str) -> bool:
    value = value.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Unsupported boolean value: {value!r}")


def read_transform_args(ds_dir: Path, dry_run: bool = False) -> list[str]:
    """
    Read rotation, scale, and optional horizontal flip from <ds_dir>/config.txt if present.

      rotation=<float or simple expression>   (degrees, CCW)
      scale=<float or simple expression>      (dimensionless)
      flip_x=<bool>                           (True/False, yes/no, 1/0)

    Returns a list of CLI args like:
      ["--scale", "<scale>", "--flip-x", "--rotate", "<rotation>"]

    - If scale is missing in config.txt, we fall back to the watcher
      CLI --scale value.
    - If rotation is missing, we simply omit --rotate.
    - If flip_x is missing, we default to no horizontal flip.
    """
    cfg_path = ds_dir / "config.txt"
    rotation_val = None
    scale_val = None
    flip_x_val = False

    if cfg_path.exists():
        try:
            text = cfg_path.read_text(encoding="utf-8")

            for line in text.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip().lower()
                value = value.strip()

                if key == "rotation":
                    rotation_val = _parse_numeric_expr(value)
                elif key == "scale":
                    scale_val = _parse_numeric_expr(value)
                elif key == "flip_x":
                    flip_x_val = _parse_bool(value)

            if rotation_val is not None:
                log_ds(
                    ds_dir,
                    f"Using rotation from config.txt: {rotation_val} degrees",
                    dry_run=dry_run,
                )

            if scale_val is not None:
                log_ds(
                    ds_dir,
                    f"Using scale from config.txt: {scale_val}",
                    dry_run=dry_run,
                )

            if flip_x_val:
                log_ds(
                    ds_dir,
                    "Using horizontal flip from config.txt: flip_x=True",
                    dry_run=dry_run,
                )

        except Exception as e:
            log_ds(
                ds_dir,
                f"config.txt present but transform not fully usable ({e}); "
                f"falling back where possible.",
                dry_run=dry_run,
            )

    # Fallback for scale: watcher CLI --scale
    if scale_val is None:
        try:
            scale_val = float(SCALE)
            log_ds(
                ds_dir,
                f"No scale in config.txt; using watcher CLI scale={scale_val}",
                dry_run=dry_run,
            )
        except Exception:
            # Last resort, default 1.0
            scale_val = 1.0
            log_ds(
                ds_dir,
                "No usable scale from config.txt or CLI; defaulting to 1.0",
                dry_run=dry_run,
            )

    args: list[str] = []

    # Always pass scale (so downstream scripts can rely on it)
    args.extend(["--scale", str(scale_val)])

    if flip_x_val:
        args.append("--flip-x")

    # Only pass rotation if we actually have one
    if rotation_val is not None:
        args.extend(["--rotate", str(rotation_val)])

    return args


def run_processing(
    ds_dir: Path,
    script_dir: Path,
    dzi_destination_dir: Optional[Path] = None,
    dry_run: bool = False
) -> bool:
    """
    Run the steps; return True on success.

    - Respects dry_run: logs "Would run:" and does not execute subprocesses.
    - Includes:
        * rotation/scale via config.txt (falls back to watcher --scale)
        * --overwrite to stitch_ndtiff.py
        * --split-channel and --no-skip-if-exists to dzi_from_bigtiff.py
        * --use-greatgrandparent-folder-name and --overwrite to move_dzi.py
    """
    # Layout:
    #   watcher + stitch_ndtiff.py live in the same folder (script_dir)
    #   dzi_from_bigtiff.py and move_dzi.py live in the parent folder
    stitch_script = script_dir / "stitch_ndtiff.py"
    dzi_script    = script_dir.parent / "dzi_from_bigtiff.py"
    metric_grid_script    = script_dir.parent / "create_metric_grid.py"
    stitching_grid_script = script_dir.parent / "create_stitching_grid.py"
    moving_script = script_dir.parent / "move_dzi.py"

    # Rotation + scale arguments from config.txt / watcher CLI
    transform_args = read_transform_args(ds_dir, dry_run=dry_run)

    # Step 1: stitch
    cmd1 = [
        sys.executable, str(stitch_script), str(ds_dir),
        *transform_args,
        "--channel", CHANNEL,
        "--overwrite",  # allow stitched BigTIFF overwrite
    ]
    log_msg = f"Would run: {' '.join(cmd1)}" if dry_run else f"Running: {' '.join(cmd1)}"
    log_ds(ds_dir, log_msg, dry_run=dry_run)
    if not dry_run:
        try:
            subprocess.run(cmd1, check=True)
        except subprocess.CalledProcessError as e:
            log_ds(ds_dir, f"ERROR: stitch_ndtiff failed with code {e.returncode}", dry_run=dry_run)
            return False
    else:
        log_ds(ds_dir, "DRY-RUN: Skipping execution of stitch_ndtiff.py", dry_run=dry_run)

    # Step 2: DZI from stitched
    stitched_dir = ds_dir / "stitched"
    cmd2 = [
        sys.executable, str(dzi_script),
        str(stitched_dir),
        "--split-channel",
        "--no-skip-if-exists",   # force regeneration of DZIs
        "--contrast-source", "pyramid",
        "--ignore-background",
        "--background", "white",
        "--background-value", "255",  # white fill used by stitch_ndtiff.py
    ]
    log_msg = f"Would run: {' '.join(cmd2)}" if dry_run else f"Running: {' '.join(cmd2)}"
    log_ds(ds_dir, log_msg, dry_run=dry_run)
    if not dry_run:
        try:
            subprocess.run(cmd2, check=True)
        except subprocess.CalledProcessError as e:
            log_ds(ds_dir, f"ERROR: dzi_from_bigtiff failed with code {e.returncode}", dry_run=dry_run)
            return False
    else:
        log_ds(ds_dir, "DRY-RUN: Skipping execution of dzi_from_bigtiff.py", dry_run=dry_run)

    # Step 2.5: create overlay grids
    # metric_grid
    cmd_metric = [
        sys.executable, str(metric_grid_script),
        str(ds_dir)
    ]
    log_msg = f"Would run: {' '.join(cmd_metric)}" if dry_run else f"Running: {' '.join(cmd_metric)}"
    log_ds(ds_dir, log_msg, dry_run=dry_run)
    if not dry_run:
        try:
            subprocess.run(cmd_metric, check=True)
        except subprocess.CalledProcessError as e:
            log_ds(ds_dir, f"ERROR: create_metric_grid failed with code {e.returncode}", dry_run=dry_run)
    else:
        log_ds(ds_dir, "DRY-RUN: Skipping execution of create_metric_grid.py", dry_run=dry_run)

    # stitching_grid
    cmd_stitching = [
        sys.executable, str(stitching_grid_script),
        str(ds_dir),
        *transform_args,
    ]
    log_msg = f"Would run: {' '.join(cmd_stitching)}" if dry_run else f"Running: {' '.join(cmd_stitching)}"
    log_ds(ds_dir, log_msg, dry_run=dry_run)
    if not dry_run:
        try:
            subprocess.run(cmd_stitching, check=True)
        except subprocess.CalledProcessError as e:
            log_ds(ds_dir, f"ERROR: create_stitching_grid failed with code {e.returncode}", dry_run=dry_run)
    else:
        log_ds(ds_dir, "DRY-RUN: Skipping execution of create_stitching_grid.py", dry_run=dry_run)

    # Step 3: move DZIs
    if dzi_destination_dir is not None:
        cmd3 = [
            sys.executable, str(moving_script),
            "--dzi-origin", str(stitched_dir),
            "--dzi-destination", str(dzi_destination_dir),
            "--use-greatgrandparent-folder-name",
            "--overwrite",  # allow replacing existing DZI targets
        ]
        log_msg = f"Would run: {' '.join(cmd3)}" if dry_run else f"Running: {' '.join(cmd3)}"
        log_ds(ds_dir, log_msg, dry_run=dry_run)
        if not dry_run:
            try:
                subprocess.run(cmd3, check=True)
            except subprocess.CalledProcessError as e:
                log_ds(ds_dir, f"ERROR: move_dzi failed with code {e.returncode}", dry_run=dry_run)
                return False
        else:
            log_ds(ds_dir, "DRY-RUN: Skipping execution of move_dzi.py", dry_run=dry_run)

    return True


# JPEG jobs use explicit state, independent of legacy log/trigger semantics.
JPEG_STATE = ".jpeg-auto-state.json"
JPEG_EXCLUDED = {"stitched", "overlays", "archive", "archives", "pyramids", "tmp", "temp", "temporary", "processing"}


def list_jpeg_datasets(inbox):
    if not inbox.exists():
        return
    for root, dirs, files in os.walk(inbox, followlinks=False):
        dirs[:] = [d for d in dirs if not d.startswith((".", "_")) and d.lower() not in JPEG_EXCLUDED
                   and not d.endswith("_files") and not (Path(root)/d).is_symlink()]
        if "scan.json" in files and not Path(root).name.startswith((".", "_")):
            dirs[:] = []  # Never descend into an acquisition's generated content.
            yield Path(root).resolve()


def source_snapshot(ds):
    paths = set(ds.paths.values()) | {ds.root/name for name in
                                    ("scan.json", "summary_table.csv", "config.txt")}
    if (ds.root/"tiles.csv").exists():
        paths.add(ds.root/"tiles.csv")
    return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(paths))


def jpeg_ready(folder, previous):
    """Metadata/path validation only; full JPEG decoding belongs to processing."""
    ds = JpegTileDataset(folder, validate_images=False)
    ds.validate_config(*ds.canvas_size)
    snapshot = source_snapshot(ds)
    return ds, snapshot, snapshot == previous


def validate_publication(folder, expected, dimensions, config, overlays=False, metadata=None):
    """Require exactly the intended layers and every DZI tile before publication."""
    if metadata is not None:
        published = json.loads((folder/"dataset.json").read_text(encoding="utf-8"))
        if published != metadata:
            raise ValueError("Published dataset.json differs from acquisition identity")
    actual = {p.name for p in folder.glob("*.dzi")}
    if actual != set(expected):
        raise ValueError(f"Unexpected DZI layer set: {actual}; expected {set(expected)}")
    for name in expected:
        descriptor = ET.parse(folder/name).getroot()
        size = descriptor.find("{*}Size")
        width, height = int(size.attrib["Width"]), int(size.attrib["Height"])
        if (width, height) != tuple(dimensions):
            raise ValueError(f"Inconsistent DZI dimensions: {name}")
        tile_size = int(descriptor.attrib["TileSize"])
        if tile_size <= 0 or descriptor.attrib["Format"] != "jpg":
            raise ValueError(f"Invalid DZI tile format: {name}")
        pyramid = folder/(Path(name).stem + "_files")
        top = math.ceil(math.log2(max(width, height)))
        for level in range(top + 1):
            factor = 2 ** (top-level)
            cols = math.ceil(math.ceil(width/factor)/tile_size)
            rows = math.ceil(math.ceil(height/factor)/tile_size)
            for x in range(cols):
                for y in range(rows):
                    tile = pyramid/str(level)/f"{x}_{y}.jpg"
                    if not tile.is_file() or tile.stat().st_size == 0:
                        raise ValueError(f"Missing/empty pyramid tile: {tile}")
    if overlays:
        if (folder/"config.txt").read_bytes() != config:
            raise ValueError("Published config.txt differs from acquisition")
        for name in ("metric-grid.json", "stitching-grid.json"):
            data = json.loads((folder/"overlays"/name).read_text(encoding="utf-8"))
            if not isinstance(data.get("items"), list):
                raise ValueError(f"Invalid overlay: {name}")


def write_jpeg_state(folder, state):
    temp = folder/(JPEG_STATE + ".tmp")
    temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temp.replace(folder/JPEG_STATE)


def run_jpeg_processing(folder, script_dir, destination, dry_run=False):
    folder, script_dir = folder.resolve(), script_dir.resolve()
    if destination is None:
        raise ValueError("JPEG automatic processing requires --dzi-destination")
    destination = destination.resolve()
    final = destination/folder.name
    token = uuid.uuid4().hex
    attempt = folder/".jpeg-attempts"/token
    stitched = attempt/"stitched"
    # A sibling staging root keeps partial datasets outside the viewer's data tree.
    stage = destination.parent/("." + destination.name + "-jpeg-staging")/token
    commands = [
        [sys.executable, str(script_dir/"stitch_ndtiff.py"), str(folder),
         "--out-dir", str(stitched), "--channel", "auto", "--scale", "1.0",
         "--feather-px", "0", "--stitch-backend", "disk"],
        [sys.executable, str(script_dir.parent/"dzi_from_bigtiff.py"), str(stitched),
         "--suffix", "jpg", "--jpeg-q", "100", "--norm", "fixed", "--lo", "0", "--hi", "255",
         "--full-color", "--no-split-channels"],
        [sys.executable, str(script_dir.parent/"create_metric_grid.py"), str(folder)],
        [sys.executable, str(script_dir.parent/"create_stitching_grid.py"), str(folder), "--scale", "1.0"],
        [sys.executable, str(script_dir.parent/"move_dzi.py"), "--dzi-origin", str(stitched),
         "--dzi-destination", str(stage), "--acquisition-dir", str(folder), "--folder-name-override", folder.name],
    ]
    if dry_run:
        for command in commands:
            print("Would run: " + " ".join(command))
        return True
    state = dict(status="running", attempt=str(attempt), staging=str(stage), destination=str(final))
    # Exclusive claim also prevents two watchers from starting the same JPEG job.
    try:
        with (folder/JPEG_STATE).open("x", encoding="utf-8") as out:
            json.dump(state, out)
    except FileExistsError:
        return False
    try:
        if final.exists():
            raise FileExistsError(f"Refusing to overwrite existing viewer dataset: {final}")
        ds = JpegTileDataset(folder, validate_images=False)  # strict scores; never recovery
        before = source_snapshot(ds)
        ds.validate_image_headers()  # Full decoding remains in the stitcher's preflight.
        ds.validate_config(*ds.canvas_size)
        if source_snapshot(ds) != before:
            raise ValueError("Source files changed during preflight")
        expected = [f"{folder.name}_Z{z}_{'rgb' if ds.layer_channel(z) == 'rgb' else 'Gray'}.dzi"
                    for z in ds.layers]
        config = (folder/"config.txt").read_bytes()
        metadata = build_dataset_metadata(folder)
        log_ds(folder, "Dataset metadata/headers validated. Processing started. " + ", ".join(
            f"Z{z}={ds.layer_channel(z)} UInt8" for z in ds.layers))
        attempt.mkdir(parents=True)
        for index, command in enumerate(commands):
            if index == 4:
                if source_snapshot(ds) != before:
                    raise ValueError("Source files changed during processing")
                validate_publication(stitched, expected, ds.canvas_size, config)
                shutil.copy2(folder/"config.txt", attempt/"config.txt")
                shutil.copytree(folder/"overlays", attempt/"overlays")
                for name in ("metric-grid.json", "stitching-grid.json"):
                    json.loads((attempt/"overlays"/name).read_text(encoding="utf-8"))
            log_ds(folder, f"Step {index+1}/5: " + " ".join(command))
            with (folder/LOG_NAME).open("a", encoding="utf-8") as output:
                subprocess.run(command, check=True, stdout=output, stderr=subprocess.STDOUT)
        staged = stage/folder.name
        validate_publication(staged, expected, ds.canvas_size, config, overlays=True, metadata=metadata)
        if source_snapshot(ds) != before:
            raise ValueError("Source files changed before publication")
        destination.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise FileExistsError(f"Viewer destination appeared during processing: {final}")
        # Atomic on the intended single-filesystem deployment; no copy fallback.
        staged.rename(final)
        validate_publication(final, expected, ds.canvas_size, config, overlays=True, metadata=metadata)
        state["status"] = "complete"
        write_jpeg_state(folder, state)
        log_ds(folder, f"Successfully deployed JPEG dataset to {final}")
        return True
    except Exception as error:
        state.update(status="failed", error=str(error))
        write_jpeg_state(folder, state)
        log_ds(folder, f"JPEG processing failed: {error}. See {JPEG_STATE}; explicit retry required.")
        return False


def poll_jpeg_inbox(inbox, snapshots, script_dir, destination, dry_run=False):
    for folder in list_jpeg_datasets(inbox):
        if STOP_REQUESTED:
            break
        if (folder/JPEG_STATE).exists():
            continue  # complete, failed, or interrupted: never loop on a failed job
        if folder not in snapshots:
            log_master(f"[{folder.name}] JPEG candidate discovered")
        try:
            ds, snapshot, stable = jpeg_ready(folder, snapshots.get(folder))
            snapshots[folder] = snapshot
            if not stable:
                log_master(f"[{folder.name}] Waiting for transfer: source files must stabilize across two polls")
                continue
            run_jpeg_processing(folder, script_dir, destination, dry_run)
        except Exception as error:
            snapshots[folder] = None
            log_master(f"[{folder.name}] Waiting for transfer/valid metadata: {error}")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Watch (recursively) for finished NDTiff datasets and process them."
    )
    ap.add_argument(
        "--base-dir", required=True,
        help="Root folder to scan recursively for NDTiff datasets"
    )
    ap.add_argument(
        "--scale", default="1.0",
        help="Default scale passed to stitch_ndtiff.py if config.txt has no 'scale=' (default: 1.0)"
    )
    ap.add_argument(
        "--channel", default="g",
        help="Channel passed to stitch_ndtiff.py (default: g)"
    )
    ap.add_argument(
        "--dzi-destination", required=False,
        help="Optional destination folder for DZIs"
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Preview commands only; legacy log skipping is unchanged; JPEG dry runs do not mark success."
    )
    ap.add_argument("--jpeg-inbox", help="Opt-in inbox for completed ida-jpeg-tiles-v1 acquisitions")
    return ap.parse_args()


def main():
    global BASE_DIR, SCALE, CHANNEL, DZI_DEST, MASTER_LOG_PATH, DRY_RUN

    args = parse_args()
    BASE_DIR = Path(args.base_dir)
    SCALE = args.scale
    CHANNEL = args.channel
    DZI_DEST = Path(args.dzi_destination) if args.dzi_destination else None
    DRY_RUN = args.dry_run

    if not BASE_DIR.exists():
        print(f"Base folder does not exist: {BASE_DIR}")
        sys.exit(1)

    MASTER_LOG_PATH = BASE_DIR / "watcher.log"
    script_dir = Path(__file__).resolve().parent

    mode = " (DRY-RUN)" if DRY_RUN else ""
    log_master(
        f"Watching (recursive) {BASE_DIR} (scripts in {script_dir}) | "
        f"default_scale={SCALE} channel={CHANNEL} dzi-destination={DZI_DEST}{mode}"
    )

    jpeg_inbox = Path(args.jpeg_inbox).resolve() if args.jpeg_inbox else None
    if jpeg_inbox is not None and DZI_DEST is None:
        raise SystemExit("--jpeg-inbox requires --dzi-destination")
    snapshots = {}
    signal.signal(signal.SIGTERM, request_stop)
    while not STOP_REQUESTED:
        try:
            for ds in list_candidate_datasets_recursive(BASE_DIR, dry_run=DRY_RUN):
                if STOP_REQUESTED:
                    break
                # Try to open and verify finished; any failure → skip, we'll retry next minute
                try:
                    from ndstorage import Dataset
                    _ = Dataset(str(ds))
                except Exception as e:
                    log_master(f"[{ds.name}] Dataset open failed ({e.__class__.__name__}: {e}); retry later.")
                    continue

                log_master(f"[{ds.name}] Finished detected; waiting {GRACE_AFTER_FINISH_SECONDS}s before processing.")
                time.sleep(GRACE_AFTER_FINISH_SECONDS)

                # Start processing (creating the dataset log now enables the 'delete to retry' behavior)
                log_ds(ds, "Processing started.", dry_run=DRY_RUN)
                ok = run_processing(ds, script_dir, DZI_DEST, dry_run=DRY_RUN)
                if ok:
                    suffix = " (DRY-RUN)" if DRY_RUN else ""
                    log_ds(ds, f"Processing complete.{suffix}", dry_run=DRY_RUN)
                else:
                    log_ds(ds, "Processing failed. Delete this log to retry.", dry_run=DRY_RUN)

            if jpeg_inbox is not None and not STOP_REQUESTED:
                poll_jpeg_inbox(jpeg_inbox, snapshots, script_dir, DZI_DEST, DRY_RUN)
            if not STOP_REQUESTED:
                time.sleep(POLL_SECONDS)
        except KeyboardInterrupt:
            print("Exiting on Ctrl+C")
            break
        except Exception as e:
            #log_master(f"Top-level loop error: {e}")
            log_master("Top-level loop error:\n" + traceback.format_exc())
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
