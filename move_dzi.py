#!/usr/bin/env python3
"""
Move DZI pairs (file.dzi + file_files/) from an origin tree into a destination,
organised under a chosen subfolder name.

Subfolder naming priority:
1) --folder-name-override
2) --use-greatgreatgrandparent-folder-name 
3) --use-greatgrandparent-folder-name  
4) --use-grandparent-folder-name
5) .dzi filename stem

Examples
--------
# Basic: move all DZI pairs found under ./in into ./out
python move_dzi.py --dzi-origin ./in --dzi-destination ./out

# Use grandparent folder as the subfolder name
python move_dzi.py --dzi-origin ./in --dzi-destination ./out --use-grandparent-folder-name

# Use great-grandparent folder as the subfolder name
python move_dzi.py --dzi-origin ./in --dzi-destination ./out --use-greatgrandparent-folder-name

# Use great-great-grandparent folder as the subfolder name
python move_dzi.py --dzi-origin ./in --dzi-destination ./out --use-greatgreatgrandparent-folder-name

# Force a specific subfolder name
python move_dzi.py --dzi-origin ./in --dzi-destination ./out --folder-name-override SampleA

# Allow replacing existing destination files/dirs
python move_dzi.py --dzi-origin ./in --dzi-destination ./out --overwrite
"""

import argparse
import shutil
from pathlib import Path
import sys
import os
from micro.viewer_metadata import (build_dataset_metadata, check_destination_identity,
                                   check_output_dimensions, write_dataset_metadata)


def find_files_folder(dzi_path: Path) -> Path | None:
    """
    Given /path/to/foo.dzi, look for a sibling directory named foo_files.
    If not found, try to find a matching *exact* directory anywhere under the same parent.
    """
    stem = dzi_path.stem
    candidate = dzi_path.parent / f"{stem}_files"
    if candidate.is_dir():
        return candidate

    # Fallback: search siblings under the same parent for exact match
    for p in dzi_path.parent.iterdir():
        if p.is_dir() and p.name == f"{stem}_files":
            return p

    return None


def compute_subfolder_name(
    dzi_path: Path,
    use_grandparent: bool,
    use_greatgrandparent: bool,
    use_greatgreatgrandparent: bool,
    override: str | None
) -> str:
    """
    Decide subfolder name with precedence:
    override > great-great-grandparent > great-grandparent > grandparent > stem
    """
    if override:
        return override

    parents = list(dzi_path.parents)
    # parents[0] = parent, [1] = grandparent, [2] = great-grandparent, [3] = great-great-grandparent

    if use_greatgreatgrandparent:
        if len(parents) >= 4 and parents[3].name:
            return parents[3].name
        if len(parents) >= 3 and parents[2].name:
            return parents[2].name
        if len(parents) >= 2 and parents[1].name:
            return parents[1].name
        return dzi_path.stem

    if use_greatgrandparent:
        if len(parents) >= 3 and parents[2].name:
            return parents[2].name
        if len(parents) >= 2 and parents[1].name:
            return parents[1].name
        return dzi_path.stem

    if use_grandparent:
        if len(parents) >= 2 and parents[1].name:
            return parents[1].name
        return dzi_path.stem

    return dzi_path.stem


def safe_move(src: Path, dst: Path, overwrite: bool) -> None:
    """
    Move src -> dst. If dst exists:
      - overwrite=False: raise FileExistsError
      - overwrite=True: remove dst then move
    """
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"Destination already exists: {dst}")
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))


def safe_copy_file(src: Path, dst: Path, overwrite: bool) -> None:
    """
    Copy a single file src -> dst.
    If dst exists:
      - overwrite=False: raise FileExistsError
      - overwrite=True: overwrite the file
    """
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"Destination already exists: {dst}")
        if dst.is_dir():
            raise IsADirectoryError(f"Destination is a directory, expected file: {dst}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst))


def safe_copy_dir(src: Path, dst: Path, overwrite: bool) -> None:
    """
    Copy an entire directory tree src -> dst.
    If dst exists:
      - overwrite=False: raise FileExistsError
      - overwrite=True: remove dst then copy
    """
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"Destination already exists: {dst}")
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)


def move_one_pair(
    dzi_path: Path,
    dest_root: Path,
    use_grandparent: bool,
    use_greatgrandparent: bool,
    use_greatgreatgrandparent: bool,
    override: str | None,
    overwrite: bool,
) -> tuple[Path, Path, Path]:
    """
    Move one DZI pair into a subfolder. Returns (target_dir, moved_dzi_path, moved_files_dir)
    """
    files_dir = find_files_folder(dzi_path)
    if files_dir is None:
        raise FileNotFoundError(
            f"Matching _files directory not found for {dzi_path} "
            f"(expected '{dzi_path.stem}_files' as a sibling)."
        )

    subfolder = compute_subfolder_name(
        dzi_path,
        use_grandparent,
        use_greatgrandparent,
        use_greatgreatgrandparent,
        override
    )

    target_dir = dest_root / subfolder
    target_dir.mkdir(parents=True, exist_ok=True)

    dzi_target = target_dir / dzi_path.name
    files_target = target_dir / files_dir.name

    safe_move(dzi_path, dzi_target, overwrite)
    safe_move(files_dir, files_target, overwrite)

    return target_dir, dzi_target, files_target


def main():
    parser = argparse.ArgumentParser(description="Move DZI pairs into a destination folder.")
    parser.add_argument("--dzi-origin", required=True, type=Path,
                        help="Folder to search (recursively) for .dzi files.")
    parser.add_argument("--dzi-destination", required=True, type=Path,
                        help="Folder where DZI pairs will be moved.")

    parser.add_argument("--use-grandparent-folder-name", action="store_true",
                        help="Use the grandparent directory name of the .dzi as the subfolder name.")
    parser.add_argument("--use-greatgrandparent-folder-name", action="store_true",
                        help="Use the great-grandparent directory name of the .dzi as the subfolder name.")
    parser.add_argument("--use-greatgreatgrandparent-folder-name", action="store_true",
                        help="Use the great-great-grandparent directory name of the .dzi as the subfolder name.")

    parser.add_argument("--folder-name-override", default=None,
                        help="Explicit subfolder name to use (overrides other naming).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing existing files/directories at the destination if they exist.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be moved without making changes.")

    parser.add_argument("--acquisition-dir", type=Path,
                        help="Acquisition metadata folder (default: parent of --dzi-origin)")
    args = parser.parse_args()

    origin: Path = args.dzi_origin
    destination: Path = args.dzi_destination

    if not origin.exists() or not origin.is_dir():
        print(f"ERROR: --dzi-origin does not exist or is not a directory: {origin}", file=sys.stderr)
        sys.exit(2)
    # New: we may also move "overlays" and "aggregated-spectra" from the parent of the origin
    origin_parent = origin.parent
    acquisition = (args.acquisition_dir or origin_parent).resolve()
    metadata = build_dataset_metadata(acquisition, origin_parent / "config.txt")
    if metadata is not None and args.folder_name_override is None:
        args.folder_name_override = acquisition.name
    overlays_moved = False
    aggspec_moved = False
    config_moved = False
    rotation_moved = False

    dzi_list = sorted(origin.rglob("*.dzi"))
    if not dzi_list:
        print(f"No .dzi files found under: {origin}")
        sys.exit(0)

    print(f"Found {len(dzi_list)} .dzi file(s) under {origin}")
    moved_count = 0
    errors: list[str] = []

    # Check all destinations before moving the first pair, even with --overwrite.
    for dzi in dzi_list:
        subfolder = compute_subfolder_name(dzi, args.use_grandparent_folder_name,
                                          args.use_greatgrandparent_folder_name,
                                          args.use_greatgreatgrandparent_folder_name,
                                          args.folder_name_override)
        if Path(subfolder).name != subfolder or subfolder in (".", ".."):
            raise ValueError("Viewer dataset name must be a single folder name")
        check_destination_identity(destination / subfolder, metadata)
        if metadata is not None:
            check_output_dimensions(dzi, origin_parent / "config.txt")

    metadata_written = set()
    for dzi in dzi_list:
        try:
            files_dir = find_files_folder(dzi)
            if files_dir is None:
                raise FileNotFoundError(
                    f"Missing _files folder for: {dzi} (expected '{dzi.stem}_files')"
                )

            subfolder = compute_subfolder_name(
                dzi,
                args.use_grandparent_folder_name,
                args.use_greatgrandparent_folder_name,
                args.use_greatgreatgrandparent_folder_name,
                args.folder_name_override
            )

            target_dir = destination / subfolder
            dzi_target = target_dir / dzi.name
            files_target = target_dir / files_dir.name

            if args.dry_run:
                if metadata is not None:
                    print(f"[DRY-RUN] Would write dataset.json for scan_id={metadata['scan_id']} in {target_dir}")
                print(f"[DRY-RUN] Would move:")
                print(f"  DZI:    {dzi} -> {dzi_target}")
                print(f"  FOLDER: {files_dir} -> {files_target}")

                # New: overlays (parent of origin)
                if not overlays_moved:
                    overlays_src = origin_parent / "overlays"
                    if overlays_src.is_dir():
                        overlays_dst = target_dir / "overlays"
                        print(f"[DRY-RUN] Would move overlays: {overlays_src} -> {overlays_dst}")
                        overlays_moved = True 

                # New: aggregated-spectra (parent of origin)
                if not aggspec_moved:
                    aggspec_src = origin_parent / "aggregated-spectra"
                    if aggspec_src.is_dir():
                        aggspec_dst = target_dir / "aggregated-spectra"
                        print(f"[DRY-RUN] Would copy aggregated-spectra: {aggspec_src} -> {aggspec_dst}")
                        aggspec_moved = True

                # New: config.txt (parent of origin) – copy in real run
                if not config_moved:
                    config_src = origin_parent / "config.txt"
                    if config_src.is_file():
                        config_dst = target_dir / "config.txt"
                        print(f"[DRY-RUN] Would copy config.txt: {config_src} -> {config_dst}")
                        config_moved = True

                # New: rotation.txt (parent of origin) – copy in real run
                if not rotation_moved:
                    rotation_src = origin_parent / "rotation.txt"
                    if rotation_src.is_file():
                        rotation_dst = target_dir / "rotation.txt"
                        print(f"[DRY-RUN] Would copy rotation.txt: {rotation_src} -> {rotation_dst}")
                        rotation_moved = True

                continue

            target_dir, moved_dzi_path, moved_files_dir = move_one_pair(
                dzi,
                destination,
                args.use_grandparent_folder_name,
                args.use_greatgrandparent_folder_name,
                args.use_greatgreatgrandparent_folder_name,
                args.folder_name_override,
                args.overwrite
            )

            if target_dir not in metadata_written:
                write_dataset_metadata(target_dir, metadata)
                metadata_written.add(target_dir)

            print(f"Moved: {dzi.name} and '{files_dir.name}' -> {target_dir}")
            moved_count += 1

            # New: move overlays directory once, if present
            if not overlays_moved:
                overlays_src = origin_parent / "overlays"
                if overlays_src.is_dir():
                    overlays_dst = target_dir / "overlays"
                    try:
                        safe_move(overlays_src, overlays_dst, args.overwrite)
                        print(f"Moved overlays: {overlays_src} -> {overlays_dst}")
                    except Exception as e:
                        msg = f"ERROR moving overlays {overlays_src} -> {overlays_dst}: {e}"
                        print(msg, file=sys.stderr)
                        errors.append(msg)
                    overlays_moved = True

            # New: move aggregated-spectra directory once, if present
            if not aggspec_moved:
                aggspec_src = origin_parent / "aggregated-spectra"
                if aggspec_src.is_dir():
                    aggspec_dst = target_dir / "aggregated-spectra"
                    try:
                        safe_copy_dir(aggspec_src, aggspec_dst, args.overwrite)
                        print(f"Copied aggregated-spectra: {aggspec_src} -> {aggspec_dst}")
                    except Exception as e:
                        msg = f"ERROR copying aggregated-spectra {aggspec_src} -> {aggspec_dst}: {e}"
                        print(msg, file=sys.stderr)
                        errors.append(msg)
                    aggspec_moved = True

            # Copy config.txt once, if present
            if not config_moved:
                config_src = origin_parent / "config.txt"
                if config_src.is_file():
                    config_dst = target_dir / "config.txt"
                    try:
                        safe_copy_file(config_src, config_dst, args.overwrite)
                        print(f"Copied config.txt: {config_src} -> {config_dst}")
                    except Exception as e:
                        msg = f"ERROR copying config.txt {config_src} -> {config_dst}: {e}"
                        print(msg, file=sys.stderr)
                        errors.append(msg)
                    config_moved = True

            # Copy rotation.txt once, if present
            if not rotation_moved:
                rotation_src = origin_parent / "rotation.txt"
                if rotation_src.is_file():
                    rotation_dst = target_dir / "rotation.txt"
                    try:
                        safe_copy_file(rotation_src, rotation_dst, args.overwrite)
                        print(f"Copied rotation.txt: {rotation_src} -> {rotation_dst}")
                    except Exception as e:
                        msg = f"ERROR copying rotation.txt {rotation_src} -> {rotation_dst}: {e}"
                        print(msg, file=sys.stderr)
                        errors.append(msg)
                    rotation_moved = True

        except Exception as e:
            msg = f"ERROR processing {dzi}: {e}"
            print(msg, file=sys.stderr)
            errors.append(msg)

    if args.dry_run:
        print("Dry-run complete. No changes made.")
    else:
        print(f"Done. Successfully moved {moved_count} DZI pair(s).")
        if errors:
            print(f"{len(errors)} error(s) occurred:", file=sys.stderr)
            for m in errors:
                print(" - " + m, file=sys.stderr)
            raise SystemExit(1)

if __name__ == "__main__":
    # On Linux/macOS make executable: chmod +x move_dzi.py
    # Then run as shown in the docstring examples.
    main()
