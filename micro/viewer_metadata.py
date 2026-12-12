"""Small, allowlisted acquisition identity metadata for Surface Viewer publication."""
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def number(value, positive=False):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and (not positive or value > 0) else None


def text(value):
    return value if isinstance(value, str) and value.strip() else None


def object_value(value):
    return value if isinstance(value, dict) else {}


def identifier(value):
    # Preserve PostgreSQL bigint IDs exactly; never round them through float.
    return value if type(value) is int and value > 0 else None


def build_dataset_metadata(acquisition, config_path=None):
    """Return only viewer-relevant fields, or None for scans without identity."""
    acquisition = Path(acquisition)
    path = acquisition / "scan.json"
    if not path.exists():
        return None
    scan = json.loads(path.read_text(encoding="utf-8-sig"))
    scan_id = text(scan.get("scan_id"))
    if scan_id is None:
        return None
    sample = object_value(scan.get("sample"))
    plan = object_value(scan.get("plan"))
    settings = object_value(scan.get("settings"))
    export = object_value(scan.get("export"))
    area = object_value(scan.get("scan_area"))
    offsets = scan.get("physical_z_offsets_um")
    count = len(offsets) if isinstance(offsets, list) and offsets else None
    layers = scan.get("exported_z_layers", [])
    best = count if count is not None and isinstance(layers, list) and count in layers else None
    spacing = number(export.get("spacing_um"), positive=True)
    if spacing is None and count is not None and count > 1:
        first, second = number(offsets[0]), number(offsets[1])
        spacing = number(second - first, positive=True) if first is not None and second is not None else None
    objective = settings.get("objective")
    magnification = number(objective, positive=True)
    if magnification is None and isinstance(objective, str):
        # Micro-Manager label, e.g. "3-20x 0.5na": use magnification, not turret slot.
        match = re.search(r"(\d+(?:\.\d+)?)\s*[x×]", objective, re.IGNORECASE)
        magnification = number(match[1], positive=True) if match else None
    region = dict(origin=text(area.get("origin")), x=number(area.get("actual_start_x_um")),
                  y=number(area.get("actual_start_y_um")),
                  width=number(area.get("actual_width_um"), positive=True),
                  height=number(area.get("actual_height_um"), positive=True))
    if any(region[key] is None for key in ("x", "y", "width", "height")):
        region = None
    pixel = number(plan.get("pixel_um"), positive=True)
    config_path = Path(config_path) if config_path else acquisition / "config.txt"
    if config_path.exists():
        config = dict(line.split("#", 1)[0].strip().split("=", 1)
                      for line in config_path.read_text(encoding="utf-8-sig").splitlines()
                      if "=" in line.split("#", 1)[0])
        config = {key.strip(): value.strip() for key, value in config.items()}
        scale = number(config.get("scale", 1), positive=True)
        if scale is None:
            raise ValueError("Identity publication requires a positive numeric config.txt scale")
        if pixel is not None:
            pixel /= scale
            configured = number(config.get("um_per_px"), positive=True)
            if configured is None or not math.isclose(configured, pixel, rel_tol=1e-9):
                raise ValueError("config.txt um_per_px must agree with plan.pixel_um / scale before publication")
    result = dict(schema=1, scan_id=scan_id,
                  sample_id=identifier(sample.get("sample_id")),
                  sample_name=text(sample.get("name")),
                  registration_id=identifier(sample.get("registration_id")),
                  registration_revision=identifier(sample.get("registration_revision")),
                  mount_label=text(sample.get("mount_label")), scan_label=text(scan.get("scan_label")),
                  created_utc=text(scan.get("created_utc")), objective_magnification=magnification,
                  physical_z_layers=count, z_spacing_um=spacing, best_focus_layer=best,
                  pixel_size_um=pixel, region_um=region)
    return result


def check_output_dimensions(dzi_path, config_path):
    """Check output dimensions against the config that will be published."""
    if not config_path.exists():
        return
    config = dict(line.split("#", 1)[0].strip().split("=", 1)
                  for line in config_path.read_text(encoding="utf-8-sig").splitlines()
                  if "=" in line.split("#", 1)[0])
    config = {key.strip(): value.strip() for key, value in config.items()}
    size = ET.parse(dzi_path).getroot().find("{*}Size")
    for key, axis in (("total_width_px", "Width"), ("total_height_px", "Height")):
        if key in config and number(config[key]) != int(size.attrib[axis]):
            raise ValueError(f"config.txt {key} disagrees with DZI dimensions: {dzi_path}")
        if key not in config and number(config.get("scale", 1)) != 1:
            raise ValueError(f"Scaled identity publication requires config.txt {key}")


def check_destination_identity(target, metadata):
    """Never use --overwrite to replace a different (or unknown) scan identity."""
    target = Path(target)
    existing_path = target / "dataset.json"
    if existing_path.exists():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        if metadata is None or existing.get("scan_id") != metadata["scan_id"]:
            raise ValueError(f"Refusing publication over a different scan_id: {target}")
    elif metadata is not None and target.exists() and any(target.iterdir()):
        raise ValueError(f"Cannot verify scan_id of existing dataset: {target}")


def write_dataset_metadata(target, metadata):
    if metadata is not None:
        target = Path(target)
        temporary = target / ".dataset.json.tmp"
        temporary.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(target / "dataset.json")
