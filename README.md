# ida-image-processing

## Microscope processing

The ND-TIFF workflow uses stored BigTIFF pyramid levels for PNG previews and
for estimating the global DZI contrast window. Use **libvips 8.17.2 or newer**
when creating these TIFFs: earlier versions can omit the floating-point type
tag from reduced levels. Updating libvips does not rewrite existing TIFFs;
restitch acquisitions whose pyramid levels were written with the affected version.
The Python `pyvips` package and the native libvips library have separate versions.

The existing `micro/watch_and_process_ndtiff.py` command enables this behaviour
automatically. Previews use the smallest stored level large enough for the
requested preview size. Percentiles use a stored level of at most approximately
four million pixels. The selected page and dimensions are printed during processing.
If a TIFF has no suitable reduced level, the selected image is resized as a fallback.

The stitched TIFF keeps its existing pixel format and geometric transformations.
DZI tiles are still generated from the full-resolution image, with one global
contrast window applied everywhere. Percentile estimates may differ slightly
from the previous full-resolution resize because the stored pyramid uses a
different reduction procedure. The microscope watcher passes the known white
fill value, 255, to avoid a full-image background-detection scan.

For direct calls to `dzi_from_bigtiff.py`, `--contrast-source pyramid` enables
the new percentile source. Its default remains `--contrast-source full` for
other processing workflows. Fixed-window and min/max normalization retain their
existing behaviour regardless of this option.

### Validation

With the application dependencies installed and a compatible libvips, run:

```bash
python3 -m unittest discover -s tests
```

These checks use small synthetic TIFFs to verify pyramid selection, previews,
rotation, global contrast mapping, full-resolution DZI tiles, and watcher arguments.

## Manual JPEG microscope scans

`micro/stitch_ndtiff.py` also accepts complete `ida-jpeg-tiles-v1` scans.
Install Pillow alongside NumPy, pandas, tqdm and pyvips/native libvips;
NDTiff input still requires ndstorage. JPEG input does not require ndstorage.
The acquisition application supplies `scan.json`, `summary_table.csv`, the JPEGs,
and `config.txt`. File paths come exclusively from the CSV. No conversion to
NDTiff is needed. The watcher and EDS workflows are unchanged.

Only full-resolution RGB output, isotropic calibration, no rotation/flip, and
no feathering are supported for JPEG v1. Explicitly pass scale 1 (the legacy
CLI default remains 0.5). Grayscale acquisition tiles expand to RGB, preserving
colored annotations in the derived best-focus layer. Disk composition remains the default:
allow 3 bytes per canvas pixel for scratch, plus space for BigTIFFs, previews
and DZI pyramids. Free scratch/destination space is reported; source images
and intermediate BigTIFFs are retained.

```bash
python micro/stitch_ndtiff.py /path/to/scan --channel rgb --scale 1.0 --feather-px 0 --stitch-backend disk
python dzi_from_bigtiff.py /path/to/scan/stitched --suffix jpg --jpeg-q 100 --norm fixed --lo 0 --hi 255 --full-color --no-split-channels
```

For a reconstructed JPEG manifest whose original focus scores were lost, explicitly
add `--allow-missing-focus-scores` to the stitching command. This permits blank/NaN
`FocusScore` entries only; infinity and invalid text still fail. A prominent warning
reports missing scores, skipped derived/source score comparisons, and XY best-focus
selections that could not be independently validated. Known scores are still checked.
The existing derived JPEGs are used without recalculating focus or fabricating scores.
All other validation, including complete acquisition status, source coordinates and
JPEG integrity, remains required. The flag does not reconstruct the CSV or change
NDTiff processing; strict score validation remains the default.

Use a fresh `--out-dir` for reruns and pass that directory to the DZI command.
`--overwrite` permits replacing existing TIFF layers only when no DZI artifacts
or stale extra TIFF layers are present. The processor checks config calibration
and native canvas dimensions without overwriting user configuration. It decodes
one JPEG at a time during preflight, then reads tiles again during composition;
corrupt/missing tiles fail rather than silently producing holes. Nominal CSV
offsets control placement; sorted PosIndex controls overlap overwrite order,
independent of acquisition order or CSV order. No registration is performed.

One-layer scans produce only `scan_Z0_rgb.dzi` and `scan_Z0_rgb_files/`.
For any odd physical layer count N > 1, scans produce physical Z0 through
Z(N-1) and derived Z(N), all with common geometry. N is inferred from
`physical_z_offsets_um`; offsets must be finite, symmetric around zero,
equally spaced and strictly increasing. The single-layer offset is zero.
The derived layer is a per-position best-focus composite selected by acquisition,
not an additional physical depth. Equal scores prefer the layer nearest zero,
then the lower physical layer index.
Use the viewer's discrete Z mode. No viewer changes or publication are performed
by this processor. To publish manually, copy the complete DZI pairs and the
acquisition's `config.txt` into a unique viewer dataset directory.

Debug labels replace scientific pixels and are unsuitable for quantitative
track analysis. JPEG recompression can change frame colors. Real acquisition
acceptance must confirm orientation, overlap and label visibility; synthetic
fixtures cannot establish microscope orientation. Acquisition computes focus
scores before labels/compression; this repository only validates source metadata
and stitches the exported images.

Run the reader checks independently of libvips:

```bash
python -m unittest discover -s tests -p test_jpeg_tile_dataset.py -v
```

The test module's `make_fixture(path, physical_layers=1)` creates a tiny 2-by-3
grid. Tests cover 1, 3, 5, 7 and 9 physical layers (1, 4, 6, 8 and 10 exported
layers), invalid offsets/layers/source metadata, and focus tie-breaking.
Fixtures use serpentine visits,
negative stage-Y increments, overlapping asymmetric tiles, and positive nominal
viewer offsets. Tests create fixtures in temporary directories and remove them.
With pyvips/libvips available, the same test module runs the disk stitcher and
DZI CLI, checking placements, layer pairs, dimensions, and source preservation.
Run all existing regression checks with `python -m unittest discover -s tests`.

Contract clarification: v1 does not specify names for status/count fields.
The reader checks optional top-level `row_count` and `exported_row_count`; grid
completeness is always checked independently. Single-layer and five-physical-layer
scans have been validated on the Leica microscope and existing Surface Viewer.
The additional layer counts have synthetic regression coverage; actual acquisition
acceptance should also be performed for these modes.
