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
NDTiff is needed. Legacy NDTiff and EDS workflows are unchanged.

JPEG v1 supports full resolution, isotropic calibration, no rotation/flip and
no feathering. Explicitly pass scale 1 (the legacy CLI default remains 0.5).
`--channel auto` selects each layer independently: all L-mode JPEGs produce a
single-band mosaic; any RGB JPEG makes that layer RGB. Mode information comes
from all tiles during preflight. `--channel gray` preserves L pixels and converts
RGB using Pillow's standard luminance conversion. `--channel rgb` forces RGB
and remains the manual default. Legacy `r/g/b` extraction is unchanged;
`auto` is JPEG-only. The NDTiff watcher still defaults to green-channel extraction.

JPEG scratch canvases and stitched BigTIFFs remain UInt8 (1 byte/pixel gray,
3 bytes/pixel RGB), with grayscale or sRGB interpretation. No contrast adjustment
is applied during stitching. Disk composition remains the default. Budget for
scratch, TIFF pyramids, previews and DZI tiles; source images and BigTIFFs are
retained. NDTiff numeric formats are unchanged.

```bash
python micro/stitch_ndtiff.py /path/to/scan --channel auto --scale 1.0 --feather-px 0 --stitch-backend disk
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

Each exported layer produces exactly one DZI pair: `scan_Z0_Gray.dzi` and
`scan_Z0_Gray_files/` for a single-band mosaic, or `_rgb` for RGB. A dataset can
contain both suffixes. Repeating DZI generation skips existing outputs without
adding an unintended Gray variant of an RGB layer.
For any odd physical layer count N > 1, scans produce physical Z0 through
Z(N-1) and derived Z(N), all with common geometry. N is inferred from
`physical_z_offsets_um`; offsets must be finite, symmetric around zero,
equally spaced and strictly increasing. The single-layer offset is zero.
The derived layer is a per-position best-focus composite selected by acquisition,
not an additional physical depth. Equal scores prefer the layer nearest zero,
then the lower physical layer index. Physical-only multilayer scans are accepted
only if `exported_z_layers` explicitly lists exactly the physical layers and the
manifest agrees (including Index using the declared exported count).
Use the viewer's discrete Z mode. The manual stitcher does not publish. To publish
manually, copy the complete DZI pairs and the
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

The reader checks optional `row_count`, `exported_row_count`, `planned_images`,
`images_written`, `planned_physical_frames`, `physical_frames` and `tiles_written`
against the manifest, as well as `plan.rows/cols` (or `nrows/ncols`). Older v1 scans
may omit these fields; grid completeness is always checked independently. Single-layer and five-physical-layer
scans have been validated on the Leica microscope and existing Surface Viewer.
The additional layer counts have synthetic regression coverage; actual acquisition
acceptance should also be performed for these modes.


## Automatic JPEG inbox and deployment

Copy completed acquisition directories into `D:\micro\ida-incoming` on the microscope
computer. Syncthing sends them to `/mnt/data2/micro/ida-incoming` on nucleonics.
The existing watcher handles both legacy NDTiff triggers and this optional inbox,
serially, with its unchanged 60-second polling interval. No second service is needed.
From the repository root, the exact command is:

```bash
cd /home/lenr/ida-image-processing
python3 micro/watch_and_process_ndtiff.py --base-dir /mnt/data2/micro --jpeg-inbox /mnt/data2/micro/ida-incoming --dzi-destination /home/lenr/proxy-server/surface-viewer/data
```

Equivalently, from `/home/lenr/ida-image-processing/micro`, use the requested
`python3 watch_and_process_ndtiff.py` with the same arguments. Omit `--jpeg-inbox`
to retain legacy-only discovery. JPEG scans need neither a trigger file nor an
`_1` subdirectory. Historical JPEG scans outside the inbox are not picked up.
Generated directories, hidden attempt directories, archives and DZI tile trees
are excluded. Use non-hidden, unique acquisition basenames.

Readiness checks reuse the reader's strict manifest/geometry/focus checks, config,
referenced file existence, optional declared row counts and plan rows/cols. Source
sizes and modification times must match across two consecutive polls. Missing,
null-byte-corrupted or still-changing inputs remain eligible for later polls.
Polling does not decode JPEGs. Full integrity/mode validation runs once processing
starts; automatic processing never enables missing-score recovery.

The JPEG job runs the existing stitcher (`auto`, scale 1, disk, no feather), DZI
generator (quality 100, fixed 0?255, no channel splitting), metric grid, stitching
grid and `move_dzi.py`, using absolute paths and the watcher's Python interpreter.
JPEG stitching grids have one rectangle per XY position, not per Z row.
Each attempt writes fresh TIFFs/DZIs into
`DATASET/.jpeg-attempts/<attempt-id>/stitched`, rather than reusing manual or failed
outputs. Source JPEGs/metadata are preserved, as are intermediate TIFFs.

Publication uses the acquisition basename. The mover first writes into a sibling
staging tree, `/home/lenr/proxy-server/surface-viewer/.data-jpeg-staging/<attempt-id>`.
The job verifies the exact DZI layer set, dimensions, every expected pyramid tile,
config and both overlay files, then renames the staged dataset into `data/NAME`.
Keep staging and `data` on the same filesystem and grant the watcher write access
to their parent. There is no cross-filesystem copy fallback or overwrite of an
existing viewer dataset. The deployed dataset is validated again before success.
This adds no live configuration changes to Syncthing or the viewer.

### Logs and retries

`/mnt/data2/micro/watcher.log` records discovery, transfer waits and step transitions.
Each acquisition's `auto_process.log` also captures subprocess output, including
per-layer channel selection and failures. `.jpeg-auto-state.json` records running,
failed or complete status and attempt/staging/destination paths. A log alone is
never success. Complete jobs survive restarts without reprocessing; failed or
interrupted jobs do not automatically loop. `--dry-run` prints the commands and
does not modify the JPEG acquisition or publication folders, so later real processing remains eligible.

For an explicit retry, first confirm no process is still handling that acquisition.
Inspect its state and log and correct the cause, then remove **only** that dataset's
`.jpeg-auto-state.json`. Two stable polls will start a new isolated attempt.
Old attempt/staging files are retained for inspection; nothing is automatically
deleted or mixed into the new attempt. If a crash happened after the final rename,
inspect/validate the existing viewer dataset first: a retry will refuse to overwrite
it. Move any incomplete publication out of the visible data tree before retrying;
do not delete an unrelated dataset. Missing original focus scores still require the
explicit manual recovery command, not this automatic path.

### Restarting the existing watcher safely

No live server configuration is changed by this update. On nucleonics, identify the
existing process and its supervisor before deploying:

```bash
pgrep -af '[w]atch_and_process_ndtiff.py'
ps -o pid,ppid,args -p WATCHER_PID
ps -o pid,ppid,args --ppid WATCHER_PID
```

For the first upgrade, the old watcher has no graceful-drain handler: wait until
its current dataset has finished (check its log and child processes), then stop it
through its existing service/supervisor or terminal. Disable automatic respawn
while replacing that invocation. Update that same supervisor's command to the one
above; do not launch a second service. Verify the old PID has exited before starting
one replacement, and verify only one watcher process afterward. The actual service
name/startup mechanism must be checked on nucleonics; it is not stored in this repo.

After this version is installed, `kill -TERM WATCHER_PID` requests a graceful drain:
the active dataset finishes, no new dataset starts, and the watcher exits. Wait for
exit before updating/restarting it. With systemd, allow enough stop time for the
largest acquisition and avoid terminating the subprocess group mid-job; use the
existing supervisor's supported drain/stop controls. A hard kill or Ctrl+C can leave
a running state that requires the explicit retry procedure above.

Validation command: `python3 -m unittest discover -s tests -v`. The suite includes
real libvips stitching/DZI and staged-publication tests when libvips is installed,
plus mocked transfer/failure/restart tests. Tests use temporary synthetic datasets.


### Surface Viewer compatibility check

The unchanged `project-ida/ida-surface-viewer` checkout at commit
`663336ad9f0d21d42c3d7cc457e2fd4bcb8fe429` was checked with an eight-layer dataset
containing Gray physical layers and an RGB derived layer. Its actual PHP discovery
endpoint and JavaScript loading/discrete-selection functions pass the optional
compatibility test. No viewer source was changed. The visual browser smoke test
remains pending because browser automation access was unavailable/denied locally.

To repeat the endpoint/client check, set `IDA_VIEWER_ROOT` to a viewer checkout and
ensure PHP and Node are on PATH (or set `PHP_BIN` and `NODE_BIN`), then run:

```bash
IDA_VIEWER_ROOT=/path/to/ida-surface-viewer python3 -m unittest discover -s tests -p test_surface_viewer_compatibility.py -v
```

Before live rollout, open a staged test dataset in the existing viewer, verify all
Z selections and the calibration, and confirm colored frames on the derived layer.


Implementation validation used pyvips 3.2.0/libvips 8.18.8, portable PHP 8.4.28,
and Node. The full suite completed with 47 passing tests and one Windows symlink
permission skip; 16 targeted checks passed after the final header-only validation
and JPEG grid adjustments. Current acquisition count names were checked against
microscope-control commit `ca33863d7348b7b89e3f41c171f26071765a3129`.
Reference checkouts, runtimes, logs and a real synthetic eight-layer publication
are kept under the ignored `.venv-validation/` directory locally; none is required
for normal deployment. The retained viewer test dataset is
`.venv-validation/viewer-reference/data/mixed_gray_rgb`.


## Sample and scan identity in published datasets

Acquisitions with a nonempty `scan_id` in `scan.json` now publish a small
`dataset.json` (schema 1). Both manual `move_dzi.py` deployment and the automatic
JPEG watcher use the same extraction helper. No database access is needed.
The acquisition `scan.json` stays in place and is not published: only the viewer
fields are selected, excluding safety settings and connection information.

The file carries the scan ID/label/time; sample ID/name; registration ID/revision;
mount label; objective magnification from `settings.objective` (including turret
labels such as `3-20x 0.5na`); physical layer count, spacing and declared derived
layer; and native `plan.pixel_um` calibration. Spacing comes from
`export.spacing_um`, or adjacent declared offsets when that field is unavailable.
Region coverage uses only `scan_area.origin`, `actual_start_x_um`,
`actual_start_y_um`, `actual_width_um` and `actual_height_um`. Incomplete/invalid
region metadata becomes null. Missing optional values are null, and unregistered
scans need no sample object. Nothing is inferred from acquisition folder names.
Coverage coordinates do not imply registration between different mountings.
Historical scans without `scan_id` continue to publish without a fabricated file.

For a normal manual deployment:

```bash
python move_dzi.py --dzi-origin /path/to/ACQUISITION/stitched --dzi-destination /path/to/viewer/data
```

Identified scans default to the acquisition basename, keeping `data/NAME/` flat.
Existing explicit folder-name options remain available. If outputs are in a
separate directory, add `--acquisition-dir /path/to/ACQUISITION`; `config.txt` and
overlays must still be beside the origin directory as in the existing mover.
The automatic watcher passes this path for its isolated attempt directories and
checks `dataset.json` in staging and again after the final rename.

`--overwrite` cannot bypass a different scan ID, or an existing nonempty target
whose identity cannot be verified. A matching scan ID permits an explicitly
requested overwrite. Historical input cannot overwrite an identified target.
The automatic watcher continues to refuse all existing final directories.
`move_dzi.py --dry-run` performs checks and reports planned work without creating
files or destination directories; JPEG job dry runs likewise do not write metadata.

JPEG processing remains native scale. For a manually scaled identified dataset,
set `config.txt` to the actual output dimensions and `um_per_px = plan.pixel_um /
scale` before publishing. Metadata uses that effective calibration; mismatches
between config, declared scale, and DZI dimensions fail before files move. The
publisher does not silently rewrite user calibration or transform region coverage.
