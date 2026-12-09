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
