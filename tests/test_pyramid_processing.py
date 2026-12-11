"""Real-libvips integration checks; run with python3 -m unittest discover -s tests.

Requires the application dependencies and a libvips with working float pyramids.
"""
import contextlib
import io
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

os.environ["VIPS_CONCURRENCY"] = "1"
ROOT = Path(os.environ.get("IDA_TEST_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

import numpy as np
import pyvips
import dzi_from_bigtiff as dzi
from micro import stitch_ndtiff as stitch
from micro import watch_and_process_ndtiff as watcher

os.environ.pop("VIPS_PROGRESS", None)
pyvips.cache_set_max(0)


def to_array(image):
    dtype = {"uchar": "uint8", "ushort": "uint16", "float": "float32"}[image.format]
    return np.frombuffer(image.write_to_memory(), dtype=dtype).reshape(
        image.height, image.width, image.bands
    )


def save_tiff(image, path, pyramid=True):
    image.tiffsave(str(path), tile=True, compression="lzw", bigtiff=True,
                   pyramid=pyramid, predictor=True)


def gradient(width, height):
    xy = pyvips.Image.xyz(width, height)
    values = 25.25 + xy[0] * (120.0 / width) + xy[1] * (60.0 / height)
    return (xy[0] < width // 16).ifthenelse(255, values).cast("float").copy(
        interpretation="b-w"
    )


class PyramidProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = tempfile.TemporaryDirectory(prefix="ida_pyramid_validation_")
        cls.folder = Path(cls.workspace.name)
        cls.large = cls.folder / "gradient.tif"
        save_tiff(gradient(4096, 2048), cls.large)
        cls.native = dzi.open_native(cls.large)

    @classmethod
    def tearDownClass(cls):
        cls.native = None
        import gc
        gc.collect()  # Release libvips handles before Windows removes the fixtures.
        cls.workspace.cleanup()

    def setUp(self):
        self.capture = contextlib.redirect_stdout(io.StringIO())
        self.capture.__enter__()

    def tearDown(self):
        self.capture.__exit__(None, None, None)

    def test_stored_percentile_level_is_bounded_and_numeric(self):
        sample = dzi.open_pyramid_sample(self.large, self.native)
        self.assertEqual((sample.width, sample.height, sample.format), (2048, 1024, "float"))
        expected = pyvips.Image.tiffload(str(self.large), page=1, access="random")
        np.testing.assert_array_equal(to_array(sample), to_array(expected))
        self.assertGreater(sample.min(), 20)
        self.assertLessEqual(sample.max(), 255)

    def test_percentiles_use_selected_pixels_and_same_background_policy(self):
        sample = dzi.open_pyramid_sample(self.large, self.native)
        sizes = []
        original_bridge = dzi._vips_to_numpy

        def bridge(image):
            sizes.append(image.width * image.height)
            return original_bridge(image)

        with mock.patch.object(dzi, "_vips_to_numpy", side_effect=bridge):
            lo, hi, why = dzi.choose_window(sample, "percentile", 1.0, None, None,
                                             ignore_background=True, background_value=255)
        values = to_array(sample)[..., 0]
        values = values[~np.isclose(values, 255.0, atol=1e-6)]
        np.testing.assert_allclose([lo, hi], np.percentile(values, [1, 99]), rtol=0, atol=1e-6)
        self.assertEqual(sizes, [2048 * 1024])
        self.assertIn("bg ignored", why)

    def test_preview_selects_reduced_page_and_preserves_rgb_values(self):
        output = self.folder / "gray_preview.png"
        loaded_pages = []
        original_load = pyvips.Image.tiffload

        def load(*args, **kwargs):
            loaded_pages.append(kwargs.get("page", 0))
            return original_load(*args, **kwargs)

        with mock.patch.object(pyvips.Image, "tiffload", side_effect=load):
            stitch.write_preview_from_tiff(self.large, output, 1600)
        self.assertEqual(loaded_pages, [0, 1, 2])
        preview = pyvips.Image.pngload(str(output))
        self.assertEqual((preview.width, preview.height), (1600, 800))
        expected = pyvips.Image.tiffload(str(self.large), page=1).copy(interpretation="b-w").resize(1600 / 2048)
        expected_path = self.folder / "gray_expected.png"
        expected.pngsave(str(expected_path), compression=6)
        np.testing.assert_array_equal(to_array(preview), to_array(pyvips.Image.pngload(str(expected_path))))

        rgb = (pyvips.Image.black(1024, 768, bands=3).cast("float") + [50, 100, 200]).copy(interpretation="srgb")
        rgb_tif, rgb_png = self.folder / "rgb.tif", self.folder / "rgb_preview.png"
        save_tiff(rgb, rgb_tif)
        stitch.write_preview_from_tiff(rgb_tif, rgb_png, 250)
        np.testing.assert_array_equal(pyvips.Image.pngload(str(rgb_png)).getpoint(120, 90), [50, 100, 200])

    def test_save_pipeline_retains_float_values_after_arbitrary_rotation(self):
        source = gradient(1024, 768)
        for angle in (0.0, 0.5):
            with self.subTest(angle=angle):
                tif = self.folder / f"rotated_{angle}.tif"
                png = self.folder / f"rotated_{angle}.png"
                args = SimpleNamespace(flip_x=False, rotate=angle, pyramid=True, preview_max=250)
                stitch.save_stitched_layer(source, tif, png, args, True, 255, [255] * 3, 1.0)
                expected = source if angle == 0 else source.similarity(angle=angle, background=255)
                actual = pyvips.Image.tiffload(str(tif), page=0)
                self.assertEqual(actual.format, "float")
                np.testing.assert_array_equal(to_array(actual), to_array(expected))
                self.assertEqual(pyvips.Image.tiffload(str(tif), page=1).format, "float")
                preview = pyvips.Image.pngload(str(png))
                self.assertEqual(max(preview.width, preview.height), 250)

    def test_plain_tiff_fallback_and_integer_pyramid(self):
        plain = self.folder / "plain.tif"
        save_tiff(gradient(1024, 768), plain, pyramid=False)
        sample = dzi.open_pyramid_sample(plain, dzi.open_native(plain), max_pixels=100_000)
        self.assertLessEqual(sample.width * sample.height, 101_000)
        self.assertEqual(sample.format, "float")
        plain_preview = self.folder / "plain_preview.png"
        stitch.write_preview_from_tiff(plain, plain_preview, 250)
        self.assertEqual(pyvips.Image.pngload(str(plain_preview)).width, 250)

        integer = self.folder / "integer.tif"
        save_tiff(gradient(1024, 768).cast("uchar"), integer)
        sample = dzi.open_pyramid_sample(integer, dzi.open_native(integer), max_pixels=200_000)
        self.assertEqual(sample.format, "uchar")
        self.assertLessEqual(sample.width * sample.height, 200_000)
        self.assertGreater(sample.min(), 20)
        self.assertLessEqual(sample.max(), 255)

    def test_one_pixel_high_pyramid_uses_reduced_pages(self):
        # The writer stops pyramids at height 1, so supply page headers/images
        # directly to exercise a valid level where only the width decreases.
        native = pyvips.Image.black(4096, 1).cast("float") + 200.25
        native.set_type(pyvips.GValue.gint_type, "n-pages", 2)
        reduced = pyvips.Image.black(2048, 1).cast("float") + 200.25
        stripe = self.folder / "stripe.tif"
        with mock.patch.object(pyvips.Image, "tiffload", return_value=reduced):
            sample = dzi.open_pyramid_sample(stripe, native, max_pixels=2048)
        self.assertEqual((sample.width, sample.height), (2048, 1))
        self.assertAlmostEqual(sample.getpoint(1000, 0)[0], 200.25)
        preview = self.folder / "stripe.png"
        with mock.patch.object(pyvips.Image, "tiffload", side_effect=[native, reduced]):
            stitch.write_preview_from_tiff(stripe, preview, 2048)
        self.assertEqual(pyvips.Image.pngload(str(preview)).width, 2048)

    def test_cli_routes_only_percentiles_through_pyramid_and_maps_native(self):
        for norm, source_mode, expected_calls in [
            ("percentile", "full", 0), ("percentile", "pyramid", 1),
            ("fixed", "pyramid", 0), ("minmax", "pyramid", 0), ("none", "pyramid", 0),
        ]:
            with self.subTest(norm=norm, source_mode=source_mode):
                args = ["dzi_from_bigtiff.py", str(self.folder), "--pattern", self.large.name,
                        "--contrast-source", source_mode, "--norm", norm, "--lo", "30", "--hi", "180",
                        "--ignore-background", "--background-value", "255", "--no-skip-if-exists"]
                native_shapes = []
                original_mapper = dzi.map_to_u8

                def mapper(image, lo, hi):
                    native_shapes.append((image.width, image.height))
                    return original_mapper(image, lo, hi)

                with mock.patch.object(sys, "argv", args), \
                     mock.patch.object(dzi, "open_pyramid_sample", wraps=dzi.open_pyramid_sample) as sampler, \
                     mock.patch.object(dzi, "map_to_u8", side_effect=mapper), \
                     mock.patch.object(dzi, "dzsave_with_progress"):
                    dzi.main()
                self.assertEqual(sampler.call_count, expected_calls)
                self.assertEqual(native_shapes, [(4096, 2048)])

        with mock.patch.object(sys, "argv", ["dzi_from_bigtiff.py", str(self.folder)]):
            self.assertEqual(dzi.parse_args().contrast_source, "full")

    def test_dzi_contains_full_resolution_pixels_with_one_global_map(self):
        output = self.folder / "dzi_output"
        args = ["dzi_from_bigtiff.py", str(self.folder), "--pattern", self.large.name,
                "--out-dir", str(output), "--contrast-source", "pyramid", "--suffix", "png",
                "--ignore-background", "--background-value", "255", "--no-skip-if-exists"]
        with mock.patch.object(sys, "argv", args):
            dzi.main()
        descriptor = output / "gradient_Gray.dzi"
        size = ET.parse(descriptor).getroot().find("{http://schemas.microsoft.com/deepzoom/2008}Size")
        self.assertEqual((int(size.attrib["Width"]), int(size.attrib["Height"])), (4096, 2048))
        sample = dzi.open_pyramid_sample(self.large, self.native)
        lo, hi, _ = dzi.choose_window(sample, "percentile", 1.0, None, None,
                                       ignore_background=True, background_value=255)
        expected = dzi.map_to_u8(self.native, lo, hi)
        full_level = int(math.ceil(math.log2(max(expected.width, expected.height))))
        for col, row in [(0, 0), (3, 1), (7, 3)]:
            tile = pyvips.Image.pngload(str(output / "gradient_Gray_files" / str(full_level) / f"{col}_{row}.png"))
            x, y = max(0, col * 512 - 1), max(0, row * 512 - 1)
            np.testing.assert_array_equal(to_array(tile), to_array(expected.crop(x, y, tile.width, tile.height)))

    def test_watcher_enables_pyramid_and_known_background(self):
        watcher.SCALE = "1.0"
        watcher.CHANNEL = "g"
        commands = []
        with mock.patch.object(watcher, "log_ds", side_effect=lambda _, message, **kwargs: commands.append(message)):
            self.assertTrue(watcher.run_processing(self.folder, ROOT / "micro", dry_run=True))
        dzi_command = next(message for message in commands if "Would run:" in message and "dzi_from_bigtiff.py" in message)
        self.assertIn("--contrast-source pyramid", dzi_command)
        self.assertIn("--background-value 255", dzi_command)


if __name__ == "__main__":
    print("Validation libvips:", ".".join(str(pyvips.version(i)) for i in range(3)))
    unittest.main(verbosity=2)
