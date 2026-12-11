"""Small contract fixtures; no hardware images or large scans are committed."""
import hashlib
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from micro.jpeg_tile_dataset import JpegTileDataset, jpeg_manifest_metadata


def make_fixture(root, physical_layers=1):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    layers = 1 if physical_layers == 1 else physical_layers + 1
    offsets = [(z - physical_layers // 2) * .5 for z in range(physical_layers)]
    palette = ['#365ADB', '#36B6D9', '#39B86B', '#E6A323', '#D94A40']
    for sequence, pos in enumerate([0, 1, 2, 5, 4, 3]):
        row, col = divmod(pos, 3)
        winner = (pos + physical_layers - 1) % physical_layers
        for z in range(layers):
            source = winner if z == physical_layers else z
            offset = offsets[source]
            filename = f'tile_{pos}_{z}.jpg'
            im = Image.new('L', (64, 64), 30 + pos*25 + source*3)
            ImageDraw.Draw(im).rectangle((3, 3, 12, 12), fill=240)
            if z == physical_layers:
                im = im.convert('RGB')
                draw = ImageDraw.Draw(im)
                draw.rectangle((16, 16, 44, 44), outline=palette[winner % len(palette)], width=4)
                draw.text((19, 24), f'Z{winner}', fill='white')
            im.save(root / filename, quality=100, subsampling=0)
            rows.append(dict(Index=pos*layers+z, PosIndex=pos, Z_layer=z,
                Z_offset_um=offset, Z_base_um=100, Z_um=100+offset, Label=f'r{row}_c{col}',
                GridRow=row, GridCol=col, X_um=1000+col*1.92, Y_um=2000-row*1.92,
                X_rel_um=col*6.0, Y_rel_um=row*6.0, Z_rel_um=offset,
                TileWidth_um=8.0, TileHeight_um=8.0, TileWidth_px=64, TileHeight_px=64,
                PixelSizeX_um=.125, PixelSizeY_um=.125, File=filename,
                FocusScore=100 if source == winner else 10+source, SourceZLayer=source,
                Derived=int(z==physical_layers), Sequence=sequence, TargetX_um=1000+col*1.92,
                TargetY_um=2000-row*1.92, TargetZ_um=100+offset))
    pd.DataFrame(rows).to_csv(root/'summary_table.csv', index=False)
    (root/'scan.json').write_text(json.dumps(dict(export_schema='ida-jpeg-tiles-v1',
        export_format='jpeg', status='complete', exported_z_layers=list(range(layers)),
        physical_z_offsets_um=offsets, jpeg_quality=100, debug_labels=physical_layers>1,
        row_count=len(rows))), encoding='utf-8')
    (root/'tiles.csv').write_text('Sequence\n', encoding='utf-8')
    (root/'config.txt').write_text('um_per_px=0.125\nscale=1\nrotation=0\nshift_x_px=0\nshift_y_px=0\ntotal_width_px=160\ntotal_height_px=112\n', encoding='utf-8')
    return root


class JpegContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_fixture(Path(self.tmp.name)/'scan')

    def tearDown(self):
        self.tmp.cleanup()

    def edit(self, fn):
        path = self.root/'summary_table.csv'
        df = pd.read_csv(path)
        fn(df)
        df.to_csv(path, index=False)

    def test_supported_layer_counts(self):
        for physical_layers in (1, 3, 5, 7, 9):
            layers = 1 if physical_layers == 1 else physical_layers + 1
            make_fixture(self.root, physical_layers)
            ds = JpegTileDataset(self.root)
            self.assertEqual(len(ds.paths), layers*6)
            ds.validate_config(160, 112)
            self.assertEqual(ds.read_image(position=0, z=0).dtype, np.uint8)
            self.assertFalse(ds.has_image(position=0, z=0, time=1))
            self.assertEqual(ds.layers, list(range(layers)))
            if physical_layers > 1:
                self.assertEqual(ds.read_image(position=0, z=physical_layers).shape, (64,64,3))

    def test_invalid_manifests(self):
        changes = [
            lambda d: d.loc.__setitem__((1,'Index'), 0),
            lambda d: d.loc.__setitem__((1,['PosIndex','Z_layer']), [0,0]),
            lambda d: d.loc.__setitem__((0,'File'), '../escape.jpg'),
            lambda d: d.loc.__setitem__((0,'File'), 'C:/escape.jpg'),
            lambda d: d.loc.__setitem__((0,'File'), 'missing.jpg'),
            lambda d: d.loc.__setitem__((0,'PixelSizeX_um'), 0),
            lambda d: d.loc.__setitem__((0,'X_rel_um'), -1),
            lambda d: d.loc.__setitem__((0,'X_um'), float('inf')),
            lambda d: d.drop(index=0, inplace=True),
        ]
        for change in changes:
            with self.subTest(change=change):
                make_fixture(self.root)
                self.edit(change)
                with self.assertRaises(ValueError):
                    JpegTileDataset(self.root)

    def metadata(self, **changes):
        path = self.root/'scan.json'
        metadata = json.loads(path.read_text())
        metadata.update(changes)
        path.write_text(json.dumps(metadata))

    def test_invalid_offsets(self):
        for offsets in (None, [], [0, 1], [1], [-1, 0, float('nan')],
                        [-1, 0, float('inf')], [0, 0, 0], [1, 0, -1],
                        [-1, 0, 2], [-2, -.5, 0, .5, 2], [-1, .1, 1],
                        ['-1', 0, 1], [False], [[0]]):
            with self.subTest(offsets=offsets):
                self.metadata(physical_z_offsets_um=offsets)
                with self.assertRaisesRegex(ValueError, 'offsets'):
                    JpegTileDataset(self.root)

    def test_exported_indices_and_missing_layers(self):
        for n in (1, 3, 5, 7, 9):
            count = 1 if n == 1 else n + 1
            for declared in (list(range(count - 1)), list(range(count + 1)),
                             list(range(count - 1)) + [count], [0.0], [False]):
                with self.subTest(n=n, declared=declared):
                    make_fixture(self.root, n)
                    self.metadata(exported_z_layers=declared)
                    with self.assertRaises(ValueError):
                        JpegTileDataset(self.root)
            for missing in range(count):
                with self.subTest(n=n, missing=missing):
                    make_fixture(self.root, n)
                    self.edit(lambda d: d.drop(index=missing, inplace=True))
                    with self.assertRaisesRegex(ValueError, 'missing layer'):
                        JpegTileDataset(self.root)
            make_fixture(self.root, n)
            self.edit(lambda d: d.loc.__setitem__((count-1, 'Z_layer'), count))
            with self.assertRaisesRegex(ValueError, 'Layer declaration'):
                JpegTileDataset(self.root)

    def set_source(self, df, n, source):
        cols = 'Z_offset_um Z_base_um Z_um Z_rel_um X_um Y_um TargetX_um TargetY_um TargetZ_um FocusScore'.split()
        df.loc[n, cols] = df.loc[source, cols]
        df.loc[n, 'SourceZLayer'] = source

    def test_derived_metadata_and_tie_breaking(self):
        for n in (3, 5, 7, 9):
            for field, value in [('Derived', 0), ('SourceZLayer', n),
                                 ('FocusScore', -1), ('X_um', -1),
                                 ('TargetZ_um', -1)]:
                with self.subTest(n=n, field=field):
                    make_fixture(self.root, n)
                    self.edit(lambda d: d.loc.__setitem__((n, field), value))
                    with self.assertRaises(ValueError):
                        JpegTileDataset(self.root)
            # Copying a valid but lower-scoring source must still fail.
            make_fixture(self.root, n)
            self.edit(lambda d: self.set_source(d, n, 0))
            with self.assertRaisesRegex(ValueError, 'best-focus winner'):
                JpegTileDataset(self.root)
            for tied, winner in [(list(range(n)), n//2), ([n//2-1, n//2+1], n//2-1)]:
                make_fixture(self.root, n)
                def tie(df):
                    df.loc[:n-1, 'FocusScore'] = 1
                    df.loc[tied, 'FocusScore'] = 100
                    self.set_source(df, n, winner)
                self.edit(tie)
                JpegTileDataset(self.root)
                loser = next(z for z in tied if z != winner)
                self.edit(lambda d: self.set_source(d, n, loser))
                with self.assertRaisesRegex(ValueError, 'best-focus winner'):
                    JpegTileDataset(self.root)

    def test_legacy_detection(self):
        (self.root/'scan.json').unlink()
        self.assertIsNone(jpeg_manifest_metadata(self.root, pd.DataFrame({'Index': [0]})))

    def recovered_fixture(self, n=7):
        make_fixture(self.root, n)
        self.edit(lambda d: d.__setitem__('FocusScore', np.nan))

    def test_recovery_requires_opt_in(self):
        self.recovered_fixture()
        before = (self.root/'summary_table.csv').read_bytes()
        derived = (self.root/'tile_0_7.jpg').read_bytes()
        with self.assertRaisesRegex(ValueError, 'Non-finite FocusScore'):
            JpegTileDataset(self.root)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            ds = JpegTileDataset(self.root, allow_missing_focus_scores=True)
        self.assertEqual(ds.missing_focus_scores, 48)
        self.assertEqual(ds.unvalidated_best_focus_selections, 6)
        self.assertEqual(ds.skipped_source_score_comparisons, 6)
        self.assertTrue(ds.df.FocusScore.isna().all())
        self.assertIn('WARNING: JPEG RECOVERY', output.getvalue())
        self.assertIn('48 of 48', output.getvalue())
        self.assertIn('6 best-focus selections', output.getvalue())
        self.assertEqual(ds.read_image(position=0, z=7).shape, (64,64,3))
        self.assertEqual((self.root/'summary_table.csv').read_bytes(), before)
        self.assertEqual((self.root/'tile_0_7.jpg').read_bytes(), derived)

    def test_recovery_retains_other_validation(self):
        mutations = [
            lambda d: d.loc.__setitem__((7, 'X_um'), -1),
            lambda d: d.loc.__setitem__((7, 'TargetZ_um'), -1),
            lambda d: d.loc.__setitem__((7, 'SourceZLayer'), 7),
            lambda d: d.loc.__setitem__((7, 'Derived'), 0),
            lambda d: d.loc.__setitem__((0, 'PixelSizeX_um'), 0),
            lambda d: d.loc.__setitem__((0, 'Sequence'), 99),
            lambda d: d.drop(index=0, inplace=True),
        ]
        for mutation in mutations:
            self.recovered_fixture()
            self.edit(mutation)
            with self.assertRaises(ValueError):
                JpegTileDataset(self.root, allow_missing_focus_scores=True)
        self.recovered_fixture()
        (self.root/'tile_0_0.jpg').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing JPEG'):
            JpegTileDataset(self.root, allow_missing_focus_scores=True)
        self.recovered_fixture()
        self.metadata(status='running')
        with self.assertRaisesRegex(ValueError, 'complete'):
            JpegTileDataset(self.root, allow_missing_focus_scores=True)

    def test_partial_score_recovery(self):
        # Derived-only missing scores do not disable physical winner validation.
        for missing, skipped_winners in [(7, 0), (6, 1), (0, 1)]:
            make_fixture(self.root, 7)
            self.edit(lambda d: d.loc.__setitem__((missing, 'FocusScore'), np.nan))
            with contextlib.redirect_stdout(io.StringIO()):
                ds = JpegTileDataset(self.root, allow_missing_focus_scores=True)
            self.assertEqual(ds.unvalidated_best_focus_selections, skipped_winners)
            self.assertEqual(ds.skipped_source_score_comparisons, int(missing in (6, 7)))
        make_fixture(self.root, 7)
        def wrong_winner(df):
            self.set_source(df, 7, 0)
            df.loc[7, 'FocusScore'] = np.nan
        self.edit(wrong_winner)
        with self.assertRaisesRegex(ValueError, 'best-focus winner'):
            JpegTileDataset(self.root, allow_missing_focus_scores=True)
        # Missing another physical score must not disable comparison of known scores.
        make_fixture(self.root, 7)
        self.edit(lambda d: d.loc.__setitem__((0, 'FocusScore'), np.nan))
        self.edit(lambda d: d.loc.__setitem__((7, 'FocusScore'), -1))
        with self.assertRaisesRegex(ValueError, 'metadata differs'):
            JpegTileDataset(self.root, allow_missing_focus_scores=True)

    def test_recovery_does_not_accept_invalid_scores(self):
        for value in (float('inf'), float('-inf'), 'invalid'):
            df = pd.read_csv(self.root/'summary_table.csv')
            df['FocusScore'] = value
            with self.assertRaises(ValueError):
                JpegTileDataset(self.root, df=df, allow_missing_focus_scores=True)

    def test_recovery_with_all_supported_counts(self):
        for n in (1, 3, 5, 7, 9):
            make_fixture(self.root, n)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                strict = JpegTileDataset(self.root)
                recovery = JpegTileDataset(self.root, allow_missing_focus_scores=True)
            pd.testing.assert_frame_equal(strict.df, recovery.df)
            self.assertEqual(output.getvalue(), '')
            self.recovered_fixture(n)
            with contextlib.redirect_stdout(io.StringIO()):
                recovery = JpegTileDataset(self.root, allow_missing_focus_scores=True)
            self.assertEqual(recovery.unvalidated_best_focus_selections, 0 if n == 1 else 6)

    def test_bad_images(self):
        for data in (b'broken', None):
            make_fixture(self.root)
            path = self.root/'tile_0_0.jpg'
            if data:
                path.write_bytes(data)
            else:
                Image.new('L',(8,8)).save(path)
            with self.assertRaisesRegex(ValueError, 'Unreadable JPEG'):
                JpegTileDataset(self.root)

    def test_incomplete_and_partial_detection(self):
        path = self.root/'scan.json'
        meta = json.loads(path.read_text())
        meta['status'] = 'running'
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'complete'):
            JpegTileDataset(self.root)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'requires'):
            jpeg_manifest_metadata(self.root, pd.read_csv(self.root/'summary_table.csv'))

    def test_layer_geometry_and_source(self):
        for field, value in [('X_rel_um', .1), ('SourceZLayer', 0), ('Z_um', 999), ('FocusScore', -1)]:
            make_fixture(self.root, 5)
            self.edit(lambda d: d.loc.__setitem__((5,field), value))
            with self.assertRaises(ValueError):
                JpegTileDataset(self.root)

    def test_config_is_never_overwritten(self):
        ds = JpegTileDataset(self.root)
        path = self.root/'config.txt'
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'total_width_px'):
            ds.validate_config(161,112)
        self.assertEqual(path.read_bytes(), before)

    def test_late_read_error(self):
        ds = JpegTileDataset(self.root)
        (self.root/'tile_0_0.jpg').unlink()
        with self.assertRaisesRegex(ValueError, 'Unreadable JPEG'):
            ds.read_image(position=0,z=0)

    def test_truncated_jpeg(self):
        path = self.root/'tile_0_0.jpg'
        data = path.read_bytes()
        path.write_bytes(data[:-30])
        with self.assertRaisesRegex(ValueError, 'Unreadable JPEG'):
            JpegTileDataset(self.root)

    def test_symlink_escape(self):
        outside = self.root.parent/'outside.jpg'
        Image.new('L', (64,64)).save(outside)
        link = self.root/'escape.jpg'
        try:
            link.symlink_to(outside)
        except OSError:
            self.skipTest('Creating symlinks is unavailable on this host')
        self.edit(lambda d: d.loc.__setitem__((0,'File'), 'escape.jpg'))
        with self.assertRaisesRegex(ValueError, 'escapes dataset'):
            JpegTileDataset(self.root)


try:
    import pyvips
except (ImportError, OSError):
    pyvips = None


@unittest.skipIf(pyvips is None, 'pyvips/libvips unavailable')
class JpegPipelineTests(unittest.TestCase):
    def test_position_fallback(self):
        from micro.stitch_ndtiff import pos_index
        self.assertEqual(pos_index(SimpleNamespace(PosIndex=7),6),7)
        self.assertEqual(pos_index(SimpleNamespace(Index=13),6),2)

    def test_disk_pipeline(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            for physical_layers, recovery in ((1,False), (3,False), (5,False),
                                               (7,False), (9,False), (7,True)):
                layers = 1 if physical_layers == 1 else physical_layers + 1
                root = make_fixture(Path(temp)/f'scan_{physical_layers}_{recovery}',physical_layers)
                if recovery:
                    manifest = pd.read_csv(root/'summary_table.csv')
                    manifest['FocusScore'] = np.nan
                    manifest.to_csv(root/'summary_table.csv', index=False)
                originals = {p: hashlib.sha256(p.read_bytes()).digest() for p in root.glob('*.jpg')}
                subprocess.run([sys.executable, str(repo/'micro/stitch_ndtiff.py'), str(root),
                    '--channel','rgb','--scale','1.0','--feather-px','0','--stitch-backend','disk']
                    + (['--allow-missing-focus-scores'] if recovery else []), check=True)
                subprocess.run([sys.executable,str(repo/'dzi_from_bigtiff.py'),str(root/'stitched'),
                    '--suffix','jpg','--jpeg-q','100','--norm','fixed','--lo','0','--hi','255',
                    '--full-color','--no-split-channels'], check=True)
                self.assertEqual(len(list((root/'stitched').glob('*.dzi'))),layers)
                ds = JpegTileDataset(root, allow_missing_focus_scores=recovery)
                for z in range(layers):
                    image = pyvips.Image.tiffload(str(root/'stitched'/f'{root.name}_Z{z}.tif'))
                    self.assertEqual((image.width,image.height),(160,112))
                    for pos in range(6):
                        row,col=divmod(pos,3)
                        a=ds.read_image(position=pos,z=z)
                        expected=a[18,18]
                        if a.ndim==2:
                            expected=[expected]*3
                        np.testing.assert_allclose(image.getpoint(col*48+18,row*48+18),expected,atol=1)
                    name=root/'stitched'/f'{root.name}_Z{z}_rgb'
                    self.assertTrue(name.with_suffix('.dzi').exists())
                    self.assertTrue(any(Path(str(name)+'_files').rglob('*.jpg')))
                    del image
                import gc
                gc.collect()
                for p,digest in originals.items():
                    self.assertEqual(hashlib.sha256(p.read_bytes()).digest(),digest)


if __name__ == '__main__':
    unittest.main()
