import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from micro.viewer_metadata import build_dataset_metadata
from micro import watch_and_process_ndtiff as watcher
import test_jpeg_watcher
from test_jpeg_watcher import fake_pyramids, ROOT
from micro.jpeg_tile_dataset import JpegTileDataset
from test_jpeg_tile_dataset import make_fixture


def add_identity(root, scan_id='scan-a', sample=True):
    path = root/'scan.json'
    data = json.loads(path.read_text())
    data.update(scan_id=scan_id, scan_label='Region A', created_utc='2026-12-10T23:10:57Z',
                sample=dict(sample_id=42, name='sample name', registration_id=17,
                            registration_revision=1, mount_label='December 2026') if sample else None,
                settings={'objective':'3-20x 0.5na'}, export={'spacing_um':.5},
                plan={'pixel_um':.125},
                scan_area=dict(origin='saved sample origin',actual_start_x_um=12233.7,
                               actual_start_y_um=18930.2,actual_width_um=20,actual_height_um=14),
                safety={'secret':'do not publish'}, database={'password':'do not publish'})
    path.write_text(json.dumps(data))
    return data


class ViewerMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = make_fixture(self.base/'acquisition',7)
        self.scan = add_identity(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def save_scan(self):
        (self.root/'scan.json').write_text(json.dumps(self.scan))

    def move(self, *extra):
        return subprocess.run([sys.executable,str(ROOT/'move_dzi.py'),
                               '--dzi-origin',str(self.root/'stitched'),
                               '--dzi-destination',str(self.base/'published'),*extra],
                              capture_output=True,text=True)

    def test_exact_extraction(self):
        result = build_dataset_metadata(self.root)
        self.assertEqual(result, dict(schema=1,scan_id='scan-a',sample_id=42,
            sample_name='sample name',registration_id=17,registration_revision=1,
            mount_label='December 2026',scan_label='Region A',created_utc='2026-12-10T23:10:57Z',
            objective_magnification=20,physical_z_layers=7,z_spacing_um=.5,best_focus_layer=7,
            pixel_size_um=.125,region_um=dict(origin='saved sample origin',x=12233.7,y=18930.2,width=20,height=14)))

    def test_identity_and_variable_acquisition_settings(self):
        a = build_dataset_metadata(self.root)
        self.scan.update(scan_id='scan-b',physical_z_offsets_um=[0],exported_z_layers=[0],
                         settings={'objective':'4-50x 0.8na'}, scan_area=None)
        self.save_scan()
        b = build_dataset_metadata(self.root)
        self.assertEqual(a['sample_id'],b['sample_id'])
        self.assertNotEqual(a['scan_id'],b['scan_id'])
        self.assertEqual(b['objective_magnification'],50)
        self.assertEqual(b['physical_z_layers'],1)
        self.assertIsNone(b['best_focus_layer'])
        self.assertIsNone(b['region_um'])

    def test_optional_fields_and_historical(self):
        for sample in (None, {}):
            (self.root/'scan.json').write_text(json.dumps({'scan_id':'unregistered','sample':sample}))
            result = build_dataset_metadata(self.root)
            self.assertEqual(result['scan_id'],'unregistered')
            self.assertTrue(all(value is None for key,value in result.items() if key not in ('scan_id','schema')))
        (self.root/'scan.json').write_text('{}')
        self.assertIsNone(build_dataset_metadata(self.root))
        (self.root/'scan.json').unlink()
        self.assertIsNone(build_dataset_metadata(self.root))

    def test_large_database_ids_preserved(self):
        self.scan['sample']['sample_id'] = 9223372036854775807
        self.save_scan()
        self.assertEqual(build_dataset_metadata(self.root)['sample_id'],9223372036854775807)

    def test_scaled_calibration_and_dimensions(self):
        config = self.root/'config.txt'
        config.write_text('scale=0.5\num_per_px=0.125\ntotal_width_px=80\ntotal_height_px=56\n')
        with self.assertRaisesRegex(ValueError,'um_per_px'):
            build_dataset_metadata(self.root)
        config.write_text(config.read_text().replace('0.125','0.25'))
        self.assertEqual(build_dataset_metadata(self.root)['pixel_size_um'],.25)
        fake_pyramids(self.root/'stitched',JpegTileDataset(self.root))
        self.assertNotEqual(self.move().returncode,0)  # unscaled DZI cannot use scaled config
        self.assertFalse((self.base/'published').exists())

    def test_manual_publication_and_nonmutating_dry_run(self):
        fake_pyramids(self.root/'stitched',JpegTileDataset(self.root))
        original = (self.root/'scan.json').read_bytes()
        before = {p.relative_to(self.base):p.read_bytes() for p in self.base.rglob('*') if p.is_file()}
        result = self.move('--dry-run')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(before,{p.relative_to(self.base):p.read_bytes() for p in self.base.rglob('*') if p.is_file()})
        self.assertFalse((self.base/'published').exists())
        result = self.move()
        self.assertEqual(result.returncode,0,result.stderr)
        target = self.base/'published'/self.root.name
        self.assertEqual(json.loads((target/'dataset.json').read_text()),build_dataset_metadata(self.root))
        self.assertEqual((self.root/'scan.json').read_bytes(),original)
        self.assertFalse((target/'scan.json').exists())
        self.assertEqual(len(list(target.glob('*.dzi'))),8)

    def test_overwrite_requires_matching_scan_id(self):
        fake_pyramids(self.root/'stitched',JpegTileDataset(self.root))
        target = self.base/'published'/self.root.name
        target.mkdir(parents=True)
        for existing in (None, {'scan_id':'different-scan'}):
            marker = target/'dataset.json'
            if existing:
                marker.write_text(json.dumps(existing))
            (target/'keep.txt').write_text('unrelated')
            result = self.move('--overwrite')
            self.assertNotEqual(result.returncode,0)
            self.assertEqual(len(list((self.root/'stitched').glob('*.dzi'))),8)
            self.assertEqual((target/'keep.txt').read_text(),'unrelated')
        (target/'dataset.json').write_text(json.dumps({'scan_id':'scan-a'}))
        result = self.move('--overwrite')
        self.assertEqual(result.returncode,0,result.stderr)

    def test_legacy_does_not_write_metadata(self):
        self.scan.pop('scan_id')
        self.save_scan()
        fake_pyramids(self.root/'stitched',JpegTileDataset(self.root))
        result = self.move('--folder-name-override',self.root.name)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertFalse((self.base/'published'/self.root.name/'dataset.json').exists())

    def test_automatic_matches_manual_metadata(self):
        before = {p.relative_to(self.base):p.read_bytes() for p in self.base.rglob('*') if p.is_file()}
        with contextlib.redirect_stdout(io.StringIO()):
            watcher.run_jpeg_processing(self.root,ROOT/'micro',self.base/'auto',dry_run=True)
        self.assertEqual(before,{p.relative_to(self.base):p.read_bytes() for p in self.base.rglob('*') if p.is_file()})
        self.assertFalse((self.base/'auto').exists())
        harness = test_jpeg_watcher.JpegWatcherTests()
        harness.ds = self.root
        harness.commands = []
        harness.real_run = subprocess.run
        with mock.patch.object(watcher,'WRITE_MASTER_LOG',False), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(watcher.subprocess,'run',side_effect=harness.processing_stub):
            self.assertTrue(watcher.run_jpeg_processing(self.root,ROOT/'micro',self.base/'auto'))
        actual = json.loads((self.base/'auto'/self.root.name/'dataset.json').read_text())
        self.assertEqual(actual,build_dataset_metadata(self.root))
        self.assertEqual(json.loads((self.root/watcher.JPEG_STATE).read_text())['status'],'complete')

    def test_missing_published_metadata_rejected(self):
        ds = JpegTileDataset(self.root)
        fake_pyramids(self.root/'stitched',ds)
        with self.assertRaises(FileNotFoundError):
            watcher.validate_publication(self.root/'stitched',[],ds.canvas_size,b'',metadata=build_dataset_metadata(self.root))
