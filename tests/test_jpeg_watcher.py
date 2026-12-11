import contextlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from micro import watch_and_process_ndtiff as watcher
from micro.jpeg_tile_dataset import JpegTileDataset
from test_jpeg_tile_dataset import make_fixture

ROOT = Path(__file__).resolve().parents[1]


def fake_pyramids(folder, ds):
    folder.mkdir(parents=True, exist_ok=True)
    width, height = ds.canvas_size
    for z in ds.layers:
        suffix = 'rgb' if ds.layer_channel(z) == 'rgb' else 'Gray'
        stem = f'{ds.root.name}_Z{z}_{suffix}'
        (folder/(stem+'.dzi')).write_text(
            f'<Image TileSize="254" Overlap="1" Format="jpg" xmlns="http://schemas.microsoft.com/deepzoom/2008"><Size Width="{width}" Height="{height}"/></Image>')
        for level in range(math.ceil(math.log2(max(width,height)))+1):
            directory = folder/(stem+'_files')/str(level)
            directory.mkdir(parents=True)
            (directory/'0_0.jpg').write_bytes(b'test tile')


class JpegWatcherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.inbox = self.base/'inbox'
        self.ds = make_fixture(self.inbox/'sample', 3)
        self.dest = self.base/'viewer'/'data'
        self.capture = contextlib.redirect_stdout(io.StringIO())
        self.capture.__enter__()
        self.logging = mock.patch.object(watcher, 'WRITE_MASTER_LOG', False)
        self.logging.start()

    def tearDown(self):
        self.logging.stop()
        self.capture.__exit__(None,None,None)
        self.temp.cleanup()

    def test_discovery_and_legacy(self):
        make_fixture(self.base/'historical')
        for name in ('archive', 'stitched', 'overlays', '.jpeg-attempts', 'tile_files'):
            make_fixture(self.inbox/name/'hidden')
        self.assertEqual(list(watcher.list_jpeg_datasets(self.inbox)), [self.ds.resolve()])
        legacy = self.base/'legacy'/'_1'
        legacy.mkdir(parents=True)
        trigger = legacy/watcher.TRIGGER_NAME
        trigger.write_text('number_of_files=2')
        self.assertEqual(list(watcher.list_candidate_datasets_recursive(self.base)), [])
        for i in range(2):
            (legacy/f'{i}.tif').touch()
        self.assertEqual(list(watcher.list_candidate_datasets_recursive(self.base)), [legacy])
        (legacy/watcher.LOG_NAME).touch()
        self.assertEqual(list(watcher.list_candidate_datasets_recursive(self.base)), [])

    def test_readiness_stability_without_decoding(self):
        with mock.patch.object(JpegTileDataset, '_read', side_effect=AssertionError('decode during poll')):
            ds, first, ready = watcher.jpeg_ready(self.ds, None)
            self.assertFalse(ready)
            self.assertTrue(watcher.jpeg_ready(self.ds, first)[2])
            path = self.ds/'tile_0_0.jpg'
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns+1_000_000))
            self.assertFalse(watcher.jpeg_ready(self.ds, first)[2])

    def test_partial_transfer_and_null_manifest_retried(self):
        snapshots = {}
        csv = self.ds/'summary_table.csv'
        original = csv.read_bytes()
        csv.unlink()
        with mock.patch.object(watcher, 'run_jpeg_processing') as run:
            watcher.poll_jpeg_inbox(self.inbox, snapshots, ROOT/'micro', self.dest)
            csv.write_bytes(b'\0'*100)
            watcher.poll_jpeg_inbox(self.inbox, snapshots, ROOT/'micro', self.dest)
            csv.write_bytes(original)
            jpg = self.ds/'tile_0_0.jpg'
            image = jpg.read_bytes()
            jpg.unlink()
            watcher.poll_jpeg_inbox(self.inbox, snapshots, ROOT/'micro', self.dest)
            run.assert_not_called()
            jpg.write_bytes(image)
            watcher.poll_jpeg_inbox(self.inbox, snapshots, ROOT/'micro', self.dest)
            run.assert_not_called()
            watcher.poll_jpeg_inbox(self.inbox, snapshots, ROOT/'micro', self.dest)
            run.assert_called_once()

    def test_plan_counts_checked(self):
        path = self.ds/'scan.json'
        metadata = json.loads(path.read_text())
        metadata['plan'] = {'rows': 10, 'cols': 3}
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, 'plan.rows'):
            watcher.jpeg_ready(self.ds, None)

    def test_acquisition_counts_checked(self):
        path = self.ds/'scan.json'
        metadata = json.loads(path.read_text())
        counts = dict(planned_images=24, images_written=24, tiles_written=6,
                      planned_physical_frames=18, physical_frames=18)
        metadata.update(counts)
        path.write_text(json.dumps(metadata))
        watcher.jpeg_ready(self.ds, None)
        for key in counts:
            path.write_text(json.dumps({**metadata, key:counts[key]+1}))
            with self.assertRaisesRegex(ValueError, key):
                watcher.jpeg_ready(self.ds, None)

    def test_drain_stops_new_jobs(self):
        with mock.patch.object(watcher, 'STOP_REQUESTED', False):
            watcher.request_stop(None, None)
            self.assertTrue(watcher.STOP_REQUESTED)
            with mock.patch.object(watcher, 'run_jpeg_processing') as run:
                watcher.poll_jpeg_inbox(self.inbox, {}, ROOT/'micro', self.dest)
                run.assert_not_called()

    def test_move_errors_return_failure(self):
        origin = self.base/'broken'
        origin.mkdir()
        (origin/'missing_Z0_Gray.dzi').write_text('missing tile directory')
        result = subprocess.run([watcher.sys.executable,str(ROOT/'move_dzi.py'),
                                 '--dzi-origin',str(origin),'--dzi-destination',str(self.dest)],
                                capture_output=True)
        self.assertNotEqual(result.returncode,0)

    def processing_stub(self, command, **kwargs):
        script = Path(command[1]).name
        self.commands.append(command)
        if script == 'stitch_ndtiff.py':
            self.stitched = Path(command[command.index('--out-dir')+1])
            self.stitched.mkdir(parents=True)
        elif script == 'dzi_from_bigtiff.py':
            fake_pyramids(self.stitched, JpegTileDataset(self.ds))
        elif script.startswith('create_'):
            overlays = self.ds/'overlays'
            overlays.mkdir(exist_ok=True)
            name = 'metric-grid.json' if script == 'create_metric_grid.py' else 'stitching-grid.json'
            (overlays/name).write_text('{"items":[{"type":"rect"}]}')
        elif script == 'move_dzi.py':
            # Execute the actual deployment helper against the test staging tree.
            self.real_run(command, **kwargs)

    def test_publication_success_restart_and_dry_run(self):
        self.assertTrue(watcher.run_jpeg_processing(self.ds, ROOT/'micro', self.dest, dry_run=True))
        self.assertFalse((self.ds/watcher.JPEG_STATE).exists())
        self.commands = []
        self.real_run = subprocess.run
        with mock.patch.object(watcher.subprocess, 'run', side_effect=self.processing_stub):
            self.assertTrue(watcher.run_jpeg_processing(self.ds, ROOT/'micro', self.dest))
        state = json.loads((self.ds/watcher.JPEG_STATE).read_text())
        self.assertEqual(state['status'], 'complete')
        self.assertEqual(len(self.commands), 5)
        self.assertIn('auto', self.commands[0])
        self.assertNotIn('--allow-missing-focus-scores', self.commands[0])
        self.assertIn('--no-split-channels', self.commands[1])
        self.assertEqual(self.commands[-1][-2:], ['--folder-name-override', 'sample'])
        self.assertTrue(all(Path(command[1]).is_absolute() for command in self.commands))
        self.assertTrue((self.dest/'sample'/'sample_Z3_rgb.dzi').exists())
        self.assertTrue((self.dest/'sample'/'sample_Z0_Gray.dzi').exists())
        self.assertTrue((self.ds/'overlays'/'metric-grid.json').exists())
        with mock.patch.object(watcher, 'run_jpeg_processing') as run:
            watcher.poll_jpeg_inbox(self.inbox, {}, ROOT/'micro', self.dest)
            run.assert_not_called()

    def test_failure_and_explicit_retry_use_new_attempt(self):
        with mock.patch.object(watcher.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'stitch')):
            self.assertFalse(watcher.run_jpeg_processing(self.ds, ROOT/'micro', self.dest))
        first = json.loads((self.ds/watcher.JPEG_STATE).read_text())
        self.assertEqual(first['status'], 'failed')
        with mock.patch.object(watcher, 'run_jpeg_processing') as run:
            watcher.poll_jpeg_inbox(self.inbox, {}, ROOT/'micro', self.dest)
            run.assert_not_called()
        (self.ds/watcher.JPEG_STATE).unlink()
        self.commands = []
        self.real_run = subprocess.run
        with mock.patch.object(watcher.subprocess, 'run', side_effect=self.processing_stub):
            self.assertTrue(watcher.run_jpeg_processing(self.ds, ROOT/'micro', self.dest))
        second = json.loads((self.ds/watcher.JPEG_STATE).read_text())
        self.assertNotEqual(first['attempt'], second['attempt'])

    def test_failed_deployment_never_marks_complete(self):
        self.commands = []
        self.real_run = subprocess.run
        def fail(command, **kwargs):
            if Path(command[1]).name == 'move_dzi.py':
                raise subprocess.CalledProcessError(1, command)
            self.processing_stub(command, **kwargs)
        with mock.patch.object(watcher.subprocess, 'run', side_effect=fail):
            self.assertFalse(watcher.run_jpeg_processing(self.ds, ROOT/'micro', self.dest))
        self.assertFalse((self.dest/'sample').exists())
        self.assertEqual(json.loads((self.ds/watcher.JPEG_STATE).read_text())['status'], 'failed')

    def test_existing_destination_not_overwritten(self):
        (self.dest/'sample').mkdir(parents=True)
        (self.dest/'sample'/'unrelated').write_text('keep')
        with mock.patch.object(watcher.subprocess, 'run') as run:
            self.assertFalse(watcher.run_jpeg_processing(self.ds, ROOT/'micro', self.dest))
            run.assert_not_called()
        self.assertEqual((self.dest/'sample'/'unrelated').read_text(), 'keep')

    def test_corrupt_image_fails_processing_not_readiness(self):
        (self.ds/'tile_0_0.jpg').write_bytes(b'corrupt')
        watcher.jpeg_ready(self.ds, None)
        with mock.patch.object(watcher.subprocess, 'run') as run:
            self.assertFalse(watcher.run_jpeg_processing(self.ds, ROOT/'micro', self.dest))
            run.assert_not_called()

    def test_incomplete_pyramid_rejected(self):
        ds = JpegTileDataset(self.ds)
        folder = self.base/'pyramid'
        fake_pyramids(folder, ds)
        expected = [p.name for p in folder.glob('*.dzi')]
        watcher.validate_publication(folder, expected, ds.canvas_size, b'')
        next(folder.rglob('*.jpg')).unlink()
        with self.assertRaisesRegex(ValueError, 'Missing/empty'):
            watcher.validate_publication(folder, expected, ds.canvas_size, b'')
