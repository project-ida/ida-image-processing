import contextlib
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

from micro.jpeg_tile_dataset import JpegTileDataset
from micro import watch_and_process_ndtiff as watcher
from test_jpeg_tile_dataset import make_fixture

try:
    import pyvips
    pyvips.cache_set_max(0)
except (ImportError, OSError):
    pyvips = None

ROOT = Path(__file__).resolve().parents[1]


class JpegModeMetadataTests(unittest.TestCase):
    def test_header_collection_does_not_decode_pixels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = make_fixture(Path(temp)/'scan',3)
            ds = JpegTileDataset(root,validate_images=False)
            with mock.patch('micro.jpeg_tile_dataset.np.array',side_effect=AssertionError('pixel decode')):
                ds.validate_image_headers()
            self.assertEqual([ds.layer_channel(z) for z in ds.layers],['gray']*3+['rgb'])

    def test_collect_modes_and_explicit_physical_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = make_fixture(Path(temp)/'scan', 7)
            ds = JpegTileDataset(root)
            self.assertEqual([ds.layer_channel(z) for z in ds.layers], ['gray']*7+['rgb'])
            frame = pd.read_csv(root/'summary_table.csv')
            frame = frame[frame.Z_layer < 7].copy()
            frame.Index = frame.PosIndex*7+frame.Z_layer
            frame.to_csv(root/'summary_table.csv', index=False)
            # Missing derived rows without an explicit declaration remain invalid.
            with self.assertRaises(ValueError):
                JpegTileDataset(root)
            meta = json.loads((root/'scan.json').read_text())
            meta.update(exported_z_layers=list(range(7)), row_count=len(frame))
            (root/'scan.json').write_text(json.dumps(meta))
            self.assertEqual(JpegTileDataset(root).layers, list(range(7)))


@unittest.skipIf(pyvips is None, 'pyvips/libvips unavailable')
class JpegChannelPipelineTests(unittest.TestCase):
    def run_command(self, command):
        result = subprocess.run([sys.executable, *map(str,command)], capture_output=True,
                                encoding='utf-8', env={**os.environ, 'PYTHONIOENCODING':'utf-8'})
        self.assertEqual(result.returncode, 0, result.stdout+'\n'+result.stderr)

    def check_pipeline(self, root, channel, backend='disk'):
        ds = JpegTileDataset(root)
        self.run_command([ROOT/'micro/stitch_ndtiff.py', root, '--channel',channel,
                          '--scale','1.0','--stitch-backend',backend])
        expected_names = set()
        for z in ds.layers:
            mode = ds.layer_channel(z) if channel == 'auto' else channel
            bands = 1 if mode == 'gray' else 3
            expected_names.add(f'{root.name}_Z{z}_{"Gray" if bands == 1 else "rgb"}.dzi')
            im = pyvips.Image.tiffload(str(root/'stitched'/f'{root.name}_Z{z}.tif'))
            self.assertEqual((im.width, im.height, im.bands, im.format), (160,112,bands,'uchar'))
            actual = np.frombuffer(im.write_to_memory(), dtype=np.uint8).reshape(112,160,bands)
            expected = np.full_like(actual,255)
            for pos in range(6):
                tile = ds.read_image(position=pos,z=z)
                if bands == 1 and tile.ndim == 3:
                    tile = np.array(Image.fromarray(tile).convert('L'))
                if tile.ndim == 2:
                    tile = tile[...,None]
                row,col = divmod(pos,3)
                expected[row*48:row*48+64,col*48:col*48+64] = tile
            np.testing.assert_array_equal(actual,expected)
            del im
        gc.collect()
        command = [ROOT/'dzi_from_bigtiff.py',root/'stitched','--suffix','jpg','--jpeg-q','100',
                   '--norm','fixed','--lo','0','--hi','255','--full-color','--no-split-channels']
        self.run_command(command)
        self.run_command(command)  # A skipped RGB output must not create Gray too.
        self.assertEqual({p.name for p in (root/'stitched').glob('*.dzi')},expected_names)
        watcher.validate_publication(root/'stitched',expected_names,ds.canvas_size,b'')

    def test_auto_gray_all_layer_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            for n in (1,3,5,7):
                with self.subTest(n=n):
                    root = make_fixture(Path(temp)/f'gray_{n}',n)
                    for path in root.glob('*.jpg'):
                        with Image.open(path) as im:
                            gray = im.convert('L')
                        gray.save(path,quality=100)
                    self.check_pipeline(root,'auto')

    def test_color_mixed_and_explicit_modes(self):
        with tempfile.TemporaryDirectory() as temp:
            for channel, backend in (('auto','disk'),('gray','disk'),('rgb','disk'),('auto','memory')):
                with self.subTest(channel=channel,backend=backend):
                    root = make_fixture(Path(temp)/f'{channel}_{backend}',3)
                    # A later RGB tile in a physical layer must change that entire layer.
                    Image.new('RGB',(64,64),(210,40,70)).save(root/'tile_5_0.jpg',quality=100)
                    self.check_pipeline(root,channel,backend)

    def test_real_watcher_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = make_fixture(Path(temp)/'incoming'/'mixed',3)
            destination = Path(temp)/'viewer'/'data'
            with mock.patch.object(watcher,'WRITE_MASTER_LOG',False), contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(watcher.run_jpeg_processing(root,ROOT/'micro',destination),
                                (root/watcher.LOG_NAME).read_text(encoding='utf-8'))
            self.assertEqual(len(list((destination/'mixed').glob('*.dzi'))),4)
            grid = json.loads((destination/'mixed'/'overlays'/'stitching-grid.json').read_text())
            self.assertEqual(len(grid['items']),6)
            self.assertEqual(json.loads((root/watcher.JPEG_STATE).read_text())['status'],'complete')

    def test_legacy_composition_format_unchanged(self):
        from micro import stitch_ndtiff as stitch
        class Legacy:
            axes = {'time':[0], 'channel':[0]}
            def has_image(self,**coords): return True
            def read_image(self,**coords): return np.full((2,2,3),[10,20,30],dtype=np.uint8)
        ds = Legacy()
        np.testing.assert_array_equal(stitch.load_tile_pos_z_safe(ds,0,0,True,1),np.full((2,2),20))
        with tempfile.TemporaryDirectory() as temp:
            rows = pd.DataFrame([dict(PosIndex=0,X_rel_um=0,Y_rel_um=0,TileWidth_um=2,TileHeight_um=2)])
            pyvips.cache_set_max(0)
            image, bad = stitch.compose_disk_backed(ds,rows,0,1,2,2,'uchar',True,1,1,1,255,[255]*3,Path(temp)/'canvas.raw')
            self.assertEqual((image.format,bad),('float',0))
            self.assertEqual(image.getpoint(0,0),[20])
            del image
            gc.collect()
