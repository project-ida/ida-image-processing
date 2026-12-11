"""Optional checks against an unchanged viewer checkout (no vendored viewer code).

Set IDA_VIEWER_ROOT, PHP_BIN and NODE_BIN as needed; requires PHP and Node.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

VIEWER = os.environ.get('IDA_VIEWER_ROOT')
PHP = os.environ.get('PHP_BIN') or shutil.which('php')
NODE = os.environ.get('NODE_BIN') or shutil.which('node')


@unittest.skipUnless(VIEWER and PHP and NODE, 'Set IDA_VIEWER_ROOT and install PHP/Node for viewer checks')
class SurfaceViewerCompatibilityTests(unittest.TestCase):
    def test_mixed_layer_discovery_and_discrete_client_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # Execute the real endpoint, unmodified, against controlled filenames.
            shutil.copy2(Path(VIEWER)/'list-datasets.php', root/'list-datasets.php')
            dataset = root/'data'/'mixed'
            dataset.mkdir(parents=True)
            names = [f'mixed_Z{z}_{"rgb" if z == 7 else "Gray"}.dzi' for z in range(8)]
            for name in reversed(names):
                (dataset/name).write_text('discovery fixture')
            result = subprocess.run([PHP,str(root/'list-datasets.php')],capture_output=True,text=True,check=True)
            listing = json.loads(result.stdout)
            self.assertEqual(len(listing['datasets']),1)
            layers = listing['datasets'][0]['layers']
            self.assertEqual([layer['z'] for layer in layers],list(range(8)))
            self.assertEqual([layer['tileSource'] for layer in layers],names)
            manifest = root/'listing.json'
            manifest.write_text(json.dumps(listing))
            # Run the actual client functions in Node with only the rendering surface mocked.
            harness = root/'check.cjs'
            harness.write_text(r'''
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const source = fs.readFileSync(process.argv[2], 'utf8');
const functions = ['getLayersForDataset', 'loadTiledLayer', 'loadDatasetLayers', 'initZUI'];
const context = {console, viewer:{forceRedraw(){}}, alert(message){throw Error(message)}};
vm.createContext(context);
for (const name of functions) {
  let start = source.indexOf(`function ${name}(`);
  if (source.slice(start-6,start) === 'async ') start -= 6;
  const end = source.indexOf('\n}',start)+2;
  vm.runInContext(source.slice(start,end),context);
}
const dataset = JSON.parse(fs.readFileSync(process.argv[3],'utf8')).datasets[0];
const requests = [];
const viewer = { addTiledImage(options) {
  requests.push(options.tileSource);
  options.success({item:{setPreload(){}, setOpacity(v){this.opacity=v}}});
}};
(async () => {
  const layers = context.getLayersForDataset(dataset, dataset.id);
  const items = await context.loadDatasetLayers(viewer,'data/mixed/',layers,i=>i===0?1:0);
  assert.deepStrictEqual(requests, dataset.layers.map(l=>'data/mixed/'+l.tileSource));
  const events = {};
  const slider = {addEventListener(name,fn){events[name]=fn}};
  const mode = {value:'discrete',addEventListener(){}};
  const label = {}, info = {};
  context.initZUI({layers,items,zSlider:slider,zLabel:label,zInfo:info,zMode:mode});
  assert.strictEqual(slider.max,'7');
  for (let z=0; z<8; z++) {
    slider.value=String(z); events.input();
    items.forEach((item,i)=>assert.strictEqual(item.opacity,i===z?1:0));
    assert.strictEqual(label.textContent,`Z = ${z}`);
  }
  console.log('Mixed Gray/RGB endpoint and all eight discrete selections passed');
})().catch(error=>{console.error(error);process.exit(1)});
''',encoding='utf-8')
            result = subprocess.run([NODE,str(harness),str(Path(VIEWER)/'app-new.js'),str(manifest)],
                                    capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
