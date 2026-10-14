const { chromium } = require('playwright'); const http = require('http'); const fs = require('fs'); const path = require('path');
const root = __dirname; const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.onnx': 'application/octet-stream' };
const srv = http.createServer((q, r) => { const f = path.join(root, decodeURIComponent(q.url.split('?')[0])); if (!fs.existsSync(f)) { r.writeHead(404); return r.end(); } r.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r); });
srv.listen(8765, async () => {
  const browser = await chromium.launch(); const page = await browser.newPage(); await page.goto('http://localhost:8765/bench.html');
  const out = { browser: 'Chromium ' + browser.version() + ' (headless)', ort_web: JSON.parse(fs.readFileSync(path.join(root, 'node_modules/onnxruntime-web/package.json'))).version, threads: 1, simd: true, warmup: 30, runs: 300, models: {} };
  for (const [name, T] of [['Encoder_only', 55], ['PocketSign', 55], ['GCN-BERT', 50], ['SiLT', 55], ['SPOTER', 55], ['Pose-TGCN', 50]]) {
    out.models[name] = await page.evaluate(([n, t]) => window.bench(n, t, 30, 300), [name, T]); console.log(name, out.models[name].p50.toFixed(2), 'ms');
  }
  fs.writeFileSync(path.join(root, 'wasm_v7.json'), JSON.stringify(out, null, 1)); await browser.close(); srv.close();
});
