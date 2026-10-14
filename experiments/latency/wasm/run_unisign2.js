const { chromium } = require('playwright'); const http = require('http'); const fs = require('fs'); const path = require('path');
const root = __dirname; const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html' };
const srv = http.createServer((q, r) => { const f = path.join(root, decodeURIComponent(q.url.split('?')[0])); if (!fs.existsSync(f)) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream', 'Content-Length': fs.statSync(f).size }); fs.createReadStream(f).pipe(r); });
srv.listen(8767, async () => {
  const [warm, runs] = (process.argv[2] || '3,10').split(',').map(Number);
  const browser = await chromium.launch(); const page = await browser.newPage(); const msgs = [];
  page.on('console', m => msgs.push(m.text().slice(0, 200))); page.on('pageerror', e => msgs.push('pageerror: ' + e.message.slice(0, 200))); page.on('crash', () => msgs.push('PAGE CRASHED'));
  await page.goto('http://localhost:8767/bench_unisign2.html');
  let res; try { res = await page.evaluate(([w, r]) => window.run(w, r), [warm, runs]); } catch (e) { res = { error: 'evaluate failed: ' + e.message.slice(0, 300) }; }
  const out = { browser: 'Chromium ' + browser.version() + ' (headless)', ort_web: JSON.parse(fs.readFileSync(path.join(root, 'node_modules/onnxruntime-web/package.json'))).version, threads: 1, simd: true, warmup: warm, runs, result: res, console: msgs.slice(0, 15) };
  console.log(JSON.stringify(out, null, 1)); fs.writeFileSync(path.join(root, 'wasm_unisign2.json'), JSON.stringify(out, null, 1)); await browser.close(); srv.close();
});
