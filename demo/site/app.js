// PocketSign browser demo. Everything runs client-side: keypoints -> frame filters -> ONNX Runtime Web.
"use strict";

const NK = 96;                       // keypoints per frame
const HAND_T = 0.25, ZERO_T = 0.75, MOV_T = 0.0005, MAX_T = 300;  // as in the evaluation code (parameters.py)
const TIMED_RUNS = 20;
const SECTION_COLOR = { pose: "#8a94a6", face: "#b9a3d6", leftHand: "#3b82c4", rightHand: "#d9822b" };
const REGIONS = [["Right hand", "rightHand"], ["Left hand", "leftHand"], ["Face", "face"], ["Body", "pose"]];

const $ = (id) => document.getElementById(id);
const state = { skeleton: null, corpora: [], corpus: null, session: null, clip: null, frame: 0, playing: true,
                gate: null, last: 0 };

ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

// ---------- preprocessing: same steps and order as SignertDataset (hands, zeros, motion), then centre ----------
function preprocess(clip, meta) {
  // clip: array of frames, each a Float32Array(192) = x0, y0, x1, y1, ...
  const mag = (f, idx) => { let s = 0; for (const k of idx) s += Math.abs(f[2 * k]) + Math.abs(f[2 * k + 1]); return s / (2 * idx.length); };
  let x = clip;
  let keep = x.filter((f) => mag(f, meta.left_hand) > HAND_T || mag(f, meta.right_hand) > HAND_T);
  x = keep.length >= 2 ? keep : x.slice(0, 2);
  keep = x.filter((f) => { let z = 0; for (let k = 0; k < NK; k++) if (f[2 * k] <= 0 && f[2 * k + 1] <= 0) z++; return z / NK < ZERO_T; });
  x = keep.length >= 1 ? keep : x.slice(0, 2);
  if (x.length >= 2) {
    keep = [];
    for (let t = 1; t < x.length; t++) {
      let m = 0;
      for (let k = 0; k < NK; k++) m += Math.hypot(x[t][2 * k] - x[t - 1][2 * k], x[t][2 * k + 1] - x[t - 1][2 * k + 1]);
      if (m / NK > MOV_T) keep.push(x[t]);
    }
    x = keep.length >= 2 ? keep : x.slice(0, 2);
  }
  x = x.slice(0, MAX_T);
  const out = new Float32Array(x.length * 2 * NK);
  x.forEach((f, t) => { for (let j = 0; j < 2 * NK; j++) out[t * 2 * NK + j] = f[j] - 0.5; });
  return { data: out, T: x.length };
}

async function recognise(clip) {
  const { data, T } = preprocess(clip, state.corpus.meta);
  const feeds = { x: new ort.Tensor("float32", data, [1, T, 2 * NK]) };
  const out = await state.session.run(feeds);
  const times = [];
  for (let i = 0; i < TIMED_RUNS; i++) {
    const t0 = performance.now(); await state.session.run(feeds); times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const logits = out.logits.data, mx = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
  const probs = e.map((v) => v / s);
  const order = probs.map((p, i) => [i, p]).sort((a, b) => b[1] - a[1]);
  const g = out.gate.data, gate = new Float32Array(NK);
  for (let k = 0; k < NK; k++) gate[k] = (g[2 * k] + g[2 * k + 1]) / 2;
  return { top5: order.slice(0, 5), gate, T, ms: times[Math.floor(TIMED_RUNS / 2)] };
}

// ---------- loading ----------
async function loadCorpus(id) {
  const meta = await (await fetch(`data/${id}/clips.json`)).json();
  const buf = new Float32Array(await (await fetch(`data/${id}/clips.bin`)).arrayBuffer());
  const clips = meta.clips.map((c) => {
    const frames = [];
    for (let t = 0; t < c.frames; t++) frames.push(buf.subarray(c.offset + t * 2 * NK, c.offset + (t + 1) * 2 * NK));
    return { ...c, data: frames };
  });
  const session = await ort.InferenceSession.create(meta.model, { executionProviders: ["wasm"] });
  return { meta, clips, session };
}

async function selectCorpus(id) {
  $("status").textContent = "Loading the model…";
  $("clips").innerHTML = "";
  const c = await loadCorpus(id);
  state.corpus = c; state.session = c.session;
  $("corpus-note").innerHTML = `${esc(c.meta.note)} Model test accuracy (top-1, all ${c.meta.n_test} test clips):
    <b>${c.meta.test_top1.toFixed(2)}%</b>.`;
  c.clips.forEach((clip, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "clip"; b.setAttribute("role", "listitem");
    b.textContent = clip.label; b.title = `${clip.frames} frames`;
    b.onclick = () => selectClip(i);
    $("clips").appendChild(b);
  });
  await selectClip(0);
}

async function selectClip(i) {
  [...$("clips").children].forEach((b, j) => b.classList.toggle("active", j === i));
  showClip({ ...state.corpus.clips[i], index: i });
}

async function showClip(clip) {
  state.clip = clip; state.frame = 0; state.gate = null;
  state.view = viewBox(clip.data, state.corpus.meta.aspect);
  $("scrub").max = clip.data.length - 1;
  $("status").textContent = "Recognising…";
  $("top5").innerHTML = ""; $("stats").innerHTML = ""; $("regions").innerHTML = "";
  $("truth").innerHTML = clip.label ? `True sign: <b>${esc(clip.label)}</b>` : "Your clip (no label)";
  const r = await recognise(clip.data);
  if (state.clip !== clip) return;  // another clip was picked meanwhile
  state.gate = r.gate;
  const classes = state.corpus.meta.classes;
  const correct = clip.label && classes[r.top5[0][0]] === clip.label;
  $("status").innerHTML = clip.label
    ? (correct ? `<span class="ok">✓ Recognised correctly</span>` : `<span class="bad">✗ Not the top prediction</span>`)
    : "Done";
  $("top5").innerHTML = r.top5.map(([c, p]) => `<li class="${classes[c] === clip.label ? "hit" : ""}">
      <span class="gloss">${esc(classes[c])}</span><span class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></span>
      <span class="mono">${(p * 100).toFixed(1)}%</span></li>`).join("");
  $("stats").innerHTML = `<dt>Inference time</dt><dd class="mono">${r.ms.toFixed(2)} ms</dd>
    <dt>Frames used</dt><dd class="mono">${r.T} of ${clip.data.length}</dd>
    <dt>Model</dt><dd>0.62M parameters, ${state.corpus.meta.classes.length} signs</dd>`;
  const sec = state.skeleton.sections;
  const means = REGIONS.map(([name, s]) => {
    let sum = 0, n = 0; sec.forEach((x, k) => { if (x === s) { sum += r.gate[k]; n++; } }); return [name, s, sum / n];
  });
  $("regions").innerHTML = means.map(([name, s, v]) => `<div class="region"><span>${name}</span>
      <span class="bar"><span style="width:${(v * 100).toFixed(1)}%;background:${SECTION_COLOR[s]}"></span></span>
      <span class="mono">${v.toFixed(2)}</span></div>`).join("");
  return r;
}

// ---------- drawing ----------
function viewBox(frames, aspect) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const f of frames) for (let k = 0; k < NK; k++) {
    const x = f[2 * k] * aspect, y = f[2 * k + 1];
    if (f[2 * k] <= 0 && f[2 * k + 1] <= 0) continue;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (!isFinite(x0)) { x0 = 0; y0 = 0; x1 = aspect; y1 = 1; }
  const pad = 0.06 * Math.max(x1 - x0, y1 - y0);
  return { x0: x0 - pad, y0: y0 - pad, w: x1 - x0 + 2 * pad, h: y1 - y0 + 2 * pad, aspect };
}

function gateColor(v, lo, hi) {  // light grey -> deep orange
  const t = hi > lo ? (v - lo) / (hi - lo) : 0.5;
  const a = [222, 226, 232], b = [196, 62, 0];
  return `rgb(${a.map((c, i) => Math.round(c + t * (b[i] - c))).join(",")})`;
}

function draw() {
  const cv = $("canvas"), ctx = cv.getContext("2d");
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const clip = state.clip; if (!clip) return;
  const f = clip.data[state.frame], v = state.view;
  const s = Math.min(W / v.w, H / v.h), ox = (W - v.w * s) / 2, oy = (H - v.h * s) / 2;
  const P = (k) => [ox + (f[2 * k] * v.aspect - v.x0) * s, oy + (f[2 * k + 1] - v.y0) * s];
  const ok = (k) => !(f[2 * k] <= 0 && f[2 * k + 1] <= 0);
  const sec = state.skeleton.sections, useGate = $("show-gate").checked && state.gate;
  let lo = Infinity, hi = -Infinity;
  if (useGate) for (const g of state.gate) { lo = Math.min(lo, g); hi = Math.max(hi, g); }

  ctx.lineWidth = 2; ctx.lineCap = "round";
  for (const [a, b] of state.skeleton.edges) {
    if (!ok(a) || !ok(b)) continue;
    ctx.strokeStyle = useGate ? "#cfd5dd" : SECTION_COLOR[sec[a]] + "99";
    const [xa, ya] = P(a), [xb, yb] = P(b);
    ctx.beginPath(); ctx.moveTo(xa, ya); ctx.lineTo(xb, yb); ctx.stroke();
  }
  const order = [...Array(NK).keys()];
  if (useGate) order.sort((a, b) => state.gate[a] - state.gate[b]);  // strongest drawn last, on top
  for (const k of order) {
    if (!ok(k)) continue;
    const [x, y] = P(k);
    let r = sec[k] === "face" ? 2.2 : 3.2, col = SECTION_COLOR[sec[k]];
    if (useGate) { const t = hi > lo ? (state.gate[k] - lo) / (hi - lo) : 0.5; r = 2 + 4.5 * t; col = gateColor(state.gate[k], lo, hi); }
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
  }
  $("scrub").value = state.frame;
  $("frame-label").textContent = `${state.frame + 1} / ${clip.data.length}`;
}

function loop(ts) {
  if (state.clip && state.playing && ts - state.last > 1000 / 25) {
    state.frame = (state.frame + 1) % state.clip.data.length; state.last = ts;
  }
  draw();
  requestAnimationFrame(loop);
}

// ---------- upload / example ----------
function clipToJSON(clip) {
  return JSON.stringify({ label: clip.label, frames: clip.data.map((f) => Array.from({ length: NK }, (_, k) =>
    [+f[2 * k].toFixed(6), +f[2 * k + 1].toFixed(6)])) });
}

async function onUpload(file) {
  try {
    const j = JSON.parse(await file.text());
    const frames = j.frames.map((fr) => {
      if (fr.length !== NK) throw new Error(`each frame needs ${NK} keypoints, got ${fr.length}`);
      const a = new Float32Array(2 * NK); fr.forEach(([x, y], k) => { a[2 * k] = x; a[2 * k + 1] = y; }); return a;
    });
    if (!frames.length) throw new Error("no frames");
    [...$("clips").children].forEach((b) => b.classList.remove("active"));
    await showClip({ label: j.label || "", data: frames, frames: frames.length });
  } catch (e) { $("status").textContent = `Could not read that file: ${e.message}`; }
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ---------- self-test (?selftest): every sample clip against the PyTorch reference stored at build time ----------
async function selftest() {
  const report = { ok: true, corpora: {} };
  for (const { corpus } of state.corpora) {
    const c = await loadCorpus(corpus); state.corpus = c; state.session = c.session;
    let agree = 0, maxdp = 0; const ms = [];
    for (const clip of c.clips) {
      const r = await recognise(clip.data);
      agree += r.top5[0][0] === clip.ref_top5[0][0];
      maxdp = Math.max(maxdp, Math.abs(r.top5[0][1] - clip.ref_top5[0][1])); ms.push(r.ms);
    }
    ms.sort((a, b) => a - b);
    report.corpora[corpus] = { clips: c.clips.length, top1_agree: agree, max_prob_diff: +maxdp.toFixed(5),
                               median_ms: +ms[Math.floor(ms.length / 2)].toFixed(3) };
    report.ok = report.ok && agree === c.clips.length && maxdp < 1e-3;
  }
  $("selftest").hidden = false; $("selftest").textContent = "SELFTEST " + JSON.stringify(report);
}

// ---------- start ----------
async function main() {
  state.skeleton = await (await fetch("data/skeleton.json")).json();
  state.corpora = await (await fetch("data/corpora.json")).json();
  if (new URLSearchParams(location.search).has("selftest")) return selftest();
  $("corpus").innerHTML = state.corpora.map((c) => `<option value="${c.corpus}">${esc(c.name)}</option>`).join("");
  $("model-links").innerHTML = state.corpora.map((c) =>
    `<a href="models/pocketsign_${c.corpus}.onnx" download>${esc(c.name)}</a>`).join(", ");
  $("corpus").onchange = (e) => selectCorpus(e.target.value);
  $("play").onclick = () => { state.playing = !state.playing; $("play").textContent = state.playing ? "Pause" : "Play"; };
  $("scrub").oninput = (e) => { state.playing = false; $("play").textContent = "Play"; state.frame = +e.target.value; };
  $("show-gate").onchange = draw;
  $("file").onchange = (e) => e.target.files[0] && onUpload(e.target.files[0]);
  $("example-link").onclick = (e) => {
    e.preventDefault(); if (!state.clip) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([clipToJSON(state.clip)], { type: "application/json" }));
    a.download = `${state.corpus.meta.corpus}_${state.clip.label || "clip"}.json`; a.click();
  };
  requestAnimationFrame(loop);
  await selectCorpus(state.corpora[0].corpus);
}
main().catch((e) => { $("status").textContent = `Error: ${e.message}`; console.error(e); });
