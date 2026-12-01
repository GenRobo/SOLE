// The simulator thread: MuJoCo (WASM), the head sensors and the policy (onnxruntime-web), paced to real time when the
// device keeps up. The SOLE-encoder runs in a second worker (perc_worker.js). The page only draws what this posts.
//
// The world: every terrain of the paper's sim-to-sim world on one heightfield (tools/export_world.py), one per difficulty.
// In:  init {base, ortBase, mjBase, gpu} | level {level} | teleport {tile} | respawn | cmd {vx, yawRate} | push | pause | show
// Out: ready {world, bodies, meta} | terrain {h, nx, ny, hscale, unit, level} | frame {..., tile} | map | status | error

import loadMujoco from '../../vendor/mujoco/mujoco.js';
import * as ort from '../../vendor/ort/ort.wasm.bundle.min.mjs';
import { Bundle, quatToMat, heading } from './runtime.js';
import { SoleSim } from './sim.js';
import { Escalator } from './escalator.js';
import { fetchBytes, fetchGz, gunzipMaybe, buffer } from './fetch.js';

const S_HEADING = 1; // the affordance channel for a sole along the robot's heading (meta map.s_yaws[1] = 0)
const EDGE = 0.6; // [m] this close to the world's edge the robot is put back on its terrain
const FALL_WAIT = 1.2; // [s] a fall stays on screen this long before the respawn

let sim = null, mj = null, world = null, base = null, scanWorker = null, level = 5, tile = 0, levelBusy = null;
let movers = []; // the moving terrain (world.escalator, world.walkway) whose step bodies the model has
let paused = false, running = false, epoch = 0, push = null, showLidar = false;
let wall0 = 0, sim0 = 0, fellAt = -1, speedWin = [];
// the encoder: one worker (several threads where the page is cross-origin isolated) or two as a pipeline
const enc = { mode: 'full', ms: {}, backends: {} };
const pending = new Map();
let nextId = 1;

const post = (msg, transfer) => self.postMessage(msg, transfer || []);

function perceive(job) {
  const id = nextId++;
  const myEpoch = epoch;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, epoch: myEpoch, job });
    scanWorker.postMessage({ type: 'scan', id, job });
  });
}

const smooth = (role, ms) => { enc.ms[role] = enc.ms[role] === undefined ? ms : 0.85 * enc.ms[role] + 0.15 * ms; };

function onPerc(ev) {
  const m = ev.data;
  if (m.type === 'error') { post({ type: 'error', message: `encoder: ${m.message}` }); return; }
  if (m.type === 'backend') { enc.backends[m.role] = m.name; post({ type: 'status', event: 'backend', name: m.name, note: m.note }); return; }
  if (m.type === 'timing') { smooth(m.role, m.ms); return; }
  if (m.type !== 'map') return;
  smooth(enc.mode === 'full' ? 'full' : 'dec', m.ms);
  const p = pending.get(m.id);
  if (!p) return;
  pending.delete(m.id);
  p.resolve({ mu: m.mu, S: m.S, sig: m.sig });
}

// the encoder's time per sweep (its latency) and a line for the page
function encStats() {
  const b = [...new Set(Object.values(enc.backends))].join(' and ') || 'CPU (WebAssembly)';
  if (enc.mode === 'full') return { ms: enc.ms.full || 0, text: `${(enc.ms.full || 0).toFixed(0)} ms per sweep, ${b}` };
  const a = enc.ms.mem || 0, d = enc.ms.dec || 0;
  return { ms: a + d, text: `${a.toFixed(0)} + ${d.toFixed(0)} ms per sweep, pipelined in two threads, ${b}` };
}

function startEncoder(msg) {
  const make = () => {
    const w = new Worker(new URL('./perc_worker.js', import.meta.url), { type: 'module' });
    w.onmessage = onPerc;
    return w;
  };
  const ready = (w) => new Promise((resolve, reject) => {
    const h = (ev) => {
      if (ev.data.type === 'ready') { w.removeEventListener('message', h); resolve(); }
      if (ev.data.type === 'error') reject(new Error(ev.data.message));
    };
    w.addEventListener('message', h);
  });
  const common = { type: 'init', base, ortBase: msg.ortBase, gpu: msg.gpu };
  if (self.crossOriginIsolated && msg.encoder !== 'pipeline') {
    enc.mode = 'full';
    scanWorker = make();
    const r = ready(scanWorker);
    scanWorker.postMessage({ ...common, role: 'full' });
    return r;
  }
  enc.mode = 'pipeline';
  const mem = make(), dec = make(), ch = new MessageChannel();
  const r = Promise.all([ready(mem), ready(dec)]);
  mem.postMessage({ ...common, role: 'mem', port: ch.port1 }, [ch.port1]);
  dec.postMessage({ ...common, role: 'dec', port: ch.port2 }, [ch.port2]);
  scanWorker = mem;
  return r;
}

async function init(msg) {
  base = msg.base;
  const wasm = await fetchGz(new URL('mujoco.wasm', msg.mjBase).href, (f) => post({ type: 'progress', frac: 0.05 + 0.3 * f, label: 'Loading MuJoCo (WebAssembly)' }));
  mj = await loadMujoco({ wasmBinary: buffer(wasm) });
  post({ type: 'progress', frac: 0.4, label: 'Loading SOLE' });
  const percReady = startEncoder(msg);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmBinary = buffer(await fetchGz(new URL('ort-wasm-simd-threaded.wasm', msg.ortBase).href,
    (f) => post({ type: 'progress', frac: 0.4 + 0.25 * f, label: 'Loading SOLE' })));
  const J = async (f) => (await fetch(new URL(f, base))).json();
  const [meta, model, pj, xmlBytes, polBytes, pat] = await Promise.all([
    J('meta.json'), J('model.json'), J('mid360.json'), fetchBytes(new URL('robot_world.xml', base).href),
    fetchBytes(new URL('policy.onnx', base).href), fetchBytes(new URL('mid360.bin', base).href)]);
  world = await J('world/world.json');
  const pol = await ort.InferenceSession.create(polBytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  const bundle = new Bundle(ort, meta, pol, null);
  const pq = new Uint16Array(buffer(pat));
  const az = new Float64Array(pj.n), el = new Float64Array(pj.n);
  for (let i = 0; i < pj.n; i++) {
    az[i] = pj.lo[0] + pq[2 * i] * (pj.hi[0] - pj.lo[0]) / 65535;
    el[i] = pj.lo[1] + pq[2 * i + 1] * (pj.hi[1] - pj.lo[1]) / 65535;
  }
  await percReady;
  post({ type: 'progress', frac: 0.9, label: 'Building the scene' });
  sim = new SoleSim(mj, { xml: new TextDecoder().decode(xmlBytes), model, meta, pattern: { az, el } }, bundle, perceive);
  if (msg.mapLatency) sim.mapLatency = msg.mapLatency; // else as trained: 2 to 8 control steps
  movers = (world.movers || ['escalator', 'walkway']).filter((k) => world[k]).map((k) => new Escalator(world[k], k)).filter((e) => e.bind(mj, sim.m));
  const bodies = [];
  for (let b = 0; b < sim.m.nbody; b++) bodies.push(mj.mj_id2name(sim.m, mj.mjtObj.mjOBJ_BODY.value, b));
  post({ type: 'ready', world, bodies, meta: { map: meta.map, grid: meta.grid, nominal: meta.nominal_pelvis, cmd: meta.cmd } });
}

// terrains the policy crosses at this level (each level's world packs only these: tools/export_world.py)
const shown = (t, lv = level) => !t.levels || t.levels.includes(lv);
// a terrain's place in this level's world: {x0, y0} its first cell, its centre [m]
const at = (t, lv = level) => t.at[String(lv)];

// the terrain under (x, y): its index in world.tiles, or -1 on the ground between and around them
function tileAt(x, y) {
  const W = world, h = W.hscale;
  const ix = (x + (W.nx - 1) * h / 2) / h, iy = (y + (W.ny - 1) * h / 2) / h;
  return W.tiles.findIndex((t) => { if (!shown(t)) return false; const a = at(t); return ix >= a.x0 && ix < a.x0 + W.tile * (t.w || 1) && iy >= a.y0 && iy < a.y0 + W.tile; });
}

async function setLevel(lv, to = tile) {
  const raw = await gunzipMaybe(await fetchBytes(new URL(`world/world_L${lv}.bin.gz`, base).href));
  const h = new Int16Array(buffer(raw));
  epoch++;
  level = lv;
  if (!world.tiles[to] || !shown(world.tiles[to])) to = Math.max(0, world.tiles.findIndex((t) => shown(t)));
  sim.setTerrain(h, world.unit);
  for (const e of movers) e.setLevel(world, lv, sim.m, sim.terrain, sim.zoff);
  post({ type: 'terrain', h: Int16Array.from(h), nx: world.nx, ny: world.ny, hscale: world.hscale, unit: world.unit, level });
  respawn(to);
}

// the robot standing at a terrain's centre, facing +x (along its row of terrains)
function respawn(to = tile) {
  epoch++;
  for (const [id, p] of pending) if (p.epoch < epoch) pending.delete(id);
  tile = Math.min(Math.max(to, 0), world.tiles.length - 1);
  const cmd = sim.cmd ? { ...sim.cmd } : { vx: 0, yawRate: 0 };
  sim.reset(at(world.tiles[tile]).center, 0, Math.floor(Math.random() * sim.lidar.n));
  if (movers.length) { for (const e of movers) { e.release(); e.drive(sim.d); } mj.mj_forward(sim.m, sim.d); for (const e of movers) e.raster(sim.terrain, sim.d.time); }
  sim.cmd = cmd;
  fellAt = -1;
  wall0 = performance.now() / 1000;
  sim0 = 0;
  speedWin = [];
  post({ type: 'status', event: 'respawn', tile });
}

// pushes: a force on one body, applied at the dragged point (torque about the body's centre of mass)
function beforePhysics(m, d) {
  for (const e of movers) e.drive(d);
  const x = d.xfrc_applied;
  x.fill(0);
  if (!push) return;
  const b = push.body, ip = d.xipos;
  const r = [push.point[0] - ip[3 * b], push.point[1] - ip[3 * b + 1], push.point[2] - ip[3 * b + 2]];
  const f = push.force;
  x[6 * b] = f[0]; x[6 * b + 1] = f[1]; x[6 * b + 2] = f[2];
  x[6 * b + 3] = r[1] * f[2] - r[2] * f[1];
  x[6 * b + 4] = r[2] * f[0] - r[0] * f[2];
  x[6 * b + 5] = r[0] * f[1] - r[1] * f[0];
}

function frame() {
  const d = sim.d, nb = sim.m.nbody;
  const pose = new Float32Array(7 * nb);
  for (let b = 0; b < nb; b++) {
    pose[7 * b] = d.xpos[3 * b]; pose[7 * b + 1] = d.xpos[3 * b + 1]; pose[7 * b + 2] = d.xpos[3 * b + 2];
    for (let i = 0; i < 4; i++) pose[7 * b + 3 + i] = d.xquat[4 * b + i];
  }
  const look = Float32Array.from(sim.lookupsWorld().flat());
  const now = performance.now() / 1000;
  speedWin.push([now, sim.t * sim.meta.control_dt]);
  while (speedWin.length > 2 && now - speedWin[0][0] > 2) speedWin.shift();
  const [w0, s0] = speedWin[0];
  const speed = now - w0 > 0.2 ? (sim.t * sim.meta.control_dt - s0) / (now - w0) : 1;
  const ages = sim.ages, age = ages.length ? ages.reduce((x, y) => x + y, 0) / ages.length : 0;
  const es = encStats();
  post({ type: 'frame', pose, look, tile, t: sim.t * sim.meta.control_dt, speed, enc: es.ms, encText: es.text, age, fell: sim.fell,
    cmd: sim.cmd, pelvis: [d.qpos[0], d.qpos[1], d.qpos[2]], time: d.time }, [pose.buffer, look.buffer]);
}

let lastMapT = -1;
function mapOut() {
  const L = sim.lastMap;
  if (!L || L.t === lastMapT || !L.sweep || !L.sweep.truth) return;
  lastMapT = L.t;
  const cx = sim.meta.map.cx, cy = sim.meta.map.cy;
  const S1 = Float32Array.from(L.S.subarray(S_HEADING * cx * cy, (S_HEADING + 1) * cx * cy));
  const mu = Float32Array.from(L.mu);
  const pts = L.sweep.points ? Float32Array.from(L.sweep.points) : new Float32Array(0);
  post({ type: 'map', S: S1, mu, truth: L.sweep.truth, points: pts, t: L.t }, [S1.buffer, mu.buffer, pts.buffer]);
}

// a macrotask turn without setTimeout's 4 ms clamp: the encoder's replies get in between control steps
const turnLoop = () => new Promise((resolve) => { const c = new MessageChannel(); c.port1.onmessage = () => resolve(); c.port2.postMessage(0); });

async function loop() {
  if (running) return;
  running = true;
  try {
    while (!paused && sim) {
      const myEpoch = epoch;
      const now = performance.now() / 1000;
      const behind = (now - wall0) - (sim.t * sim.meta.control_dt - sim0);
      if (behind < 0) { await new Promise((r) => setTimeout(r, Math.max(1, Math.min(20, -behind * 1000)))); continue; }
      // a slow device drops the backlog instead of racing to catch up (the speed readout then shows it)
      if (behind > 0.1) { wall0 = now - (sim.t * sim.meta.control_dt - sim0); }
      for (const e of movers) e.raster(sim.terrain, sim.d.time); // the sensors see the steps where they are now
      const fell = await sim.step(beforePhysics);
      if (myEpoch !== epoch) continue;
      recordSweep();
      if (fell && fellAt < 0) { fellAt = now; post({ type: 'status', event: 'fell' }); }
      frame();
      mapOut();
      const p = sim.d.qpos;
      if (fellAt >= 0 && performance.now() / 1000 - fellAt > FALL_WAIT) respawn();
      else if (fellAt < 0) {
        const E = world.layout[String(level)].extent; // this level's block of terrains and its 2 m border
        if (p[0] < E[0] + EDGE || p[0] > E[1] - EDGE || p[1] < E[2] + EDGE || p[1] > E[3] - EDGE) { post({ type: 'status', event: 'edge' }); respawn(); }
        else { const k = tileAt(p[0], p[1]); if (k >= 0) tile = k; } // falls put it back on the terrain it was on
      }
      await turnLoop();
    }
  } catch (e) {
    post({ type: 'error', message: String(e && e.stack || e) });
  }
  running = false;
}

// remember the true pose at each sweep's end, so the page can draw that map where it was made
let lastSweep = null;
function recordSweep() {
  const j = sim.lastSweep;
  if (!j || j === lastSweep) return;
  lastSweep = j;
  if (!showLidar) { j.points = null; return; }
  // the sweep's LiDAR points in the world (a subsample, for the page)
  const { o, R: Rs } = sim.trueSensor('lidar');
  const n = j.ok.length, keep = [];
  for (let k = 0; k < n; k += 4) {
    if (!j.ok[k]) continue;
    const x = j.pts[3 * k], y = j.pts[3 * k + 1], z = j.pts[3 * k + 2];
    keep.push(o[0] + Rs[0] * x + Rs[1] * y + Rs[2] * z, o[1] + Rs[3] * x + Rs[4] * y + Rs[5] * z, o[2] + Rs[6] * x + Rs[7] * y + Rs[8] * z);
  }
  j.points = keep;
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') { await init(msg); }
    else if (msg.type === 'level') { await setLevel(msg.level, msg.tile ?? tile); loop(); }
    else if (msg.type === 'teleport') { respawn(msg.tile); loop(); }
    else if (msg.type === 'respawn') { respawn(); loop(); }
    else if (msg.type === 'cmd') { if (sim) sim.cmd = { vx: msg.vx, yawRate: msg.yawRate }; }
    else if (msg.type === 'push') { push = msg.body >= 0 ? msg : null; }
    else if (msg.type === 'show') { showLidar = !!msg.lidar; }
    else if (msg.type === 'pause') { paused = msg.on; if (!paused) { wall0 = performance.now() / 1000; sim0 = sim.t * sim.meta.control_dt; loop(); } }
  } catch (e) {
    post({ type: 'error', message: String(e && e.stack || e) });
  }
};
