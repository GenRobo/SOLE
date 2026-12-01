// The SOLE-encoder in worker threads: onnxruntime-web on the bundle's perception graph. One script, three roles:
//   full  the whole perception.onnx; with several WebAssembly threads where the page is cross-origin isolated
//   mem   perception_mem.onnx, the memory update (voxels + memory -> new memory), keeps the memory
//   dec   perception_dec.onnx, the decoder (new memory -> height, affordance, sigma)
// Without threads the simulator runs mem and dec as a two-stage pipeline (tools/split_encoder.py: the decoder reads only
// the new memory, so the halves compute exactly what the whole graph does), which halves the time per sweep.
// Each role starts on the CPU. When it is slow and the browser has WebGPU, it loads onnxruntime's WebGPU build, runs its
// last inputs through both backends and switches only if the outputs agree (heights within the map's quantum, affordance
// within its 1/15 steps) and the GPU is faster.
// Parent messages: init {role, base, ortBase, gpu, port?} -> ready; scan {id, job} (full, mem); reset.
// Out: map {id, mu, S, sig, ms} (full, dec), timing {role, ms} (mem), backend {role, name, note}.
import * as ortCpu from '../../vendor/ort/ort.wasm.bundle.min.mjs';
import { Mount, voxelize } from './runtime.js';
import { fetchBytes, fetchGz, buffer } from './fetch.js';

const GRAPH = { full: 'perception.onnx', mem: 'perception_mem.onnx', dec: 'perception_dec.onnx' };
const SLOW_MS = { full: 70, mem: 45, dec: 45 }; // above this on the CPU, try the GPU
const H_Q = 1 / 127; // the map's height quantum (meta map.h_q)
const TOL = { mu: 2 * H_Q + 1e-6, S: 1 / 15 + 1e-6, sig: 0.01, h_new: 0.05, d_new: 0.01 };

let role = 'full', ort = ortCpu, sess = null, bytes = null, meta = null, ortBase = null, gpuMode = 'auto', threads = 1;
let port = null, lidarM = null, depthM = null, h = null, dPrev = null, started = 0;
let times = [], tried = false, last = null, backendName = 'CPU (WebAssembly)';

const T = (o, data, dims) => new o.Tensor('float32', data, dims);

async function init(msg) {
  role = msg.role || 'full';
  ortBase = msg.ortBase;
  gpuMode = msg.gpu || 'auto';
  // threads need a cross-origin-isolated page (SharedArrayBuffer); a few cores stay free for physics and drawing
  threads = role === 'full' && self.crossOriginIsolated ? Math.max(1, Math.min(4, (self.navigator.hardwareConcurrency || 4) - 3)) : 1;
  ortCpu.env.wasm.numThreads = threads;
  ortCpu.env.wasm.proxy = false;
  ortCpu.env.wasm.wasmPaths = ortBase; // its thread workers load the runtime's script from here
  ortCpu.env.wasm.wasmBinary = buffer(await fetchGz(new URL('ort-wasm-simd-threaded.wasm', ortBase).href));
  meta = await (await fetch(new URL('meta.json', msg.base))).json();
  bytes = await fetchBytes(new URL(GRAPH[role], msg.base).href);
  sess = await ortCpu.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  lidarM = new Mount(meta.waist, meta.lidar.pos, meta.lidar.rpy);
  depthM = new Mount(meta.waist, meta.depth.pos, meta.depth.rpy);
  backendName = threads > 1 ? `CPU (WebAssembly, ${threads} threads)` : 'CPU (WebAssembly)';
  reset();
  if (msg.port) {
    port = msg.port;
    if (role === 'dec') port.onmessage = (ev) => queue(() => decode(ev.data));
  }
}

function reset() {
  h = new Float32Array(meta.memory.ch * meta.grid.nx * meta.grid.ny);
  dPrev = new Float32Array(4);
  started = 0;
}

// sensor-frame points -> the voxel grid the encoder reads (onrobot Perception.points + voxelize)
function voxels(j) {
  const nl = j.ok.length, nd = j.depth ? j.dok.length : 0;
  const pts = new Float32Array(3 * (nl + nd)), ok = new Uint8Array(nl + nd);
  pts.set(lidarM.toPelvis(j.pts, j.Rrel), 0);
  ok.set(j.ok, 0);
  if (nd) { pts.set(depthM.toPelvis(j.depth, j.Rrel), 3 * nl); ok.set(j.dok, nl); }
  return voxelize(pts, ok, meta);
}

async function run(feeds) {
  const out = await sess.run(feeds);
  const r = {};
  for (const k of Object.keys(out)) r[k] = Float32Array.from(out[k].data);
  return r;
}

// full and mem: one sweep
async function scan(id, j) {
  if (j.reset) reset();
  const e = voxels(j);
  const hIn = h, dIn = dPrev, sIn = started;
  const make = (o) => {
    const g = meta.grid;
    return { h: T(o, hIn, [1, meta.memory.ch, g.nx, g.ny]), d_prev: T(o, dIn, [1, 4]), e: T(o, e, [1, g.nz, g.nx, g.ny]),
      turn: T(o, Float32Array.of(j.turn), [1]), started: T(o, Float32Array.of(sIn), [1]) };
  };
  const t0 = performance.now();
  const out = await run(make(ort));
  const ms = performance.now() - t0;
  note(ms, make, out);
  h = out.h_new;
  dPrev = out.d_new;
  started = 1;
  if (role === 'mem') {
    const hm = Float32Array.from(h);
    port.postMessage({ id, h: hm }, [hm.buffer]);
    self.postMessage({ type: 'timing', role, ms });
  } else {
    self.postMessage({ type: 'map', id, mu: out.mu, S: out.S, sig: out.sig, ms }, [out.mu.buffer, out.S.buffer, out.sig.buffer]);
  }
}

// dec: one new memory -> the map
async function decode({ id, h: hm }) {
  const g = meta.grid;
  const make = (o) => ({ h_new: T(o, hm, [1, meta.memory.ch, g.nx, g.ny]) });
  const t0 = performance.now();
  const out = await run(make(ort));
  const ms = performance.now() - t0;
  note(ms, make, out);
  self.postMessage({ type: 'map', id, mu: out.mu, S: out.S, sig: out.sig, ms }, [out.mu.buffer, out.S.buffer, out.sig.buffer]);
}

function note(ms, make, out) {
  times.push(ms);
  if (times.length > 20) times.shift();
  if (tried) return;
  const keep = {};
  for (const k of Object.keys(out)) keep[k] = Float32Array.from(out[k]);
  last = { make, out: keep };
  const avg = times.reduce((x, y) => x + y, 0) / times.length;
  if (times.length >= 8 && (avg > SLOW_MS[role] || gpuMode === 'force' || gpuMode === 'test-wasm')) tryGpu();
}

// the GPU against the CPU on the same inputs; the faster one keeps the work if they agree
async function tryGpu() {
  tried = true;
  const say = (name, msg) => { backendName = name; self.postMessage({ type: 'backend', role, name, note: msg }); };
  const test = gpuMode === 'test-wasm';
  if (gpuMode === 'off' || !last || (!test && !(self.navigator && self.navigator.gpu))) return;
  try {
    if (!test) {
      const adapter = await self.navigator.gpu.requestAdapter();
      if (!adapter) { say(backendName, 'no WebGPU adapter'); return; }
    }
    const ortGpu = await import('../../vendor/ort/ort.webgpu.bundle.min.mjs');
    ortGpu.env.wasm.numThreads = 1;
    ortGpu.env.wasm.proxy = false;
    ortGpu.env.wasm.wasmBinary = buffer(await fetchGz(new URL('ort-wasm-simd-threaded.jsep.wasm', ortBase).href));
    const ep = test ? 'wasm' : 'webgpu'; // test-wasm: the whole check with the CPU standing in for the GPU (tests)
    const gpuSess = await ortGpu.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' });
    const { make, out } = last;
    await gpuSess.run(make(ortGpu)); // the first run compiles the shaders
    const t0 = performance.now();
    let o = null;
    for (let k = 0; k < 3; k++) o = await gpuSess.run(make(ortGpu));
    const ms = (performance.now() - t0) / 3;
    const diffs = Object.keys(out).map((k) => {
      let m = 0;
      for (let i = 0; i < out[k].length; i++) m = Math.max(m, Math.abs(out[k][i] - o[k].data[i]));
      return [k, m];
    });
    const agree = diffs.every(([k, m]) => m <= (TOL[k] ?? 0.01));
    const cpuMs = times.reduce((x, y) => x + y, 0) / times.length;
    const msg = `${role}: GPU ${ms.toFixed(0)} ms vs CPU ${cpuMs.toFixed(0)} ms; max differences ${diffs.map(([k, m]) => `${k} ${m.toExponential(1)}`).join(', ')}`;
    if (agree && ms < 0.7 * cpuMs) {
      sess = gpuSess;
      ort = ortGpu;
      say(test ? 'CPU (WebAssembly, WebGPU build)' : 'GPU (WebGPU)', msg);
    } else {
      say(backendName, `${agree ? 'WebGPU not faster' : 'WebGPU disagreed with the CPU'}: ${msg}`);
    }
  } catch (err) {
    say(backendName, `WebGPU unavailable: ${String(err && err.message || err).slice(0, 160)}`);
  }
}

// one message at a time: a session must not run twice at once (a slow device can queue sweeps)
let chain = Promise.resolve();
const queue = (fn) => { chain = chain.then(fn).catch((e) => self.postMessage({ type: 'error', message: String(e && e.message || e) })); };
self.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    queue(async () => {
      await init(msg);
      self.postMessage({ type: 'ready', role });
      self.postMessage({ type: 'backend', role, name: backendName, note: '' });
    });
  } else if (msg.type === 'scan') queue(() => scan(msg.id, msg.job));
  else if (msg.type === 'reset') queue(async () => reset());
};
