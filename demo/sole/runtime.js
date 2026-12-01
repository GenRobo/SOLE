// The SOLE controller as it runs on the G1, in JavaScript: a line-for-line port of the SOLE code's onrobot/runtime.py and the
// parts of onrobot/state.py the sim-to-sim runner uses, on the exported deploy bundle
// (meta.json, perception.onnx, policy.onnx) through onnxruntime-web. Runs in the browser and in Node (tests/node_parity.mjs
// checks it against the bundle's parity_cases.npz).
//
// Frames (as the Python): ``pose`` = (x, y, heading, z) of the pelvis in the odometry frame; sensor points in each
// sensor's own frame; R_rel = the torso's attitude in the pelvis's heading frame. Matrices are row-major arrays of 9.
// Arithmetic the Python does in float32 is rounded with Math.fround so the voxel bins match.

export const F = Math.fround;

export function rotRpy(r, p, y) {
  const cr = Math.cos(r), sr = Math.sin(r), cp = Math.cos(p), sp = Math.sin(p), cy = Math.cos(y), sy = Math.sin(y);
  return Float32Array.from([
    cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
    sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
    -sp, cp * sr, cp * cr]);
}

export const rotZ = (y) => rotRpy(0, 0, y);

export function quatToMat(q) {
  const [w, x, y, z] = q;
  return Float64Array.from([
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]);
}

export const heading = (R) => Math.atan2(R[3], R[0]);

// Python's (a + pi) % (2 pi) - pi (floor modulo)
export function wrap(a) {
  const t = 2 * Math.PI;
  return ((((a + Math.PI) % t) + t) % t) - Math.PI;
}

// 3x3 products. f32: every product and sum rounded to float32 (numpy float32 matmul); f64 otherwise.
function mm(A, B, f32) {
  const out = f32 ? new Float32Array(9) : new Float64Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    if (f32) {
      let s = F(F(A[3 * i] * B[j]) + F(A[3 * i + 1] * B[3 + j]));
      out[3 * i + j] = F(s + F(A[3 * i + 2] * B[6 + j]));
    } else {
      out[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
    }
  }
  return out;
}
function mv32(A, v) {
  const out = new Float32Array(3);
  for (let i = 0; i < 3; i++) out[i] = F(F(F(A[3 * i] * v[0]) + F(A[3 * i + 1] * v[1])) + F(A[3 * i + 2] * v[2]));
  return out;
}

export class Mount {
  // A head sensor on the torso (vision._mount with the pelvis at the origin).
  constructor(waist, pos, rpy) {
    this.w = Float32Array.from(waist);
    this.pos = Float32Array.from(pos);
    this.Rm = rotRpy(...rpy);
  }

  // -> origin (3) and attitude (9) in the pelvis's heading frame for the torso attitude R_rel
  pose(Rrel) {
    const R = Float32Array.from(Rrel);
    const Rz = rotZ(Math.atan2(R[3], R[0]));
    const d = Float32Array.from([F(this.pos[0] - this.w[0]), F(this.pos[1] - this.w[1]), F(this.pos[2] - this.w[2])]);
    const a = mv32(Rz, this.w), b = mv32(R, d);
    return { o: Float32Array.from([F(a[0] + b[0]), F(a[1] + b[1]), F(a[2] + b[2])]), Rs: mm(R, this.Rm, true) };
  }

  // sensor-frame points (n * 3) -> the pelvis's heading frame (f32)
  toPelvis(pts, Rrel, out = new Float32Array(pts.length)) {
    const { o, Rs } = this.pose(Rrel);
    const n = pts.length / 3;
    for (let k = 0; k < n; k++) {
      const x = pts[3 * k], y = pts[3 * k + 1], z = pts[3 * k + 2];
      for (let i = 0; i < 3; i++) {
        const s = F(F(F(x * Rs[3 * i]) + F(y * Rs[3 * i + 1])) + F(z * Rs[3 * i + 2]));
        out[3 * k + i] = F(o[i] + s);
      }
    }
    return out;
  }
}

// Points (n * 3) in the pelvis's heading frame and validity (n) -> log point counts (1, nz, NX, NY) in height bins above
// the stance ground (onrobot.runtime.voxelize).
export function voxelize(pts, ok, meta, counts = null) {
  const g = meta.grid;
  const nx = g.nx, ny = g.ny, nz = g.nz;
  const cell = F(g.cell), x0 = F(g.x0), y0 = F(g.y0), dz = F(g.dz), lo = F(g.h_clamp[0]), hi = g.h_clamp[1];
  const xe = F(x0 + F(nx * g.cell)), ye = F(y0 + F(ny * g.cell));
  const zlo = F(g.h_clamp[0] - 0.5), zhi = F(hi + 0.5), nom = F(meta.nominal_pelvis);
  const c = counts || new Uint16Array(nx * ny * nz);
  c.fill(0);
  const n = ok.length;
  for (let k = 0; k < n; k++) {
    if (!ok[k]) continue;
    const x = pts[3 * k], y = pts[3 * k + 1], z = F(pts[3 * k + 2] + nom);
    if (!(x >= x0 && x < xe && y >= y0 && y < ye && z > zlo && z < zhi)) continue;
    const ix = Math.min(Math.max(Math.trunc(F(F(x - x0) / cell)), 0), nx - 1);
    const iy = Math.min(Math.max(Math.trunc(F(F(y - y0) / cell)), 0), ny - 1);
    const iz = Math.min(Math.max(Math.trunc(F(F(z - lo) / dz)), 0), nz - 1);
    c[(ix * ny + iy) * nz + iz]++;
  }
  const e = new Float32Array(nz * nx * ny);
  for (let ix = 0; ix < nx; ix++) for (let iy = 0; iy < ny; iy++) {
    const base = (ix * ny + iy) * nz;
    for (let iz = 0; iz < nz; iz++) {
      const v = c[base + iz];
      if (v) e[(iz * nx + ix) * ny + iy] = F(Math.log1p(v));
    }
  }
  return e;
}

// The D435 rays the encoder was trained on: (W * H, 3) unit vectors in camera_link, u-major.
export function depthRays(meta) {
  const d = meta.depth;
  const [W, H] = d.res;
  const a0 = Math.tan((d.fov_deg[0] / 2) * Math.PI / 180), a1 = Math.tan((d.fov_deg[1] / 2) * Math.PI / 180);
  const lin = (a, n) => Float32Array.from({ length: n }, (_, i) => (n === 1 ? -a : -a + (2 * a * i) / (n - 1)));
  const U = lin(a0, W), V = lin(a1, H);
  const r = new Float32Array(W * H * 3);
  for (let iu = 0; iu < W; iu++) for (let iv = 0; iv < H; iv++) {
    const k = iu * H + iv, u = U[iu], v = V[iv];
    const nrm = F(Math.sqrt(F(F(1 + F(u * u)) + F(v * v))));
    r[3 * k] = F(1 / nrm); r[3 * k + 1] = F(u / nrm); r[3 * k + 2] = F(v / nrm);
  }
  return r;
}

// The exported networks behind one interface (onnxruntime-web sessions).
export class Bundle {
  constructor(ort, meta, pol, per) {
    this.ort = ort;
    this.meta = meta;
    this.pol = pol;
    this.per = per;
    this.sigma = !!meta.sigma;
    this.noReg = !!meta.no_reg;
  }

  static async create(ort, meta, policyBytes, perceptionBytes, opts = {}) {
    const so = { executionProviders: ['wasm'], graphOptimizationLevel: 'all', ...opts };
    const [pol, per] = await Promise.all([ort.InferenceSession.create(policyBytes, so), ort.InferenceSession.create(perceptionBytes, so)]);
    return new Bundle(ort, meta, pol, per);
  }

  tensor(data, dims) { return new this.ort.Tensor('float32', data, dims); }

  // -> action (29), qloc (K * 2)
  async policy(obsHist, cmdObs, mu, S, mapPose, pose, age, sig) {
    const m = this.meta.map;
    const f = {
      obs_hist: this.tensor(obsHist, [1, this.meta.hist, obsHist.length / this.meta.hist]),
      cmd_obs: this.tensor(cmdObs, [1, 3]),
      mu: this.tensor(mu, [1, m.cx, m.cy]),
      S: this.tensor(S, [1, S.length / (m.cx * m.cy), m.cx, m.cy]),
      map_pose: this.tensor(mapPose, [1, 4]),
      pose: this.tensor(pose, [1, 4]),
    };
    if (this.noReg) f.age = this.tensor(age, [1]);
    if (this.sigma) {
      if (!sig) throw new Error("this bundle's policy reads the map's height sigma: pass sig");
      f.sig = this.tensor(sig, [1, m.cx, m.cy]);
    }
    const out = await this.pol.run(f);
    return { action: out.action.data, qloc: out.qloc.data };
  }

  async perception(h, dPrev, e, turn, started) {
    const g = this.meta.grid;
    const f = {
      h: this.tensor(h, [1, this.meta.memory.ch, g.nx, g.ny]),
      d_prev: this.tensor(dPrev, [1, 4]),
      e: this.tensor(e, [1, g.nz, g.nx, g.ny]),
      turn: this.tensor(Float32Array.of(turn), [1]),
      started: this.tensor(Float32Array.of(started), [1]),
    };
    const out = await this.per.run(f);
    return { h: out.h_new.data, d: out.d_new.data, mu: out.mu.data, S: out.S.data, sig: this.sigma ? out.sig.data : null };
  }
}

// The encoder, one call per scan: its memory, the motion it last predicted and whether it has seen a scan.
export class Perception {
  constructor(bundle) {
    this.b = bundle;
    const m = bundle.meta;
    this.lidar = new Mount(m.waist, m.lidar.pos, m.lidar.rpy);
    this.depth = new Mount(m.waist, m.depth.pos, m.depth.rpy);
    this.reset();
  }

  reset() {
    const m = this.b.meta;
    this.h = new Float32Array(m.memory.ch * m.grid.nx * m.grid.ny);
    this.dPrev = new Float32Array(4);
    this.started = 0;
  }

  points(lidar, lidarOk, depth, depthOk, Rrel) {
    const nl = lidarOk.length, nd = depth ? depthOk.length : 0;
    const pts = new Float32Array(3 * (nl + nd)), ok = new Uint8Array(nl + nd);
    pts.set(this.lidar.toPelvis(lidar, Rrel), 0);
    ok.set(lidarOk, 0);
    if (depth) {
      pts.set(this.depth.toPelvis(depth, Rrel), 3 * nl);
      ok.set(depthOk, nl);
    }
    return { pts, ok };
  }

  // sensor-frame points (de-skewed to the scan's end), validity, R_rel at the scan, the yaw change since the last scan
  // -> the map {mu (CX*CY), S (4*CX*CY), sig (CX*CY) or null} in the heading frame of the pelvis at the scan
  async scan(lidar, lidarOk, depth, depthOk, Rrel, turn) {
    const { pts, ok } = this.points(lidar, lidarOk, depth, depthOk, Rrel);
    const e = voxelize(pts, ok, this.b.meta);
    const out = await this.b.perception(this.h, this.dPrev, e, turn, this.started);
    this.h = out.h; this.dPrev = out.d; this.started = 1;
    return { mu: out.mu, S: out.S, sig: out.sig, e };
  }
}

// The 50 Hz policy: proprioception history, the latest published map with its scan pose, the pose now -> joint targets.
export class Controller {
  constructor(bundle) {
    this.b = bundle;
    const m = bundle.meta;
    this.defaultQ = Float32Array.from(m.default_q);
    this.alpha = Float32Array.from(m.action_scale);
    this.H = m.hist;
    this.reset();
  }

  reset() {
    this.hist = null;
    this.aPrev = new Float32Array(29);
    this.map = null;
    this.mapSig = null;
  }

  // a finished scan's map; scanPose = (x, y, heading, z) of the pelvis when it was scanned, tScan its time [s]
  publish(mu, S, scanPose, tScan = 0, sig = null) {
    if (this.b.meta.sigma && !sig) throw new Error("this bundle's policy reads the map's height sigma: publish it");
    const [x, y, psi, z] = scanPose;
    this.map = { mu, S, pose: Float32Array.of(x, y, psi, z - this.b.meta.nominal_pelvis) };
    this.mapSig = sig;
    this.tScan = tScan;
  }

  proprio(q, qd, gyro, gravity) {
    const o = new Float32Array(29 + 29 + 3 + 3 + 29);
    for (let i = 0; i < 29; i++) { o[i] = F(q[i] - this.defaultQ[i]); o[29 + i] = qd[i]; o[64 + i] = this.aPrev[i]; }
    o.set(gyro, 58); o.set(gravity, 61);
    return o;
  }

  // -> {target (29), action (29), qloc (K * 2)}
  async step(q, qd, gyro, gravity, cmdObs, pose, tNow = 0, ageMax = null) {
    if (!this.map) throw new Error('no map published yet');
    const o = this.proprio(q, qd, gyro, gravity);
    const D = o.length;
    if (!this.hist) {
      this.hist = new Float32Array(this.H * D);
      for (let k = 0; k < this.H; k++) this.hist.set(o, k * D);
    } else {
      this.hist.copyWithin(0, D);
      this.hist.set(o, (this.H - 1) * D);
    }
    const { mu, S, pose: mapPose } = this.map;
    let age = null;
    let p = Float32Array.from(pose);
    if (this.b.meta.no_reg) {
      p = Float32Array.of(mapPose[0], mapPose[1], pose[2], mapPose[3] + this.b.meta.nominal_pelvis);
      let a = Math.round((tNow - this.tScan) / this.b.meta.control_dt);
      if (ageMax !== null) a = Math.min(a, ageMax);
      age = Float32Array.of(a);
    }
    const { action, qloc } = await this.b.policy(this.hist, Float32Array.from(cmdObs), mu, S, mapPose, p, age, this.mapSig);
    this.aPrev = Float32Array.from(action);
    const target = new Float32Array(29);
    for (let i = 0; i < 29; i++) target[i] = F(this.defaultQ[i] + F(this.alpha[i] * this.aPrev[i]));
    return { target, action: this.aPrev, qloc };
  }
}

// The command input (LocoMDP.cmd_obs): the yaw command steers toward a heading target.
export function cmdObs(vx, vy, headingTarget, psi, gain = 1, velRobot = false, frameClip = true) {
  let err = wrap(headingTarget - psi);
  if (frameClip) err = Math.max(-1, Math.min(1, err));
  if (velRobot) {
    const c = Math.cos(err), s = Math.sin(err);
    [vx, vy] = [c * vx - s * vy, s * vx + c * vy];
  }
  return Float32Array.of(vx, vy, Math.max(-1, Math.min(1, gain * wrap(headingTarget - psi))));
}

// -- onrobot/state.py ---------------------------------------------------------------------------------------------------
// the torso's attitude in the pelvis's heading frame
export function relativeAttitude(Rp, Rt) {
  const Rz = rotZ(-heading(Rp));
  const out = mm(Float64Array.from(Rz), Rt, false);
  return Float32Array.from(out);
}

// a head sensor's pose (4x4 row-major, 16) in the odometry frame from the pelvis pose (x, y, heading, z) and R_rel
export function sensorPose(pose, Rrel, mount) {
  const { o, Rs } = mount.pose(Rrel);
  const Rz = Float64Array.from(rotZ(pose[2]));
  const R = mm(Rz, Float64Array.from(Rs), false);
  const t = [pose[0], pose[1], pose[3]];
  const T = new Float64Array(16);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) T[4 * i + j] = R[3 * i + j];
    T[4 * i + 3] = t[i] + Rz[3 * i] * o[0] + Rz[3 * i + 1] * o[1] + Rz[3 * i + 2] * o[2];
  }
  T[15] = 1;
  return T;
}

// rigid inverse of a 4x4 pose
function invPose(T) {
  const I = new Float64Array(16);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) I[4 * i + j] = T[4 * j + i];
    I[4 * i + 3] = -(T[i] * T[3] + T[4 + i] * T[7] + T[8 + i] * T[11]);
  }
  I[15] = 1;
  return I;
}
function mul4(A, B) {
  const C = new Float64Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += A[4 * i + k] * B[4 * k + j];
    C[4 * i + j] = s;
  }
  return C;
}

// LiDAR points measured in the sensor frame at poses Ts[batch] -> the sensor frame at the sweep's end (Ts[last])
export function deskew(pts, batch, Ts) {
  const inv = invPose(Ts[Ts.length - 1]);
  const rel = Ts.map((T) => mul4(inv, T));
  const out = new Float32Array(pts.length);
  const n = batch.length;
  for (let k = 0; k < n; k++) {
    const r = rel[batch[k]], x = pts[3 * k], y = pts[3 * k + 1], z = pts[3 * k + 2];
    out[3 * k] = r[0] * x + r[1] * y + r[2] * z + r[3];
    out[3 * k + 1] = r[4] * x + r[5] * y + r[6] * z + r[7];
    out[3 * k + 2] = r[8] * x + r[9] * y + r[10] * z + r[11];
  }
  return out;
}

export const yawChange = (now, then) => wrap(now - then);
