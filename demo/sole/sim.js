// The deployable SOLE system in MuJoCo (WASM), as tools/sim2sim_deploy.py runs it: the exported bundle driven by the
// robot-side code (runtime.js), the head sensors simulated by ray casts (sensors.js), explicit PD at 1 kHz clipped at the
// motor limits, MuJoCo contacts on the training MJCF's capsules, self-collisions on. As on the robot (meta no_reg), the
// controller has no position estimate: the IMU's heading only, and each LiDAR sweep is de-skewed for rotation only.
// Each map reaches the policy between ``latency[0]`` and ``latency[1]`` control steps after its sweep ends: as soon as the
// encoder has it, but not before latency[0] (the runner's default, 2) and never later than latency[1] (8, the most the
// policy trained with: past it the loop waits for the encoder). ``mapLatency = n`` fixes it at n (the parity tests).
// The interactive parts (a live command, respawns, pushes) are the page's; the loop itself is the runner's.

import { Controller, Mount, cmdObs, deskew, depthRays, heading, quatToMat, relativeAttitude, sensorPose, wrap, yawChange, F } from './runtime.js';
import { Caster, Lidar, rotateDirs } from './sensors.js';

export class SoleSim {
  // A: {xml, model (model.json), meta (meta.json), pattern {az, el}}; bundle: runtime.Bundle (policy);
  // perceive({pts, ok, depth, dok, Rrel, turn, reset}) -> Promise<{mu, S, sig}> (the encoder, maybe in a worker)
  constructor(mj, A, bundle, perceive) {
    this.mj = mj;
    this.A = A;
    this.meta = A.meta;
    this.bundle = bundle;
    this.perceive = perceive;
    this.ctrl = new Controller(bundle);
    this.lidarM = new Mount(this.meta.waist, this.meta.lidar.pos, this.meta.lidar.rpy);
    this.depthM = new Mount(this.meta.waist, this.meta.depth.pos, this.meta.depth.rpy);
    this.drays = Float64Array.from(depthRays(this.meta));
    this.lidar = new Lidar(A.pattern);
    this.period = this.meta.perception_period_steps;
    this.nLidar = this.meta.lidar.points_per_scan;
    this.latency = [2, 8];
    this.build();
  }

  set mapLatency(n) { this.latency = [n, n]; }

  id(kind, name) {
    const i = this.mj.mj_name2id(this.m, this.mj.mjtObj[`mjOBJ_${kind}`].value, name);
    if (i < 0) throw new Error(`no ${kind.toLowerCase()} named ${name}`);
    return i;
  }

  build() {
    const mj = this.mj, M = this.A.model;
    const m = this.m = mj.MjModel.from_xml_string(this.A.xml);
    this.d = new mj.MjData(m);
    const jid = M.joints.map((j) => this.id('JOINT', j));
    this.qadr = jid.map((i) => m.jnt_qposadr[i]);
    this.vadr = jid.map((i) => m.jnt_dofadr[i]);
    this.act = M.joints.map((j) => this.id('ACTUATOR', j));
    this.eff = Float64Array.from(M.effort);
    M.joints.forEach((_, i) => {
      m.dof_armature[this.vadr[i]] = M.armature[i];
      m.actuator_ctrlrange[2 * this.act[i]] = -this.eff[i];
      m.actuator_ctrlrange[2 * this.act[i] + 1] = this.eff[i];
      m.jnt_actfrcrange[2 * jid[i]] = -this.eff[i];
      m.jnt_actfrcrange[2 * jid[i] + 1] = this.eff[i];
    });
    for (const g of M.ray_skip_geoms) m.geom_group[g] = 3; // the terrain (cast separately) and the head shell
    const meta = this.meta;
    this.kp = Float64Array.from(meta.kp);
    this.kd = Float64Array.from(meta.kd);
    this.defaultQ = Float64Array.from(meta.default_q);
    this.torso = this.id('BODY', 'torso_link');
    this.pelvis = this.id('BODY', 'pelvis');
    this.sub = Math.round(meta.control_dt / M.phys_dt);
    // each sensor in the torso link's frame, from where the training's mount model puts it at zero joint angles
    const d = this.d;
    mj.mj_resetData(m, d);
    d.qpos[3] = 1;
    mj.mj_kinematics(m, d);
    const t3 = 3 * this.torso, p3 = 3 * this.pelvis, t9 = 9 * this.torso;
    const xt = [d.xpos[t3] - d.xpos[p3], d.xpos[t3 + 1] - d.xpos[p3 + 1], d.xpos[t3 + 2] - d.xpos[p3 + 2]];
    const Rt = Array.from(d.xmat.subarray(t9, t9 + 9));
    const I = Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1);
    this.sens = {};
    for (const [k, mnt] of [['lidar', this.lidarM], ['depth', this.depthM]]) {
      const { o, Rs } = mnt.pose(I);
      const v = [o[0] - xt[0], o[1] - xt[1], o[2] - xt[2]];
      const p = [0, 1, 2].map((i) => Rt[i] * v[0] + Rt[3 + i] * v[1] + Rt[6 + i] * v[2]); // Rt^T v
      const R = new Float64Array(9);
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) R[3 * i + j] = Rt[i] * Rs[j] + Rt[3 + i] * Rs[3 + j] + Rt[6 + i] * Rs[6 + j];
      this.sens[k] = { p, R };
    }
    // the heightfield as compiled (a tile or the whole world): rows along y, centred on the origin
    const nr = m.hfield_nrow[0], nc = m.hfield_ncol[0], sx = m.hfield_size[0], sy = m.hfield_size[1];
    this.elev = m.hfield_size[2];
    this.terrain = { nr, nc, dx: (2 * sx) / (nc - 1), x0: -sx, y0: -sy, h: new Float64Array(nr * nc), hmax: 0 };
    this.caster = new Caster(mj, m, this.terrain);
  }

  // heights (nr * nc, rows y) as values * scale [m]; shifted so the lowest is 0, as the runners fill MuJoCo's heightfield
  setTerrain(values, scale = this.A.model.hfield.vscale) {
    const T = this.terrain, data = this.m.hfield_data;
    let lo = Infinity;
    for (let k = 0; k < values.length; k++) lo = Math.min(lo, values[k]);
    let hi = -Infinity;
    for (let k = 0; k < T.h.length; k++) {
      T.h[k] = (values[k] - lo) * scale;
      data[k] = T.h[k] / this.elev;
      if (T.h[k] > hi) hi = T.h[k];
    }
    T.hmax = hi;
    this.zoff = -lo * scale; // world heights -> the simulator's (the lowest at 0)
    // the highest point of each 32 x 32-cell block, so a ray cast prunes with the ground within its own reach
    const B = 32, br = Math.ceil(T.nr / B), bc = Math.ceil(T.nc / B), bm = new Float64Array(br * bc).fill(-Infinity);
    for (let r = 0; r < T.nr; r++) {
      const row = r * T.nc, brow = Math.floor(r / B) * bc;
      for (let c = 0; c < T.nc; c++) { const k = brow + Math.floor(c / B); if (T.h[row + c] > bm[k]) bm[k] = T.h[row + c]; }
    }
    T.block = { B, br, bc, max: bm };
  }

  // the simulator's surface height at (x, y) (two triangles per cell, as MuJoCo collides)
  groundAt(x, y) {
    const T = this.terrain, nc = T.nc;
    const u0 = (x - T.x0) / T.dx, v0 = (y - T.y0) / T.dx;
    const c = Math.min(Math.max(Math.floor(u0), 0), nc - 2), r = Math.min(Math.max(Math.floor(v0), 0), T.nr - 2);
    const u = Math.min(Math.max(u0 - c, 0), 1), v = Math.min(Math.max(v0 - r, 0), 1);
    const h = T.h, h00 = h[r * nc + c], h01 = h[r * nc + c + 1], h10 = h[(r + 1) * nc + c], h11 = h[(r + 1) * nc + c + 1];
    return v > u ? h00 + v * (h10 - h00) + u * (h11 - h10) : h00 + u * (h01 - h00) + v * (h11 - h01);
  }

  trueSensor(k) {
    const d = this.d, t3 = 3 * this.torso, t9 = 9 * this.torso;
    const Rt = d.xmat.subarray(t9, t9 + 9), { p, R } = this.sens[k];
    const o = [0, 1, 2].map((i) => d.xpos[t3 + i] + Rt[3 * i] * p[0] + Rt[3 * i + 1] * p[1] + Rt[3 * i + 2] * p[2]);
    const Rw = new Float64Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) Rw[3 * i + j] = Rt[3 * i] * R[j] + Rt[3 * i + 1] * R[3 + j] + Rt[3 * i + 2] * R[6 + j];
    return { o, R: Rw };
  }

  castLidar(n) {
    const ds = this.lidar.next(n);
    const { o, R } = this.trueSensor('lidar');
    const L = this.meta.lidar;
    const { t, ok } = this.caster.cast(this.d, o, rotateDirs(ds, R), 0.05, L.range_max);
    const pts = new Float32Array(3 * n);
    for (let k = 0; k < n; k++) {
      if (!(t[k] > L.range_min)) ok[k] = 0;
      for (let i = 0; i < 3; i++) pts[3 * k + i] = ds[3 * k + i] * t[k];
    }
    return { pts, ok, world: ok.some((v) => v) ? { o, R } : null };
  }

  castDepth() {
    const { o, R } = this.trueSensor('depth');
    const D = this.meta.depth, n = this.drays.length / 3;
    const { t, ok } = this.caster.cast(this.d, o, rotateDirs(this.drays, R), 0.05, D.range[1]);
    const pts = new Float32Array(3 * n);
    for (let k = 0; k < n; k++) {
      if (!(t[k] > D.range[0])) ok[k] = 0;
      for (let i = 0; i < 3; i++) pts[3 * k + i] = this.drays[3 * k + i] * t[k];
    }
    return { pts, ok };
  }

  reset(xy = [0, 0], yaw = 0, lidarStart = 0) {
    const mj = this.mj, m = this.m, d = this.d;
    mj.mj_resetData(m, d);
    d.qpos[0] = xy[0]; d.qpos[1] = xy[1]; d.qpos[2] = this.groundAt(xy[0], xy[1]) + this.A.model.spawn_dz;
    d.qpos[3] = Math.cos(yaw / 2); d.qpos[4] = 0; d.qpos[5] = 0; d.qpos[6] = Math.sin(yaw / 2);
    this.qadr.forEach((a, i) => { d.qpos[a] = this.defaultQ[i]; });
    mj.mj_forward(m, d);
    this.ctrl.reset();
    this.lidar.i = lidarStart % this.lidar.n;
    this.psiScan = null;
    this.t = 0;
    this.k = 0;
    this.target = Float64Array.from(this.defaultQ);
    this.lid = [];
    this.maps = [];
    this.ages = [];
    this.psiTarget = yaw;
    this.cmd = { vx: 0, yawRate: 0 };
    this.lastMap = null;
    this.perceptionReset = true;
    this.fell = false;
  }

  // what the robot reads: joints, the pelvis IMU (attitude, gyro in its frame)
  robot() {
    const d = this.d;
    return {
      q: Float32Array.from(this.qadr, (a) => d.qpos[a]),
      qd: Float32Array.from(this.vadr, (a) => d.qvel[a]),
      quat: [d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]],
      gyro: Float32Array.of(d.qvel[3], d.qvel[4], d.qvel[5]),
    };
  }

  // The sweep's end: de-skew its LiDAR batches with the sensor poses, add the depth frame, start the encoder.
  sweep(lid, Rp, Rrel) {
    let n = 0;
    for (const b of lid) n += b.ok.length;
    const pts = new Float32Array(3 * n), ok = new Uint8Array(n), batch = new Int32Array(n);
    let off = 0;
    lid.forEach((b, i) => { pts.set(b.pts, 3 * off); ok.set(b.ok, off); batch.fill(i, off, off + b.ok.length); off += b.ok.length; });
    const des = deskew(pts, batch, lid.map((b) => b.T));
    const dp = this.castDepth();
    const psi = heading(Rp);
    const turn = this.psiScan === null ? 0 : yawChange(psi, this.psiScan);
    this.psiScan = psi;
    const reset = this.perceptionReset;
    this.perceptionReset = false;
    const job = { pts: des, ok, depth: dp.pts, dok: dp.ok, Rrel, turn, reset };
    const d = this.d; // the true pelvis at the sweep's end (for drawing the map where it was made; the robot never sees it)
    job.truth = [d.qpos[0], d.qpos[1], d.qpos[2], heading(quatToMat([d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]]))];
    this.lastSweep = job;
    return this.perceive(job);
  }

  // One 50 Hz control step. beforePhysics(m, d) runs before every physics step (the page's pushes).
  async step(beforePhysics = null) {
    const mj = this.mj, m = this.m, d = this.d, meta = this.meta, dt = meta.control_dt;
    mj.mj_kinematics(m, d);
    const { q, qd, quat, gyro } = this.robot();
    const Rp = quatToMat(quat);
    const t9 = 9 * this.torso;
    const Rt = Float64Array.from(d.xmat.subarray(t9, t9 + 9));
    const psi = heading(Rp);
    const pose = [0, 0, psi, 0]; // no estimator: the IMU's heading only (meta no_reg)
    const Rrel = relativeAttitude(Rp, Rt);
    if (this.t === 0) { // the first sweep, all at once from the spawn pose, shown at once (as training's resets)
      const b = this.castLidar(this.nLidar);
      const map = await this.sweep([{ ...b, T: sensorPose(pose, Rrel, this.lidarM) }], Rp, Rrel);
      this.ctrl.publish(map.mu, map.S, pose, 0, map.sig);
      this.lastMap = { ...map, pose, t: 0, sweep: this.lastSweep };
    } else {
      const b = this.castLidar(Math.floor(this.nLidar / this.period));
      this.lid.push({ ...b, T: sensorPose(pose, Rrel, this.lidarM) });
      if (this.lid.length === this.period) {
        const job = this.sweep(this.lid, Rp, Rrel);
        const item = { t0: this.t, job, pose: pose.slice(), ts: this.t * dt, sweep: this.lastSweep, done: false };
        job.then(() => { item.done = true; }, () => { item.done = true; });
        this.maps.push(item);
        this.lid = [];
      }
    }
    while (this.maps.length) {
      const age = this.t - this.maps[0].t0;
      if (age < this.latency[0] || (!this.maps[0].done && age < this.latency[1])) break;
      const { job, pose: sp, ts, sweep } = this.maps.shift();
      this.ages.push(age);
      if (this.ages.length > 50) this.ages.shift();
      const map = await job;
      this.ctrl.publish(map.mu, map.S, sp, ts, map.sig);
      this.lastMap = { ...map, pose: sp, t: ts, sweep };
    }
    // the heading target follows the turn command and stays within reach (sim2sim_live)
    this.psiTarget += this.cmd.yawRate * dt;
    this.psiTarget = psi + Math.max(-1, Math.min(1, wrap(this.psiTarget - psi)));
    const gravity = Float32Array.of(-Rp[6], -Rp[7], -Rp[8]);
    const c = cmdObs(this.cmd.vx, 0, this.psiTarget, psi, meta.cmd.heading_gain, meta.cmd.vel_frame === 'robot', meta.cmd.frame_clip ?? true);
    const { target, qloc } = await this.ctrl.step(q, qd, gyro, gravity, c, pose, this.t * dt);
    this.qloc = qloc;
    this.target = Float64Array.from(target);
    const n = this.qadr.length;
    for (let s = 0; s < this.sub; s++) {
      const qpos = d.qpos, qvel = d.qvel, ctrl = d.ctrl;
      for (let i = 0; i < n; i++) {
        const tau = this.kp[i] * (this.target[i] - qpos[this.qadr[i]]) - this.kd[i] * qvel[this.vadr[i]];
        ctrl[this.act[i]] = Math.min(Math.max(tau, -this.eff[i]), this.eff[i]);
      }
      if (beforePhysics) beforePhysics(m, d);
      mj.mj_step(m, d);
      this.k++;
    }
    this.t++;
    this.fell = this.fell || this.fallen();
    return this.fell;
  }

  // the page's fall rule (not the training's): the pelvis low over the ground or tipped past 60 degrees, or a NaN
  fallen() {
    const d = this.d;
    for (let i = 0; i < 7; i++) if (!Number.isFinite(d.qpos[i])) return true;
    const R = quatToMat([d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]]);
    const up = R[8];
    const low = d.qpos[2] - this.groundAt(d.qpos[0], d.qpos[1]) < 0.4;
    return up < 0.5 || low;
  }

  // where the policy reads its map: qloc (K x 2) is in the heading frame now; without a position estimate the policy reads
  // it from where the map was made (onrobot/perception_check.py), so in the world: the map's true scan position + R(psi) qloc
  lookupsWorld() {
    if (!this.qloc || !this.lastMap) return [];
    const d = this.d, psi = heading(quatToMat([d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]]));
    const base = this.lastMap.sweep && this.lastMap.sweep.truth ? this.lastMap.sweep.truth : [d.qpos[0], d.qpos[1]];
    const c = Math.cos(psi), s = Math.sin(psi), out = [];
    for (let i = 0; i < this.qloc.length / 2; i++) {
      const x = this.qloc[2 * i], y = this.qloc[2 * i + 1];
      const wx = base[0] + c * x - s * y, wy = base[1] + s * x + c * y;
      out.push([wx, wy, this.groundAt(wx, wy)]);
    }
    return out;
  }
}

export { F };
