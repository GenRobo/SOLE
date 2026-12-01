// The demo world's moving terrain (tools/export_world.py MOVERS; the paper's model, videos/escalator/escalator.py): every
// step (or walkway pallet) a box on x/z slide joints whose pose and velocity are written before every 1 ms physics step from
// its chain's path, so friction carries the feet; the physics heightfield has pits under them, and the sensors' copy
// (sim.terrain) gets them rasterized every control step. A chain runs along x from its lower comb at x (u = 0), or back
// from it (sign -1: the escalator's down half, carrying the robot on in +x). Physics simulates only the steps near the
// robot: each chain has a pool of bodies (<prefix><chain><j>), each owned by one step while that step is within WIN of the
// robot and handed to a step entering the window when it leaves (at the window's edge, away from the feet), so the cost
// does not grow with the escalator. The page draws every step from the same path (poses()).

export class Escalator {
  constructor(spec, kind = 'escalator') {
    this.e = spec;
    this.kind = kind;
    this.prefix = spec.prefix || 'esc';
    // the path as escalator.py's Path: the polyline (u, z), arc-length parametrised, dense at 2 mm, slopes by central differences
    const U = spec.u, Z = spec.z, s = [0];
    for (let i = 1; i < U.length; i++) s.push(s[i - 1] + Math.hypot(U[i] - U[i - 1], Z[i] - Z[i - 1]));
    const L = s[s.length - 1], n = Math.floor(L / 0.002) + 1, ds = L / (n - 1);
    const u = new Float64Array(n), z = new Float64Array(n);
    for (let i = 0, j = 0; i < n; i++) {
      const si = i * ds;
      while (j < s.length - 2 && s[j + 1] < si) j++;
      const f = s[j + 1] > s[j] ? Math.min(1, Math.max(0, (si - s[j]) / (s[j + 1] - s[j]))) : 0;
      u[i] = U[j] + f * (U[j + 1] - U[j]);
      z[i] = Z[j] + f * (Z[j + 1] - Z[j]);
    }
    const grad = (a) => { const g = new Float64Array(n); for (let i = 0; i < n; i++) { const i0 = Math.max(0, i - 1), i1 = Math.min(n - 1, i + 1); g[i] = (a[i1] - a[i0]) / ((i1 - i0) * ds); } return g; };
    Object.assign(this, { u, z, tu: grad(u), tz: grad(z), ds, length: L, n: spec.n, loop: spec.n * spec.pitch });
    this.chains = spec.chains.map((c) => ({ sign: 1, x: spec.x_comb, ...c, qx: [], qz: [], vx: [], vz: [], body: [], y: 0, xd: 0 }));
    this.WIN = 1.6; // [m] steps this close to the robot (along x) have physics bodies
    this.xd = 0;
    this.on = false;
  }

  // chain c's steps at time t: arc lengths as escalator.py's Chain.s, then (u, z, du/ds, dz/ds, visible) per step
  state(c, t, out) {
    const e = this.e, P = e.pitch, mod = (a, m) => ((a % m) + m) % m;
    for (let k = 0; k < this.n; k++) {
      const s = mod(k * P + c.v * t, this.loop) - (this.loop - this.length) / 2;
      const vis = s >= 0 && s <= this.length, i = Math.min(this.u.length - 1, Math.max(0, Math.round(s / this.ds)));
      out[5 * k] = this.u[i]; out[5 * k + 1] = this.z[i]; out[5 * k + 2] = this.tu[i]; out[5 * k + 3] = this.tz[i]; out[5 * k + 4] = vis ? 1 : 0;
    }
    return out;
  }

  // each chain's pool of step bodies in the model (<prefix><chain><j>, joints ...x / ...z)
  bind(mj, m) {
    const J = mj.mjtObj.mjOBJ_JOINT.value, B = mj.mjtObj.mjOBJ_BODY.value;
    for (const c of this.chains) {
      for (let j = 0; ; j++) {
        const p = `${this.prefix}${c.id}${j}`, jx = mj.mj_name2id(m, J, `${p}x`), jz = mj.mj_name2id(m, J, `${p}z`), b = mj.mj_name2id(m, B, p);
        if (jx < 0 || jz < 0 || b < 0) break;
        c.qx.push(m.jnt_qposadr[jx]); c.qz.push(m.jnt_qposadr[jz]); c.vx.push(m.jnt_dofadr[jx]); c.vz.push(m.jnt_dofadr[jz]); c.body.push(b);
      }
      if (!c.body.length) return false;
      c.owner = new Int32Array(c.body.length).fill(-1); // body j -> the step it is, or -1 (parked)
      c.held = new Int32Array(this.n).fill(-1); // step k -> its body, or -1
    }
    this.buf = new Float64Array(5 * this.n);
    return true;
  }

  // forget which body is which step (a respawn: the robot is somewhere else)
  release() {
    for (const c of this.chains) if (c.owner) { c.owner.fill(-1); c.held.fill(-1); }
  }

  // this level's place without a model (the page's drawing too): the chains' xd and y, the height offset
  place(world, level, zoff) {
    const t = world.tiles.find((x) => x.kind === this.kind), a = t && t.at[String(level)];
    this.on = !!a;
    if (!a) return false;
    for (const c of this.chains) { c.xd = a.tc[0] + c.x; c.y = a.tc[1] + c.yc; }
    this.xd = this.chains[0].xd;
    this.zoff = zoff;
    return true;
  }

  // every step's pose at time t, for drawing: (x, y, z, visible) per step per chain into out (chains x n x 4)
  poses(t, out) {
    const S = this.buf || (this.buf = new Float64Array(5 * this.n));
    let o = 0;
    for (const c of this.chains) {
      this.state(c, t, S);
      for (let k = 0; k < this.n; k++, o += 4) {
        out[o] = c.xd + c.sign * S[5 * k]; out[o + 1] = c.y; out[o + 2] = S[5 * k + 1] + this.zoff; out[o + 3] = S[5 * k + 4];
      }
    }
    return out;
  }

  // this level's place: the tile's centre (world.tiles[].at[level].tc); the steps' bodies move to their corridors' y, and the
  // sensors' copy gets the cells the steps cover (rows within the corridor, columns over the pit) and taller ray-cast blocks
  setLevel(world, level, m, T, zoff) {
    if (!this.place(world, level, zoff)) return;
    this.release();
    const e = this.e, eps = 1e-6;
    for (const c of this.chains) {
      for (const b of c.body) m.body_pos[3 * b + 1] = c.y;
      const r0 = Math.ceil((c.y - e.width / 2 - T.y0) / T.dx - eps), r1 = Math.floor((c.y + e.width / 2 - T.y0) / T.dx + eps);
      c.rows = [Math.max(0, r0), Math.min(T.nr - 1, r1)];
      // the columns over the pit, 0 <= u < top (u = sign (x - xd))
      const q = c.sign > 0 ? [Math.ceil((c.xd - T.x0) / T.dx - eps), Math.ceil((c.xd + e.top - T.x0) / T.dx - eps) - 1]
        : [Math.floor((c.xd - e.top - T.x0) / T.dx + eps) + 1, Math.floor((c.xd - T.x0) / T.dx + eps)];
      c.cols = [Math.max(0, q[0]), Math.min(T.nc - 1, q[1])];
      c.prof = new Float64Array(Math.max(1, c.cols[1] - c.cols[0] + 1));
    }
    // the ray caster prunes by each block's highest cell: blocks over the pits get the steps' highest tread
    if (T.block) {
      const { B, bc, max } = T.block, top = e.rise - e.drop + zoff;
      for (const c of this.chains) for (let r = c.rows[0]; r <= c.rows[1]; r += 1) for (let q = c.cols[0]; q <= c.cols[1]; q += 1) {
        const k = Math.floor(r / B) * bc + Math.floor(q / B);
        if (max[k] < top) max[k] = top;
      }
      if (T.hmax < top) T.hmax = top;
    }
  }

  // before every physics step: the steps within WIN of the robot (pelvis x; the chain within 3 m in y) each have a pool body at
  // their pose and velocity on the path (x mirrors with sign, z does not); a body keeps its step while the step stays in the
  // window; the others are parked deep underground
  drive(d) {
    if (!this.on) return;
    const t = d.time, S = this.buf, xr = d.qpos[0], yr = d.qpos[1];
    for (const c of this.chains) {
      const near = Math.abs(c.y - yr) < 3.0;
      this.state(c, t, S);
      const inWin = (k) => near && S[5 * k + 4] > 0 && Math.abs(c.xd + c.sign * S[5 * k] - xr) < this.WIN;
      for (let j = 0; j < c.owner.length; j++) { const k = c.owner[j]; if (k >= 0 && !inWin(k)) { c.held[k] = -1; c.owner[j] = -1; } }
      let free = 0;
      for (let k = 0; k < this.n; k++) {
        if (c.held[k] >= 0 || !inWin(k)) continue;
        while (free < c.owner.length && c.owner[free] >= 0) free++;
        if (free >= c.owner.length) break; // (the pool covers the window: 2 WIN / pitch steps)
        c.owner[free] = k; c.held[k] = free;
      }
      for (let j = 0; j < c.owner.length; j++) {
        const k = c.owner[j];
        if (k >= 0) {
          d.qpos[c.qx[j]] = c.xd + c.sign * S[5 * k]; d.qpos[c.qz[j]] = S[5 * k + 1] + this.zoff;
          d.qvel[c.vx[j]] = c.sign * c.v * S[5 * k + 2]; d.qvel[c.vz[j]] = c.v * S[5 * k + 3];
        } else {
          d.qpos[c.qx[j]] = c.xd - c.sign * (3.0 + 0.5 * j); d.qpos[c.qz[j]] = -6.0 + this.zoff;
          d.qvel[c.vx[j]] = 0; d.qvel[c.vz[j]] = 0;
        }
      }
    }
  }

  // every control step: the sensors' heightfield gets the steps' top surface over the pits (escalator.py Scene.sensor)
  raster(T, t) {
    if (!this.on) return;
    const e = this.e, S = this.buf, lo = e.lo + this.zoff;
    for (const c of this.chains) {
      const P = c.prof, [q0, q1] = c.cols;
      this.state(c, t, S);
      P.fill(-Infinity);
      for (let k = 0; k < this.n; k++) {
        if (!(S[5 * k + 4] > 0)) continue;
        const uk = S[5 * k], zk = S[5 * k + 1] + this.zoff;
        const xa = c.xd + c.sign * (uk - e.half), xb = c.xd + c.sign * (uk + e.half);
        const a = Math.max(q0, Math.ceil((Math.min(xa, xb) - 1e-6 - T.x0) / T.dx)), b = Math.min(q1, Math.floor((Math.max(xa, xb) + 1e-6 - T.x0) / T.dx));
        for (let q = a; q <= b; q++) if (zk > P[q - q0]) P[q - q0] = zk;
      }
      for (let r = c.rows[0]; r <= c.rows[1]; r++) {
        const row = r * T.nc;
        for (let q = q0; q <= q1; q++) T.h[row + q] = Math.max(P[q - q0], lo);
      }
    }
  }
}
