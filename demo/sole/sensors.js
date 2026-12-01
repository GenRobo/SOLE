// The head sensors of tools/sim2sim_deploy.py, in JavaScript: rays against MuJoCo's heightfield triangles
// (terrain.tri_raycast_np of the SOLE code, one ray at a time) and against the robot's own collision geoms (mj_multiRay, group 0;
// a return that hits the robot first is dropped, as the robot's self-filter does). Ideal sensors: no noise, no dropout.

// The exact first hit of a ray on heights h (rows y, cols x, nr x nc) from (x0, y0) every dx, each cell two triangles
// split along its (x0, y0)-(x1, y1) diagonal; -1 when it misses within [tmin, tmax] or leaves the field. ``hmax``: the
// field's highest point (the part of the ray above it cannot hit anything and is skipped; same result).
export function triRaycast(h, nr, nc, x0, y0, dx, ox, oy, oz, ux, uy, uz, tmin, tmax, hmax = Infinity) {
  const dy = dx;
  const x1 = x0 + (nc - 1) * dx, y1 = y0 + (nr - 1) * dy;
  let ta = tmin, tb = tmax;
  if (ux !== 0) { const a = (x0 - ox) / ux, b = (x1 - ox) / ux; ta = Math.max(ta, Math.min(a, b)); tb = Math.min(tb, Math.max(a, b)); }
  else if (ox < x0 || ox > x1) return -1;
  if (uy !== 0) { const a = (y0 - oy) / uy, b = (y1 - oy) / uy; ta = Math.max(ta, Math.min(a, b)); tb = Math.min(tb, Math.max(a, b)); }
  else if (oy < y0 || oy > y1) return -1;
  if (!(ta <= tb)) return -1;
  // above the highest ground nothing is hit: start where the ray comes down to it, stop where it climbs past it
  if (uz < 0) { if (oz + ta * uz > hmax) ta = Math.max(ta, (hmax - oz) / uz - 1e-6); }
  else if (oz + ta * uz > hmax) return -1;
  else if (uz > 0) tb = Math.min(tb, (hmax - oz) / uz + 1e-6);
  if (!(ta <= tb)) return -1;
  const eps = 1e-9;
  let t0 = ta;
  let c = Math.floor((ox + (t0 + eps) * ux - x0) / dx), r = Math.floor((oy + (t0 + eps) * uy - y0) / dy);
  c = c < 0 ? 0 : c > nc - 2 ? nc - 2 : c;
  r = r < 0 ? 0 : r > nr - 2 ? nr - 2 : r;
  const sx = ux > 0 ? 1 : ux < 0 ? -1 : 0, sy = uy > 0 ? 1 : uy < 0 ? -1 : 0;
  const bu = ux / dx, bv = uy / dy;
  for (;;) {
    const xc = x0 + c * dx, yc = y0 + r * dy;
    const tx = ux > 0 ? (xc + dx - ox) / ux : ux < 0 ? (xc - ox) / ux : Infinity;
    const ty = uy > 0 ? (yc + dy - oy) / uy : uy < 0 ? (yc - oy) / uy : Infinity;
    const s1 = Math.min(tx, ty, tb);
    const i00 = r * nc + c;
    const h00 = h[i00], h01 = h[i00 + 1], h10 = h[i00 + nc], h11 = h[i00 + nc + 1];
    const au = (ox - xc) / dx, av = (oy - yc) / dy;
    const td = bu !== bv ? -(au - av) / (bu - bv) : Infinity;
    const sm = td > t0 && td < s1 ? td : s1;
    for (let seg = 0; seg < 2; seg++) {
      const lo = seg === 0 ? t0 : sm, hi = seg === 0 ? sm : s1;
      if (!(hi > lo)) continue;
      const mid = 0.5 * (lo + hi);
      const upper = av + bv * mid > au + bu * mid;
      let u = au + bu * lo, v = av + bv * lo;
      const g0 = oz + lo * uz - (upper ? h00 + v * (h10 - h00) + u * (h11 - h10) : h00 + u * (h01 - h00) + v * (h11 - h01));
      if (g0 <= 0) return lo;
      u = au + bu * hi; v = av + bv * hi;
      const g1 = oz + hi * uz - (upper ? h00 + v * (h10 - h00) + u * (h11 - h10) : h00 + u * (h01 - h00) + v * (h11 - h01));
      if (g1 <= 0) return lo + (hi - lo) * g0 / (g0 - g1);
    }
    if (!(s1 < tb - eps)) return -1;
    if (tx <= ty + eps) c += sx;
    if (ty <= tx + eps) r += sy;
    t0 = s1;
    if (c < 0 || c > nc - 2 || r < 0 || r > nr - 2) return -1;
  }
}

// Ranges and validity of rays (unit dirs n * 3, world frame) from o: the terrain, unless the robot's body is hit first.
export class Caster {
  constructor(mj, model, terrain) {
    this.mj = mj;
    this.m = model;
    this.terrain = terrain; // {h: Float64Array rows y, nr, nc, x0, y0, dx, hmax}
    this.groups = Uint8Array.of(1, 0, 0, 0, 0, 0);
  }

  // output buffers per ray count (mj_multiRay wants them exactly nray long)
  buffers(n) {
    this.bufs = this.bufs || new Map();
    let b = this.bufs.get(n);
    if (!b) { b = { gid: new this.mj.IntBuffer(n), dist: new this.mj.DoubleBuffer(n) }; this.bufs.set(n, b); }
    return b;
  }

  cast(d, o, dirs, tmin, tmax) {
    const n = dirs.length / 3;
    const T = this.terrain;
    // the highest ground within the rays' reach (tmax around o): no ray can hit above it (same hits, fewer cells walked)
    let hmax = T.hmax;
    if (T.block) {
      const { B, br, bc, max } = T.block, s = B * T.dx;
      const c0 = Math.max(0, Math.floor((o[0] - tmax - T.x0) / s)), c1 = Math.min(bc - 1, Math.floor((o[0] + tmax - T.x0) / s));
      const r0 = Math.max(0, Math.floor((o[1] - tmax - T.y0) / s)), r1 = Math.min(br - 1, Math.floor((o[1] + tmax - T.y0) / s));
      hmax = -Infinity;
      for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) if (max[r * bc + c] > hmax) hmax = max[r * bc + c];
      if (hmax === -Infinity) hmax = T.hmax;
    }
    const t = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      t[k] = triRaycast(T.h, T.nr, T.nc, T.x0, T.y0, T.dx, o[0], o[1], o[2], dirs[3 * k], dirs[3 * k + 1], dirs[3 * k + 2], tmin, tmax, hmax);
    }
    const B = this.buffers(n);
    this.mj.mj_multiRay(this.m, d, Float64Array.from(o), dirs, this.groups, 1, -1, B.gid, B.dist, null, n, tmax);
    const gid = B.gid.GetView(), dist = B.dist.GetView();
    const ok = new Uint8Array(n);
    for (let k = 0; k < n; k++) {
      const body = gid[k] >= 0 && dist[k] < (t[k] > 0 ? t[k] : Infinity);
      ok[k] = t[k] > 0 && !body ? 1 : 0;
    }
    return { t, ok };
  }
}

// The MID-360's recorded scan pattern (azimuth, elevation), read in order from a cursor.
export class Lidar {
  constructor(pattern) {
    this.az = pattern.az;
    this.el = pattern.el;
    this.n = this.az.length;
    this.i = 0;
  }

  // the next n ray directions in the sensor frame (n * 3)
  next(n) {
    const out = new Float64Array(3 * n);
    for (let k = 0; k < n; k++) {
      const j = (this.i + k) % this.n, az = this.az[j], el = this.el[j];
      out[3 * k] = Math.cos(el) * Math.cos(az);
      out[3 * k + 1] = Math.cos(el) * Math.sin(az);
      out[3 * k + 2] = Math.sin(el);
    }
    this.i = (this.i + n) % this.n;
    return out;
  }
}

// sensor-frame directions -> world (R row-major 9)
export function rotateDirs(ds, R) {
  const n = ds.length / 3, out = new Float64Array(ds.length);
  for (let k = 0; k < n; k++) {
    const x = ds[3 * k], y = ds[3 * k + 1], z = ds[3 * k + 2];
    out[3 * k] = R[0] * x + R[1] * y + R[2] * z;
    out[3 * k + 1] = R[3] * x + R[4] * y + R[5] * z;
    out[3 * k + 2] = R[6] * x + R[7] * y + R[8] * z;
  }
  return out;
}
