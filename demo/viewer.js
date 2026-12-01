// three.js rendering of the live-play scene: the terrain tile, the G1 (the locomanipulation site's visual model), the
// SOLE-encoder's latest map painted on the ground where it was made, the policy's map lookups and the last LiDAR sweep.
// MuJoCo is z-up; three is y-up: (x, y, z) -> (x, z, -y).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';

export const toThree = (p) => new THREE.Vector3(p[0], p[2], -p[1]);
export const fromThree = (v) => [v.x, -v.z, v.y];

// paper/style.py SAFETY: fails (0) -> holds (1)
const STOPS = [[0, '#8E1F2F'], [0.18, '#B8323F'], [0.42, '#E9A27E'], [0.55, '#F4EEE2'], [0.72, '#7FC0A6'], [1, '#0D5E50']]
  .map(([s, c]) => [s, new THREE.Color(c)]);
export function safety(v, out = new THREE.Color()) {
  v = Math.min(Math.max(v, 0), 1);
  for (let i = 1; i < STOPS.length; i++) {
    if (v <= STOPS[i][0]) {
      const [s0, c0] = STOPS[i - 1], [s1, c1] = STOPS[i];
      return out.copy(c0).lerp(c1, (v - s0) / (s1 - s0));
    }
  }
  return out.copy(STOPS[STOPS.length - 1][1]);
}

export class Viewer {
  constructor(container) {
    this.container = container;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    this.maxRatio = Math.min(window.devicePixelRatio || 1, 1.5); // sharp enough; a phone at 3x would draw 4x the pixels
    renderer.setPixelRatio(this.maxRatio);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);
    this.renderer = renderer;
    const scene = this.scene = new THREE.Scene();
    scene.background = new THREE.Color(0xeceef1);
    scene.fog = new THREE.Fog(0xeceef1, 10, 26);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.05, 60);
    this.camera.position.set(-2.8, 2.6, 2.6);
    this.controls = new OrbitControls(this.camera, renderer.domElement);
    this.controls.target.set(0.6, 0.6, 0);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 1;
    this.controls.maxDistance = 12;
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8d949c, 1.5));
    const sun = this.sun = new THREE.DirectionalLight(0xffffff, 2.1);
    sun.position.set(3, 6, 2);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024); // only the robot casts shadows (the terrain's own would cost a second terrain pass)
    Object.assign(sun.shadow.camera, { left: -2, right: 2, top: 2, bottom: -2, near: 0.5, far: 20 });
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = 0.02;
    scene.add(sun, sun.target);

    this.world = new THREE.Group();
    this.world.rotation.x = -Math.PI / 2; // MuJoCo frame under it
    scene.add(this.world);
    this.bodyGroups = [];
    this.robotMeshes = [];
    this.raycaster = new THREE.Raycaster();

    // the encoder's map: one quad per cell, draped on the true ground
    this.mapMesh = null;
    // the policy's lookups
    const disc = new THREE.CylinderGeometry(0.035, 0.035, 0.012, 24);
    disc.rotateX(Math.PI / 2); // along MuJoCo z
    this.looks = new THREE.InstancedMesh(disc, new THREE.MeshStandardMaterial({ color: 0x1d2230, roughness: 0.5 }), 16);
    this.looks.count = 0;
    this.looks.frustumCulled = false; // instances move every frame; a stale bounding sphere would cull them
    this.world.add(this.looks);
    // LiDAR points
    this.points = new THREE.Points(new THREE.BufferGeometry(),
      new THREE.PointsMaterial({ color: 0xb8770a, size: 3.5, sizeAttenuation: false, transparent: true, opacity: 0.9, depthWrite: false }));
    this.points.visible = false;
    this.world.add(this.points);
    this.forceLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: 0xd62828, depthTest: false }));
    this.forceLine.renderOrder = 10;
    this.forceLine.visible = false;
    scene.add(this.forceLine);
    this.follow = true;
    this.lastPelvis = null;
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
  }

  resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  // -- terrain -------------------------------------------------------------------------------------------------------
  // The world (or a tile) as chunks of CHUNK x CHUNK cells: every chunk has a coarse mesh (every 4th sample, 10 cm); the
  // chunks near the robot swap in their full-resolution mesh (2.5 cm, MuJoCo's own triangles), built when first needed.
  setTerrain({ h, nx, ny, hscale, unit }) {
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < h.length; k++) { if (h[k] < lo) lo = h[k]; if (h[k] > hi) hi = h[k]; }
    const z = new Float32Array(h.length);
    for (let k = 0; k < h.length; k++) z[k] = (h[k] - lo) * unit; // as the simulator: lowest at 0
    this.zoff = -lo * unit; // world heights -> the simulator's
    this.tile = { nx, ny, dx: hscale, x0: -(nx - 1) * hscale / 2, y0: -(ny - 1) * hscale / 2, z, zmax: (hi - lo) * unit };
    if (this.chunks) for (const c of this.chunks) { for (const m of [c.coarse, c.fine]) if (m) { this.world.remove(m); m.geometry.dispose(); } }
    this.terrainMat = this.terrainMat || new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9, metalness: 0, flatShading: true });
    const C = 160;
    this.chunks = [];
    for (let r0 = 0; r0 < ny - 1; r0 += C) for (let c0 = 0; c0 < nx - 1; c0 += C) {
      const ch = { r0, c0, r1: Math.min(r0 + C, ny - 1), c1: Math.min(c0 + C, nx - 1), fine: null };
      ch.cx = this.tile.x0 + (c0 + ch.c1) / 2 * hscale;
      ch.cy = this.tile.y0 + (r0 + ch.r1) / 2 * hscale;
      ch.coarse = this.chunkMesh(ch, 4);
      this.chunks.push(ch);
    }
    this.fineRadius = Math.min(window.innerWidth, window.innerHeight) < 700 ? 5 : 7;
    this.updateChunks(true);
    this.dirty = true;
    this.clearMap();
  }

  chunkMesh(ch, stride) {
    const T = this.tile, nx = T.nx;
    const cols = [], rows = [];
    for (let c = ch.c0; c < ch.c1; c += stride) cols.push(c);
    cols.push(ch.c1);
    for (let r = ch.r0; r < ch.r1; r += stride) rows.push(r);
    rows.push(ch.r1);
    const w = cols.length, hgt = rows.length;
    const pos = new Float32Array(w * hgt * 3), col = new Float32Array(w * hgt * 3);
    const dark = new THREE.Color('#aeb4be'), light = new THREE.Color('#eaecef'), c = new THREE.Color();
    const zmax = T.zmax || 1;
    for (let j = 0; j < hgt; j++) for (let i = 0; i < w; i++) {
      const k = j * w + i, zz = T.z[rows[j] * nx + cols[i]];
      pos[3 * k] = T.x0 + cols[i] * T.dx; pos[3 * k + 1] = T.y0 + rows[j] * T.dx; pos[3 * k + 2] = zz;
      c.copy(dark).lerp(light, Math.pow(Math.min(Math.max(zz / zmax, 0), 1), 0.45));
      col[3 * k] = c.r; col[3 * k + 1] = c.g; col[3 * k + 2] = c.b;
    }
    const idx = new Uint32Array((w - 1) * (hgt - 1) * 6);
    let q = 0;
    for (let j = 0; j < hgt - 1; j++) for (let i = 0; i < w - 1; i++) {
      const a = j * w + i, b = a + 1, cc = a + w, d = cc + 1; // MuJoCo's split: (x0, y0)-(x1, y1)
      idx[q++] = a; idx[q++] = b; idx[q++] = d; idx[q++] = a; idx[q++] = d; idx[q++] = cc;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
    geo.computeBoundingSphere();
    const m = new THREE.Mesh(geo, this.terrainMat);
    m.receiveShadow = true;
    this.world.add(m);
    return m;
  }

  // full resolution near the robot, coarse elsewhere; at most one new fine mesh per call (no hitches)
  updateChunks(force = false) {
    if (!this.chunks || !this.lastPelvis) { if (force && this.chunks) for (const c of this.chunks) c.coarse.visible = true; return; }
    const px = this.lastPelvis.x, py = -this.lastPelvis.z, R = this.fineRadius;
    let built = 0;
    for (const ch of this.chunks) {
      const near = Math.max(Math.abs(ch.cx - px), Math.abs(ch.cy - py)) < R;
      if (near && !ch.fine && built < 1) { ch.fine = this.chunkMesh(ch, 1); built++; }
      const fine = near && !!ch.fine;
      if (ch.fine) ch.fine.visible = fine;
      ch.coarse.visible = !fine;
    }
    if (built) this.dirty = true;
  }

  groundAt(x, y) {
    const T = this.tile;
    if (!T) return 0;
    const nx = T.nx, u0 = (x - T.x0) / T.dx, v0 = (y - T.y0) / T.dx;
    const c = Math.min(Math.max(Math.floor(u0), 0), nx - 2), r = Math.min(Math.max(Math.floor(v0), 0), T.ny - 2);
    const u = Math.min(Math.max(u0 - c, 0), 1), v = Math.min(Math.max(v0 - r, 0), 1);
    const h = T.z, h00 = h[r * nx + c], h01 = h[r * nx + c + 1], h10 = h[(r + 1) * nx + c], h11 = h[(r + 1) * nx + c + 1];
    return v > u ? h00 + v * (h10 - h00) + u * (h11 - h10) : h00 + u * (h01 - h00) + v * (h11 - h01);
  }

  // -- the encoder's map ------------------------------------------------------------------------------------------------
  clearMap() {
    if (this.mapMesh) { this.world.remove(this.mapMesh); this.mapMesh.geometry.dispose(); this.mapMesh = null; }
  }

  // S (CX * CY) in the pelvis heading frame at the sweep (truth = x, y, z, heading), painted on the true ground
  setMap(meta, S, truth, visible) {
    const { crop_x: [x0], crop_y: [y0], cx, cy } = meta.map;
    const cell = meta.grid.cell;
    if (!this.mapMesh) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(cx * cy * 4 * 3), 3));
      geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(cx * cy * 4 * 3), 3));
      const nrm = new Float32Array(cx * cy * 4 * 3);
      for (let i = 2; i < nrm.length; i += 3) nrm[i] = 1; // lit as flat ground (set once; the cells follow the terrain)
      geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
      const idx = new Uint32Array(cx * cy * 6);
      for (let i = 0; i < cx * cy; i++) {
        const a = 4 * i;
        idx.set([a, a + 1, a + 2, a, a + 2, a + 3], 6 * i);
      }
      geo.setIndex(new THREE.BufferAttribute(idx, 1));
      this.mapMesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, transparent: true,
        opacity: 0.88, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, side: THREE.DoubleSide }));
      this.mapMesh.receiveShadow = false;
      this.world.add(this.mapMesh);
    }
    this.mapMesh.visible = visible;
    const pos = this.mapMesh.geometry.attributes.position.array, col = this.mapMesh.geometry.attributes.color.array;
    const [px, py, , psi] = truth, c = Math.cos(psi), s = Math.sin(psi), col3 = new THREE.Color();
    const half = cell / 2 * 0.94, onMover = [];
    for (let i = 0; i < cx; i++) for (let j = 0; j < cy; j++) {
      const k = i * cy + j;
      const lx = x0 + (i + 0.5) * cell, ly = y0 + (j + 0.5) * cell;
      safety(S[k], col3);
      for (let q = 0; q < 4; q++) {
        const dx = (q === 0 || q === 3 ? -half : half), dy = (q < 2 ? -half : half);
        const wx = px + c * (lx + dx) - s * (ly + dy), wy = py + s * (lx + dx) + c * (ly + dy);
        const v = 3 * (4 * k + q);
        const mz = this.moverZ(wx, wy); // over the moving steps: on their surface, not in the pit beneath them
        pos[v] = wx; pos[v + 1] = wy; pos[v + 2] = (mz !== null ? mz : this.groundAt(wx, wy)) + 0.006;
        if (mz !== null) onMover.push(v);
        col[v] = col3.r; col[v + 1] = col3.g; col[v + 2] = col3.b;
      }
    }
    this.mapMover = Int32Array.from(onMover);
    this.mapMesh.geometry.attributes.position.needsUpdate = true;
    this.mapMesh.geometry.attributes.color.needsUpdate = true;
    this.mapMesh.geometry.computeBoundingSphere();
    this.dirty = true;
  }

  setPoints(pts, visible) {
    this.points.visible = visible && pts.length > 0;
    this.points.geometry.setAttribute('position', new THREE.BufferAttribute(pts, 3));
    this.points.geometry.computeBoundingSphere();
    this.dirty = true;
  }

  setLookups(look, visible) {
    const n = Math.min(look.length / 3, 16), m = new THREE.Matrix4();
    this.looks.count = visible ? n : 0;
    for (let i = 0; i < n; i++) {
      m.makeTranslation(look[3 * i], look[3 * i + 1], look[3 * i + 2] + 0.012);
      this.looks.setMatrixAt(i, m);
    }
    this.looks.instanceMatrix.needsUpdate = true;
    this.dirty = true;
  }

  // -- robot -----------------------------------------------------------------------------------------------------------
  async loadRobot(glbBytes, metaJson, bodyNames) {
    const loader = new GLTFLoader();
    loader.setMeshoptDecoder(MeshoptDecoder);
    const gltf = await loader.parseAsync(glbBytes.buffer.slice(glbBytes.byteOffset, glbBytes.byteOffset + glbBytes.byteLength), '');
    const nodes = {};
    gltf.scene.traverse((o) => { if (o.isMesh) nodes[o.name] = o; });
    const mats = {};
    const byName = Object.fromEntries(bodyNames.map((b, i) => [b, i]));
    this.bodyGroups = bodyNames.map(() => {
      const g = new THREE.Group();
      this.world.add(g);
      return g;
    });
    for (const n of metaJson.nodes) {
      let mesh = nodes[n.node];
      if (!mesh) gltf.scene.traverse((o) => { if (o.isMesh && o.parent && o.parent.name === n.node) mesh = o; });
      if (!mesh || byName[n.body] === undefined) continue;
      const key = n.rgba.join(',');
      if (!mats[key]) {
        const dark = n.rgba[0] < 0.4;
        mats[key] = new THREE.MeshStandardMaterial({ color: new THREE.Color(n.rgba[0], n.rgba[1], n.rgba[2]).convertSRGBToLinear(),
          metalness: dark ? 0.1 : 0.35, roughness: dark ? 0.55 : 0.38 });
      }
      mesh.updateWorldMatrix(true, false);
      const m = new THREE.Mesh(toCreasedNormals(mesh.geometry, Math.PI / 6), mats[key]);
      m.matrixAutoUpdate = false;
      m.matrix.copy(mesh.matrixWorld);
      m.castShadow = true;
      m.receiveShadow = true;
      m.userData.body = byName[n.body];
      this.bodyGroups[byName[n.body]].add(m);
      this.robotMeshes.push(m);
    }
    this.pelvisBody = byName.pelvis;
  }

  // the moving terrain's steps and pallets (demo/sole/escalator.js), drawn from their path at the simulation's time rather
  // than from physics bodies (physics simulates only the ones near the robot): a box each, yellow lines along its sides and
  // its back edge
  addMovers(movers) {
    const steel = new THREE.MeshStandardMaterial({ color: 0x5f636b, metalness: 0.45, roughness: 0.5 });
    const yel = new THREE.MeshStandardMaterial({ color: 0xf2c214, roughness: 0.6 });
    this.movers = movers.map((mv) => {
      const e = mv.e, N = mv.chains.length * mv.n;
      const mat = e.color ? new THREE.MeshStandardMaterial({ color: new THREE.Color(e.color), roughness: 0.85, metalness: 0 }) : steel;
      const mk = (g, m, n) => { const x = new THREE.InstancedMesh(g, m, n); x.frustumCulled = false; x.count = 0; this.world.add(x); return x; };
      const steps = mk(new THREE.BoxGeometry(2 * e.half, e.width, e.box_h).translate(0, 0, -e.box_h / 2), mat, N);
      steps.castShadow = true; steps.receiveShadow = true;
      const strips = e.strips !== false; // the moving pallets: plain wood, no yellow lines
      return { mv, steps, side: mk(new THREE.BoxGeometry(2 * e.half - 0.01, 0.04, 0.004), yel, strips ? 2 * N : 0),
        back: mk(new THREE.BoxGeometry(0.04, e.width - 0.01, 0.004), yel, strips ? N : 0), strips, buf: new Float64Array(4 * N) };
    });
  }

  placeMovers(world, level) {
    for (const M of this.movers || []) M.mv.place(world, level, this.zoff || 0);
  }

  setMovers(t) {
    if (!this.movers || t === undefined) return;
    const m4 = this._m4 || (this._m4 = new THREE.Matrix4());
    for (const M of this.movers) {
      const { mv, steps, side, back, buf, strips } = M;
      if (!mv.on) { steps.count = side.count = back.count = 0; continue; }
      mv.poses(t, buf);
      const e = mv.e, w = e.width / 2 - 0.02;
      let k = 0;
      for (let ci = 0; ci < mv.chains.length; ci++) {
        const sg = mv.chains[ci].sign;
        for (let i = 0; i < mv.n; i++) {
          const o = 4 * (ci * mv.n + i);
          if (!(buf[o + 3] > 0)) continue;
          const x = buf[o], y = buf[o + 1], z = buf[o + 2];
          steps.setMatrixAt(k, m4.makeTranslation(x, y, z));
          if (strips) {
            side.setMatrixAt(2 * k, m4.makeTranslation(x, y + w, z + 0.002));
            side.setMatrixAt(2 * k + 1, m4.makeTranslation(x, y - w, z + 0.002));
            back.setMatrixAt(k, m4.makeTranslation(x + sg * (-e.half + 0.02), y, z + 0.002));
          }
          k++;
        }
      }
      steps.count = k; back.count = strips ? k : 0; side.count = strips ? 2 * k : 0;
      steps.instanceMatrix.needsUpdate = side.instanceMatrix.needsUpdate = back.instanceMatrix.needsUpdate = true;
      // each chain's top surface along u now (2 cm bins; the pit where no step covers), for the map's cells
      M.prof = M.prof || mv.chains.map(() => new Float64Array(Math.ceil(e.top / 0.02)));
      for (let ci = 0; ci < mv.chains.length; ci++) {
        const c = mv.chains[ci], P = M.prof[ci];
        P.fill(e.lo + (this.zoff || 0));
        for (let i = 0; i < mv.n; i++) {
          const o = 4 * (ci * mv.n + i);
          if (!(buf[o + 3] > 0)) continue;
          const u = c.sign * (buf[o] - c.xd), z = buf[o + 2];
          for (let bb = Math.max(0, Math.floor((u - e.half) / 0.02)), b1 = Math.min(P.length - 1, Math.floor((u + e.half) / 0.02)); bb <= b1; bb++) if (z > P[bb]) P[bb] = z;
        }
      }
    }
    // the encoder's map rides on the moving steps: its cells over them follow their surface every frame
    if (this.mapMesh && this.mapMover && this.mapMover.length) {
      const pos = this.mapMesh.geometry.attributes.position.array;
      for (const v of this.mapMover) { const z = this.moverZ(pos[v], pos[v + 1]); if (z !== null) pos[v + 2] = z + 0.006; }
      this.mapMesh.geometry.attributes.position.needsUpdate = true;
    }
  }

  // the moving terrain's surface under (x, y) now (the last frame's), or null off it
  moverZ(x, y) {
    for (const M of this.movers || []) {
      if (!M.mv.on || !M.prof) continue;
      const e = M.mv.e;
      for (let ci = 0; ci < M.mv.chains.length; ci++) {
        const c = M.mv.chains[ci];
        if (Math.abs(y - c.y) >= e.width / 2) continue;
        const u = c.sign * (x - c.xd);
        if (u < 0 || u >= e.top) continue;
        const P = M.prof[ci];
        return P[Math.min(P.length - 1, Math.floor(u / 0.02))];
      }
    }
    return null;
  }

  setPose(pose) {
    for (let b = 1; b < this.bodyGroups.length; b++) {
      const g = this.bodyGroups[b];
      g.position.set(pose[7 * b], pose[7 * b + 1], pose[7 * b + 2]);
      g.quaternion.set(pose[7 * b + 4], pose[7 * b + 5], pose[7 * b + 6], pose[7 * b + 3]);
    }
    const p = this.pelvisBody;
    const pel = toThree([pose[7 * p], pose[7 * p + 1], pose[7 * p + 2]]);
    this.sun.position.set(pel.x - 2, pel.y + 6, pel.z + 2.5);
    this.sun.target.position.copy(pel);
    if (this.follow && this.lastPelvis) {
      const d = pel.clone().sub(this.lastPelvis);
      if (d.length() < 1) { this.camera.position.add(d); this.controls.target.add(d); }
      else { this.controls.target.copy(pel); }
    }
    this.lastPelvis = pel;
    this.dirty = true;
    this.updateChunks();
  }

  resetCamera() {
    if (!this.lastPelvis) return;
    this.controls.target.copy(this.lastPelvis).add(new THREE.Vector3(0.6, -0.3, 0));
    this.camera.position.copy(this.lastPelvis).add(new THREE.Vector3(-2.8, 1.9, 2.4));
  }

  // draws only when something moved (a new simulation frame, the camera); halves the pixel ratio when frames run long
  render(now = performance.now()) {
    const moved = this.controls.update();
    if (!moved && !this.dirty) return false;
    const t0 = performance.now();
    this.renderer.render(this.scene, this.camera);
    this.dirty = false;
    const ms = performance.now() - t0;
    this.drawMs = this.drawMs === undefined ? ms : 0.95 * this.drawMs + 0.05 * ms;
    if (this.drawMs > 12 && this.renderer.getPixelRatio() > 1 && now - (this.lastDrop || 0) > 3000) {
      this.renderer.setPixelRatio(1);
      this.resize();
      this.lastDrop = now;
    }
    return true;
  }

  // -- picking for pushes -------------------------------------------------------------------------------------------------
  ndc(event) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    return new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  }

  pickRobot(event) {
    this.raycaster.setFromCamera(this.ndc(event), this.camera);
    const hit = this.raycaster.intersectObjects(this.robotMeshes, false)[0];
    return hit ? { body: hit.object.userData.body, point: hit.point.clone() } : null;
  }

  dragPoint(event, point) {
    this.raycaster.setFromCamera(this.ndc(event), this.camera);
    const normal = new THREE.Vector3();
    this.camera.getWorldDirection(normal);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, point);
    const out = new THREE.Vector3();
    return this.raycaster.ray.intersectPlane(plane, out) ? out : null;
  }

  showForce(a, b) {
    if (!a) { this.forceLine.visible = false; return; }
    const pos = this.forceLine.geometry.attributes.position;
    pos.setXYZ(0, a.x, a.y, a.z);
    pos.setXYZ(1, b.x, b.y, b.z);
    pos.needsUpdate = true;
    this.forceLine.visible = true;
  }
}
