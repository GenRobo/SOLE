// Drop a foot: per terrain, 3000 drops of the G1 foot and ankle traced in MuJoCo with the paper's probe (the foot on the
// ankle's pitch and roll joints under a load; tools/make_drops.py -> static/data/drops/<id>.json) and the label model's
// foothold affordance. Drops play on their own a few at a time (Pause stops them); a click replays the recorded drop that
// starts nearest the clicked point and tags it with its outcome and the label model's affordance for that drop; the page
// runs no physics.
// The foot and the ankle's pitch link are the G1's own meshes (the live demo's g1_visual.glb), posed as recorded; the load
// (the robot's weight over the ankle, held upright unless a tip knocks it over) is drawn as the bottom of the G1's shin,
// fading out above SHIN_H.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';
import { fetchBytes } from '../../demo/sole/fetch.js';

const DATA = new URL('../data/drops/', import.meta.url);
const ROBOT = new URL('../../demo/assets/robot/', import.meta.url);
const MESHES = { shin: 'g05_left_knee_link', ankle: 'g06_left_ankle_pitch_link', foot: 'g07_left_ankle_roll_link' };
const KNEE_TO_ANKLE = [0, -9.4445e-05, -0.30001]; // the ankle pitch joint in the knee link's frame (robot_world.xml)
const SHIN_H = 0.15; // [m] how much of the shin above the ankle joint is drawn (it fades out by SHIN_H - 0.015)
// paper/style.py SAFETY scale (fails -> holds) and the porcelain-to-graphite terrain base, as sRGB bytes
const STOPS = [[0.0, '#8E1F2F'], [0.18, '#B8323F'], [0.42, '#E9A27E'], [0.55, '#F4EEE2'], [0.72, '#7FC0A6'], [1.0, '#0D5E50']];
const LO = [150, 158, 168], HI = [232, 235, 239];

const root = document.getElementById('drops-demo');
if (root) init(root);

function init(root) {
  const stage = root.querySelector('.drops-stage');
  const msg = root.querySelector('.drops-msg');
  const say = (t) => { msg.textContent = t; };
  let started = false;
  const go = () => { if (!started) { started = true; load(); } };
  // load the data when the demo nears the screen
  new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) go(); }, { rootMargin: '400px 0px' }).observe(stage);

  async function load() {
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch (e) {
      say('This demo needs WebGL, which this browser has turned off.');
      return;
    }
    run(renderer);
  }

  function run(renderer) {
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    stage.prepend(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xeceef1);
    const camera = new THREE.PerspectiveCamera(32, 16 / 9, 0.05, 60);
    camera.position.set(-3.6, 3.1, 2.3);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0.25, -0.25, 0);
    controls.enableDamping = !reduce;
    controls.enablePan = false;
    controls.minDistance = 1.2;
    controls.maxDistance = 9;
    controls.maxPolarAngle = 1.35;
    controls.update();

    scene.add(new THREE.HemisphereLight(0xffffff, 0x8d949c, 1.5));
    const sun = new THREE.DirectionalLight(0xffffff, 1.9);
    sun.position.set(-2.2, 5.0, 2.6);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -2.8, right: 2.8, top: 2.8, bottom: -2.8, near: 0.5, far: 14 });
    sun.shadow.bias = -0.0008;
    sun.shadow.normalBias = 0.01;
    scene.add(sun);

    const dec = (s, T) => { const b = atob(s); const u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
    const lin = (c) => { const s = c / 255; return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; };
    const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
    const SC = STOPS.map(([s, h]) => [s, hex(h)]);
    const scale = (a, out, k) => { // affordance in [0, 1] -> linear RGB
      let j = 1;
      while (j < SC.length - 1 && a > SC[j][0]) j++;
      const [s0, c0] = SC[j - 1], [s1, c1] = SC[j], u = Math.min(1, Math.max(0, (a - s0) / (s1 - s0)));
      for (let c = 0; c < 3; c++) out[k + c] = lin(c0[c] + (c1[c] - c0[c]) * u);
    };

    // -- the foot and ankle: G1 meshes in the body frames (MuJoCo -> three: x, z, -y), a box until they load ---------
    const toThree = new THREE.Matrix4().makeRotationX(-Math.PI / 2);
    const footBox = new THREE.BoxGeometry(0.206, 0.04, 0.072).translate(0.039, -0.02, 0); // the 7-capsule sole's box
    const matFoot = new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 0.1, roughness: 0.55 });
    const matAnkle = new THREE.MeshStandardMaterial({ color: new THREE.Color(0.7, 0.7, 0.7).convertSRGBToLinear(), metalness: 0.35, roughness: 0.38 });
    const matShin = new THREE.MeshStandardMaterial({ color: new THREE.Color(0.7, 0.7, 0.7).convertSRGBToLinear(), metalness: 0.35, roughness: 0.38, transparent: true, alphaTest: 0.04 }); // the faded top never hides a leg behind it
    matShin.onBeforeCompile = (sh) => { // fade out towards the cut, in the shin's own frame (three y = height above the ankle)
      sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying float vH;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvH = position.y;');
      sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vH;')
        .replace('#include <color_fragment>', `#include <color_fragment>\ndiffuseColor.a *= 1.0 - smoothstep(${(SHIN_H - 0.1).toFixed(3)}, ${(SHIN_H - 0.015).toFixed(3)}, vH);`);
    };
    const NMAX = 4000; // drops per terrain at most (the files hold 3000)
    const feet = new THREE.InstancedMesh(footBox, matFoot, NMAX);
    const ankles = new THREE.InstancedMesh(new THREE.BufferGeometry(), matAnkle, NMAX);
    const shins = new THREE.InstancedMesh(new THREE.BufferGeometry(), matShin, NMAX);
    for (const m of [feet, ankles, shins]) { m.castShadow = m !== shins; m.count = 0; m.frustumCulled = false; m.instanceMatrix.setUsage(THREE.DynamicDrawUsage); scene.add(m); }
    feet.setColorAt(0, new THREE.Color());
    (async () => {
      try {
        const buf = await fetchBytes(new URL('g1_visual.glb', ROBOT).href);
        const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), '');
        const find = (name) => { let m = null; gltf.scene.traverse((o) => { if (!m && o.isMesh && (o.name === name || (o.parent && o.parent.name === name))) m = o; }); return m; };
        const bake = (mesh) => {
          mesh.updateWorldMatrix(true, false);
          const g = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld).applyMatrix4(toThree);
          return toCreasedNormals(g, Math.PI / 6);
        };
        const f = find(MESHES.foot), a = find(MESHES.ankle), k = find(MESHES.shin);
        if (f && a) { feet.geometry = bake(f); ankles.geometry = bake(a); }
        if (k) { // the shin's bottom in the load's frame (origin at the ankle pitch joint): triangles below SHIN_H
          k.updateWorldMatrix(true, false);
          const src = k.geometry.toNonIndexed().attributes.position, F = new Float32Array(src.count * 3); // quantized: read as floats
          for (let i = 0; i < src.count; i++) { F[3 * i] = src.getX(i); F[3 * i + 1] = src.getY(i); F[3 * i + 2] = src.getZ(i); }
          const g = new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(F, 3)).applyMatrix4(k.matrixWorld)
            .applyMatrix4(new THREE.Matrix4().makeTranslation(-KNEE_TO_ANKLE[0], -KNEE_TO_ANKLE[1], -KNEE_TO_ANKLE[2]));
          const P = g.attributes.position.array, keep = [];
          for (let t = 0; t < P.length; t += 9) if (Math.max(P[t + 2], P[t + 5], P[t + 8]) < SHIN_H) for (let j = 0; j < 9; j++) keep.push(P[t + j]);
          const cut = new THREE.BufferGeometry();
          cut.setAttribute('position', new THREE.Float32BufferAttribute(keep, 3));
          shins.geometry = toCreasedNormals(cut.applyMatrix4(toThree), Math.PI / 6);
        }
      } catch (e) {
        console.info('drops: the G1 foot meshes did not load, showing the sole as a box', e);
      }
    })();
    const dots = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.02, 0.02, 0.006, 16), new THREE.MeshStandardMaterial({ roughness: 0.5 }), NMAX);
    dots.frustumCulled = false;
    scene.add(dots);
    const C_FOOT = new THREE.Color(0.2, 0.2, 0.2).convertSRGBToLinear(), C_HOLD = new THREE.Color('#16806B'), C_FAIL = new THREE.Color('#B8323F');
    const ZERO = new THREE.Matrix4().makeScale(0, 0, 0);

    // -- one terrain at a time ------------------------------------------------------------------------------------------
    const cache = new Map();
    let T = null; // the shown terrain's data and derived arrays (bodies per frame: nb = 3 load, pitch, foot; 2 pitch, foot)
    let terrain = null, wash = 0, washTo = 0;
    const active = new Map(); // drop -> {t0, rate}
    let placed = new Uint8Array(NMAX), nHold = 0, nFail = 0;
    const nh = root.querySelector('.n-hold'), nfl = root.querySelector('.n-fail'), nAll = root.querySelector('.n-all');
    const tally = () => { nh.textContent = nHold; nfl.textContent = nFail; };
    const v = new THREE.Vector3(), m4 = new THREE.Matrix4(), qt = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1), pv = new THREE.Vector3();
    const toV = (x, y, z, out) => out.set(x - T.cx, z - T.cz, -(y - T.cy)); // MuJoCo (x, y, z) -> three (x, z, -y), centred

    const paint = (t) => {
      const C = terrain.geometry.attributes.color.array, B = T.base, A = T.aff;
      for (let k = 0; k < C.length; k++) C[k] = B[k] * (1 - t) + A[k] * t;
      terrain.geometry.attributes.color.needsUpdate = true;
    };

    function build(D) {
      const Zq = dec(D.z, Uint16Array), AF = dec(D.aff, Uint8Array);
      const { nx, ny } = D, N = nx * ny;
      const nb = D.nb || 2;
      T = { D, nx, ny, nd: D.nd, nf: D.nf, nb, bLoad: nb === 3 ? 0 : -1, bPitch: nb - 2, bFoot: nb - 1, PRED: D.pred ? dec(D.pred, Uint8Array) : null, POS: dec(D.pos, Int16Array), QUAT: dec(D.quat, D.qscale === 127 ? Int8Array : Int16Array), LAB: dec(D.label, Uint8Array),
        REST: dec(D.rest, Int16Array), cx: D.x0 + (nx - 1) * D.step / 2, cy: D.y0 + (ny - 1) * D.step / 2, cz: D.zmin + 0.55,
        base: new Float32Array(N * 3), aff: new Float32Array(N * 3) };
      let zmax = 1;
      for (let k = 0; k < N; k++) if (Zq[k] > zmax) zmax = Zq[k];
      const P = new Float32Array(N * 3);
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        toV(D.x0 + i * D.step, D.y0 + j * D.step, D.zmin + Zq[k] / 1000, v);
        P[3 * k] = v.x; P[3 * k + 1] = v.y; P[3 * k + 2] = v.z;
        const zn = (Zq[k] / zmax) ** 0.8; // pit floors graphite-grey, tops porcelain
        for (let c = 0; c < 3; c++) T.base[3 * k + c] = lin(LO[c] + (HI[c] - LO[c]) * zn);
        scale(AF[k] / 255, T.aff, 3 * k);
      }
      const idx = new Uint32Array((nx - 1) * (ny - 1) * 6);
      let q = 0;
      for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
        const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
        idx[q++] = a; idx[q++] = b; idx[q++] = c; idx[q++] = b; idx[q++] = d; idx[q++] = c;
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(P, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(N * 3), 3));
      geo.setIndex(new THREE.BufferAttribute(idx, 1));
      geo.computeVertexNormals();
      if (terrain) { scene.remove(terrain); terrain.geometry.dispose(); }
      terrain = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0 }));
      terrain.receiveShadow = true;
      terrain.castShadow = true;
      scene.add(terrain);
      paint(wash);
      // a fresh tally: some drops already marked, so the first frame is not empty
      active.clear();
      placed = new Uint8Array(NMAX);
      nHold = 0; nFail = 0;
      for (let i = 0; i < NMAX; i++) dots.setMatrixAt(i, ZERO);
      feet.count = 0; ankles.count = 0; shins.count = 0;
      for (let i = 0; i < Math.min(300, T.nd); i++) place(i);
      dots.instanceMatrix.needsUpdate = true;
      if (nAll) nAll.textContent = String(T.nd);
      // the label model against the simulated outcomes on this terrain (affordance >= 0.5 means it predicts a hold)
      T.agree = T.PRED ? T.LAB.reduce((n, l, i) => n + ((T.PRED[i] >= 128) === (l === 0) ? 1 : 0), 0) / T.nd : null;
      T.order = shuffle([...Array(T.nd).keys()].filter((i) => !placed[i]));
      nextAt = 0;
      tags.forEach((g) => g.el.remove());
      tags.length = 0;
      tally();
    }

    // the pose of drop i's body b (T.bLoad, T.bPitch, T.bFoot) at frame f, lifted by `lift` m, into m4
    const pose = (i, f, b, lift) => {
      const o = ((i * T.nf + f) * T.nb + b) * 3, o4 = ((i * T.nf + f) * T.nb + b) * 4, P = T.POS, Q = T.QUAT;
      toV(P[o] / 1000, P[o + 1] / 1000, P[o + 2] / 1000 + lift, pv);
      qt.set(Q[o4 + 1], Q[o4 + 3], -Q[o4 + 2], Q[o4]).normalize(); // int8 x 127 or int16 x 1e4: the scale drops out
      return m4.compose(pv, qt, one);
    };
    function place(i) {
      if (placed[i]) return;
      placed[i] = 1;
      const R = T.REST;
      toV(R[3 * i] / 1000, R[3 * i + 1] / 1000, R[3 * i + 2] / 1000 - 0.02, pv);
      dots.setMatrixAt(i, m4.makeTranslation(pv.x, pv.y, pv.z));
      const hold = T.LAB[i] === 0;
      dots.setColorAt(i, hold ? C_HOLD : C_FAIL);
      if (hold) nHold++; else nFail++;
      dots.instanceMatrix.needsUpdate = true;
      dots.instanceColor.needsUpdate = true;
    }
    const start = (i, delay, rate) => {
      if (placed[i] || active.has(i)) return;
      active.set(i, { t0: performance.now() / 1000 + delay, rate });
    };

    // drops play on their own while the demo is on screen: one every GAP s, in a shuffled order
    const GAP = 0.22;
    let playing = !reduce, nextAt = 0;
    const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
    const stream = (now) => {
      if (!playing || !T) return;
      if (now < nextAt) return;
      nextAt = Math.max(nextAt + GAP, now - 1);
      while (T.order.length) { const i = T.order.pop(); if (!placed[i] && !active.has(i)) { start(i, 0, 1); break; } }
    };

    // the tags on clicked drops: the outcome and the label model's affordance, shown once the foot has settled
    const tags = [];
    const pv2 = new THREE.Vector3();
    const tagFor = (i) => {
      const el = document.createElement('p');
      const hold = T.LAB[i] === 0;
      el.className = `drops-tag ${hold ? 'hold' : 'fail'}`;
      el.setAttribute('aria-hidden', 'true');
      el.innerHTML = '';
      const w = T.D.labels[T.LAB[i]];
      el.append(w.charAt(0).toUpperCase() + w.slice(1));
      if (T.PRED) { const sm = document.createElement('small'); sm.textContent = `label model ${(T.PRED[i] / 255).toFixed(2)}`; el.append(sm); }
      el.hidden = true;
      stage.append(el);
      tags.push({ i, el, until: 0 });
    };
    const placeTags = (now) => {
      const r = stage.getBoundingClientRect();
      for (let k = tags.length - 1; k >= 0; k--) {
        const g = tags[k];
        if (!placed[g.i] && !(active.get(g.i) || {}).settled) continue;
        if (!g.until) { g.until = now + 3.2; g.el.hidden = false; }
        if (now > g.until) { g.el.remove(); tags.splice(k, 1); continue; }
        const R = T.REST;
        toV(R[3 * g.i] / 1000, R[3 * g.i + 1] / 1000, R[3 * g.i + 2] / 1000 + 0.2, pv2);
        pv2.project(camera);
        g.el.style.left = `${((pv2.x + 1) / 2) * r.width}px`;
        g.el.style.top = `${((1 - pv2.y) / 2) * r.height}px`;
        g.el.classList.toggle('fading', now > g.until - 0.4);
      }
    };

    // each frame: the drops in flight fill the first instances (the meshes are detailed: only these are drawn)
    const LEAD = 0.22, HOLD = 0.7, LIFT = 0.18;
    const step = (now) => {
      if (!T) return;
      stream(now);
      const dur = T.D.dt * T.nf;
      let k = 0;
      const changed = active.size > 0 || feet.count > 0;
      for (const [i, s] of active) {
        const t = (now - s.t0) * s.rate;
        if (t < 0) continue;
        if (reduce || t > LEAD + dur + HOLD) { place(i); active.delete(i); continue; }
        let f = 0, lift = 0, settled = false;
        if (t < LEAD) { const u = 1 - t / LEAD; lift = LIFT * u * u; }
        else if (t < LEAD + dur) f = Math.min(T.nf - 1, Math.floor((t - LEAD) / T.D.dt));
        else { f = T.nf - 1; settled = true; s.settled = true; }
        if (T.bLoad >= 0) shins.setMatrixAt(k, pose(i, f, T.bLoad, lift));
        ankles.setMatrixAt(k, pose(i, f, T.bPitch, lift));
        feet.setMatrixAt(k, pose(i, f, T.bFoot, lift));
        feet.setColorAt(k, settled ? (T.LAB[i] === 0 ? C_HOLD : C_FAIL) : C_FOOT);
        k++;
      }
      if (changed) {
        feet.count = k; ankles.count = k; shins.count = T.bLoad >= 0 ? k : 0;
        feet.instanceMatrix.needsUpdate = true; ankles.instanceMatrix.needsUpdate = true; shins.instanceMatrix.needsUpdate = true;
        if (feet.instanceColor) feet.instanceColor.needsUpdate = true;
        tally();
      }
      if (tags.length) placeTags(now);
    };

    // click to drop: the recorded drop whose release point is nearest
    const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
    let down = null;
    const el = renderer.domElement;
    el.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, t: performance.now() }; });
    el.addEventListener('pointerup', (e) => {
      if (!T || !down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 6 || performance.now() - down.t > 500) { down = null; return; }
      down = null;
      const r = el.getBoundingClientRect();
      ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, camera);
      const hit = ray.intersectObject(terrain, false)[0];
      if (!hit) return;
      const wx = hit.point.x + T.cx, wy = -hit.point.z + T.cy;
      let best = -1, bd = 1e9;
      for (let i = 0; i < T.nd; i++) {
        const o = (i * T.nf * T.nb + T.bFoot) * 3, dx = T.POS[o] / 1000 - wx, dy = T.POS[o + 1] / 1000 - wy, d2 = dx * dx + dy * dy; // the foot at frame 0
        if (!placed[i] && !active.has(i) && d2 < bd) { bd = d2; best = i; }
      }
      if (best < 0 || Math.sqrt(bd) > 0.3) { say('No unused drop starts near that point. Try the middle of the tile.'); return; }
      start(best, 0, 0.5);
      tagFor(best);
      const lab = T.LAB[best], word = T.D.labels[lab], pr = T.PRED ? ` The label model gave it ${(T.PRED[best] / 255).toFixed(2)}, its estimate of the chance that a foot holds there.` : '';
      setTimeout(() => say(lab === 0 ? `This foot holds.${pr}` : `This foot ${word}.${pr}`), reduce ? 0 : 2 * (LEAD + T.D.dt * T.nf) * 1000);
    });

    const pb = root.querySelector('.drops-play');
    const setPlaying = (on) => {
      playing = on && !reduce;
      if (!pb) return;
      pb.setAttribute('aria-pressed', String(!playing));
      pb.textContent = playing ? 'Pause' : 'Play';
    };
    if (pb) pb.addEventListener('click', () => setPlaying(!playing));
    setPlaying(playing);
    const all = root.querySelector('.drops-all');
    if (all) all.addEventListener('click', () => {
      if (!T) return;
      for (let i = 0; i < T.nd; i++) if (!active.has(i)) place(i);
      tally();
      say(`All ${T.nd} outcomes: teal where the foot held, red where it tipped, slipped or fell.`);
    });
    const lb = root.querySelector('.drops-labels');
    lb.addEventListener('click', () => {
      const on = lb.getAttribute('aria-pressed') !== 'true';
      lb.setAttribute('aria-pressed', String(on));
      lb.classList.toggle('on', on);
      washTo = on ? 1 : 0;
      if (reduce && terrain) { wash = washTo; paint(wash); }
      const ag = T && T.agree != null ? ` On this terrain it agrees with ${Math.round(T.agree * 100)}% of the ${T.nd} drops.` : '';
      say(on ? `The label model, trained on drops like these, colors each point by how likely a foot holds there.${ag}` : 'Click the terrain to drop a foot there.');
    });
    root.querySelector('.drops-clear').addEventListener('click', () => {
      if (!T) return;
      active.clear(); placed.fill(0); nHold = 0; nFail = 0;
      for (let i = 0; i < NMAX; i++) dots.setMatrixAt(i, ZERO);
      feet.count = 0; ankles.count = 0; shins.count = 0;
      dots.instanceMatrix.needsUpdate = true;
      T.order = shuffle([...Array(T.nd).keys()]);
      tags.forEach((g) => g.el.remove());
      tags.length = 0;
      tally();
      say('Click the terrain to drop a foot there.');
    });

    // the terrain chips
    const chips = [...root.querySelectorAll('.drops-terrains [data-id]')];
    let want = null;
    const show = async (id) => {
      want = id;
      chips.forEach((c) => c.setAttribute('aria-pressed', String(c.dataset.id === id)));
      const name = chips.find((c) => c.dataset.id === id)?.textContent || id;
      if (!cache.has(id)) say(`Loading ${name.toLowerCase()}…`);
      let D;
      try {
        if (!cache.has(id)) cache.set(id, fetch(new URL(`${id}.json`, DATA)).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }));
        D = await cache.get(id);
      } catch (e) {
        cache.delete(id);
        say(`The drops on ${name.toLowerCase()} did not load.`);
        return;
      }
      if (want !== id) return; // another terrain was picked meanwhile
      build(D);
      root.classList.add('ready');
      say('Click the terrain to drop a foot there.');
    };
    chips.forEach((c) => c.addEventListener('click', () => show(c.dataset.id)));
    root.__drops = { feet, ankles, shins, terrain: () => T && T.D.id }; // for tests
    show((chips.find((c) => c.getAttribute('aria-pressed') === 'true') || chips[0] || { dataset: { id: 'rocks' } }).dataset.id);

    const resize = () => {
      const w = stage.clientWidth, h = stage.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    new ResizeObserver(resize).observe(stage);
    resize();
    let visible = true;
    new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(stage);
    let last = performance.now() / 1000;
    const loop = () => {
      requestAnimationFrame(loop);
      const now = performance.now() / 1000, dt = Math.min(0.1, now - last);
      last = now;
      if (!visible) return;
      if (terrain && wash !== washTo) { wash = washTo > wash ? Math.min(washTo, wash + dt / 1.2) : Math.max(washTo, wash - dt / 1.2); paint(wash); }
      step(now);
      controls.update();
      renderer.render(scene, camera);
    };
    loop();
  }
}
