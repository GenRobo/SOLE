// Live play: the deployed SOLE system (policy + SOLE-encoder) in MuJoCo (WASM), simulated in two workers
// (sole/sim_worker.js, sole/perc_worker.js); this thread draws and takes the controls.
//
// Driving: hold W or the up arrow to walk (Shift: 1 m/s), A / D or the side arrows to turn, S or the down arrow to stop.
// The keys work while the pointer is over the demo, after a click in it, or in full screen; they never scroll the page
// then. Until the first key the robot walks on its own at the speed slider's value. The on-stage pad does the same by touch.
import { Viewer, fromThree } from './viewer.js';
import { fetchBytes } from './sole/fetch.js';
import { Escalator } from './sole/escalator.js';

const BASE = new URL('./assets/sole/', import.meta.url);
const ROBOT = new URL('./assets/robot/', import.meta.url);
const ORT = new URL('../vendor/ort/', import.meta.url);
const MJ = new URL('../vendor/mujoco/', import.meta.url);
const PARAMS = new URLSearchParams(location.search);

const LABELS = {
  flat: 'Flat', rough: 'Rough', slopes: 'Slopes', waves: 'Waves', ame_rough: 'Rough mounds', rubble: 'Rubble',
  stairs_up: 'Stairs up', stairs_down: 'Stairs down', stairs_irregular: 'Irregular stairs', stairs_rand: 'Random stairs',
  climb_up: 'Climb up', climb_down: 'Climb down', gaps: 'Gaps', gaps_rand: 'Random gaps', gaps_wide: 'Wide gaps',
  concentric_gaps: 'Ring gaps', hurdles: 'Hurdles', obstacles: 'Obstacles', stones: 'Stepping stones',
  stones_rand: 'Random stones', ame_stones: 'Small stones', beams: 'Beams', beam_balance: 'Balance beam', slats: 'Slats',
  boulders: 'Boulders', rocks: 'Rocks', ridges: 'Ridges', scatter: 'Scattered blocks', patchwork: 'Patchwork', mixed: 'Mixed',
  ame_boxes: 'Boxes', ame_pallets: 'Pallets', pallets_wys: 'Pallet gaps', consecutive: 'Gap series',
  escalator: 'Escalator', walkway: 'Moving walkways', moving_pallets: 'Moving pallets',
};
const ROW_NAMES = ['Ground', 'Steps', 'Gaps', 'Sparse footholds', 'Rough and blocky', 'Boxes and pallets', 'Moving']; // world.tiles[].group
const LEVEL_WORD = { 2: 'easy', 5: 'medium', 8: 'hard' };
const START = 'escalator'; // start on the moving terrain
const TURN_RATE = 0.6; // rad/s while a turn key is held
const RUN = 1.0; // m/s with Shift: the top of the policy's command range (meta cmd.vx)
const PUSH_K = 400, PUSH_MAX = 300; // N/m, N
// key -> pad action
const KEYS = {
  w: 'up', arrowup: 'up', s: 'down', arrowdown: 'down', a: 'left', arrowleft: 'left', d: 'right', arrowright: 'right',
};

const $ = (s) => document.querySelector(s);

class Play {
  constructor() {
    this.tile = -1; // the terrain the robot is on (world.tiles index)
    this.level = 5;
    this.vx = 0.6;
    this.auto = true; // walks on its own until a walking key is pressed
    this.held = new Set(); // pad actions held (keys or touch)
    this.shift = false;
    this.show = { map: true, lidar: false };
    this.drag = null;
    this.paused = false;
    this.armed = false; // keys drive the robot (pointer over the demo, a click in it, or full screen)
    this.hover = false;
    this.lastCmd = '';
  }

  progress(frac, label) {
    $('#play-loading .bar span').style.width = `${Math.round(frac * 100)}%`;
    if (label) $('#play-loading p').textContent = `${label}…`;
  }

  fail(message) {
    const el = $('#play-loading');
    el.classList.remove('hidden');
    el.classList.add('error');
    el.querySelector('p').textContent = `The live demo could not start here: ${message}`;
  }

  start() {
    if (this.worker) return;
    this.progress(0.02, 'Starting');
    this.viewer = new Viewer($('#play-viewer'));
    this.worker = new Worker(new URL('./sole/sim_worker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = (ev) => this.onMessage(ev.data);
    this.worker.onerror = (e) => this.fail(e.message || 'the simulator thread stopped');
    this.worker.postMessage({ type: 'init', base: BASE.href, ortBase: ORT.href, mjBase: MJ.href, gpu: PARAMS.get('gpu') || 'auto', encoder: PARAMS.get('encoder') || 'auto' });
    this.bindControls();
    this.bindKeys();
    const loop = (now) => { this.viewer.render(now); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  async onMessage(m) {
    switch (m.type) {
      case 'progress': this.progress(m.frac, m.label); break;
      case 'ready': {
        this.meta = m.meta;
        this.world = m.world;
        this.progress(0.95, 'Loading the robot');
        const [glb, vis] = await Promise.all([fetchBytes(new URL('g1_visual.glb', ROBOT).href),
          fetch(new URL('g1_visual.json', ROBOT)).then((r) => r.json())]);
        await this.viewer.loadRobot(glb, vis, m.bodies);
        this.viewer.addMovers((m.world.movers || ['escalator', 'walkway']).filter((k) => m.world[k]).map((k) => new Escalator(m.world[k], k)));
        this.buildPicker();
        this.sendCmd(true);
        this.worker.postMessage({ type: 'level', level: this.level, tile: this.homeTile(this.level) });
        break;
      }
      case 'terrain':
        this.level = m.level;
        this.viewer.setTerrain(m);
        this.viewer.placeMovers(this.world, m.level);
        this.minimap.setTerrain(m);
        this.fillMenu();
        this.label();
        $('#play-loading').classList.add('hidden');
        this.firstFrame = true;
        break;
      case 'frame':
        this.viewer.setPose(m.pose);
        this.viewer.setMovers(m.time);
        if (this.firstFrame) { this.viewer.resetCamera(); this.firstFrame = false; }
        this.viewer.setLookups(m.look, this.show.map);
        this.hud(m);
        if (m.tile !== this.tile) { this.tile = m.tile; this.label(); }
        this.minimap.setRobot(m.pelvis, m.tile, this.yawOf(m.pose));
        if (this.drag) this.updatePush();
        break;
      case 'map':
        this.viewer.setMap(this.meta, m.S, m.truth, this.show.map);
        if (this.show.lidar) this.viewer.setPoints(m.points, true);
        break;
      case 'status':
        if (m.event === 'fell') this.flash('Fell. Starting again', 'bad');
        else if (m.event === 'edge') this.flash('Edge of the world. Back to this terrain', 'good');
        else if (m.event === 'respawn') this.firstFrame = true;
        else if (m.event === 'backend') { this.backendNote = m.note; console.info(`SOLE-encoder on ${m.name}: ${m.note || ''}`); }
        break;
      case 'error': this.fail(m.message.split('\n')[0]); console.error(m.message); break;
      default: break;
    }
  }

  yawOf(pose) {
    const b = this.viewer.pelvisBody || 1, w = pose[7 * b + 3], x = pose[7 * b + 4], y = pose[7 * b + 5], z = pose[7 * b + 6];
    return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  }

  hud(m) {
    const now = performance.now();
    if (now - (this.hudAt || 0) < 250) return;
    this.hudAt = now;
    const sp = $('#play-speed');
    const slow = m.speed < 0.95 && !this.paused;
    sp.hidden = !slow;
    if (slow) { sp.textContent = `${m.speed.toFixed(2)}× real time`; sp.dataset.state = 'slow'; }
    const ps = $('#play-stats'); // (the page may leave the encoder's timing out)
    if (ps && m.enc > 0) ps.textContent = `Encoder: ${m.encText}. Maps reach the policy ${(m.age * 20).toFixed(0)} ms after their sweep.`;
  }

  place(i, hover = false) {
    const el = $('#play-place'), t = this.world && this.world.tiles[i];
    if (!el) return;
    if (!t) { el.textContent = ''; return; }
    el.innerHTML = '';
    el.append(`${hover ? '' : 'Now on '}${LABELS[t.kind] || t.kind}`);
    if (!t.trained) { const s = document.createElement('span'); s.className = 'unseen'; s.textContent = ', never seen in training'; el.append(s); }
  }

  label() {
    const t = this.world && this.world.tiles[this.tile];
    $('#play-terrain').textContent = t ? `${LABELS[t.kind] || t.kind}, ${LEVEL_WORD[this.level]}` : `Between terrains, ${LEVEL_WORD[this.level]}`;
    if (t) $('#play-all').value = String(this.tile);
    if (!this.minimap || this.minimap.hover < 0) this.place(this.tile);
  }

  flash(text, state) {
    const el = $('#play-terrain');
    el.textContent = text;
    el.dataset.state = state;
    clearTimeout(this.flashTimer);
    this.flashTimer = setTimeout(() => { this.label(); delete el.dataset.state; }, 1600);
  }

  // teleport: the robot stands at the terrain's centre facing +x, along its row of terrains
  goTo(i) {
    this.viewer.clearMap();
    this.worker.postMessage({ type: 'teleport', tile: i });
    if (window.matchMedia('(max-width: 900px)').matches) $('#play-stage').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    this.setAuto(true); // it walks on its own until a key takes over
  }

  // the terrains the policy crosses at a level (the world leaves the others out for now)
  shown(t, level = this.level) { return !!t && (!t.levels || t.levels.includes(level)); }

  // where a level starts: the start terrain, or the first one shown at that level
  homeTile(level) {
    const T = this.world.tiles, i = T.findIndex((t) => t.kind === START);
    return this.shown(T[i], level) ? i : Math.max(0, T.findIndex((t) => this.shown(t, level)));
  }

  setLevel(level) {
    this.level = level;
    this.viewer.clearMap();
    const keep = this.tile >= 0 && this.shown(this.world.tiles[this.tile], level);
    this.worker.postMessage({ type: 'level', level, tile: keep ? this.tile : this.homeTile(level) });
    document.querySelectorAll('#play-level button').forEach((b) => b.classList.toggle('on', Number(b.dataset.level) === level));
    this.setAuto(true);
  }

  randomTile() {
    const pool = this.world.tiles.map((t, i) => i).filter((i) => i !== this.tile && this.world.tiles[i].kind !== 'flat'
      && this.shown(this.world.tiles[i]));
    const i = pool[Math.floor(Math.random() * pool.length)];
    $('#play-random').classList.add('rolling');
    setTimeout(() => $('#play-random').classList.remove('rolling'), 600);
    this.goTo(i);
  }

  // a button for the moving terrain beside the random one: the escalator, the walkways, the moving pallets in turn
  movingTile() {
    const W = this.world, kinds = W.movers || [];
    const pool = W.tiles.map((t, i) => i).filter((i) => kinds.includes(W.tiles[i].kind) && this.shown(W.tiles[i]));
    if (!pool.length) return;
    const at = pool.indexOf(this.tile);
    this.goTo(pool[(at + 1) % pool.length]);
  }

  // the world map (click a terrain to go there) and a menu of every terrain by name
  buildPicker() {
    this.minimap = new Minimap($('#play-minimap'), this.world, (i) => this.goTo(i), (i) => {
      const t = this.world.tiles[i];
      return `${LABELS[t.kind] || t.kind}${t.trained ? '' : ', never seen in training'}`;
    }, (i) => this.place(i >= 0 ? i : this.tile, i >= 0), (t) => this.shown(t));
    $('#play-all').onchange = () => this.goTo(Number($('#play-all').value));
    this.fillMenu();
  }

  fillMenu() {
    const all = $('#play-all');
    all.innerHTML = '';
    for (let r = 0; r < ROW_NAMES.length; r++) {
      const g = document.createElement('optgroup');
      g.label = ROW_NAMES[r];
      this.world.tiles.forEach((t, i) => {
        if (t.group !== r || !this.shown(t)) return;
        const o = document.createElement('option');
        o.value = String(i);
        o.textContent = `${LABELS[t.kind] || t.kind}${t.trained ? '' : ' (never in training)'}`;
        g.appendChild(o);
      });
      if (g.children.length) all.appendChild(g);
    }
    if (this.shown(this.world.tiles[this.tile])) all.value = String(this.tile);
  }

  // -- the command -----------------------------------------------------------------------------------------------------
  command() {
    const speed = this.shift ? RUN : this.vx;
    const walk = this.held.has('up') || (this.auto && !this.held.has('down'));
    const turn = (this.held.has('left') ? 1 : 0) - (this.held.has('right') ? 1 : 0);
    return { vx: walk ? speed : 0, yawRate: turn * TURN_RATE };
  }

  sendCmd(force = false) {
    if (!this.worker) return;
    const c = this.command();
    const key = `${c.vx}|${c.yawRate}`;
    if (!force && key === this.lastCmd) return;
    this.lastCmd = key;
    this.worker.postMessage({ type: 'cmd', ...c });
    document.querySelectorAll('#play-pad button').forEach((b) => b.classList.toggle('on', this.held.has(b.dataset.key)));
  }

  setAuto(on) {
    this.auto = on;
    this.sendCmd();
  }

  press(action, down) {
    if (down) {
      if (this.held.has(action)) return;
      this.held.add(action);
      $('#play-hint').classList.add('gone');
      if (action === 'up' || action === 'down') this.setAuto(false);
    } else {
      this.held.delete(action);
    }
    this.sendCmd();
  }

  arm(on) {
    this.armed = on;
    $('#play-stage').classList.toggle('armed', on);
  }

  keysActive() {
    return this.armed || this.hover || $('#play-demo').classList.contains('is-fullscreen');
  }

  bindKeys() {
    const demo = $('#play-demo');
    const stage = $('#play-stage');
    demo.addEventListener('pointerenter', () => { this.hover = true; stage.classList.add('hover'); });
    demo.addEventListener('pointerleave', () => { this.hover = false; stage.classList.remove('hover'); });
    demo.addEventListener('pointerdown', () => this.arm(true));
    // a click anywhere else, or the demo scrolling out of view, hands the keys back to the page
    document.addEventListener('pointerdown', (e) => { if (!demo.contains(e.target)) this.arm(false); });
    new IntersectionObserver((es) => { if (!es[0].isIntersecting) { this.arm(false); this.releaseAll(); } }, { threshold: 0.25 }).observe(demo);
    window.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === 'shift') { this.shift = true; this.sendCmd(); return; }
      if (!this.keysActive()) return;
      const tag = (e.target && e.target.tagName) || '';
      if (tag === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
      if (KEYS[k]) { e.preventDefault(); if (!e.repeat) this.press(KEYS[k], true); return; }
      if (e.repeat) return;
      if (k === ' ') { e.preventDefault(); $('#play-pause').click(); }
      else if (k === 'r') $('#play-restart').click();
      else if (k === 't') this.randomTile();
      else if (k === 'm') $('#play-map').click();
      else if (k === 'l') $('#play-lidar').click();
    });
    window.addEventListener('keyup', (e) => {
      const k = e.key.toLowerCase();
      if (k === 'shift') { this.shift = false; this.sendCmd(); return; }
      if (KEYS[k]) this.press(KEYS[k], false);
    });
    window.addEventListener('blur', () => this.releaseAll());
    // the pad: hold a key cap with the mouse or a finger
    document.querySelectorAll('#play-pad button').forEach((b) => {
      const on = (e) => { e.preventDefault(); e.stopPropagation(); b.setPointerCapture?.(e.pointerId); this.arm(true); this.press(b.dataset.key, true); };
      const off = () => this.press(b.dataset.key, false);
      b.addEventListener('pointerdown', on);
      b.addEventListener('pointerup', off);
      b.addEventListener('pointercancel', off);
      b.addEventListener('lostpointercapture', off);
    });
  }

  releaseAll() {
    this.held.clear();
    this.shift = false;
    this.sendCmd();
  }

  bindControls() {
    $('#play-random').onclick = () => this.randomTile();
    if ($('#play-moving')) $('#play-moving').onclick = () => this.movingTile();
    document.querySelectorAll('#play-level button').forEach((b) => {
      b.onclick = () => this.setLevel(Number(b.dataset.level));
    });
    const toggle = (id, fn) => {
      const b = $(id);
      b.onclick = () => {
        const on = b.getAttribute('aria-pressed') !== 'true';
        b.setAttribute('aria-pressed', String(on));
        b.classList.toggle('on', on);
        fn(on);
      };
    };
    toggle('#play-map', (on) => {
      this.show.map = on;
      if (this.viewer.mapMesh) this.viewer.mapMesh.visible = on;
      this.viewer.setLookups(new Float32Array(0), false);
      $('#play-legend').hidden = !on;
      this.viewer.dirty = true;
    });
    toggle('#play-lidar', (on) => {
      this.show.lidar = on;
      this.viewer.points.visible = on;
      this.viewer.dirty = true;
      this.worker.postMessage({ type: 'show', lidar: on });
    });
    $('#play-restart').onclick = () => this.goTo(Math.max(this.tile, 0));
    $('#play-pause').onclick = () => {
      this.paused = !this.paused;
      const b = $('#play-pause');
      b.setAttribute('aria-pressed', String(this.paused));
      b.setAttribute('aria-label', this.paused ? 'Resume' : 'Pause');
      b.title = this.paused ? 'Resume (space)' : 'Pause (space)';
      $('#play-stage').classList.toggle('paused', this.paused);
      if (this.paused) { $('#play-terrain').textContent = 'Paused'; } else this.label();
      this.worker.postMessage({ type: 'pause', on: this.paused });
    };
    // buttons keep the keyboard on the robot (focus goes back to the stage)
    document.querySelectorAll('#play .panel button, #play .hud button').forEach((el) => {
      el.addEventListener('click', () => $('#play-stage').focus({ preventScroll: true }));
    });
    // pushes: drag the robot; the force pulls the grabbed point toward the pointer
    const stage = $('#play-stage');
    const el = this.viewer.renderer.domElement;
    el.addEventListener('pointerdown', (e) => {
      stage.focus({ preventScroll: true });
      const hit = this.viewer.pickRobot(e);
      if (!hit) return;
      const g = this.viewer.bodyGroups[hit.body];
      this.drag = { body: hit.body, local: g.worldToLocal(hit.point.clone()), event: e };
      this.viewer.controls.enabled = false;
      el.setPointerCapture(e.pointerId);
    });
    el.addEventListener('pointermove', (e) => { if (this.drag) { this.drag.event = e; this.updatePush(); } });
    const end = () => {
      if (!this.drag) return;
      this.drag = null;
      this.viewer.controls.enabled = true;
      this.viewer.showForce(null);
      this.viewer.dirty = true;
      this.worker.postMessage({ type: 'push', body: -1 });
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
    // full screen: static/js/main.js (#btn-fullscreen), as on the locomanipulation page; the viewer follows the size
  }

  updatePush() {
    const d = this.drag, g = this.viewer.bodyGroups[d.body];
    const anchor = g.localToWorld(d.local.clone());
    const p = this.viewer.dragPoint(d.event, anchor) || anchor;
    const f = p.clone().sub(anchor).multiplyScalar(PUSH_K);
    if (f.length() > PUSH_MAX) f.setLength(PUSH_MAX);
    this.viewer.showForce(anchor, p);
    this.viewer.dirty = true;
    this.worker.postMessage({ type: 'push', body: d.body, point: fromThree(anchor), force: fromThree(f) });
  }
}

// The world from above: a hillshade of this level's block of terrains (each level packs the ones it shows, so the map has
// no holes), each terrain outlined (hatched: never in training; the key is under the map), the robot as an arrow along its
// heading. Click (or tap) a terrain to go there; hovering names it in the line under the map. The box keeps the tallest
// level's height, so the panel does not move when the difficulty changes; a shorter block sits in its middle.
class Minimap {
  constructor(canvas, world, onPick, nameOf, onHover, shown = () => true) {
    this.c = canvas;
    this.w = world;
    this.shown = shown;
    this.nameOf = nameOf;
    this.robot = null;
    this.yaw = 0;
    this.tile = -1;
    this.hover = -1;
    this.level = null;
    this.boxH = Math.max(...Object.values(world.layout).map((l) => l.cells[3] - l.cells[2])); // [cells]
    canvas.style.aspectRatio = `${world.nx} / ${this.boxH}`;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const size = () => {
      const s = canvas.clientWidth || 260;
      canvas.width = Math.round(s * dpr);
      canvas.height = Math.round(s * dpr * this.boxH / world.nx);
      this.draw();
    };
    new ResizeObserver(size).observe(canvas);
    size();
    const pick = (e) => {
      const r = canvas.getBoundingClientRect();
      return this.tileAt(((e.clientX - r.left) / r.width), ((e.clientY - r.top) / r.height));
    };
    canvas.addEventListener('click', (e) => { const i = pick(e); if (i >= 0) onPick(i); });
    canvas.addEventListener('mousemove', (e) => {
      const i = pick(e);
      if (i === this.hover) return;
      this.hover = i;
      canvas.title = i >= 0 ? nameOf(i) : '';
      onHover(i);
      this.draw();
    });
    canvas.addEventListener('mouseleave', () => { this.hover = -1; onHover(-1); this.draw(); });
  }

  // this level's block on the canvas: k px per heightfield cell, the block centred in the box (canvas up = +y)
  frame() {
    const W = this.w, [cx0, , cy0, cy1] = W.layout[String(this.level)].cells, k = this.c.width / W.nx;
    const oy = (this.c.height - (cy1 - cy0) * k) / 2;
    return { k, cx0, cy0, cy1, oy, X: (ix) => (ix - cx0) * k, Y: (iy) => oy + (cy1 - iy) * k };
  }

  // (u, v) in [0, 1] across the canvas -> the terrain there
  tileAt(u, v) {
    if (this.level == null) return -1;
    const W = this.w, f = this.frame(), ix = (u * this.c.width) / f.k + f.cx0, iy = f.cy1 - (v * this.c.height - f.oy) / f.k;
    return W.tiles.findIndex((t) => {
      const a = this.shown(t) && t.at[String(this.level)];
      return !!a && ix >= a.x0 && ix < a.x0 + W.tile * (t.w || 1) && iy >= a.y0 && iy < a.y0 + W.tile;
    });
  }

  setTerrain({ h, nx, ny, level }) {
    this.level = level;
    const S = 4, w = Math.floor(nx / S), hh = Math.floor(ny / S);
    this.baseStep = S;
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < h.length; k += S) { if (h[k] < lo) lo = h[k]; if (h[k] > hi) hi = h[k]; }
    const img = new ImageData(w, hh), unit = this.w.unit, dx = this.w.hscale * S;
    for (let j = 0; j < hh; j++) for (let i = 0; i < w; i++) {
      const at = (ii, jj) => h[Math.min(ny - 1, Math.max(0, jj * S)) * nx + Math.min(nx - 1, Math.max(0, ii * S))];
      const z = at(i, j);
      const gx = (at(i + 1, j) - at(i - 1, j)) * unit / (2 * dx), gy = (at(i, j + 1) - at(i, j - 1)) * unit / (2 * dx);
      const shade = Math.max(0, Math.min(1, 0.62 - 0.55 * gx + 0.55 * gy)); // light from the upper left
      const tone = Math.pow((z - lo) / Math.max(1, hi - lo), 0.6); // low ground darker
      const v = 112 + 120 * (0.45 * shade + 0.55 * tone); // #707070 .. #e8e8e8
      const k = 4 * ((hh - 1 - j) * w + i); // canvas rows go down: +y up
      img.data[k] = v - 5; img.data[k + 1] = v - 2; img.data[k + 2] = v + 2; img.data[k + 3] = 255;
    }
    const off = document.createElement('canvas');
    off.width = w; off.height = hh;
    off.getContext('2d').putImageData(img, 0, 0);
    this.base = off;
    this.draw();
  }

  setRobot(p, tile, yaw) {
    const now = performance.now();
    this.robot = p;
    this.tile = tile;
    this.yaw = yaw;
    if (now - (this.drawn || 0) > 100) this.draw();
  }

  draw() {
    const g = this.c.getContext('2d'), s = this.c.width, H = this.c.height, W = this.w;
    this.drawn = performance.now();
    g.clearRect(0, 0, s, H);
    if (!this.base || this.level == null) return;
    const f = this.frame(), S = this.baseStep, bh = (f.cy1 - f.cy0) * f.k, lw = Math.max(1, s / 260);
    g.save();
    g.beginPath();
    if (g.roundRect) g.roundRect(0, f.oy, s, bh, s * 0.035); else g.rect(0, f.oy, s, bh);
    g.clip();
    g.imageSmoothingEnabled = true;
    g.drawImage(this.base, f.cx0 / S, this.base.height - f.cy1 / S, (W.nx - f.cx0) / S, (f.cy1 - f.cy0) / S, 0, f.oy, s, bh);
    // terrains the policy never trained on: a light diagonal hatch
    if (!this.hatch) {
      const c = document.createElement('canvas'); c.width = c.height = 8;
      const x = c.getContext('2d'); x.strokeStyle = 'rgba(255,255,255,0.55)'; x.lineWidth = 2;
      x.beginPath(); x.moveTo(-2, 10); x.lineTo(10, -2); x.stroke();
      this.hatch = g.createPattern(c, 'repeat');
    }
    const d = W.tile * f.k;
    W.tiles.forEach((t, i) => {
      const a = this.shown(t) && t.at[String(this.level)];
      if (!a) return;
      const x = f.X(a.x0), y = f.Y(a.y0 + W.tile), dw = d * (t.w || 1); // the moving terrains are 2 tiles long
      if (!t.trained) { g.fillStyle = this.hatch; g.fillRect(x, y, dw, d); }
      const on = i === this.tile, hov = i === this.hover;
      g.setLineDash(t.trained ? [] : [Math.max(2, s / 110), Math.max(2, s / 110)]);
      g.lineWidth = on ? Math.max(2.5, s / 100) : hov ? Math.max(2, s / 140) : lw;
      g.strokeStyle = on ? '#16806b' : hov ? 'rgba(26,26,26,0.9)' : 'rgba(26,26,26,0.4)';
      g.strokeRect(x + g.lineWidth / 2, y + g.lineWidth / 2, dw - g.lineWidth, d - g.lineWidth);
    });
    g.setLineDash([]);
    if (this.robot) {
      const h = W.hscale, ix = (this.robot[0] + (W.nx - 1) * h / 2) / h, iy = (this.robot[1] + (W.ny - 1) * h / 2) / h;
      const x = f.X(ix), y = f.Y(iy), r = Math.max(6, s / 34), ang = -this.yaw; // canvas y points down
      g.translate(x, y);
      g.rotate(ang);
      g.beginPath();
      g.moveTo(r, 0); g.lineTo(-r * 0.7, r * 0.62); g.lineTo(-r * 0.35, 0); g.lineTo(-r * 0.7, -r * 0.62); g.closePath();
      g.fillStyle = '#1a1a1a'; g.strokeStyle = '#fff'; g.lineWidth = Math.max(1.5, s / 200);
      g.fill(); g.stroke();
    }
    g.restore();
  }
}

const play = new Play();
window.__play = play; // for tests
const section = document.getElementById('play');
if (section) {
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); play.start(); } }, { rootMargin: '400px' });
    io.observe(section);
  } else {
    play.start();
  }
}
