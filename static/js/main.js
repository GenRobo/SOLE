// Videos load when they approach the viewport and play only while visible; with reduced motion they do not autoplay
// (a click opens the clip with controls, below). Each clip is labelled with its caption for screen readers.
const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const videos = document.querySelectorAll('video.lazy');
const io = new IntersectionObserver((entries) => {
  for (const e of entries) {
    const v = e.target;
    if (e.isIntersecting) {
      if (!v.src && v.dataset.src) v.src = v.dataset.src;
      if (v.muted && !still && !v.closest('figure.off')) v.play().catch(() => {});
    } else if (!v.paused) {
      v.pause();
    }
  }
}, { rootMargin: '200px 0px' });
document.querySelectorAll('video').forEach((v) => {
  const cap = v.closest('figure')?.querySelector('figcaption, .clip-title');
  if (cap && !v.getAttribute('aria-label')) v.setAttribute('aria-label', cap.textContent.trim());
  if (still) { v.removeAttribute('autoplay'); v.pause(); }
});
videos.forEach((v) => io.observe(v));

// Head-to-head player: one OmniContact failure mode at a time, auto-advancing through its clips.
const dataEl = document.getElementById('h2h-data');
if (dataEl && document.getElementById('h2h-video')) {
  const data = JSON.parse(dataEl.textContent);
  const video = document.getElementById('h2h-video');
  const tabs = [...document.querySelectorAll('.h2h-tabs [data-mode]')];
  const $ = (id) => document.getElementById(id);
  let mode = 'fell';
  let index = 0;
  let visible = false;

  const show = (autoplay) => {
    const clips = data.modes[mode];
    const c = clips[index];
    video.poster = c.poster;
    video.src = c.src;
    $('h2h-title').innerHTML = '';
    $('h2h-title').append(c.title);
    if (c.tag) {
      const tag = document.createElement('span');
      tag.className = 'tag';
      tag.textContent = `ours: ${c.tag}`;
      $('h2h-title').append(' ', tag);
    }
    $('h2h-ours').textContent = `Ours: ✓ ${c.ours}`;
    $('h2h-oc').textContent = `OmniContact: ✗ ${c.oc}`;
    $('h2h-speed').textContent = c.speed !== 1 ? `${c.speed}× speed` : '';
    $('h2h-caption').textContent = c.caption;
    $('h2h-count').textContent = `${index + 1} / ${clips.length}`;
    $('h2h-prev').disabled = $('h2h-next').disabled = clips.length < 2;
    tabs.forEach((t) => {
      const on = t.dataset.mode === mode;
      t.classList.toggle('on', on);
      t.setAttribute('aria-selected', on);
    });
    document.querySelectorAll('.bar [data-mode]').forEach((s) => s.classList.toggle('dim', s.dataset.mode !== mode && s.dataset.mode !== 'success'));
    if (autoplay) video.play().catch(() => {});
  };

  tabs.forEach((t) => t.addEventListener('click', () => { mode = t.dataset.mode; index = 0; show(true); }));
  $('h2h-next').addEventListener('click', () => { index = (index + 1) % data.modes[mode].length; show(true); });
  $('h2h-prev').addEventListener('click', () => { const n = data.modes[mode].length; index = (index + n - 1) % n; show(true); });
  // At the end of a clip, play the next one of the same mode (or replay a single clip).
  video.addEventListener('ended', () => { index = (index + 1) % data.modes[mode].length; show(true); });
  video.addEventListener('click', () => (video.paused ? video.play() : video.pause()));

  // Outcome bars.
  const NAMES = { success: 'Success', fell: 'Fell', never: 'Never lifted', holding: 'Still holding at the end', drop: 'Dropped / set down off the goal', other: 'Other' };
  const bar = (el, rows) => {
    const total = rows.reduce((s, [, n]) => s + n, 0);
    for (const [key, n] of rows) {
      if (!n) continue;
      const seg = document.createElement(key in data.modes ? 'button' : 'span');
      seg.className = `seg-${key}`;
      seg.dataset.mode = key;
      seg.style.flexGrow = n;
      seg.title = `${NAMES[key]}: ${n} of ${total}`;
      if (n / total > 0.045) seg.textContent = key === 'success' ? `${(100 * n / total).toFixed(1)}%` : n;
      if (key in data.modes) seg.addEventListener('click', () => { mode = key; index = 0; show(true); });
      el.append(seg);
    }
  };
  bar($('bar-oc'), data.outcomes.oc);
  if ($('bar-boxonly') && data.outcomes.boxonly) bar($('bar-boxonly'), data.outcomes.boxonly);
  bar($('bar-ours'), data.outcomes.ours);
  $('bar-legend').innerHTML = Object.entries(NAMES)
    .map(([k, v]) => `<span><i class="seg-${k}"></i>${v}</span>`).join('');

  show(false);
  new IntersectionObserver((entries) => {
    visible = entries.some((e) => e.isIntersecting);
    if (visible) video.play().catch(() => {});
    else video.pause();
  }, { threshold: 0.25 }).observe(video);
}

// Outcome bars above the comparison gallery.
if (dataEl && !document.getElementById('h2h-video')) {
  const data = JSON.parse(dataEl.textContent);
  const NAMES = { success: 'Success', fell: 'Fell', never: 'Never lifted', holding: 'Still holding at the end', drop: 'Dropped / set down off the goal', other: 'Other' };
  const bar = (el, rows) => {
    if (!el || !rows) return;
    const total = rows.reduce((s, [, n]) => s + n, 0);
    for (const [key, n] of rows) {
      if (!n) continue;
      const seg = document.createElement('span');
      seg.className = `seg-${key}`;
      seg.style.flexGrow = n;
      seg.title = `${NAMES[key]}: ${n} of ${total}`;
      if (n / total > 0.045) seg.textContent = key === 'success' ? `${(100 * n / total).toFixed(1)}%` : n;
      el.append(seg);
    }
  };
  bar(document.getElementById('bar-oc'), data.outcomes.oc);
  bar(document.getElementById('bar-boxonly'), data.outcomes.boxonly);
  bar(document.getElementById('bar-ours'), data.outcomes.ours);
  document.getElementById('bar-legend').innerHTML = Object.entries(NAMES)
    .map(([k, v]) => `<span><i class="seg-${k}"></i>${v}</span>`).join('');
}

// Clip carousels: one clip in the middle, its neighbours dimmed at the sides (a click on one centres it), a row of named tabs
// above (from each figure's data-tab), arrows. Circular: a copy of the last clip sits before the first and a copy
// of the first after the last; landing on a copy jumps, without animation, to the clip it copies. Only the current clip plays.
for (const car of document.querySelectorAll('.carousel')) {
  const row = car.querySelector('.gallery');
  const prev = car.querySelector('.car-btn.prev');
  const next = car.querySelector('.car-btn.next');
  const figs = [...row.children];
  const n = figs.length, loop = n > 1;
  let all = figs;
  if (loop) {
    const copy = (f) => {
      const c = f.cloneNode(true);
      c.setAttribute('aria-hidden', 'true');
      c.dataset.copy = '1';
      c.querySelectorAll('video').forEach((v) => { v.removeAttribute('src'); v.classList.remove('lazy'); v.removeAttribute('autoplay'); });
      return c;
    };
    const head = copy(figs[n - 1]), tail = copy(figs[0]);
    row.prepend(head);
    row.append(tail);
    all = [head, ...figs, tail];
  }
  const first = loop ? 1 : 0; // all[j] shows figs[(j - first) mod n]
  const step = () => Math.max(1, all.length > 1 ? all[1].offsetLeft - all[0].offsetLeft : row.clientWidth); // clip + gap
  const atJ = () => Math.round(row.scrollLeft / step());
  const real = (j) => (((j - first) % n) + n) % n;
  const goJ = (j, smooth = true) => row.scrollTo({ left: Math.max(0, Math.min(all.length - 1, j)) * step(), behavior: smooth ? 'smooth' : 'instant' });
  const tabs = document.createElement('div');
  tabs.className = 'car-tabs';
  tabs.setAttribute('role', 'group');
  tabs.setAttribute('aria-label', 'Clips');
  const buttons = figs.map((f, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = f.dataset.tab || f.querySelector('.clip-title')?.textContent || `Clip ${i + 1}`;
    b.addEventListener('click', () => goJ(i + first));
    tabs.append(b);
    return b;
  });
  car.before(tabs);
  const sync = () => {
    const j = atJ(), i = real(j);
    prev.disabled = !loop && row.scrollLeft <= 2;
    next.disabled = !loop && row.scrollLeft + row.clientWidth >= row.scrollWidth - 2;
    buttons.forEach((b, k) => b.setAttribute('aria-current', k === i ? 'true' : 'false'));
    all.forEach((f, k) => {
      f.classList.toggle('off', k !== j);
      const v = f.querySelector('video');
      if (!v) return;
      if (k !== j || f.dataset.copy) { if (!v.paused) v.pause(); return; }
      const r = row.getBoundingClientRect();
      if (v.paused && v.muted && !still && r.bottom > 0 && r.top < innerHeight) {
        if (!v.src && v.dataset.src) v.src = v.dataset.src;
        v.play().catch(() => {});
      }
    });
  };
  // on a copy once the scrolling stops: the clip it copies, in place
  let settle = null;
  const land = () => {
    const j = atJ();
    if (loop && (j <= 0 || j >= all.length - 1)) goJ(j <= 0 ? n : 1, false);
    sync();
  };
  // a neighbour peeking in at the side (dimmed): a click brings it to the middle instead of opening it
  all.forEach((f, k) => f.addEventListener('click', (e) => {
    if (!f.classList.contains('off')) return;
    e.preventDefault();
    e.stopPropagation();
    goJ(k);
  }, true));
  prev.addEventListener('click', () => goJ(atJ() - 1));
  next.addEventListener('click', () => goJ(atJ() + 1));
  row.addEventListener('scroll', () => { sync(); clearTimeout(settle); settle = setTimeout(land, 160); }, { passive: true });
  row.addEventListener('scrollend', () => { clearTimeout(settle); land(); });
  window.addEventListener('resize', () => goJ(Math.max(first, Math.min(n - 1 + first, atJ())), false));
  goJ(first, false);
  sync();
}

// Enlarge any video in an overlay (Esc or a click outside closes it).
const openLightbox = (video, caption) => {
  const box = document.createElement('div');
  box.className = 'lightbox';
  box.setAttribute('role', 'dialog');
  const v = document.createElement('video');
  v.src = video.currentSrc || video.src || video.dataset.src;
  v.muted = true; v.loop = true; v.playsInline = true; v.controls = true; v.autoplay = true;
  if (video.currentTime) v.currentTime = video.currentTime;
  const close = document.createElement('button');
  close.className = 'close'; close.textContent = '×'; close.setAttribute('aria-label', 'Close');
  box.append(close, v);
  if (caption) { const p = document.createElement('p'); p.textContent = caption; box.append(p); }
  const done = () => { box.remove(); document.removeEventListener('keydown', onKey); if (!video.paused) video.play().catch(() => {}); };
  const onKey = (e) => { if (e.key === 'Escape') done(); };
  box.addEventListener('click', (e) => { if (e.target === box) done(); });
  close.addEventListener('click', done);
  document.addEventListener('keydown', onKey);
  video.pause();
  document.body.append(box);
  v.play().catch(() => {});
};
for (const fig of document.querySelectorAll('figure')) {
  const video = fig.querySelector('video');
  if (!video) continue;
  const b = document.createElement('button');
  b.className = 'expand'; b.textContent = '⤢'; b.title = 'Enlarge'; b.setAttribute('aria-label', 'Enlarge video');
  const cap = fig.querySelector('figcaption, .clip-title');
  const open = () => openLightbox(video, cap ? cap.textContent.trim() : '');
  b.addEventListener('click', open);
  const wrap = document.createElement('div');  // the button sits on the video's corner, not the caption's
  wrap.className = 'vwrap';
  video.replaceWith(wrap);
  wrap.append(video, b);
  video.style.cursor = 'zoom-in';
  video.addEventListener('click', open);
}

// Full screen for the live demo (stage and controls). Laptops and iPads use the Fullscreen API
// (prefixed on older iPadOS Safari); where it is missing or refused, e.g. iPhone Safari, the demo
// instead fills the window as a fixed overlay. The viewer follows the new size by itself.
const demoBox = document.querySelector('#play .demo, #demo .demo');
const fsBtn = document.getElementById('btn-fullscreen');
if (demoBox && fsBtn) {
  const nativeEl = () => document.fullscreenElement || document.webkitFullscreenElement || null;
  const canNative = !!(demoBox.requestFullscreen || demoBox.webkitRequestFullscreen)
    && (document.fullscreenEnabled || document.webkitFullscreenEnabled) !== false;
  let overlay = false;
  const isOn = () => overlay || nativeEl() === demoBox;
  const sync = () => {
    const on = isOn();
    demoBox.classList.toggle('is-fullscreen', on);
    document.documentElement.classList.toggle('demo-fs-lock', overlay);
    fsBtn.classList.toggle('on', on);
    fsBtn.setAttribute('aria-pressed', String(on));
    const label = on ? 'Exit full screen' : 'Full screen';
    fsBtn.setAttribute('aria-label', label);
    fsBtn.title = label;
    fsBtn.querySelector('.fs-label').textContent = label;
  };
  const useOverlay = () => { overlay = true; sync(); };
  const enter = () => {
    if (!canNative) return useOverlay();
    try {
      const p = demoBox.requestFullscreen ? demoBox.requestFullscreen({ navigationUI: 'hide' }) : demoBox.webkitRequestFullscreen();
      if (p && p.catch) p.catch(useOverlay);
    } catch (e) {
      useOverlay();
    }
  };
  const exit = () => {
    if (overlay) { overlay = false; sync(); return; }
    if (document.exitFullscreen) document.exitFullscreen().catch(() => {});
    else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
  };
  fsBtn.addEventListener('click', () => (isOn() ? exit() : enter()));
  document.addEventListener('fullscreenchange', sync);
  document.addEventListener('webkitfullscreenchange', sync);
  // older iPadOS Safari reports a refused request with an event rather than a rejected promise
  document.addEventListener('fullscreenerror', useOverlay);
  document.addEventListener('webkitfullscreenerror', useOverlay);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && overlay) exit(); });
}

// The abstract's later paragraphs: one tap away on phones, open with the summary hidden on wider screens (apex.css .abs-more)
const wideQ = window.matchMedia('(min-width: 641px)');
const openWide = () => {
  for (const d of document.querySelectorAll('details[data-open-wide]')) {
    d.classList.toggle('wide', wideQ.matches);
    if (wideQ.matches) d.open = true;
  }
};
openWide();
wideQ.addEventListener('change', openWide);

// A refresh starts at the top. In-page links (the pills, the Method steps) scroll without writing their #name into the
// address: the artifact viewer's address bar follows the hash, so a refresh after clicking "Real robot" reopened the page
// there. A link that arrives with a #name still opens at it once, and the name is then dropped.
if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
const dropHash = () => { try { history.replaceState(null, '', location.pathname + location.search); } catch (e) { /* sandboxed */ } };
if (location.hash.length > 1) {
  const t = document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (t) addEventListener('load', () => { t.scrollIntoView(); dropHash(); }, { once: true });
  else dropHash();
}
document.addEventListener('click', (e) => {
  const a = e.target.closest && e.target.closest('a[href^="#"]');
  if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey) return;
  const t = a.getAttribute('href').length > 1 && document.getElementById(decodeURIComponent(a.getAttribute('href').slice(1)));
  if (!t) return;
  e.preventDefault();
  t.scrollIntoView({ behavior: still ? 'auto' : 'smooth', block: 'start' });
});
