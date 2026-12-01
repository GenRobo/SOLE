// Cross-origin isolation on any static host (GitHub Pages cannot set headers): this service worker adds the
// COOP / COEP headers to the site's responses, which lets the live demo's encoder run on several WebAssembly threads.
// Same idea as coi-serviceworker (MIT); registered by static/js/coi.js. COEP "credentialless" where the browser has it,
// else "require-corp" with CORP on proxied responses.
let credentialless = true;
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('message', (e) => { if (e.data && e.data.type === 'coep') credentialless = !!e.data.credentialless; });
self.addEventListener('fetch', (e) => {
  const r = e.request;
  if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return;
  const req = credentialless && r.mode === 'no-cors' ? new Request(r, { credentials: 'omit' }) : r;
  e.respondWith(fetch(req).then((res) => {
    if (res.status === 0) return res; // opaque: untouched
    const h = new Headers(res.headers);
    h.set('Cross-Origin-Embedder-Policy', credentialless ? 'credentialless' : 'require-corp');
    if (!credentialless) h.set('Cross-Origin-Resource-Policy', 'cross-origin');
    h.set('Cross-Origin-Opener-Policy', 'same-origin');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
  }).catch((err) => { console.error(err); throw err; }));
});
