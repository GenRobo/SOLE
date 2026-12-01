// Registers coi-sw.js (cross-origin isolation for the live demo's encoder threads) and reloads the page once when it
// first takes control. Does nothing where the page is already isolated or service workers are unavailable.
(() => {
  if (window.crossOriginIsolated || !window.isSecureContext || !('serviceWorker' in navigator)) return;
  const KEY = 'sole-coi-reload';
  let tried = false;
  try { tried = sessionStorage.getItem(KEY) === '1'; } catch (e) { /* storage blocked */ }
  const credentialless = !!window.chrome || /Firefox\//.test(navigator.userAgent);
  navigator.serviceWorker.register(new URL('../../coi-sw.js', document.currentScript.src).href).then((reg) => {
    const sw = reg.active || reg.installing || reg.waiting;
    if (sw) sw.postMessage({ type: 'coep', credentialless });
    if (navigator.serviceWorker.controller && !tried) {
      try { sessionStorage.setItem(KEY, '1'); } catch (e) { /* storage blocked */ }
      location.reload();
    } else if (!navigator.serviceWorker.controller) {
      navigator.serviceWorker.addEventListener('controllerchange', () => {
        if (tried) return;
        try { sessionStorage.setItem(KEY, '1'); } catch (e) { /* storage blocked */ }
        location.reload();
      });
    }
  }).catch(() => { /* not allowed here: the encoder runs on one thread */ });
})();
