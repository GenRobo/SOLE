// Fetching binary assets on any static host. Hosts that do not serve binary types (the private preview host) get a
// base64 JSON copy at ``<url>.b64.json`` (tools/b64_copies.py); ``.gz`` files are decompressed here (DecompressionStream).

export async function fetchBytes(url, onProgress) {
  let res;
  try { res = await fetch(url); } catch (e) { res = null; }
  if (!res || !res.ok) {
    const alt = await fetch(`${url}.b64.json`);
    if (!alt.ok) throw new Error(`${url}: HTTP ${res ? res.status : 'error'}`);
    const s = (await alt.json()).b64;
    const bin = atob(s);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < out.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !onProgress || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(Math.min(got / total, 1));
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

export async function gunzipMaybe(bytes) {
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// ``url.gz`` if the host has it (smaller), else ``url``
export async function fetchGz(url, onProgress) {
  if (typeof DecompressionStream !== 'undefined') {
    try { return await gunzipMaybe(await fetchBytes(`${url}.gz`, onProgress)); } catch (e) { /* fall back */ }
  }
  return fetchBytes(url, onProgress);
}

export const buffer = (u8) => u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
