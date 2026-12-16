/* Solstice LoRA Atlas: read a LoRA .safetensors file and analyse it from its factors, in the browser or in Node.
   The weight change of a layer is dW = (alpha / rank) * B @ A, with A [rank, in] and B [out, rank]. It is never built:
   - ||dW||_F^2 = scale^2 * trace((B^T B)(A A^T));
   - the singular values are those of scale * Rb Ra^T, with B = Qb Rb and A^T = Qa Ra;
   - the sketch is scale * (R_out B)(A R_in^T), with the seeded projections that build.py also uses. */
(function (root) {
  "use strict";

  // ---- safetensors -------------------------------------------------------------------------------
  const halfToFloat = (() => {
    const table = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      table[h] = e === 0 ? s * Math.pow(2, -14) * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return table;
  })();

  function readTensor(buffer, start, info) {
    const count = info.shape.reduce((a, b) => a * b, 1);
    const from = start + info.data_offsets[0], bytes = info.data_offsets[1] - info.data_offsets[0];
    const view = new DataView(buffer, from, bytes);
    const out = new Float32Array(count);
    if (info.dtype === "F32") { for (let i = 0; i < count; i++) out[i] = view.getFloat32(4 * i, true); }
    else if (info.dtype === "F64") { for (let i = 0; i < count; i++) out[i] = view.getFloat64(8 * i, true); }
    else if (info.dtype === "F16") { for (let i = 0; i < count; i++) out[i] = halfToFloat[view.getUint16(2 * i, true)]; }
    else if (info.dtype === "BF16") {   // the top 16 bits of a float32
      const word = new DataView(new ArrayBuffer(4));
      for (let i = 0; i < count; i++) { word.setUint32(0, view.getUint16(2 * i, true) << 16); out[i] = word.getFloat32(0); }
    } else throw new Error("unsupported tensor type " + info.dtype);
    return out;
  }

  /** ArrayBuffer -> { meta, tensors: { name: { shape, data: Float32Array } } } */
  function parseSafetensors(buffer) {
    if (buffer.byteLength < 8) throw new Error("not a safetensors file (too short)");
    const head = new DataView(buffer, 0, 8);
    const size = head.getUint32(0, true) + head.getUint32(4, true) * 4294967296;
    if (size <= 0 || size > buffer.byteLength - 8 || size > 100e6) throw new Error("not a safetensors file (bad header length)");
    let header;
    try { header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, size))); }
    catch (e) { throw new Error("not a safetensors file (header is not JSON)"); }
    const meta = header.__metadata__ || {};
    const tensors = {};
    for (const [name, info] of Object.entries(header)) {
      if (name === "__metadata__") continue;
      tensors[name] = { shape: info.shape, data: readTensor(buffer, 8 + size, info) };
    }
    return { meta, tensors };
  }

  // ---- seeded projection (same numbers as build.py) ------------------------------------------------------
  function fnv1a32(text) {
    let h = 0x811c9dc5;
    for (const byte of new TextEncoder().encode(text)) h = Math.imul(h ^ byte, 0x01000193) >>> 0;
    return h >>> 0;
  }

  /** [rows, cols] row-major Float32Array; entry = (sum of four mulberry32 uniforms - 2) * sqrt(3). */
  function projection(seedText, rows, cols) {
    let a = fnv1a32(seedText);
    const next = () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), a | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return (t ^ (t >>> 14)) >>> 0;
    };
    const out = new Float32Array(rows * cols), k = Math.sqrt(3);
    for (let i = 0; i < out.length; i++) out[i] = ((next() + next() + next() + next()) / 4294967296 - 2) * k;
    return out;
  }

  // ---- small dense linear algebra (float64) ------------------------------------------------------------
  /** R of the QR of an m x n matrix (m >= n is not required), by Householder. `get(i, j)` reads the matrix. */
  function qrR(m, n, get) {
    const a = new Float64Array(m * n);
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) a[i * n + j] = get(i, j);
    const steps = Math.min(m, n), v = new Float64Array(m);
    for (let k = 0; k < steps; k++) {
      let norm = 0;
      for (let i = k; i < m; i++) norm += a[i * n + k] * a[i * n + k];
      norm = Math.sqrt(norm);
      if (norm === 0) continue;
      const alpha = a[k * n + k] > 0 ? -norm : norm;
      let vv = 0;
      for (let i = k; i < m; i++) { v[i] = a[i * n + k] - (i === k ? alpha : 0); vv += v[i] * v[i]; }
      if (vv === 0) continue;
      for (let j = k; j < n; j++) {
        let dot = 0;
        for (let i = k; i < m; i++) dot += v[i] * a[i * n + j];
        const f = 2 * dot / vv;
        for (let i = k; i < m; i++) a[i * n + j] -= f * v[i];
      }
    }
    const r = new Float64Array(n * n);   // rows past m stay zero
    for (let i = 0; i < Math.min(m, n); i++) for (let j = i; j < n; j++) r[i * n + j] = a[i * n + j];
    return r;
  }

  /** Singular values (descending) of an n x n matrix, by one-sided Jacobi. */
  function singularValues(mat, n) {
    const a = Float64Array.from(mat);
    for (let sweep = 0; sweep < 60; sweep++) {
      let moved = 0;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
        let app = 0, aqq = 0, apq = 0;
        for (let i = 0; i < n; i++) { const x = a[i * n + p], y = a[i * n + q]; app += x * x; aqq += y * y; apq += x * y; }
        if (Math.abs(apq) <= 1e-15 * Math.sqrt(app * aqq) || apq === 0) continue;
        moved++;
        const zeta = (aqq - app) / (2 * apq);
        const t = Math.sign(zeta || 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t), s = c * t;
        for (let i = 0; i < n; i++) {
          const x = a[i * n + p], y = a[i * n + q];
          a[i * n + p] = c * x - s * y; a[i * n + q] = s * x + c * y;
        }
      }
      if (!moved) break;
    }
    const out = new Float64Array(n);
    for (let j = 0; j < n; j++) { let s = 0; for (let i = 0; i < n; i++) s += a[i * n + j] * a[i * n + j]; out[j] = Math.sqrt(s); }
    return out.sort().reverse();
  }

  function spectrumStats(s) {
    let total = 0;
    for (const x of s) total += x * x;
    if (!(total > 0)) return { erank: 0, r90: 0, top1: 0 };
    let entropy = 0, run = 0, r90 = 0;
    for (let i = 0; i < s.length; i++) {
      const p = s[i] * s[i] / total;
      if (p > 1e-30) entropy -= p * Math.log(p);
      if (!r90) { if (run < 0.9) { run += p; if (run >= 0.9) r90 = i + 1; } }
    }
    return { erank: Math.exp(entropy), r90: r90 || s.length, top1: s[0] * s[0] / total };
  }

  // ---- analysis ------------------------------------------------------------------------------------
  const THIRD = { "sa.q": 0, "sa.k": 1, "sa.v": 2 };

  /** Analyse a parsed file against the atlas layer list (data.json `layers`).
      Returns { rank, alpha, scale, modules, unknown, layers: [per atlas layer: null or { fro, s1, erank, r90, top1, spec, sketch }] }. */
  function analyse(parsed, layers, sketchSize) {
    const t = parsed.tensors, meta = parsed.meta;
    const modules = [...new Set(Object.keys(t).filter(k => k.endsWith(".A")).map(k => k.slice(0, -2)))].filter(m => t[m + ".B"]);
    if (!modules.length) throw new Error("no <module>.A / <module>.B tensor pairs in this file: not a Solstice LoRA");
    const known = new Set(layers.map(l => l.module));
    const unknown = modules.filter(m => !known.has(m));
    if (unknown.length === modules.length) throw new Error("none of this file's modules belong to Solstice 62M d62-1211 (first: " + modules[0] + ")");
    const firstRank = t[modules[0] + ".A"].shape[0];
    const rank = Number(meta.rank || firstRank), alpha = Number(meta.alpha || rank), scale = alpha / rank;
    const cache = new Map();   // per module: A A^T and Ra, shared by the q, k and v thirds
    const result = [];
    for (const L of layers) {
      const A = t[L.module + ".A"], B = t[L.module + ".B"];
      if (!A || !B) { result.push(null); continue; }
      const r = A.shape[0], dIn = A.shape[1], rowsAll = B.shape[0];
      const third = L.module.endsWith("self_attn.qkv") ? THIRD[L.type] : undefined;
      const dOut = third === undefined ? rowsAll : rowsAll / 3, row0 = third === undefined ? 0 : third * dOut;
      if (dIn !== L.in || dOut !== L.out || B.shape[1] !== r)
        throw new Error(`${L.module}: shapes A [${A.shape}] B [${B.shape}] do not fit a ${L.out} x ${L.in} layer`);
      let side = cache.get(L.module);
      if (!side) {
        const aat = new Float64Array(r * r);
        for (let i = 0; i < r; i++) for (let j = i; j < r; j++) {
          let s = 0;
          for (let k = 0; k < dIn; k++) s += A.data[i * dIn + k] * A.data[j * dIn + k];
          aat[i * r + j] = aat[j * r + i] = s;
        }
        side = { aat, ra: qrR(dIn, r, (i, j) => A.data[j * dIn + i]) };
        cache.set(L.module, side);
      }
      const bd = B.data, base = row0 * r;
      let fro2 = 0;   // trace((B^T B)(A A^T))
      for (let i = 0; i < r; i++) for (let j = 0; j < r; j++) {
        let s = 0;
        for (let k = 0; k < dOut; k++) s += bd[base + k * r + i] * bd[base + k * r + j];
        fro2 += s * side.aat[j * r + i];
      }
      const rb = qrR(dOut, r, (i, j) => bd[base + i * r + j]);
      const core = new Float64Array(r * r);   // scale * Rb Ra^T
      for (let i = 0; i < r; i++) for (let j = 0; j < r; j++) {
        let s = 0;
        for (let k = 0; k < r; k++) s += rb[i * r + k] * side.ra[j * r + k];
        core[i * r + j] = scale * s;
      }
      const spec = singularValues(core, r);
      const stats = spectrumStats(spec);
      const m = sketchSize, key = L.module + "|" + L.type;
      const ro = projection(key + "|out", m, dOut), ri = projection(key + "|in", m, dIn);
      const left = new Float64Array(m * r), right = new Float64Array(r * m);
      for (let i = 0; i < m; i++) for (let k = 0; k < dOut; k++) {
        const w = ro[i * dOut + k];
        for (let j = 0; j < r; j++) left[i * r + j] += w * bd[base + k * r + j];
      }
      for (let j = 0; j < r; j++) for (let i = 0; i < m; i++) {
        let s = 0;
        for (let k = 0; k < dIn; k++) s += A.data[j * dIn + k] * ri[i * dIn + k];
        right[j * m + i] = s;
      }
      const sketch = new Float32Array(m * m);
      for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
        let s = 0;
        for (let k = 0; k < r; k++) s += left[i * r + k] * right[k * m + j];
        sketch[i * m + j] = scale * s;
      }
      result.push({ fro: scale * Math.sqrt(Math.max(fro2, 0)), s1: spec[0], erank: stats.erank, r90: stats.r90, top1: stats.top1,
                    spec: Float32Array.from(spec), sketch });
    }
    return { rank: firstRank, alpha, scale, modules: modules.length, unknown, layers: result };
  }

  /** "owner/repo", "owner/repo/file.safetensors" or a huggingface.co URL -> { repo, file (or null), rev }. */
  function parseHfRef(text) {
    let s = text.trim().replace(/^https?:\/\/(www\.)?huggingface\.co\//, "").replace(/[?#].*$/, "").replace(/\/+$/, "");
    const m = s.match(/^([\w.-]+\/[\w.-]+)(?:\/(?:resolve|blob|tree)\/([^/]+))?(?:\/(.+))?$/);
    if (!m) return null;
    return { repo: m[1], rev: m[2] || "main", file: m[3] && m[3].endsWith(".safetensors") ? m[3] : null };
  }

  const api = { parseSafetensors, analyse, projection, fnv1a32, qrR, singularValues, spectrumStats, parseHfRef };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LoraLib = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
