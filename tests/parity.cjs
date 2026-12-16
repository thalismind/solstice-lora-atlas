// Prints what lora.js computes for one adapter, for tests/test_parity.py to compare with build.py.
//   node tests/parity.cjs <adapter.safetensors> <data.json>
const fs = require("fs");
const crypto = require("crypto");
const lib = require("../lora.js");
const [file, dataPath] = process.argv.slice(2);
const data = JSON.parse(fs.readFileSync(dataPath, "utf8"));
const buf = fs.readFileSync(file);
const t0 = performance.now();
const parsed = lib.parseSafetensors(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const res = lib.analyse(parsed, data.layers, data.sketch.size);
const ms = performance.now() - t0;
const hash = p => crypto.createHash("sha256").update(Buffer.from(p.buffer, p.byteOffset, p.byteLength)).digest("hex");
const q8 = s => { let peak = 0; for (const x of s) peak = Math.max(peak, Math.abs(x)); return Array.from(s, x => Math.round(x / (peak || 1) * 127)); };
console.log(JSON.stringify({
  ms, rank: res.rank, scale: res.scale,
  projections: [["a|b|out", 16, 384], ["bottleneck.3.mlp.w12|mlp.in|out", 16, 2048], ["x", 3, 5]].map(([s, r, c]) => hash(lib.projection(s, r, c))),
  fro: res.layers.map(l => l && l.fro), erank: res.layers.map(l => l && l.erank), r90: res.layers.map(l => l && l.r90),
  spec: res.layers.map(l => l && Array.from(l.spec)), sketch8: res.layers.map(l => l && q8(l.sketch)),
}));
