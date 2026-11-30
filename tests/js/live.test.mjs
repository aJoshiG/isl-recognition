// Unit tests for web/js/live.js (run: node --test tests/js/live.test.mjs; also run by pytest).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { CustomSignStore, GRID_FPS, Recognizer, decideWithCustom, meanUnit, resampleToGrid } from "../../web/js/live.js";

const frame = (...v) => Float32Array.from(v);

test("frames already on the 25 fps grid come back unchanged", () => {
  const buf = Array.from({ length: 10 }, (_, i) => ({ t: 1000 + i * 40, frame: frame(i, -i) }));
  const out = resampleToGrid(buf, 10, GRID_FPS, 1000 + 9 * 40);
  out.forEach((f, i) => assert.deepEqual(Array.from(f), [i, -i]));
});

test("uneven frames are interpolated linearly; missing values stay missing", () => {
  const buf = [{ t: 0, frame: frame(0, 0) }, { t: 100, frame: frame(10, NaN) }];
  const out = resampleToGrid(buf, 3, GRID_FPS, 80); // grid times 0, 40, 80
  assert.deepEqual(Array.from(out[1]).slice(0, 1), [4]);
  assert.ok(Math.abs(out[2][0] - 8) < 1e-6);
  assert.ok(Number.isNaN(out[1][1]));
});

test("grid times before the first frame or inside a long stall are NaN", () => {
  const buf = [{ t: 100, frame: frame(1) }, { t: 140, frame: frame(2) }, { t: 1000, frame: frame(3) }];
  const out = resampleToGrid(buf, 3, GRID_FPS, 140); // 60, 100, 140
  assert.ok(Number.isNaN(out[0][0]));
  assert.equal(out[1][0], 1);
  const stalled = resampleToGrid(buf, 1, GRID_FPS, 500);
  assert.ok(Number.isNaN(stalled[0][0]));
});

const unit = (v) => { const n = Math.hypot(...v); return Float32Array.from(v, (x) => x / n); };
const model = { centroids: Float32Array.from([1, 0, 0, 0, 1, 0]), numSigns: 2, noSignIndex: 2, threshold: 0.5 };

test("decision: no-sign head, threshold, and taught signs that beat the built-in centroids", () => {
  const e = unit([0.9, 0.1, 0.1]);
  assert.equal(decideWithCustom([5, 0, 0], e, model, []).cls, 0);
  assert.equal(decideWithCustom([0, 0, 5], e, model, []).reason, "no-sign");
  assert.equal(decideWithCustom([5, 0, 0], unit([0.2, 0.2, 1]), model, []).reason, "rejected");
  const custom = [{ name: "x", prototype: unit([0, 0, 1]) }];
  const d = decideWithCustom([5, 0, 0], unit([0.1, 0.1, 1]), model, custom);
  assert.equal(d.cls, 3); // numSigns + 1 + 0
  assert.equal(decideWithCustom([0, 0, 5], unit([0, 0, 1]), model, custom).cls, -1); // no-sign still wins
  assert.equal(decideWithCustom([5, 0, 0], e, model, custom).cls, 0);                 // built-in is closer
});

test("prototype is the unit mean", () => {
  const p = meanUnit([unit([1, 0]), unit([0, 1])]);
  assert.ok(Math.abs(p[0] - Math.SQRT1_2) < 1e-6 && Math.abs(Math.hypot(...p) - 1) < 1e-6);
});

test("taught signs are kept per model hash", () => {
  const mem = new Map();
  const storage = { getItem: (k) => mem.get(k) ?? null, setItem: (k, v) => mem.set(k, v), removeItem: (k) => mem.delete(k) };
  const a = new CustomSignStore("hashA", storage);
  a.save([{ name: "hello", prototype: Float32Array.from([0.6, 0.8]) }]);
  assert.equal(a.load()[0].name, "hello");
  assert.ok(a.load()[0].prototype instanceof Float32Array);
  assert.deepEqual(new CustomSignStore("hashB", storage).load(), []);
});

test("recogniser: gate closed -> model not run; raised wrist -> model runs every stride", async () => {
  const config = JSON.parse(readFileSync(new URL("../../web/model/model_config.json", import.meta.url)));
  const L = config.layout_indices.length;
  const idx = (abs) => config.layout_indices.indexOf(abs);
  const ls = idx(489 + 11), rs = idx(489 + 12), lw = idx(489 + 15), rw = idx(489 + 16);
  const mk = (raised) => {
    const f = new Float32Array(L * 3).fill(0.5);
    f[ls * 3] = 0.55; f[ls * 3 + 1] = 0.45; f[rs * 3] = 0.45; f[rs * 3 + 1] = 0.45;
    f[lw * 3 + 1] = 0.95; // left arm always resting (far below the -1.35 shoulder-width line)
    f[rw * 3 + 1] = raised ? 0.3 : 0.95;
    return f;
  };
  const C = config.labels.length, D = config.embedding_dim;
  const centroids = new Float32Array((C - 1) * D);
  centroids[0] = 1; // sign 0 points along the first axis
  let calls = 0;
  const runModel = async (x, mask) => {
    calls++;
    assert.equal(x.length, config.num_frames * config.feature_dim);
    assert.equal(mask.length, config.num_frames);
    const logits = new Float32Array(C); logits[0] = 9;
    const embedding = new Float32Array(D); embedding[0] = 1;
    return { logits, embedding };
  };
  const rec = new Recognizer(config, centroids, runModel);
  rec.setFrameSize(1280, 720);
  let t = 0, outputs = [];
  for (let i = 0; i < 100; i++, t += 33) rec.addFrame(t, mk(false));
  for (let k = 0; k < 5; k++, t += 200) { const r = await rec.step(t); if (r) outputs.push(r); }
  assert.ok(outputs.length > 0 && outputs.every((r) => !r.gate && r.raw === -1));
  assert.equal(calls, 0);
  for (let i = 0; i < 100; i++, t += 33) rec.addFrame(t, mk(true));
  outputs = [];
  for (let k = 0; k < 4; k++, t += 200) { const r = await rec.step(t); if (r) outputs.push(r); }
  assert.equal(calls, 4);
  assert.deepEqual(outputs.map((r) => r.raw), [0, 0, 0, 0]);
  assert.deepEqual(outputs.map((r) => r.output), [-1, -1, 0, 0]); // smoothed: 3 identical windows needed
});
