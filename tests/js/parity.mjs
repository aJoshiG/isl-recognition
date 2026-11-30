// Node side of tests/test_js_parity.py: run web/js/preprocessing.js on the fixture's raw windows.
// Usage: node tests/js/parity.mjs <fixture.json> <out.json>
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

const mod = await import(pathToFileURL(resolve("web/js/preprocessing.js")).href);
const fx = JSON.parse(readFileSync(process.argv[2], "utf8"));
const toFrames = (clip) => clip.map((f) => Float32Array.from(f, (v) => (v === null ? NaN : v)));
const pre = new mod.Preprocessor(fx.preprocessing, fx.layout_indices);

const clips = fx.clips.map((c) => {
  const frames = toFrames(c.frames);
  const { x, mask } = pre.process(frames, c.width, c.height, c.fps);
  return { x: Array.from(x), mask: Array.from(mask), gate: pre.hasRaisedWrist(frames, c.width, c.height) };
});

const d = fx.decisions;
const cent = Float32Array.from(d.centroids.flat());
const raw = d.logits.map((lg, i) =>
  mod.decide(lg, d.embeddings[i], cent, d.num_signs, d.no_sign_index, d.threshold).cls);
const smoothed = raw.map((_, i) => mod.smoothLast(raw.slice(0, i + 1), d.m));

writeFileSync(process.argv[3], JSON.stringify({ feature_dim: pre.featureDim, clips, raw, smoothed }));
