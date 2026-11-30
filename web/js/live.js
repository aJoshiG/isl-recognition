// Live recognition logic, independent of the DOM, MediaPipe and ONNX Runtime (so Node can test it).
//
// Pipeline per window (the same as experiments/stream_eval.py, which measured it offline):
//   landmark frames with timestamps -> resample onto a fixed 25 fps grid (64 frames = 2.56 s)
//   -> raised-wrist gate (no raised wrist: no prediction, the model is not even run)
//   -> preprocessing (web/js/preprocessing.js, parity-tested against Python) -> model
//   -> decision: "no sign" head, then nearest prototype + cosine threshold -> 3-window smoothing.

import { Preprocessor, maxCosine, smoothLast, softmax } from "./preprocessing.js";

export const GRID_FPS = 25; // INCLUDE's frame rate: the model was trained and evaluated on 25 fps windows

/**
 * Resample timestamped frames onto an evenly spaced grid of `n` frames ending at `tEnd` (ms).
 * Linear interpolation between the two nearest detections; a NaN in either neighbour stays NaN
 * (a missing hand is not invented), as in the Python resampling. Grid times before the first
 * frame or in a gap longer than `maxGapMs` (detection stalled) are NaN frames.
 * @param {{t: number, frame: Float32Array}[]} buffer  sorted by t
 */
export function resampleToGrid(buffer, n, fps, tEnd, maxGapMs = 250) {
  const step = 1000 / fps;
  const size = buffer[0].frame.length;
  const out = [];
  let j = 0;
  for (let i = 0; i < n; i++) {
    const t = tEnd - (n - 1 - i) * step;
    while (j + 1 < buffer.length && buffer[j + 1].t <= t) j++;
    const a = buffer[j], b = buffer[Math.min(j + 1, buffer.length - 1)];
    const q = new Float32Array(size);
    if (t < buffer[0].t - 1e-6 || t > buffer[buffer.length - 1].t + 1e-6 || b.t - a.t > maxGapMs) {
      q.fill(NaN);
    } else if (b.t === a.t) {
      q.set(a.frame);
    } else {
      const w = (t - a.t) / (b.t - a.t);
      for (let k = 0; k < size; k++) q[k] = a.frame[k] * (1 - w) + b.frame[k] * w;
    }
    out.push(q);
  }
  return out;
}

/** Unit-length mean of unit vectors (a few-shot prototype). */
export function meanUnit(vectors) {
  const D = vectors[0].length, m = new Float32Array(D);
  for (const v of vectors) for (let d = 0; d < D; d++) m[d] += v[d];
  const norm = Math.hypot(...m) || 1;
  return m.map((v) => v / norm);
}

export function cosine(a, b) {
  let s = 0;
  for (let d = 0; d < a.length; d++) s += a[d] * b[d];
  return s;
}

/**
 * Decision for one window with built-in and custom (taught) signs.
 *  1. argmax is the no-sign class -> nothing (the head decides whether a sign is happening);
 *  2. if a taught sign's prototype is closer than every built-in centroid and passes the
 *     threshold -> that taught sign;
 *  3. otherwise the built-in rule of src/open_set.decide: argmax sign if the nearest built-in
 *     centroid passes the threshold.
 * Custom signs get ids numSigns + 1 + i, so the smoothing works on plain numbers.
 */
export function decideWithCustom(logits, embedding, model, custom) {
  let pred = 0;
  for (let c = 1; c < logits.length; c++) if (logits[c] > logits[pred]) pred = c;
  const builtin = maxCosine(embedding, model.centroids, model.numSigns);
  let best = { id: -1, cosine: -Infinity };
  custom.forEach((s, i) => {
    const c = cosine(embedding, s.prototype);
    if (c > best.cosine) best = { id: model.numSigns + 1 + i, cosine: c };
  });
  const info = { pred, builtinCosine: builtin.value, customCosine: best.cosine };
  if (pred === model.noSignIndex) return { cls: -1, reason: "no-sign", ...info };
  if (best.id >= 0 && best.cosine > builtin.value && best.cosine >= model.threshold) {
    return { cls: best.id, reason: "custom", ...info };
  }
  if (builtin.value >= model.threshold) return { cls: pred, reason: "sign", ...info };
  return { cls: -1, reason: "rejected", ...info };
}

/**
 * Sliding-window recogniser. Feed it frames with `addFrame`; call `step(now)` often; it runs
 * the model every `strideMs` when the window has data and the gate is open.
 * `runModel(x, mask)` must resolve to {logits: Float32Array, embedding: Float32Array}.
 */
export class Recognizer {
  constructor(config, centroids, runModel) {
    this.cfg = config;
    this.pre = new Preprocessor(config.preprocessing, config.layout_indices);
    this.windowFrames = config.stream.window_frames;               // 64
    this.strideMs = (config.stream.stride_frames / GRID_FPS) * 1000; // 160 ms
    this.smoothing = config.stream.smoothing_windows;              // 3
    this.model = {
      centroids, numSigns: config.labels.length - 1, noSignIndex: config.no_sign_index,
      threshold: config.rejection.threshold,
    };
    this.runModel = runModel;
    this.custom = [];
    this.buffer = [];
    this.history = [];
    this.lastStep = -Infinity;
    this.busy = false;
    this.width = 0;
    this.height = 0;
  }

  get windowMs() { return (this.windowFrames / GRID_FPS) * 1000; }

  setFrameSize(width, height) { this.width = width; this.height = height; }

  addFrame(t, frame) {
    this.buffer.push({ t, frame });
    const keep = t - Math.max(this.windowMs, 3200) - 1000; // enough for a "teach" recording too
    while (this.buffer.length && this.buffer[0].t < keep) this.buffer.shift();
  }

  reset() { this.buffer = []; this.history = []; }

  /** The current 64-frame window on the 25 fps grid, or null if there is not enough data yet. */
  window(tEnd) {
    if (this.buffer.length < 2 || tEnd - this.buffer[0].t < this.windowMs * 0.9) return null;
    return resampleToGrid(this.buffer, this.windowFrames, GRID_FPS, tEnd);
  }

  /** Embed arbitrary frames (already on the grid), e.g. a "teach" recording. */
  async embed(frames) {
    const { x, mask } = this.pre.process(frames, this.width, this.height, GRID_FPS);
    return this.runModel(x, mask);
  }

  /** Run one window if it is time. Resolves to a result object, or null if nothing ran. */
  async step(now) {
    if (this.busy || now - this.lastStep < this.strideMs) return null;
    const tEnd = this.buffer.length ? this.buffer[this.buffer.length - 1].t : now;
    const frames = this.window(tEnd);
    if (!frames) return null;
    this.lastStep = now;
    const gate = this.pre.hasRaisedWrist(frames, this.width, this.height);
    if (!gate) {
      this.history.push(-1);
      return { gate, raw: -1, output: smoothLast(this.history, this.smoothing) };
    }
    this.busy = true;
    try {
      const t0 = performance.now();
      const { x, mask } = this.pre.process(frames, this.width, this.height, GRID_FPS);
      const t1 = performance.now();
      const { logits, embedding } = await this.runModel(x, mask);
      const t2 = performance.now();
      const d = decideWithCustom(logits, embedding, this.model, this.custom);
      this.history.push(d.cls);
      if (this.history.length > 50) this.history.shift();
      const probs = softmax(logits);
      const top3 = probs.map((p, i) => [i, p]).filter(([i]) => i !== this.model.noSignIndex)
        .sort((a, b) => b[1] - a[1]).slice(0, 3);
      return {
        gate, raw: d.cls, output: smoothLast(this.history, this.smoothing), decision: d, top3,
        noSignProb: probs[this.model.noSignIndex], preprocessMs: t1 - t0, inferenceMs: t2 - t1,
      };
    } finally {
      this.busy = false;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Taught signs: stored ONLY in this browser (localStorage), never uploaded anywhere.
// Prototypes belong to one model: they are dropped if the model file changes (sha256 differs).
// ---------------------------------------------------------------------------------------------

const STORE_KEY = "isl-demo.custom-signs.v1";

export class CustomSignStore {
  constructor(modelHash, storage = globalThis.localStorage) {
    this.modelHash = modelHash;
    this.storage = storage;
  }

  load() {
    try {
      const data = JSON.parse(this.storage.getItem(STORE_KEY) || "null");
      if (!data || data.model !== this.modelHash) return [];
      return data.signs.map((s) => ({ ...s, prototype: Float32Array.from(s.prototype) }));
    } catch {
      return [];
    }
  }

  save(signs) {
    this.storage.setItem(STORE_KEY, JSON.stringify({
      model: this.modelHash,
      signs: signs.map((s) => ({ ...s, prototype: Array.from(s.prototype) })),
    }));
  }

  clear() { this.storage.removeItem(STORE_KEY); }
}
