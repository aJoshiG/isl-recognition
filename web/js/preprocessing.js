// Port of src/data/preprocessing.py (inference path only: no augmentation).
// Every function mirrors the Python function of the same name. tests/test_js_parity.py
// runs this file under Node on clips preprocessed by Python and checks the outputs match.
//
// Data layout: a clip is an array of frames; each frame is a Float32Array of L*3 values
// (x, y, z per SELECTED landmark, in the order of config.layout_indices), NaN = missing.

const HAND_WRIST = 0;
const HAND_MIDDLE_MCP = 9;
const POSE = { L_SHOULDER: 11, R_SHOULDER: 12, L_WRIST: 15, R_WRIST: 16 };
const OFFSETS = { face: 0, left_hand: 468, pose: 489, right_hand: 522 };

/** Median of the non-NaN values (numpy.nanmedian); NaN if there are none. */
export function nanmedian(values) {
  const v = values.filter((a) => !Number.isNaN(a)).sort((a, b) => a - b);
  if (v.length === 0) return NaN;
  const m = v.length >> 1;
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

/** Where each part sits inside the selected subset (Python: build_layout). */
export function buildLayout(layoutIndices) {
  const parts = {};
  const find = (abs) => {
    const i = layoutIndices.indexOf(abs);
    if (i < 0) throw new Error(`landmark ${abs} not in the subset`);
    return i;
  };
  layoutIndices.forEach((abs, i) => {
    const part = abs >= OFFSETS.right_hand ? "right_hand" : abs >= OFFSETS.pose ? "pose"
      : abs >= OFFSETS.left_hand ? "left_hand" : "face";
    if (!parts[part]) parts[part] = { start: i, end: i };
    parts[part].end = i + 1;
  });
  return {
    numLandmarks: layoutIndices.length,
    parts,
    lShoulder: find(OFFSETS.pose + POSE.L_SHOULDER),
    rShoulder: find(OFFSETS.pose + POSE.R_SHOULDER),
    lWrist: find(OFFSETS.pose + POSE.L_WRIST),
    rWrist: find(OFFSETS.pose + POSE.R_WRIST),
  };
}

/** Steps 2-3: aspect-correct, centre on the median shoulder midpoint, scale by median shoulder width. */
export function normalize(frames, layout, width, height) {
  const L = layout.numLandmarks;
  const aspect = width / height;
  const p = frames.map((f) => {
    const q = Float64Array.from(f);
    for (let l = 0; l < L; l++) { q[l * 3] *= aspect; q[l * 3 + 2] *= aspect; }
    return q;
  });
  const ls = layout.lShoulder * 3, rs = layout.rShoulder * 3;
  const noShoulders = (k) => p.every((q) => Number.isNaN(q[k]));
  let centre, scale;
  if (noShoulders(ls) || noShoulders(rs)) {
    // Fallback (rare): centre = mean of all points, scale = 2 * std of all x and y values.
    centre = [0, 1, 2].map((d) => {
      let s = 0, n = 0;
      for (const q of p) for (let l = 0; l < L; l++) { const v = q[l * 3 + d]; if (!Number.isNaN(v)) { s += v; n++; } }
      return n ? s / n : NaN;
    });
    const xy = [];
    for (const q of p) for (let l = 0; l < L; l++) { xy.push(q[l * 3], q[l * 3 + 1]); }
    const v = xy.filter((a) => !Number.isNaN(a));
    const mean = v.reduce((a, b) => a + b, 0) / v.length;
    scale = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length) * 2;
  } else {
    centre = [0, 1, 2].map((d) => nanmedian(p.map((q) => (q[ls + d] + q[rs + d]) / 2)));
    scale = nanmedian(p.map((q) => Math.hypot(q[ls] - q[rs], q[ls + 1] - q[rs + 1])));
  }
  if (!Number.isFinite(scale) || scale < 1e-6) scale = 1.0;
  for (const q of p) for (let l = 0; l < L; l++) for (let d = 0; d < 3; d++) q[l * 3 + d] = (q[l * 3 + d] - centre[d]) / scale;
  return p;
}

/** [first, last] frame in which a pose wrist is at least `threshold` shoulder widths above... (see Python), or null. */
export function activeSegment(points, layout, threshold) {
  let first = -1, last = -1;
  points.forEach((q, t) => {
    const midY = (q[layout.lShoulder * 3 + 1] + q[layout.rShoulder * 3 + 1]) / 2;
    let best = -Infinity;
    for (const w of [layout.lWrist, layout.rWrist]) {
      const h = midY - q[w * 3 + 1];
      if (!Number.isNaN(h) && h > best) best = h;
    }
    if (best >= threshold) { if (first < 0) first = t; last = t; }
  });
  return first < 0 ? null : [first, last];
}

/** Step 3b: keep the active segment plus `margin` frames; a clip with no active frame is kept whole. */
export function trimIdle(points, layout, threshold, margin) {
  const seg = activeSegment(points, layout, threshold);
  if (seg === null) return points;
  return points.slice(Math.max(0, seg[0] - margin), seg[1] + margin + 1);
}

/** Step 4: linear resample down to n frames, or pad (NaN) and mask. Returns {points, mask, stretch}. */
export function resampleOrPad(points, n) {
  const t = points.length;
  const size = points[0].length;
  if (t <= n) {
    const out = [], mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (i < t) { out.push(points[i]); mask[i] = 1; } else out.push(new Float64Array(size).fill(NaN));
    }
    return { points: out, mask, stretch: 1.0 };
  }
  const out = [];
  for (let i = 0; i < n; i++) {
    const pos = (i * (t - 1)) / (n - 1); // numpy.linspace(0, t-1, n)
    const lo = Math.floor(pos), hi = Math.min(lo + 1, t - 1), w = pos - lo;
    const q = new Float64Array(size);
    for (let k = 0; k < size; k++) q[k] = points[lo][k] * (1 - w) + points[hi][k] * w;
    out.push(q);
  }
  return { points: out, mask: new Uint8Array(n).fill(1), stretch: (n - 1) / (t - 1) };
}

/** Hand points relative to the wrist, divided by the clip's median wrist-to-middle-knuckle length. */
function handShape(pts, part, dims) {
  const n = pts.length, k = part.end - part.start;
  const lengths = pts.map((q) => {
    const w = part.start + HAND_WRIST, m = part.start + HAND_MIDDLE_MCP;
    return Math.hypot(q[m * dims] - q[w * dims], q[m * dims + 1] - q[w * dims + 1]);
  });
  const size = lengths.some(Number.isFinite) ? nanmedian(lengths) : NaN;
  const out = new Float64Array(n * k * dims);
  if (!Number.isFinite(size) || size < 1e-6) return out.fill(NaN);
  pts.forEach((q, t) => {
    for (let j = 0; j < k; j++) for (let d = 0; d < dims; d++) {
      out[(t * k + j) * dims + d] = (q[(part.start + j) * dims + d] - q[(part.start + HAND_WRIST) * dims + d]) / size;
    }
  });
  return out;
}

export class Preprocessor {
  /** @param {object} cfg  model_config.json -> preprocessing; @param {number[]} layoutIndices */
  constructor(cfg, layoutIndices) {
    this.cfg = cfg;
    this.layout = buildLayout(layoutIndices);
    this.numFrames = cfg.num_frames;
    this.dims = cfg.use_z ? 3 : 2;
    this.feats = cfg.features;
    this.clipValue = cfg.clip_value ?? 10.0;
    this.trim = cfg.trim_idle ?? { enabled: false };
  }

  get featureDim() {
    const d = this.layout.numLandmarks * this.dims;
    return (this.feats.position ? d : 0) + (this.feats.velocity ? d : 0)
      + (this.feats.hand_shape ? 2 * 21 * this.dims : 0) + (this.feats.presence ? 2 : 0);
  }

  /** Steps 2-3b on selected points. */
  prepareSelected(frames, width, height) {
    let pts = normalize(frames, this.layout, width, height);
    if (this.trim.enabled) pts = trimIdle(pts, this.layout, this.trim.threshold, this.trim.margin_frames);
    return pts;
  }

  /** The live gate: does any frame of the (normalised) window have a raised wrist? */
  hasRaisedWrist(frames, width, height) {
    const pts = normalize(frames, this.layout, width, height);
    return activeSegment(pts, this.layout, this.trim.threshold) !== null;
  }

  /** Steps 4-6 -> {x: Float32Array(N*F), mask: Float32Array(N)}. */
  finalize(points, fps) {
    const { points: rs, mask, stretch } = resampleOrPad(points, this.numFrames);
    const n = this.numFrames, L = this.layout.numLandmarks, dims = this.dims;
    const pts = rs.map((q) => { // keep x, y (and z if used)
      const o = new Float64Array(L * dims);
      for (let l = 0; l < L; l++) for (let d = 0; d < dims; d++) o[l * dims + d] = q[l * 3 + d];
      return o;
    });
    const F = this.featureDim, D = L * dims;
    const x = new Float32Array(n * F);
    let col = 0;
    const put = (t, c, v) => { x[t * F + c] = v; };
    if (this.feats.position) {
      for (let t = 0; t < n; t++) for (let k = 0; k < D; k++) put(t, col + k, pts[t][k]);
      col += D;
    }
    if (this.feats.velocity) {
      const effFps = fps * stretch;
      for (let t = 1; t < n; t++) {
        const ok = mask[t] && mask[t - 1];
        for (let k = 0; k < D; k++) put(t, col + k, ok ? (pts[t][k] - pts[t - 1][k]) * effFps : 0);
      }
      col += D;
    }
    if (this.feats.hand_shape) {
      for (const part of ["left_hand", "right_hand"]) {
        const hs = handShape(pts, this.layout.parts[part], dims), K = 21 * dims;
        for (let t = 0; t < n; t++) for (let k = 0; k < K; k++) put(t, col + k, hs[t * K + k]);
        col += K;
      }
    }
    if (this.feats.presence) {
      for (let t = 0; t < n; t++) {
        ["left_hand", "right_hand"].forEach((part, j) => {
          put(t, col + j, mask[t] && !Number.isNaN(pts[t][this.layout.parts[part].start * dims]) ? 1 : 0);
        });
      }
      col += 2;
    }
    const c = this.clipValue;
    for (let t = 0; t < n; t++) {
      for (let k = 0; k < F; k++) {
        const i = t * F + k;
        const v = x[i];
        x[i] = !mask[t] || !Number.isFinite(v) ? 0 : Math.min(c, Math.max(-c, v));
      }
    }
    return { x, mask: Float32Array.from(mask) };
  }

  /** Full live path for one window of selected frames: normalise, trim, features. */
  process(frames, width, height, fps) {
    return this.finalize(this.prepareSelected(frames, width, height), fps);
  }
}

// ---------------------------------------------------------------------------------------------
// Decision rule (Python: src/open_set.decide with score "centroid_cosine", then src/stream.smooth)
// ---------------------------------------------------------------------------------------------

/** Class index, or -1 for "nothing": argmax no-sign -> nothing; else the sign if the window's
 *  embedding is close enough (cosine >= threshold) to its nearest sign centroid. */
export function decide(logits, embedding, centroids, numSigns, noSignIndex, threshold) {
  let pred = 0;
  for (let c = 1; c < logits.length; c++) if (logits[c] > logits[pred]) pred = c;
  if (pred === noSignIndex) return { cls: -1, pred, cosine: NaN };
  const cosine = maxCosine(embedding, centroids, numSigns).value;
  return { cls: cosine >= threshold ? pred : -1, pred, cosine };
}

/** Largest dot product between a unit embedding and the rows of a [K, D] unit-centroid matrix. */
export function maxCosine(embedding, centroids, k) {
  const D = embedding.length;
  let value = -Infinity, index = -1;
  for (let c = 0; c < k; c++) {
    let s = 0;
    for (let d = 0; d < D; d++) s += embedding[d] * centroids[c * D + d];
    if (s > value) { value = s; index = c; }
  }
  return { value, index };
}

/** Output a sign only once it was the raw output in each of the last m windows (Python: smooth). */
export function smoothLast(history, m) {
  if (history.length < m) return -1;
  const w = history.slice(-m);
  return w[0] >= 0 && w.every((v) => v === w[0]) ? w[0] : -1;
}

/** Softmax over logits (for showing top-3 confidences). */
export function softmax(logits) {
  const m = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
