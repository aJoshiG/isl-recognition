// Browser demo: webcam -> MediaPipe Holistic -> sliding window -> preprocessing -> ONNX Transformer.
//
// URL parameters (for testing):
//   ?video=<url>     use a video file instead of the webcam (not mirrored; media time as clock)
//   ?delegate=CPU    run MediaPipe on the CPU instead of the GPU (WebGL)

import { FilesetResolver, HolisticLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import { CustomSignStore, GRID_FPS, Recognizer, cosine, meanUnit, resampleToGrid } from "./live.js";
import { maxCosine } from "./preprocessing.js";

// Pinned versions: the landmark model must match the one the backend check used
// (experiments/mediapipe_backends.json); model_config.json records the same values.
const MP_VERSION = "0.10.21";
const MP_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`;
const MP_MODEL = "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task";
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const TEACH_EXAMPLES = 3;
const TEACH_RECORD_MS = 3200;   // per example; idle frames are trimmed by the preprocessing
const TEACH_COUNTDOWN_S = 3;
const HOLD_MS = 1500;           // keep showing the last sign this long after it stops

const params = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const ui = {
  stage: $("stage"), video: $("video"), overlay: $("overlay"), stageMsg: $("stageMsg"), loadStatus: $("loadStatus"),
  startBtn: $("startBtn"), countdown: $("countdown"), gateChip: $("gateChip"), fps: $("fps"), mpMs: $("mpMs"),
  modelMs: $("modelMs"), frameSize: $("frameSize"), showLandmarks: $("showLandmarks"), current: $("current"),
  why: $("why"), top3: $("top3"), transcript: $("transcript"), teachForm: $("teachForm"), teachName: $("teachName"),
  teachBtn: $("teachBtn"), teachProgress: $("teachProgress"), teachMsg: $("teachMsg"), teachCancel: $("teachCancel"),
  customList: $("customList"), vocab: $("vocab"), vocabFilter: $("vocabFilter"), vocabCount: $("vocabCount"),
};

const state = {
  config: null, recognizer: null, landmarker: null, session: null, store: null,
  running: false, lastVideoTime: -1, fpsTimes: [], lastShown: { id: -1, at: 0 }, transcript: [],
  teaching: null, // {name, examples: [], cancelled}
};
// Exposed for automated checks (e.g. a browser test reading the latest output).
window.__isl = state;

// ------------------------------------------------------------------------------------------
// Loading
// ------------------------------------------------------------------------------------------

async function loadModel() {
  const config = await (await fetch("model/model_config.json")).json();
  const centroids = new Float32Array(await (await fetch(`model/${config.files.centroids}`)).arrayBuffer());
  if (centroids.length !== (config.labels.length - 1) * config.embedding_dim) throw new Error("centroids.bin has the wrong size");
  const session = await ort.InferenceSession.create(`model/${config.files.onnx}`, { executionProviders: ["wasm"] });
  const F = config.feature_dim, N = config.num_frames;
  const runModel = async (x, mask) => {
    const out = await session.run({ x: new ort.Tensor("float32", x, [1, N, F]),
                                     mask: new ort.Tensor("float32", mask, [1, N]) });
    return { logits: out.logits.data, embedding: out.embedding.data };
  };
  return { config, centroids, session, runModel };
}

async function loadLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
  const delegate = (params.get("delegate") || "GPU").toUpperCase();
  const make = (d) => HolisticLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MP_MODEL, delegate: d }, runningMode: "VIDEO",
  });
  try {
    return { landmarker: await make(delegate), delegate };
  } catch (err) {
    if (delegate === "CPU") throw err;
    console.warn("GPU delegate failed, using CPU", err);
    return { landmarker: await make("CPU"), delegate: "CPU" };
  }
}

async function init() {
  try {
    ui.loadStatus.textContent = "Loading the sign model…";
    const m = await loadModel();
    state.config = m.config;
    state.session = m.session;
    state.recognizer = new Recognizer(m.config, m.centroids, m.runModel);
    state.store = new CustomSignStore(m.config.files.onnx_sha256);
    state.recognizer.custom = state.store.load();
    renderCustomList();
    renderVocab();
    $("thr").textContent = m.config.rejection.threshold.toFixed(3);
    $("mpVersion").textContent = MP_VERSION;
    $("version").textContent = `Model: ${m.config.run}, ONNX Runtime Web 1.31.1, MediaPipe ${MP_VERSION}.`;

    ui.loadStatus.textContent = "Loading MediaPipe Holistic…";
    const lm = await loadLandmarker();
    state.landmarker = lm.landmarker;
    state.delegate = lm.delegate;
    ui.loadStatus.textContent = params.get("video") ? "Ready (video file mode)." : "Ready. Your camera image stays on this device.";
    ui.startBtn.disabled = false;
    if (params.get("video")) ui.startBtn.textContent = "Play video";
  } catch (err) {
    console.error(err);
    ui.loadStatus.textContent = `Could not load: ${err.message}`;
  }
}

// ------------------------------------------------------------------------------------------
// Camera / video source
// ------------------------------------------------------------------------------------------

async function start() {
  ui.startBtn.disabled = true;
  const video = ui.video;
  try {
    if (params.get("video")) {
      video.src = params.get("video");
      video.loop = true;
      ui.stage.classList.remove("mirrored");
    } else {
      // Ask for 720p; whatever the camera actually delivers is read back below and used for the
      // aspect-ratio correction (videoWidth / videoHeight), never an assumed size.
      video.srcObject = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false,
      });
      ui.stage.classList.add("mirrored"); // CSS mirror of the PREVIEW only; MediaPipe gets the raw frames
    }
    await video.play();
    await new Promise((r) => (video.videoWidth ? r() : video.addEventListener("loadedmetadata", r, { once: true })));
  } catch (err) {
    ui.loadStatus.textContent = `Camera not available: ${err.message}`;
    ui.startBtn.disabled = false;
    return;
  }
  const w = video.videoWidth, h = video.videoHeight;
  state.recognizer.setFrameSize(w, h);
  ui.overlay.width = w;
  ui.overlay.height = h;
  ui.stage.style.aspectRatio = `${w} / ${h}`;
  ui.frameSize.textContent = `${w}×${h}, MediaPipe ${state.delegate}`;
  ui.stageMsg.hidden = true;
  ui.teachBtn.disabled = false;
  state.running = true;
  setCurrent(null, "sign when ready");
  requestAnimationFrame(loop);
}

// ------------------------------------------------------------------------------------------
// Per-frame loop
// ------------------------------------------------------------------------------------------

/** Holistic result -> one Float32Array of the selected landmarks (x, y, z; NaN = missing). */
function toFrame(result, layoutIndices) {
  const parts = [
    [0, 468, result.faceLandmarks[0]], [468, 489, result.leftHandLandmarks[0]],
    [489, 522, result.poseLandmarks[0]], [522, 543, result.rightHandLandmarks[0]],
  ];
  const out = new Float32Array(layoutIndices.length * 3).fill(NaN);
  layoutIndices.forEach((abs, i) => {
    for (const [start, end, lms] of parts) {
      if (abs >= start && abs < end) {
        const p = lms?.[abs - start];
        if (p) { out[i * 3] = p.x; out[i * 3 + 1] = p.y; out[i * 3 + 2] = p.z; }
        break;
      }
    }
  });
  return out;
}

function loop() {
  if (!state.running) return;
  const video = ui.video;
  const fileMode = !!params.get("video");
  if (video.currentTime !== state.lastVideoTime && video.readyState >= 2) {
    state.lastVideoTime = video.currentTime;
    // Clock: media time for files (frames keep their real spacing even if processing is slow),
    // wall time for the webcam.
    const t = fileMode ? video.currentTime * 1000 : performance.now();
    if (fileMode && state.recognizer.buffer.length && t < state.recognizer.buffer.at(-1).t) state.recognizer.reset(); // looped
    const t0 = performance.now();
    const result = state.landmarker.detectForVideo(video, mpTimestamp(t));
    ui.mpMs.textContent = (performance.now() - t0).toFixed(0);
    state.recognizer.addFrame(t, toFrame(result, state.config.layout_indices));
    draw(result);
    tickFps();
    if (!state.teaching) {
      state.recognizer.step(t).then((r) => r && show(r, t)).catch((e) => console.error(e));
    }
  }
  requestAnimationFrame(loop);
}

// MediaPipe requires strictly increasing timestamps (ms); a looping video file restarts its media time.
let lastMpTs = -1;
function mpTimestamp(t) {
  lastMpTs = Math.max(Math.round(t), lastMpTs + 1);
  return lastMpTs;
}

function tickFps() {
  const now = performance.now();
  state.fpsTimes.push(now);
  while (state.fpsTimes[0] < now - 1000) state.fpsTimes.shift();
  ui.fps.textContent = state.fpsTimes.length;
}

const HAND_LINKS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],
  [14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const POSE_LINKS = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24]];

function draw(result) {
  const c = ui.overlay.getContext("2d");
  const W = ui.overlay.width, H = ui.overlay.height;
  c.clearRect(0, 0, W, H);
  if (!ui.showLandmarks.checked) return;
  const lw = Math.max(2, W / 400);
  const lines = (lms, links, color) => {
    if (!lms) return;
    c.strokeStyle = color; c.lineWidth = lw; c.beginPath();
    for (const [a, b] of links) { c.moveTo(lms[a].x * W, lms[a].y * H); c.lineTo(lms[b].x * W, lms[b].y * H); }
    c.stroke();
    c.fillStyle = color;
    for (const p of lms) { c.beginPath(); c.arc(p.x * W, p.y * H, lw * 1.2, 0, 2 * Math.PI); c.fill(); }
  };
  lines(result.poseLandmarks[0], POSE_LINKS, "rgba(255,255,255,.7)");
  // Colours by the SIGNER's side: left hand orange, right hand cyan (consistent in the mirrored preview).
  lines(result.leftHandLandmarks[0], HAND_LINKS, "#ffa94d");
  lines(result.rightHandLandmarks[0], HAND_LINKS, "#4dd8ff");
}

// ------------------------------------------------------------------------------------------
// Output
// ------------------------------------------------------------------------------------------

function nameOf(id) {
  const n = state.config.labels.length - 1;
  if (id < 0) return null;
  if (id < n) return { text: state.config.display_names[id], custom: false };
  const s = state.recognizer.custom[id - n - 1];
  return s ? { text: s.name, custom: true } : null;
}

function setCurrent(name, why) {
  ui.current.textContent = name ? name.text : "–";
  ui.current.className = `current${name?.custom ? " custom" : ""}${name ? "" : " idle"}`;
  ui.why.textContent = why;
}

function show(r, t) {
  ui.gateChip.textContent = r.gate ? "hands: raised" : "hands: down";
  ui.gateChip.classList.toggle("on", r.gate);
  if (r.inferenceMs !== undefined) ui.modelMs.textContent = (r.preprocessMs + r.inferenceMs).toFixed(0);
  if (r.top3) renderTop3(r);

  if (r.output >= 0) {
    if (r.output !== state.lastShown.id || t - state.lastShown.at > HOLD_MS) addTranscript(r.output);
    state.lastShown = { id: r.output, at: t };
    const d = r.decision;
    const cos = d.reason === "custom" ? d.customCosine : d.builtinCosine;
    setCurrent(nameOf(r.output), `similarity ${cos.toFixed(2)} · stable for ${state.recognizer.smoothing} windows`);
  } else if (t - state.lastShown.at > HOLD_MS) {
    const reason = !r.gate ? "hands down: not predicting"
      : r.decision?.reason === "no-sign" ? "no sign (transition or rest)"
      : r.decision?.reason === "rejected" ? "not sure: not close to any known sign"
      : "waiting for a stable answer";
    setCurrent(null, reason);
  }
}

function renderTop3(r) {
  ui.top3.replaceChildren(...r.top3.map(([i, p]) => {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><span class="p">${(p * 100).toFixed(0)}%</span><span class="bar"><i style="width:${(p * 100).toFixed(1)}%"></i></span>`;
    li.firstChild.textContent = state.config.display_names[i];
    return li;
  }));
}

function addTranscript(id) {
  const name = nameOf(id);
  if (!name) return;
  state.transcript.push(name.text);
  if (state.transcript.length > 12) state.transcript.shift();
  ui.transcript.replaceChildren(...state.transcript.map((s) => Object.assign(document.createElement("span"), { textContent: s })));
}

function renderVocab() {
  const { labels, display_names: names, categories } = state.config;
  ui.vocabCount.textContent = labels.length - 1;
  const render = () => {
    const q = ui.vocabFilter.value.trim().toLowerCase();
    const byCat = {};
    names.forEach((n, i) => {
      if (i === state.config.no_sign_index || (q && !n.toLowerCase().includes(q))) return;
      (byCat[categories[i]] ||= []).push(n);
    });
    ui.vocab.replaceChildren(...Object.keys(byCat).sort().flatMap((cat) => [
      Object.assign(document.createElement("h3"), { textContent: cat }),
      Object.assign(document.createElement("p"), { textContent: byCat[cat].sort().join(", ") }),
    ]));
  };
  ui.vocabFilter.addEventListener("input", render);
  render();
}

// ------------------------------------------------------------------------------------------
// Teach a new sign (few-shot): 3 recordings -> mean embedding = prototype
// ------------------------------------------------------------------------------------------

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clock = () => (params.get("video") ? ui.video.currentTime * 1000 : performance.now());

async function recordExample(i) {
  ui.countdown.hidden = false;
  ui.countdown.classList.remove("recording");
  for (let s = TEACH_COUNTDOWN_S; s > 0; s--) {
    ui.countdown.textContent = s;
    ui.teachMsg.textContent = `Example ${i + 1} of ${TEACH_EXAMPLES}: get ready, hands down…`;
    await sleep(1000);
    if (state.teaching.cancelled) return null;
  }
  ui.countdown.classList.add("recording");
  ui.countdown.textContent = "Recording: sign now";
  ui.teachMsg.textContent = `Example ${i + 1}: sign it once, then lower your hands.`;
  const tStart = clock();
  await sleep(TEACH_RECORD_MS);
  ui.countdown.hidden = true;
  if (state.teaching.cancelled) return null;
  const tEnd = clock();
  const rec = state.recognizer;
  const buf = rec.buffer.filter((f) => f.t >= tStart - 100 && f.t <= tEnd + 100);
  if (buf.length < 10) return { error: "Too few camera frames were captured. Try again." };
  const n = Math.round(((tEnd - tStart) / 1000) * GRID_FPS);
  const frames = resampleToGrid(buf, n, GRID_FPS, Math.min(tEnd, buf.at(-1).t));
  if (!rec.pre.hasRaisedWrist(frames, rec.width, rec.height)) {
    return { error: "No raised hand was seen. Sign in front of your chest, with your shoulders in view." };
  }
  const { embedding } = await rec.embed(frames);
  return { embedding: Float32Array.from(embedding) };
}

async function teach(name) {
  state.teaching = { name, examples: [], cancelled: false };
  ui.teachProgress.hidden = false;
  ui.teachBtn.disabled = true;
  ui.teachMsg.className = "";
  const dots = [...ui.teachProgress.querySelectorAll(".dots span")];
  dots.forEach((d) => d.classList.remove("done"));
  setCurrent(null, "teaching mode: recognition paused");
  try {
    let tries = 0;
    while (state.teaching.examples.length < TEACH_EXAMPLES && !state.teaching.cancelled) {
      const ex = await recordExample(state.teaching.examples.length);
      if (!ex) break;
      if (ex.error) {
        ui.teachMsg.textContent = ex.error;
        ui.teachMsg.className = "warn";
        if (++tries > 6) break;
        await sleep(2000);
        ui.teachMsg.className = "";
        continue;
      }
      state.teaching.examples.push(ex.embedding);
      dots[state.teaching.examples.length - 1].classList.add("done");
    }
    if (state.teaching.examples.length < TEACH_EXAMPLES) {
      if (!state.teaching.cancelled) ui.teachMsg.textContent = "Stopped. Nothing was saved.";
      return;
    }
    const ex = state.teaching.examples;
    const prototype = meanUnit(ex);
    // Quality hints: how alike the 3 examples are, and the closest built-in sign.
    const pairs = [cosine(ex[0], ex[1]), cosine(ex[0], ex[2]), cosine(ex[1], ex[2])];
    const consistency = pairs.reduce((a, b) => a + b, 0) / 3;
    const near = maxCosine(prototype, state.recognizer.model.centroids, state.recognizer.model.numSigns);
    const sign = { name, prototype, consistency, nearest: state.config.display_names[near.index],
                   nearestCosine: near.value, created: new Date().toISOString() };
    const custom = state.recognizer.custom.filter((s) => s.name.toLowerCase() !== name.toLowerCase());
    custom.push(sign);
    state.recognizer.custom = custom;
    state.store.save(custom);
    renderCustomList();
    ui.teachMsg.textContent = `Saved “${name}”. Try it now.`;
    ui.teachName.value = "";
  } finally {
    state.teaching = null;
    state.recognizer.reset();
    ui.teachBtn.disabled = false;
    ui.countdown.hidden = true;
    setTimeout(() => { if (!state.teaching) ui.teachProgress.hidden = true; }, 4000);
  }
}

function renderCustomList() {
  ui.customList.replaceChildren(...state.recognizer.custom.map((s, i) => {
    const li = document.createElement("li");
    const close = s.nearestCosine > s.consistency;
    li.innerHTML = `<span><b></b><br><small></small></span><button class="link" type="button">delete</button>`;
    li.querySelector("b").textContent = s.name;
    const small = li.querySelector("small");
    small.textContent = `examples agree ${s.consistency.toFixed(2)} · closest known sign: ${s.nearest} (${s.nearestCosine.toFixed(2)})`
      + (close ? ". It may be confused with it." : "");
    if (close) small.classList.add("warn");
    li.querySelector("button").addEventListener("click", () => {
      state.recognizer.custom = state.recognizer.custom.filter((_, j) => j !== i);
      state.store.save(state.recognizer.custom);
      renderCustomList();
    });
    return li;
  }));
}

ui.teachForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const name = ui.teachName.value.trim();
  if (name && state.running && !state.teaching) teach(name);
});
ui.teachCancel.addEventListener("click", () => { if (state.teaching) state.teaching.cancelled = true; });
ui.startBtn.addEventListener("click", start);
init();
