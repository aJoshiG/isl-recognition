// End-to-end check of the browser demo in headless Chromium (Edge or Chrome), with a video file as
// the webcam. Optional (needs a Chromium browser, network access to the CDNs, and INCLUDE videos).
//
//   python scripts/make_fake_webcam.py <dir>/fake_cam.y4m 6      # prints the clip order
//   cd web && python -m http.server 8765 --bind 127.0.0.1          # in another terminal
//   cd tests/e2e && npm install && node demo_e2e.mjs <dir>/fake_cam.y4m saturday,dress,cellphone,war,author,doctor
//
// Checks: the page uses the camera's ACTUAL frame size; only the preview is mirrored, while
// MediaPipe sees unmirrored frames (the signer's left shoulder is on the image's right, and the
// "left hand" sits at the pose's left wrist); the model runs; every clip's sign is recognised.
// Env: BROWSER=<path to msedge/chrome>, URL=<page url>, SECONDS=<run time, default 45>.
import puppeteer from "puppeteer-core";

const [, , y4m, expectedArg] = process.argv;
if (!y4m || !expectedArg) { console.error("usage: node demo_e2e.mjs <fake_cam.y4m> <sign1,sign2,...>"); process.exit(2); }
const expected = expectedArg.split(",");
const browser = await puppeteer.launch({
  executablePath: process.env.BROWSER || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  headless: true,
  args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
         `--use-file-for-fake-video-capture=${y4m}`, "--enable-unsafe-swiftshader"],
});
const page = await browser.newPage();
page.on("pageerror", (e) => console.log("pageerror:", e.message));
await page.goto(process.env.URL || "http://127.0.0.1:8765/");
await page.waitForFunction(() => !document.getElementById("startBtn").disabled, { timeout: 180000 });
await page.click("#startBtn");
await page.evaluate(() => {
  window.__steps = [];
  const rec = window.__isl.recognizer, orig = rec.step.bind(rec);
  rec.step = async (t) => { const r = await orig(t); if (r) window.__steps.push(r); return r; };
});
await new Promise((r) => setTimeout(r, Number(process.env.SECONDS || 45) * 1000));

const res = await page.evaluate(() => {
  const s = window.__isl, rec = s.recognizer, cfg = s.config, video = document.getElementById("video");
  const ix = (a) => cfg.layout_indices.indexOf(a);
  const ls = ix(500), rs = ix(501), lw = ix(504), rw = ix(505), lh = ix(468);
  let shoulders = 0, shouldersOk = 0, hands = 0, handsOk = 0;
  for (const { frame: f } of rec.buffer) {
    if (!Number.isNaN(f[ls * 3] + f[rs * 3])) { shoulders++; shouldersOk += f[ls * 3] > f[rs * 3]; }
    if (!Number.isNaN(f[lh * 3] + f[lw * 3] + f[rw * 3])) {
      hands++; handsOk += Math.abs(f[lh * 3] - f[lw * 3]) < Math.abs(f[lh * 3] - f[rw * 3]);
    }
  }
  const ran = window.__steps.filter((r) => r.inferenceMs !== undefined);
  return {
    videoSize: [video.videoWidth, video.videoHeight], recognizerSize: [rec.width, rec.height],
    videoTransform: getComputedStyle(video).transform, shoulders, shouldersOk, hands, handsOk,
    modelRuns: ran.length, modelMs: ran.reduce((a, r) => a + r.preprocessMs + r.inferenceMs, 0) / Math.max(1, ran.length),
    mediapipeMs: Number(document.getElementById("mpMs").textContent),
    recognised: [...new Set(window.__steps.filter((r) => r.output >= 0).map((r) => cfg.labels[r.output]))],
  };
});
await browser.close();
console.log(JSON.stringify(res, null, 1));

const checks = [
  ["camera frame size is used (not INCLUDE's 1920x1080)",
    res.recognizerSize.join() === res.videoSize.join() && res.videoSize.join() !== "1920,1080"],
  ["preview is mirrored with CSS", res.videoTransform === "matrix(-1, 0, 0, 1, 0, 0)"],
  ["MediaPipe sees unmirrored frames (left shoulder on the image right)", res.shoulders > 20 && res.shouldersOk === res.shoulders],
  ["left hand is at the pose's left wrist (no L/R swap)", res.hands > 20 && res.handsOk / res.hands > 0.95],
  ["the model ran", res.modelRuns > 20],
  ...expected.map((s) => [`sign recognised: ${s}`, res.recognised.includes(s)]),
];
let failed = 0;
for (const [name, ok] of checks) { console.log(`${ok ? "PASS" : "FAIL"}  ${name}`); failed += !ok; }
process.exit(failed ? 1 : 0);
