/*
  FLUX 3 Action — Live Simulation Viewer
  Interactive HUD logic, 3 policy camera tiles, Scenes selector, Settings popover,
  and live streaming 3D MuJoCo playback over Gradio's queued SSE API.

  Panel arrangement adapted from amazon-far/Ora (Apache-2.0; see LICENSE-ORA).
  3D MuJoCo scene playback uses locally bundled Three.js r170 (MIT; vendor/three/LICENSE-THREE).
*/

import {
  createViewer3D,
  decodePosesChunkBase64,
  isWebGLSupported,
} from "./viewer3d.js";

function signUrl(url) {
  return typeof globalThis !== "undefined" && typeof globalThis.__hfSignUrl === "function"
    ? globalThis.__hfSignUrl(url)
    : url;
}

/* Crisp 1.5px stroke icons (24-unit grid) for functional controls only */
const ICON_PATHS = {
  check: '<path d="M5 13l4 4L19 7"/>',
  scene: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  gear: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
  cams: '<rect x="3" y="6" width="12" height="12" rx="1"/><path d="M15 10.5l6-3.5v10l-6-3.5"/>',
  camReset: '<circle cx="12" cy="12" r="3"/><path d="M3 12h3M18 12h3M12 3v3M12 18v3"/>',
  play: '<path d="M7 4.5v15l12.5-7.5z"/>',
  pause: '<path d="M6.5 5h3.5v14H6.5zM14 5h3.5v14H14z"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="1"/>',
  reset: '<path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4.5V9h4.5"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
};

function makeIcon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = ICON_PATHS[name] || "";
  return svg;
}

function clearChildren(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function hydrateIcons(root) {
  const nodes = (root || document).querySelectorAll("[data-icon]");
  for (let i = 0; i < nodes.length; i++) {
    const el = nodes[i];
    clearChildren(el);
    el.appendChild(makeIcon(el.getAttribute("data-icon")));
  }
}

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  if (attrs) {
    Object.keys(attrs).forEach((k) => {
      const v = attrs[k];
      if (v == null || v === false) return;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k.indexOf("on") === 0 && typeof v === "function") {
        el.addEventListener(k.slice(2), v);
      } else if (v === true) {
        el.setAttribute(k, "");
      } else {
        el.setAttribute(k, String(v));
      }
    });
  }
  for (let i = 0; i < children.length; i++) {
    const child = children[i];
    if (child == null || child === false) continue;
    if (Array.isArray(child)) {
      child.forEach((c) => {
        if (c == null || c === false) return;
        el.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
      });
    } else {
      el.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
    }
  }
  return el;
}

const webglAvailable = isWebGLSupported();
let viewer3d = null;

const state = {
  sceneInfo: null,
  catalog: [],
  currentSceneId: null,
  switchingScene: false,
  initPosesF32: null,
  initCamKeyframe: null,
  sceneReady: false,
  viewMode: "3d", // "3d" | "2d"
  fallbackNotice: null,
  theme: "dark",
  display: {
    cams: true,
    loop: false,
  },
  speed: 1.0,
  rollout: {
    maxSteps: 256,
    stepsPerChunk: 32,
    stopOnSuccess: true,
    seed: 1,
  },
  orbitInteracted: false,
  timeline: {
    time: 0,
    duration: 0,
    playing: false,
    ended: false,
    lastFrameMs: 0,
  },
  live: {
    running: false,
    stopping: false,
    runId: null,
    phase: "ready", // ready | queued | predicting | stepping | done | error
    prediction: 0,
    stepsDone: 0,
    maxSteps: 256,
    lastPredMs: null,
    success: false,
    stopped: false,
    error: null,
    abortController: null,
  },
  activeRun: null,
  scrubbing: false,
  camTiles: [],
  lastPaintedKeyframe: null,
};

const els = {
  stage: document.getElementById("stage"),
  stage3d: document.getElementById("stage-3d"),
  stage2d: document.getElementById("stage-2d"),
  viewLoading: document.getElementById("view-loading"),
  vlTitle: document.getElementById("vl-title"),
  vlDetail: document.getElementById("vl-detail"),
  orbitHint: document.getElementById("orbit-hint"),
  sceneBtn: document.getElementById("scene-btn"),
  scenePanel: document.getElementById("scene-panel"),
  sceneClose: document.getElementById("scene-close"),
  sceneBody: document.getElementById("scene-body"),
  sceneFootNote: document.getElementById("scene-foot-note"),
  settingsBtn: document.getElementById("settings-btn"),
  settingsPop: document.getElementById("settings-pop"),
  cams: document.getElementById("cams"),
  loadError: document.getElementById("load-error"),
  loadErrorText: document.getElementById("load-error-text"),
  activePrompt: document.getElementById("active-prompt"),
  activeScene: document.getElementById("active-scene"),
  activeStatus: document.getElementById("active-status"),
  composer: document.getElementById("composer"),
  input: document.getElementById("input"),
  inputClear: document.getElementById("input-clear"),
  runBtn: document.getElementById("run-btn"),
  barCamsBtn: document.getElementById("bar-cams-btn"),
  resetCamBtn: document.getElementById("reset-cam-btn"),
  scrubWrap: document.getElementById("scrub-wrap"),
  scrubBuffered: document.getElementById("scrub-buffered"),
  scrubFill: document.getElementById("scrub-fill"),
  scrub: document.getElementById("scrub"),
  timeReadout: document.getElementById("time-readout"),
  playBtn: document.getElementById("play-btn"),
  replayBtn: document.getElementById("replay-btn"),
  stageNotice: document.getElementById("stage-notice"),
  srStatus: document.getElementById("sr-status"),
};

function announce(msg) {
  if (!els.srStatus) return;
  els.srStatus.textContent = "";
  window.setTimeout(() => { els.srStatus.textContent = msg; }, 30);
}

function setTheme(themeName) {
  state.theme = themeName === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", state.theme);
  if (viewer3d) viewer3d.setTheme(state.theme);
}

function setLoadingOverlay(show, title, detail) {
  els.viewLoading.hidden = !show;
  if (show) {
    if (els.vlTitle) els.vlTitle.textContent = title || "Loading live scene";
    if (els.vlDetail) els.vlDetail.textContent = detail || "";
  }
}

function setStageNotice(msg, isError) {
  if (!els.stageNotice) return;
  const effectiveMsg = msg || state.fallbackNotice;
  const effectiveErr = msg ? Boolean(isError) : false;
  if (!effectiveMsg) {
    els.stageNotice.hidden = true;
    clearChildren(els.stageNotice);
    return;
  }
  clearChildren(els.stageNotice);
  els.stageNotice.appendChild(h("span", { class: "dot " + (effectiveErr ? "fail" : "warn"), "aria-hidden": "true" }));
  els.stageNotice.appendChild(h("span", { text: effectiveMsg }));
  els.stageNotice.hidden = false;
}

function fmtTime(sec) {
  if (!isFinite(sec) || sec < 0) sec = 0;
  const s = Math.floor(sec);
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return m + ":" + (rem < 10 ? "0" : "") + rem;
}

function nowClock() {
  const d = new Date();
  return String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0");
}

// Unguessable per-run id (128 random bits): the server only lets a Stop with this exact id cancel
// the run, so one visitor cannot stop another visitor's rollout.
function makeRunId() {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return "run_" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

/* ---- Three policy camera tiles (Ext Left, Wrist, Ext Right) ---- */
function buildCameraTiles() {
  clearChildren(els.cams);
  state.camTiles = [];

  const bar = h("div", { class: "cams-bar" },
    h("span", { class: "cams-bar-title", text: "Live policy inputs · 3 cameras" }),
    h("button", {
      type: "button",
      class: "icon-btn xs",
      "aria-label": "Shrink camera tiles",
      onclick: (ev) => { ev.stopPropagation(); els.cams.classList.remove("big"); },
    }, makeIcon("close"))
  );
  els.cams.appendChild(bar);

  const row = h("div", { class: "cams-row" });
  const specs = [
    { key: "left", label: "Ext Left", shortLabel: "Left" },
    { key: "wrist", label: "Wrist", shortLabel: "Wrist" },
    { key: "right", label: "Ext Right", shortLabel: "Right" },
  ];

  specs.forEach((spec) => {
    const canvas = h("canvas", { width: "480", height: "270" });
    const tag = h("div", { class: "cam-tag" },
      h("span", { class: "lbl-full", text: spec.label }),
      h("span", { class: "lbl-short", text: spec.shortLabel })
    );
    const tile = h("div", {
      class: "cam",
      role: "button",
      tabindex: "0",
      "aria-label": spec.label + " camera view (activate to enlarge)",
      onclick: () => toggleBigCams(),
      onkeydown: (ev) => {
        if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); toggleBigCams(); }
      },
    }, canvas, tag);
    row.appendChild(tile);
    state.camTiles.push({ spec, tile, canvas, ctx: canvas.getContext("2d") });
  });

  els.cams.appendChild(row);
}

function toggleBigCams() {
  els.cams.classList.toggle("big");
}

function makeCameraKeyframe(step, dt, views) {
  const kf = {
    step: Number(step) || 0,
    time: (Number(step) || 0) * dt,
    views: views || {},
    imgs: {},
    ready: { left: false, wrist: false, right: false },
  };
  ["left", "wrist", "right"].forEach((key) => {
    const src = views && views[key];
    if (!src) return;
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      kf.ready[key] = true;
      // Repaint if this keyframe is currently the active one
      if (state.lastPaintedKeyframe === kf || !state.lastPaintedKeyframe) {
        paintCameraKeyframe(kf, true);
      }
    };
    img.src = src;
    kf.imgs[key] = img;
  });
  return kf;
}

function paintCameraKeyframe(kf, force) {
  if (!kf) return;
  if (!force && state.lastPaintedKeyframe === kf) return;
  let drewAny = false;
  for (let i = 0; i < state.camTiles.length; i++) {
    const item = state.camTiles[i];
    const key = item.spec.key;
    const img = kf.imgs[key];
    if (img && kf.ready[key] && img.naturalWidth > 0) {
      item.ctx.drawImage(img, 0, 0, item.canvas.width, item.canvas.height);
      drewAny = true;
    }
  }
  if (state.viewMode === "2d" && els.stage2d) {
    const stageSrc = (kf.views && (kf.views.left || kf.views.right || kf.views.wrist)) || "";
    if (stageSrc && els.stage2d.src !== stageSrc) {
      els.stage2d.src = stageSrc;
      drewAny = true;
    }
  }
  if (drewAny) {
    state.lastPaintedKeyframe = kf;
  }
}

function paintCameraTilesForTime(tSec, force) {
  const kfs = (state.activeRun && state.activeRun.cameraKeyframes) || [];
  if (!kfs.length) {
    if (state.initCamKeyframe) paintCameraKeyframe(state.initCamKeyframe, Boolean(force));
    return;
  }
  let chosen = kfs[0];
  for (let i = 0; i < kfs.length; i++) {
    if (kfs[i].time <= tSec + 1e-3) {
      chosen = kfs[i];
    } else {
      break;
    }
  }
  paintCameraKeyframe(chosen, Boolean(force));
}

/* ---- ZeroGPU iframe header handshake + Gradio queued SSE client ---- */
async function getZeroGpuHeaders() {
  const origin = typeof window.__hfZeroGpuOrigin === "function"
    ? window.__hfZeroGpuOrigin(window.location.hostname)
    : null;
  if (!origin || window.parent === window || !window.supports_zerogpu_headers) {
    return {};
  }
  return await new Promise((resolve) => {
    let settled = false;
    const done = (val) => {
      if (settled) return;
      settled = true;
      resolve(val && typeof val === "object" ? val : {});
    };
    const timer = window.setTimeout(() => done({}), 1500);
    try {
      const ch = new MessageChannel();
      ch.port1.onmessage = (ev) => {
        window.clearTimeout(timer);
        try { ch.port1.close(); } catch (_e) {}
        done(ev.data);
      };
      window.parent.postMessage("zerogpu-headers", origin, [ch.port2]);
    } catch (_e) {
      window.clearTimeout(timer);
      done({});
    }
  });
}

function parseSseError(dataStr) {
  if (!dataStr || dataStr === "null") return "Server reported an error while running the rollout.";
  try {
    const parsed = JSON.parse(dataStr);
    if (typeof parsed === "string" && parsed.trim()) return parsed.trim();
    if (parsed && typeof parsed === "object") {
      if (typeof parsed.message === "string" && parsed.message.trim()) return parsed.message.trim();
      if (typeof parsed.error === "string" && parsed.error.trim()) return parsed.error.trim();
      if (typeof parsed.title === "string" && parsed.title.trim()) return parsed.title.trim();
    }
  } catch (_e) {}
  return String(dataStr).slice(0, 280);
}

async function streamLiveEpisode(params, onEvent, signal) {
  const zgHeaders = await getZeroGpuHeaders();
  const postHeaders = Object.assign({ "Content-Type": "application/json" }, zgHeaders);

  const postResp = await fetch(signUrl("gradio_api/call/run_episode"), {
    method: "POST",
    headers: postHeaders,
    body: JSON.stringify({
      data: [
        params.prompt,
        params.maxSteps,
        params.stepsPerChunk,
        params.stopOnSuccess,
        params.seed,
        params.runId,
        Boolean(params.streamSubchunkViews),
        params.sceneId || "",
      ],
    }),
    signal,
  });

  if (!postResp.ok) {
    let detail = "";
    try {
      const errBody = await postResp.json();
      detail = errBody && (errBody.detail || errBody.error) ? ": " + (errBody.detail || errBody.error) : "";
    } catch (_e) {}
    if (postResp.status === 503) {
      throw new Error("Queue is currently busy (HTTP 503). Please try again in a moment.");
    }
    throw new Error("Failed to start rollout (HTTP " + postResp.status + detail + ")");
  }

  const postJson = await postResp.json();
  const eventId = postJson && postJson.event_id;
  if (!eventId) {
    throw new Error("Gradio server did not return an event_id.");
  }

  const sseResp = await fetch(
    signUrl("gradio_api/call/run_episode/" + encodeURIComponent(eventId)),
    {
      method: "GET",
      headers: { Accept: "text/event-stream" },
      signal,
    }
  );
  if (!sseResp.ok || !sseResp.body) {
    throw new Error("Failed to open rollout stream (HTTP " + sseResp.status + ")");
  }

  const reader = sseResp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "";
  let lastSeq = -1;

  async function processFrame(frameText) {
    let evName = "message";
    const dataLines = [];
    const lines = frameText.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (!line || line[0] === ":") continue;
      if (line.indexOf("event:") === 0) {
        evName = line.slice(6).trim();
      } else if (line.indexOf("data:") === 0) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (!dataLines.length) return;
    const dataStr = dataLines.join("\n");

    if (evName === "heartbeat") return;
    if (evName === "error") {
      throw new Error(parseSseError(dataStr));
    }
    if (evName === "generating" || evName === "complete" || evName === "message") {
      if (!dataStr || dataStr === "null") return;
      let parsed;
      try {
        parsed = JSON.parse(dataStr);
      } catch (_e) {
        return;
      }
      const payload = Array.isArray(parsed) ? parsed[0] : parsed;
      if (!payload || typeof payload !== "object") return;
      if (typeof payload.seq === "number") {
        if (payload.seq <= lastSeq) return;
        lastSeq = payload.seq;
      }
      await onEvent(payload);
    }
  }

  while (true) {
    const { done, value } = await reader.read();
    if (value) {
      buf += decoder.decode(value, { stream: !done });
    } else if (done) {
      buf += decoder.decode();
    }

    let sepIdx;
    while ((sepIdx = buf.search(/\r?\n\r?\n/)) !== -1) {
      const sepMatch = buf.slice(sepIdx).match(/^\r?\n\r?\n/);
      const frame = buf.slice(0, sepIdx);
      buf = buf.slice(sepIdx + (sepMatch ? sepMatch[0].length : 2));
      if (frame.trim()) {
        await processFrame(frame);
      }
    }

    if (done) {
      if (buf.trim()) {
        await processFrame(buf);
      }
      break;
    }
  }
}

/* ---- Stage, timeline, and playback controls ---- */
function applyStageDisplay() {
  const is3D = state.viewMode === "3d";
  els.stage.classList.toggle("mode-3d", is3D);
  els.stage.classList.toggle("mode-2d", !is3D);
  els.stage3d.hidden = !is3D;
  if (els.stage2d) els.stage2d.hidden = is3D;
  els.resetCamBtn.hidden = !is3D;

  els.cams.classList.toggle("off", !state.display.cams);
  els.barCamsBtn.classList.toggle("on", state.display.cams);
  els.barCamsBtn.setAttribute("aria-pressed", String(state.display.cams));

  const showHint = is3D && state.sceneReady && !state.orbitInteracted;
  els.orbitHint.hidden = !showHint;
}

function hasPlayableFrames() {
  return Boolean(state.activeRun && state.activeRun.numFrames > 1);
}

function isAtEnd() {
  const tl = state.timeline;
  return Boolean(
    !state.live.running &&
    (tl.ended || (tl.duration > 0 && tl.time >= tl.duration - 1e-3))
  );
}

function updatePlayButton() {
  const playable = hasPlayableFrames();
  els.playBtn.disabled = !playable;
  els.replayBtn.disabled = !playable;
  els.scrub.disabled = !playable;

  const playing = state.timeline.playing;
  const ended = !playing && isAtEnd();
  const label = playing ? "Pause" : (ended ? "Replay" : "Play");
  const icon = playing ? "pause" : (ended ? "reset" : "play");
  clearChildren(els.playBtn);
  els.playBtn.appendChild(makeIcon(icon));
  els.playBtn.appendChild(h("span", { class: "play-lbl", text: label }));
  els.playBtn.setAttribute("aria-label", label);
}

function updateRunButton() {
  if (!state.sceneReady) {
    els.runBtn.disabled = true;
    els.runBtn.classList.remove("stopping");
    els.runBtn.textContent = "Run";
    return;
  }
  if (state.live.running) {
    els.runBtn.disabled = state.live.stopping;
    els.runBtn.classList.add("stopping");
    els.runBtn.textContent = state.live.stopping ? "Stopping…" : "Stop";
  } else {
    els.runBtn.disabled = false;
    els.runBtn.classList.remove("stopping");
    els.runBtn.textContent = "Run";
  }
}

function setTimelineTime(targetSec) {
  const dur = state.timeline.duration;
  const clamped = dur > 0 ? Math.max(0, Math.min(dur, targetSec)) : 0;
  state.timeline.time = clamped;
  state.timeline.ended = !state.live.running && dur > 0 && clamped >= dur - 1e-4;
  if (viewer3d) viewer3d.setTime(clamped);
  paintCameraTilesForTime(clamped, false);
  updateRunProgress();
}

function startPlayback() {
  if (!hasPlayableFrames()) return;
  if (!state.live.running && isAtEnd()) {
    state.timeline.time = 0;
    state.timeline.ended = false;
    if (viewer3d) viewer3d.setTime(0);
    paintCameraTilesForTime(0, true);
  }
  state.timeline.playing = true;
  state.timeline.lastFrameMs = performance.now();
  updatePlayButton();
}

function pausePlayback() {
  state.timeline.playing = false;
  updatePlayButton();
}

function togglePlay() {
  if (!hasPlayableFrames()) return;
  if (state.timeline.playing) pausePlayback();
  else startPlayback();
}

function replayActiveRun() {
  if (!hasPlayableFrames()) return;
  setTimelineTime(0);
  startPlayback();
}

function reset3DCamera() {
  if (viewer3d) {
    viewer3d.resetCamera();
    announce("Reset 3D camera.");
  }
}

function updateRunProgress() {
  const tl = state.timeline;
  const run = state.activeRun;
  const maxDur = run ? (run.maxSteps * run.dt) : 0;
  const denom = state.live.running && maxDur > tl.duration ? maxDur : tl.duration;
  const playRatio = denom > 0 ? Math.max(0, Math.min(1, tl.time / denom)) : 0;
  const bufRatio = denom > 0 ? Math.max(0, Math.min(1, tl.duration / denom)) : 0;

  if (!state.scrubbing) {
    const scrubRatio = tl.duration > 0 ? Math.max(0, Math.min(1, tl.time / tl.duration)) : 0;
    els.scrub.value = String(Math.round((state.live.running ? playRatio : scrubRatio) * 1000));
  }
  if (els.scrubBuffered) {
    els.scrubBuffered.style.width = (bufRatio * 100).toFixed(2) + "%";
  }
  if (els.scrubFill) {
    els.scrubFill.style.width = (playRatio * 100).toFixed(2) + "%";
  }

  if (state.live.running && !state.live.stopping) {
    els.timeReadout.textContent = fmtTime(tl.time) + " / " + fmtTime(tl.duration) + " · P" + Math.max(1, state.live.prediction);
  } else {
    els.timeReadout.textContent = fmtTime(tl.time) + " / " + fmtTime(tl.duration);
  }
}

function renderMetaLine() {
  const info = state.sceneInfo;
  const sceneTitle = info && info.scene && info.scene.title ? info.scene.title : "";
  const roomLabel = info && info.scene_3d && info.scene_3d.scene_label
    ? info.scene_3d.scene_label
    : "Kitchen (House 100)";
  const sceneLabel = sceneTitle ? sceneTitle + " · " + roomLabel : roomLabel;
  els.activeScene.textContent = sceneLabel;

  const run = state.activeRun;
  const promptText = run
    ? run.prompt
    : ((els.input.value || "").trim() || (info ? info.default_prompt : "Ready"));
  els.activePrompt.textContent = promptText;
  els.activePrompt.title = sceneLabel + " — " + promptText;

  clearChildren(els.activeStatus);
  const lv = state.live;
  if (lv.running) {
    const statusText = lv.stopping
      ? "Stopping…"
      : lv.phase === "queued"
      ? "Queued…"
      : lv.phase === "predicting"
      ? "Prediction " + Math.max(1, lv.prediction) + " · Policy"
      : "Prediction " + Math.max(1, lv.prediction) + " · " + lv.stepsDone + " / " + lv.maxSteps + " steps";
    els.activeStatus.appendChild(h("span", { class: "dot live", "aria-hidden": "true" }));
    els.activeStatus.appendChild(h("span", { class: "res-label live", text: statusText }));
  } else if (lv.error) {
    els.activeStatus.appendChild(h("span", { class: "dot fail", "aria-hidden": "true" }));
    els.activeStatus.appendChild(h("span", { class: "res-label fail", text: "Error" }));
  } else if (run && run.metrics) {
    const ok = Boolean(run.success);
    const label = ok
      ? "Success · step " + run.metrics.steps_done
      : run.stopped
      ? "Stopped · step " + run.metrics.steps_done
      : "Finished · " + run.metrics.steps_done + " steps";
    els.activeStatus.appendChild(h("span", { class: "dot " + (ok ? "ok" : "warn"), "aria-hidden": "true" }));
    els.activeStatus.appendChild(h("span", { class: "res-label " + (ok ? "ok" : "warn"), text: label }));
  } else {
    els.activeStatus.appendChild(h("span", { class: "dot", "aria-hidden": "true" }));
    els.activeStatus.appendChild(h("span", { class: "res-label", text: state.sceneReady ? "Ready" : "Loading" }));
  }
}

/* ---- Reset active scene view & timeline to initial step-0 state ---- */
function resetSceneToInitialState() {
  const info = state.sceneInfo;
  const fps = (info && info.simulator && info.simulator.fps) || 15.152;
  state.activeRun = null;
  state.timeline.time = 0;
  state.timeline.duration = 0;
  state.timeline.playing = false;
  state.timeline.ended = false;
  state.timeline.lastFrameMs = performance.now();
  state.lastPaintedKeyframe = null;

  if (viewer3d && state.initPosesF32) {
    viewer3d.resetDynamicTrack(state.initPosesF32, fps);
  }
  if (state.initCamKeyframe) {
    paintCameraKeyframe(state.initCamKeyframe, true);
  }
  els.scrub.value = "0";
  updatePlayButton();
  updateRunProgress();
}

/* ---- Live rollout execution ---- */
async function startLiveRollout(promptOverride) {
  if (!state.sceneReady || state.live.running || state.switchingScene) return;
  const info = state.sceneInfo;
  const sceneId = state.currentSceneId || (info && info.scene_id) || "pick_and_place_ep003";
  const sceneTitle = (info && info.scene && info.scene.title) || sceneId;
  const prompt = ((typeof promptOverride === "string" ? promptOverride : els.input.value) || "").trim()
    || (info ? info.default_prompt : "pick up the potato and place it on the bowl.");

  els.input.value = prompt;
  els.inputClear.hidden = prompt.length === 0;

  const runId = makeRunId();
  const abortController = new AbortController();
  const fps = (info && info.simulator && info.simulator.fps) || 15.152;
  const dt = 1.0 / fps;

  state.live = {
    running: true,
    stopping: false,
    runId,
    phase: "queued",
    prediction: 0,
    stepsDone: 0,
    maxSteps: state.rollout.maxSteps,
    lastPredMs: null,
    success: false,
    stopped: false,
    error: null,
    abortController,
  };

  const runRecord = {
    id: runId,
    sceneId,
    sceneTitle,
    prompt,
    seed: state.rollout.seed,
    maxSteps: state.rollout.maxSteps,
    stepsPerChunk: state.rollout.stepsPerChunk,
    fps,
    dt,
    numFrames: 1,
    duration: 0,
    cameraKeyframes: state.initCamKeyframe ? [state.initCamKeyframe] : [],
    metrics: null,
    success: false,
    stopped: false,
  };
  state.activeRun = runRecord;
  state.timeline.time = 0;
  state.timeline.duration = 0;
  state.timeline.playing = false;
  state.timeline.ended = false;
  state.lastPaintedKeyframe = null;

  if (viewer3d && state.initPosesF32) {
    viewer3d.resetDynamicTrack(state.initPosesF32, fps);
  }
  paintCameraTilesForTime(0, true);
  setStageNotice(null);
  updateRunButton();
  updatePlayButton();
  renderMetaLine();
  renderScenePanel();
  renderSettings();
  announce("Starting live rollout: " + prompt);

  try {
    await streamLiveEpisode(
      {
        sceneId,
        prompt,
        maxSteps: state.rollout.maxSteps,
        stepsPerChunk: state.rollout.stepsPerChunk,
        stopOnSuccess: state.rollout.stopOnSuccess,
        seed: state.rollout.seed,
        runId,
        streamSubchunkViews: state.viewMode === "2d",
      },
      async (ev) => {
        if (state.live.runId !== runId) return;
        if (state.live.stopping && ev.type !== "done") return;

        if (ev.type === "started") {
          runRecord.fps = Number(ev.fps) || fps;
          runRecord.dt = Number(ev.dt_s) || (1.0 / runRecord.fps);
          if (ev.init_poses_b64 && viewer3d) {
            const initF32 = await decodePosesChunkBase64(ev.init_poses_b64, ev.poses_fmt);
            viewer3d.resetDynamicTrack(initF32, runRecord.fps);
          }
          if (ev.views) {
            const kf0 = makeCameraKeyframe(0, runRecord.dt, ev.views);
            runRecord.cameraKeyframes = [kf0];
            paintCameraKeyframe(kf0, true);
          }
          state.live.phase = "predicting";
          renderMetaLine();
          return;
        }

        if (ev.type === "predicting") {
          state.live.phase = "predicting";
          state.live.prediction = Number(ev.prediction) || (state.live.prediction + 1);
          renderMetaLine();
          updateRunProgress();
          return;
        }

        if (ev.type === "poses") {
          state.live.phase = "stepping";
          state.live.prediction = Number(ev.prediction) || state.live.prediction;
          state.live.stepsDone = Number(ev.steps_done) || state.live.stepsDone;
          if (typeof ev.pred_ms === "number") {
            state.live.lastPredMs = ev.pred_ms;
          }
          if (ev.success_info && ev.success_info.success) {
            state.live.success = true;
            runRecord.success = true;
          }
          if (ev.poses_b64 && viewer3d) {
            const chunkF32 = await decodePosesChunkBase64(ev.poses_b64, ev.poses_fmt);
            const res = viewer3d.appendPoseChunk(
              Number(ev.start_step) || 1,
              Number(ev.num_steps) || 0,
              chunkF32
            );
            runRecord.numFrames = res.numFrames;
            runRecord.duration = res.duration;
            state.timeline.duration = res.duration;
          } else {
            const stepsNow = Number(ev.steps_done) || ((Number(ev.start_step) || 1) + (Number(ev.num_steps) || 0) - 1);
            runRecord.numFrames = Math.max(runRecord.numFrames, stepsNow + 1);
            runRecord.duration = Math.max(0, (runRecord.numFrames - 1) / runRecord.fps);
            state.timeline.duration = runRecord.duration;
          }
          if (!state.timeline.playing && runRecord.numFrames > 1) {
            state.timeline.playing = true;
            state.timeline.ended = false;
            state.timeline.lastFrameMs = performance.now();
          }
          updatePlayButton();
          updateRunProgress();
          renderMetaLine();
          return;
        }

        if (ev.type === "cameras") {
          if (ev.views) {
            const kf = makeCameraKeyframe(Number(ev.step) || state.live.stepsDone, runRecord.dt, ev.views);
            runRecord.cameraKeyframes.push(kf);
            paintCameraTilesForTime(state.timeline.time, false);
          }
          return;
        }

        if (ev.type === "done") {
          const wasStopped = Boolean(ev.stopped) || state.live.stopping;
          state.live.running = false;
          state.live.stopping = false;
          if (wasStopped) {
            if (ev.init_poses_b64 && viewer3d) {
              state.initPosesF32 = await decodePosesChunkBase64(ev.init_poses_b64, ev.poses_fmt);
            }
            if (ev.views) {
              state.initCamKeyframe = makeCameraKeyframe(0, runRecord.dt, ev.views);
            }
            state.live.phase = "ready";
            state.live.prediction = 0;
            state.live.stepsDone = 0;
            state.live.success = false;
            state.live.stopped = false;
            state.live.error = null;
            resetSceneToInitialState();
            updateRunButton();
            renderMetaLine();
            renderScenePanel();
            renderSettings();
            announce("Rollout stopped and scene reset.");
            return;
          }
          state.live.phase = "done";
          state.live.stepsDone = Number(ev.steps_done) || state.live.stepsDone;
          state.live.success = Boolean(ev.success);
          state.live.stopped = false;
          runRecord.success = Boolean(ev.success);
          runRecord.stopped = false;
          runRecord.metrics = ev.metrics || null;
          updateRunButton();
          updatePlayButton();
          renderMetaLine();
          renderScenePanel();
          renderSettings();
          announce(
            runRecord.success
              ? "Rollout succeeded at step " + runRecord.metrics.steps_done + "."
              : "Rollout finished after " + state.live.stepsDone + " steps."
          );
        }
      },
      abortController.signal
    );

    // If stream ended without an explicit "done" event (e.g. abrupt close)
    if (state.live.running && state.live.runId === runId) {
      const wasStopping = state.live.stopping;
      state.live.running = false;
      state.live.stopping = false;
      if (wasStopping) {
        state.live.phase = "ready";
        state.live.prediction = 0;
        state.live.stepsDone = 0;
        state.live.success = false;
        state.live.stopped = false;
        resetSceneToInitialState();
      } else {
        state.live.phase = "done";
      }
      updateRunButton();
      updatePlayButton();
      renderMetaLine();
      renderScenePanel();
      renderSettings();
    }
  } catch (err) {
    if (state.live.runId !== runId) return;
    const isAbort = err && err.name === "AbortError";
    const wasStopping = state.live.stopping;
    state.live.running = false;
    state.live.stopping = false;
    if (isAbort || wasStopping) {
      state.live.phase = "ready";
      state.live.prediction = 0;
      state.live.stepsDone = 0;
      state.live.success = false;
      state.live.stopped = false;
      state.live.error = null;
      resetSceneToInitialState();
      announce("Rollout stopped and scene reset.");
    } else {
      const msg = err && err.message ? err.message : String(err);
      state.live.phase = "error";
      state.live.error = msg;
      setStageNotice(msg, true);
      console.error("[FLUX 3 Action Live]", err);
    }
    updateRunButton();
    updatePlayButton();
    renderMetaLine();
    renderScenePanel();
    renderSettings();
  }
}

function stopLiveRollout() {
  if (!state.live.running || state.live.stopping) return;
  state.live.stopping = true;
  const runId = state.live.runId;
  resetSceneToInitialState();
  updateRunButton();
  renderMetaLine();

  fetch(signUrl("api/cancel"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_id: runId }),
  }).catch(() => {});

  // If still queued (no poses yet), abort immediately so the UI unlocks right away; the server
  // remembers the cancel above and ends the queued job before any GPU work.
  if (state.live.phase === "queued" && state.live.abortController) {
    try { state.live.abortController.abort(); } catch (_e) {}
  }
}

/* ---- Scene selector panel (top right) ---- */
function toggleScenePanel(forceOpen) {
  if (!els.scenePanel || !els.sceneBtn) return;
  const open = typeof forceOpen === "boolean" ? forceOpen : els.scenePanel.hidden;
  if (open && !els.settingsPop.hidden) toggleSettings(false);
  els.scenePanel.hidden = !open;
  els.sceneBtn.classList.toggle("on", open);
  els.sceneBtn.setAttribute("aria-expanded", String(open));
  if (open) renderScenePanel();
}

function renderScenePanel() {
  if (!els.sceneBody || els.scenePanel.hidden) return;
  clearChildren(els.sceneBody);
  const scenes = state.catalog || [];
  if (!scenes.length) {
    els.sceneBody.appendChild(h("p", { class: "empty-note", text: "Loading scenes…" }));
    return;
  }

  const grid = h("div", { class: "swatches", role: "list" });
  const locked = state.live.running || state.switchingScene;

  scenes.forEach((sc) => {
    const isActive = sc.scene_id === state.currentSceneId;
    const card = h("button", {
      type: "button",
      class: "swatch" + (isActive ? " on" : ""),
      role: "listitem",
      disabled: locked,
      "aria-current": isActive ? "true" : null,
      title: sc.title + " — " + sc.default_prompt,
      onclick: () => {
        if (sc.scene_id === state.currentSceneId) {
          toggleScenePanel(false);
          return;
        }
        switchScene(sc.scene_id, { closePanel: true });
      },
    },
      h("img", {
        src: signUrl(sc.thumb_url),
        alt: sc.title + " (" + sc.scene_label + ")",
        loading: "lazy",
        decoding: "async",
      }),
      h("div", { class: "swatch-body" },
        h("span", { class: "swatch-task", text: sc.task_label || sc.task_type },
          sc.tag ? h("span", { class: "swatch-tag", text: sc.tag }) : null),
        h("b", { text: sc.title }),
        h("small", { text: sc.scene_label }),
        h("span", { class: "swatch-prompt", text: sc.default_prompt })
      )
    );
    grid.appendChild(card);
  });

  els.sceneBody.appendChild(grid);
  if (els.sceneFootNote) {
    els.sceneFootNote.textContent = locked
      ? (state.live.running ? "Stop rollout to switch scenes" : "Loading scene…")
      : scenes.length + " scenes · switching resets the robot";
  }
}

async function applySceneInfo(info, opts) {
  const options = opts || {};
  state.sceneInfo = info;
  state.currentSceneId = info.scene_id || (info.scene && info.scene.scene_id) || "pick_and_place_ep003";
  if (Array.isArray(info.catalog) && info.catalog.length) {
    state.catalog = info.catalog;
  }

  state.activeRun = null;
  state.live.error = null;
  state.live.phase = "ready";
  state.live.prediction = 0;
  state.live.stepsDone = 0;
  state.live.lastPredMs = null;
  state.live.success = false;
  state.live.stopped = false;
  state.timeline.time = 0;
  state.timeline.duration = 0;
  state.timeline.playing = false;
  state.timeline.ended = false;
  state.lastPaintedKeyframe = null;

  if (!options.preservePrompt) {
    els.input.value = info.default_prompt || "";
    els.inputClear.hidden = els.input.value.length === 0;
  }

  const dt = (info.simulator && info.simulator.policy_dt_ms ? info.simulator.policy_dt_ms / 1000 : 0.066);
  if (info.init_views) {
    state.initCamKeyframe = makeCameraKeyframe(0, dt, info.init_views);
    paintCameraKeyframe(state.initCamKeyframe, true);
  }

  if (viewer3d && state.viewMode === "3d") {
    const initPosesF32 = await decodePosesChunkBase64(info.init_poses_b64, info.poses_fmt);
    state.initPosesF32 = initPosesF32;
    await viewer3d.loadLiveScene(
      info.scene_3d.glb_url,
      info.scene_3d,
      initPosesF32,
      (msg) => setLoadingOverlay(true, "Loading " + ((info.scene && info.scene.title) || "scene"), msg)
    );
    viewer3d.setVisible(true);
  }
}

async function switchScene(sceneId, opts) {
  const options = opts || {};
  if (!sceneId || state.live.running || state.switchingScene) return false;
  if (sceneId === state.currentSceneId && !options.force) return true;

  const targetMeta = state.catalog.find((s) => s.scene_id === sceneId);
  const label = targetMeta ? targetMeta.title : sceneId;

  state.switchingScene = true;
  state.sceneReady = false;
  updateRunButton();
  updatePlayButton();
  renderScenePanel();
  setStageNotice(null);
  setLoadingOverlay(true, "Loading " + label, "Fetching scene state");

  try {
    const resp = await fetch(
      signUrl("api/scene-info?scene_id=" + encodeURIComponent(sceneId)),
      { cache: "no-cache" }
    );
    if (!resp.ok) {
      let detail = "";
      try {
        const errBody = await resp.json();
        detail = errBody && errBody.detail ? ": " + errBody.detail : "";
      } catch (_e) {}
      throw new Error("HTTP " + resp.status + detail);
    }
    const info = await resp.json();
    await applySceneInfo(info, options);
    state.sceneReady = true;
    setLoadingOverlay(false);
    applyStageDisplay();
    if (options.closePanel) toggleScenePanel(false);
    announce("Switched to scene: " + label);
    return true;
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    setLoadingOverlay(false);
    state.sceneReady = Boolean(state.sceneInfo);
    setStageNotice("Could not switch scene (" + msg + ").", true);
    console.error("[FLUX 3 Action Live] Scene switch failed:", err);
    return false;
  } finally {
    state.switchingScene = false;
    updateRunButton();
    updatePlayButton();
    renderMetaLine();
    renderScenePanel();
    renderSettings();
  }
}

/* ---- Settings popover (BFL label-column grid) ---- */
function makeSection(label, ...children) {
  return h("section", { class: "set-section" },
    h("div", { class: "set-k", text: label }),
    h("div", { class: "set-v" }, children)
  );
}

function toggleSettings(forceOpen) {
  const open = typeof forceOpen === "boolean" ? forceOpen : els.settingsPop.hidden;
  if (open && els.scenePanel && !els.scenePanel.hidden) toggleScenePanel(false);
  els.settingsPop.hidden = !open;
  els.settingsBtn.classList.toggle("on", open);
  els.settingsBtn.setAttribute("aria-expanded", String(open));
  if (open) renderSettings();
}

function renderSettings() {
  if (els.settingsPop.hidden || !state.sceneInfo) return;
  const oldBody = els.settingsPop.querySelector(".set-body");
  const keepScroll = oldBody ? oldBody.scrollTop : 0;
  const d = state.display;
  const r = state.rollout;
  const info = state.sceneInfo;
  const m = state.activeRun && state.activeRun.metrics ? state.activeRun.metrics : null;

  const tog = (ic, label, on, onClick, tip) => h("button", {
    type: "button",
    class: "tog-btn" + (on ? " on" : ""),
    "aria-pressed": String(on),
    title: tip || label,
    onclick: () => { onClick(!on); renderSettings(); },
  }, makeIcon(ic), label);

  const displayBtns = [
    tog("cams", "Cameras", d.cams, (v) => { d.cams = v; applyStageDisplay(); }, "Toggle policy camera tiles"),
    tog("reset", "Loop", d.loop, (v) => { d.loop = v; }, "Loop playback after rollout finishes"),
    h("button", {
      type: "button",
      class: "tog-btn",
      title: "Reset 3D camera (R)",
      onclick: () => reset3DCamera(),
    }, makeIcon("camReset"), "Reset view"),
  ];
  const stopOnSuccessBtn = tog(
    "check",
    "Stop on success",
    r.stopOnSuccess,
    (v) => { if (!state.live.running) r.stopOnSuccess = v; },
    "End the run as soon as the simulator detects task success"
  );
  if (state.live.running) stopOnSuccessBtn.disabled = true;

  const themeSeg = h("div", { class: "seg-track", role: "group", "aria-label": "Theme" },
    [["dark", "Dark"], ["light", "Light"]].map((pair) => h("button", {
      type: "button",
      class: "seg-btn" + (state.theme === pair[0] ? " on" : ""),
      "aria-pressed": String(state.theme === pair[0]),
      text: pair[1],
      onclick: () => { setTheme(pair[0]); renderSettings(); },
    }))
  );

  const speedSeg = h("div", { class: "seg-track", role: "group", "aria-label": "Playback speed" },
    [0.5, 1, 1.5, 2].map((spd) => h("button", {
      type: "button",
      class: "seg-btn" + (state.speed === spd ? " on" : ""),
      "aria-pressed": String(state.speed === spd),
      text: spd + "×",
      onclick: () => {
        state.speed = spd;
        // Live playback is paced by the policy stream, so show the effect right away on a finished run.
        if (!state.live.running && hasPlayableFrames() && !state.timeline.playing) replayActiveRun();
        renderSettings();
      },
    }))
  );

  const maxStepsSeg = h("div", { class: "seg-track", role: "group", "aria-label": "Max policy steps" },
    [128, 256, 384, 512].map((n) => h("button", {
      type: "button",
      class: "seg-btn" + (r.maxSteps === n ? " on" : ""),
      "aria-pressed": String(r.maxSteps === n),
      disabled: state.live.running,
      text: String(n),
      onclick: () => { r.maxSteps = n; renderSettings(); },
    }))
  );

  const chunkSeg = h("div", { class: "seg-track", role: "group", "aria-label": "Steps per prediction" },
    [16, 32].map((c) => h("button", {
      type: "button",
      class: "seg-btn" + (r.stepsPerChunk === c ? " on" : ""),
      "aria-pressed": String(r.stepsPerChunk === c),
      disabled: state.live.running,
      text: c + " steps",
      onclick: () => { r.stepsPerChunk = c; renderSettings(); },
    }))
  );

  const seedRow = h("div", { class: "seed-row" },
    h("label", { for: "seed-input", text: "Seed" }),
    h("input", {
      id: "seed-input",
      type: "number",
      class: "seed-input",
      value: String(r.seed),
      min: "0",
      max: "999999",
      step: "1",
      disabled: state.live.running,
      onchange: (ev) => {
        const v = parseInt(ev.target.value, 10);
        r.seed = isFinite(v) && v >= 0 ? Math.min(999999, v) : 1;
        ev.target.value = String(r.seed);
      },
    }),
    h("button", {
      type: "button",
      class: "tog-btn seed-new",
      title: "Pick a new random seed",
      disabled: state.live.running,
      onclick: () => { r.seed = 1 + Math.floor(Math.random() * 99999); renderSettings(); },
    }, "New")
  );

  const infoItems = [
    h("dt", { text: "Scene" }), h("dd", { text: (info.scene ? info.scene.title + " · " : "") + info.scene_3d.scene_label }),
    h("dt", { text: "Task" }), h("dd", { text: (info.scene && (info.scene.task_label || info.scene.task_type)) || "Pick & Place" }),
    ...(info.scene && info.scene.tag ? [h("dt", { text: "Note" }), h("dd", { text: info.scene.tag })] : []),
    ...(info.scene && info.scene.credit ? [h("dt", { text: "Credit" }), h("dd", { text: info.scene.credit })] : []),
    h("dt", { text: "Policy" }), h("dd", { text: info.policy.repo + " (" + info.policy.variant + ")" }),
    h("dt", { text: "Simulator" }), h("dd", { text: "MuJoCo " + info.simulator.mujoco_version + " (" + info.simulator.fps + " Hz)" }),
  ];
  if (m) {
    const lastRun = state.activeRun;
    infoItems.unshift(
      h("dt", { text: "Outcome" }), h("dd", { text: m.success ? "Success" : (m.stopped ? "Stopped" : "Completed") }),
      h("dt", { text: "Steps" }), h("dd", { text: m.steps_done + " / " + m.max_steps }),
      h("dt", { text: "Predictions" }), h("dd", { text: m.policy_queries + " × " + m.steps_per_chunk + " steps" + (lastRun ? " · seed " + lastRun.seed : "") })
    );
  }
  const stopNote = r.stopOnSuccess
    ? "The run ends when the simulator detects success (e.g. close the drawer succeeds in ~30 steps), so Max steps only caps runs that don't succeed. Turn off Stop on success to always run to Max steps."
    : "The robot keeps acting after success until Max steps is reached.";

  const setBody = h("div", { class: "set-body" },
    makeSection("Display",
      h("div", { class: "tog-grid" }, displayBtns),
      themeSeg,
      h("p", { class: "set-note", text: "Drag to orbit, right-drag to pan, scroll to zoom, R to reset." })
    ),
    makeSection("Speed",
      speedSeg,
      h("p", { class: "set-note", text: "Live playback can't run ahead of the policy (ZeroGPU produces ~0.5 s of motion per second), so speeds above 1× show when you replay a finished run. Picking a speed after a run replays it." })
    ),
    makeSection("Rollout",
      h("div", { class: "tog-grid" }, [stopOnSuccessBtn]),
      h("span", { class: "set-sublbl", text: "Max steps (15 Hz)" }),
      maxStepsSeg,
      h("p", { class: "set-note", text: stopNote }),
      h("span", { class: "set-sublbl", text: "Chunk size" }),
      chunkSeg,
      h("p", { class: "set-note", text: "Steps executed per policy prediction. 16 replans twice as often (watch the P counter and camera tiles), so it reacts more but runs slower." }),
      seedRow,
      h("p", { class: "set-note", text: "The same seed replays the same rollout; a new seed samples different policy noise, so the motion and step count change slightly." })
    ),
    makeSection("Session", h("dl", { class: "kv" }, infoItems)),
    makeSection("About",
      h("p", { class: "set-note", text: "Live ZeroGPU rollout of FLUX 3 Action (7B, DROID gd-fp8r eager) controlling a simulated Franka FR3 arm and Robotiq 2F-85 gripper across MolmoSpaces THOR scenes and two workbench scenes built from robosuite (MIT), which are outside the policy's training data." }),
      h("p", { class: "set-note", text: "Policy predictions run on ZeroGPU; MuJoCo physics and 3-camera OSMesa rendering run on CPU in an isolated worker and stream live to the Three.js 3D viewer (or live 2D camera view without WebGL)." }),
      h("p", { class: "set-links" },
        h("a", { href: "https://github.com/black-forest-labs/flux-action", target: "_blank", rel: "noopener noreferrer", text: "flux-action (Apache-2.0)" }),
        " · ",
        h("a", { href: "https://huggingface.co/black-forest-labs/flux-3-action-droid", target: "_blank", rel: "noopener noreferrer", text: "DROID weights" }),
        " · ",
        h("a", { href: "https://github.com/allenai/molmospaces", target: "_blank", rel: "noopener noreferrer", text: "MolmoSpaces" }),
        " · ",
        h("a", { href: "https://github.com/ARISE-Initiative/robosuite", target: "_blank", rel: "noopener noreferrer", text: "robosuite (MIT)" }),
        " · ",
        h("a", { href: "https://github.com/amazon-far/Ora", target: "_blank", rel: "noopener noreferrer", text: "Layout adapted from Ora (Apache-2.0)" }),
        " · ",
        h("a", { href: "https://threejs.org/", target: "_blank", rel: "noopener noreferrer", text: "Three.js r170 (MIT)" })
      ),
      h("p", { class: "set-note", text: "Runs on Hugging Face ZeroGPU." })
    )
  );

  clearChildren(els.settingsPop);
  els.settingsPop.appendChild(h("div", { class: "panel-head" },
    h("span", { class: "panel-title", text: "Settings" }),
    h("button", { type: "button", class: "icon-btn xs", "aria-label": "Close settings", onclick: () => toggleSettings(false) }, makeIcon("close"))
  ));
  els.settingsPop.appendChild(setBody);
  setBody.scrollTop = keepScroll;
}

/* ---- Animation loop (smooth sim-rate pacing with live buffering) ---- */
function animLoop(nowMs) {
  const tl = state.timeline;
  if (state.sceneReady) {
    if (tl.playing) {
      const dt = tl.lastFrameMs > 0 ? Math.min(0.1, (nowMs - tl.lastFrameMs) / 1000) : 0;
      tl.time += dt * state.speed;
      if (tl.duration > 0 && tl.time >= tl.duration) {
        if (state.live.running) {
          // Hold smoothly at the frontier of the live buffer while waiting for the next chunk
          tl.time = tl.duration;
        } else if (state.display.loop) {
          tl.time = tl.time % tl.duration;
        } else {
          tl.time = tl.duration;
          tl.playing = false;
          tl.ended = true;
          updatePlayButton();
        }
      }
      if (viewer3d) viewer3d.setTime(tl.time);
      if (state.display.cams || state.viewMode === "2d") paintCameraTilesForTime(tl.time, false);
    }
    tl.lastFrameMs = nowMs;
    if (viewer3d) viewer3d.tick();
    updateRunProgress();
  } else {
    tl.lastFrameMs = nowMs;
  }
  window.requestAnimationFrame(animLoop);
}

/* ---- Events & keyboard shortcuts ---- */
function bindEvents() {
  if (els.sceneBtn) els.sceneBtn.addEventListener("click", () => toggleScenePanel());
  if (els.sceneClose) els.sceneClose.addEventListener("click", () => toggleScenePanel(false));
  els.settingsBtn.addEventListener("click", () => toggleSettings());
  if (els.stage2d) {
    els.stage2d.addEventListener("click", () => togglePlay());
  }

  els.barCamsBtn.addEventListener("click", () => {
    state.display.cams = !state.display.cams;
    applyStageDisplay();
    renderSettings();
  });
  els.resetCamBtn.addEventListener("click", reset3DCamera);

  els.playBtn.addEventListener("click", togglePlay);
  els.replayBtn.addEventListener("click", replayActiveRun);

  els.scrub.addEventListener("pointerdown", () => { state.scrubbing = true; });
  els.scrub.addEventListener("pointerup", () => { state.scrubbing = false; });
  els.scrub.addEventListener("change", () => {
    state.scrubbing = false;
    const dur = state.timeline.duration;
    if (dur > 0) setTimelineTime((Number(els.scrub.value) / 1000) * dur);
  });
  els.scrub.addEventListener("input", () => {
    const dur = state.timeline.duration;
    if (dur > 0) setTimelineTime((Number(els.scrub.value) / 1000) * dur);
  });

  els.composer.addEventListener("submit", (ev) => {
    ev.preventDefault();
    if (state.live.running) {
      stopLiveRollout();
    } else {
      startLiveRollout();
    }
  });

  els.input.addEventListener("input", () => {
    els.inputClear.hidden = els.input.value.length === 0;
  });

  els.inputClear.addEventListener("click", () => {
    els.input.value = "";
    els.inputClear.hidden = true;
    els.input.focus();
  });

  const isEventInside = (ev, el) => {
    if (!el) return false;
    if (typeof ev.composedPath === "function") {
      const path = ev.composedPath();
      if (path && path.indexOf(el) !== -1) return true;
    }
    return Boolean(ev.target && typeof el.contains === "function" && el.contains(ev.target));
  };

  document.addEventListener("pointerdown", (ev) => {
    if (!els.settingsPop.hidden && !isEventInside(ev, els.settingsPop) && !isEventInside(ev, els.settingsBtn)) {
      toggleSettings(false);
    }
    if (els.scenePanel && !els.scenePanel.hidden && !isEventInside(ev, els.scenePanel) && !isEventInside(ev, els.sceneBtn)) {
      toggleScenePanel(false);
    }
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (els.cams.classList.contains("big")) { els.cams.classList.remove("big"); return; }
      if (els.scenePanel && !els.scenePanel.hidden) { toggleScenePanel(false); return; }
      if (!els.settingsPop.hidden) { toggleSettings(false); return; }
    }
    const tag = ev.target && ev.target.tagName ? ev.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (ev.code === "Space" && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
      ev.preventDefault();
      togglePlay();
    } else if ((ev.key === "r" || ev.key === "R") && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
      ev.preventDefault();
      reset3DCamera();
    }
  });
}

function showLoadError(message) {
  setLoadingOverlay(false);
  els.loadError.hidden = false;
  els.loadErrorText.textContent = message;
}

function enterFallback2D(notice) {
  viewer3d = null;
  state.viewMode = "2d";
  state.fallbackNotice = notice;
  state.display.cams = true;
  setStageNotice(notice, false);
  if (state.initCamKeyframe) {
    paintCameraKeyframe(state.initCamKeyframe, true);
  }
}

async function boot() {
  window.__fluxAppBooted = true;
  setTheme("dark");
  hydrateIcons(document);
  buildCameraTiles();
  bindEvents();
  updatePlayButton();
  updateRunButton();

  try {
    setLoadingOverlay(true, "Loading live scene", "Fetching scene metadata");
    const resp = await fetch(signUrl("api/scene-info"), { cache: "no-cache" });
    if (!resp.ok) throw new Error("HTTP " + resp.status + " fetching api/scene-info");
    const info = await resp.json();
    state.sceneInfo = info;
    state.currentSceneId = info.scene_id || (info.scene && info.scene.scene_id) || "pick_and_place_ep003";
    state.catalog = Array.isArray(info.catalog) ? info.catalog : [];

    if (info.defaults) {
      state.rollout.maxSteps = Number(info.defaults.max_steps) || 256;
      state.rollout.stepsPerChunk = Number(info.defaults.steps_per_chunk) || 32;
      state.rollout.stopOnSuccess = Boolean(info.defaults.stop_on_success);
      state.rollout.seed = Number(info.defaults.seed) || 1;
    }

    els.input.value = info.default_prompt || "";
    els.inputClear.hidden = els.input.value.length === 0;

    const dt = (info.simulator && info.simulator.policy_dt_ms ? info.simulator.policy_dt_ms / 1000 : 0.066);
    if (info.init_views) {
      state.initCamKeyframe = makeCameraKeyframe(0, dt, info.init_views);
      paintCameraKeyframe(state.initCamKeyframe, true);
    }

    if (webglAvailable) {
      try {
        const initPosesF32 = await decodePosesChunkBase64(info.init_poses_b64, info.poses_fmt);
        state.initPosesF32 = initPosesF32;

        viewer3d = createViewer3D(els.stage3d, {
          theme: state.theme,
          onFirstInteract: () => {
            state.orbitInteracted = true;
            els.orbitHint.classList.add("faded");
            window.setTimeout(() => { els.orbitHint.hidden = true; }, 220);
          },
          onContextLost: () => {
            enterFallback2D("WebGL context lost — switched to live 2D camera stream (reload for interactive 3D).");
            applyStageDisplay();
          },
        });

        await viewer3d.loadLiveScene(
          info.scene_3d.glb_url,
          info.scene_3d,
          initPosesF32,
          (msg) => setLoadingOverlay(true, "Loading live scene", msg)
        );
        state.viewMode = "3d";
        viewer3d.setVisible(true);
      } catch (err3d) {
        console.warn("[FLUX 3 Action Live] 3D viewer unavailable, falling back to 2D cameras:", err3d);
        enterFallback2D("3D WebGL view unavailable in this browser — showing live 2D camera stream.");
      }
    } else {
      enterFallback2D("WebGL unavailable in this browser — showing live 2D camera stream (use a WebGL-enabled browser for interactive 3D).");
    }

    state.sceneReady = true;
    setLoadingOverlay(false);
    applyStageDisplay();
    updateRunButton();
    updatePlayButton();
    renderMetaLine();
    renderScenePanel();
    window.requestAnimationFrame(animLoop);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    showLoadError("Could not initialize live scene (" + msg + ").");
    console.error("[FLUX 3 Action Live] Boot failed:", err);
  }
}

boot();
