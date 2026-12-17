/*
  FLUX 3 Action — Static Recorded Simulation Viewer
  Interactive HUD logic, camera tiles, History drawer, Settings popover, and Scene/Task
  panel adapted from amazon-far/Ora (ora/playground/static/{app.js,icons.js}), pinned
  commit a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da, licensed under Apache-2.0.
  Upstream NOTICE: Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
  See LICENSE-ORA for full license text and statement of changes.

  3D MuJoCo scene playback uses locally bundled Three.js r170 (MIT; vendor/three/LICENSE-THREE)
  with one unified timeline keeping the 3D scene and the three policy camera tiles in sync.
*/

import { createViewer3D, isWebGLSupported } from "./viewer3d.js";

const SCRIPTED_LABEL = "Scripted test motion, not FLUX";

function signUrl(url) {
  return typeof globalThis !== "undefined" && typeof globalThis.__hfSignUrl === "function"
    ? globalThis.__hfSignUrl(url)
    : url;
}

/* Crisp 1.5px stroke icons (24-unit grid) for functional controls only */
const ICON_PATHS = {
  history: '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v4h4"/><path d="M12 7v5l3 2"/>',
  gear: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
  scene: '<rect x="3" y="4" width="18" height="16" rx="1"/><path d="M3 15l5-5 4 4 3-3 6 6"/><circle cx="15.5" cy="9" r="1.2"/>',
  cams: '<rect x="3" y="6" width="12" height="12" rx="1"/><path d="M15 10.5l6-3.5v10l-6-3.5"/>',
  view: '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>',
  camReset: '<circle cx="12" cy="12" r="3"/><path d="M3 12h3M18 12h3M12 3v3M12 18v3"/>',
  play: '<path d="M7 4.5v15l12.5-7.5z"/>',
  pause: '<path d="M6.5 5h3.5v14H6.5zM14 5h3.5v14H14z"/>',
  reset: '<path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4.5V9h4.5"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
  search: '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>',
  expand: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>'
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
  manifest: null,
  sceneId: null,
  episodeId: null,
  theme: "dark",
  display: {
    cams: true,
    fill: true,
    loop: false,
    prefer3d: true
  },
  speed: 1.0,
  mode: "video", // "3d" | "video"
  loading3d: false,
  orbitInteracted: false,
  fallbackReason: null,
  stageVideoEpisodeId: null,
  timeline: {
    time: 0,
    duration: 0,
    playing: false,
    ended: false,
    lastFrameMs: 0,
    lastVideoSeekMs: 0
  },
  scenePanel: {
    tab: "tasks",
    query: "",
    suite: null,
    outcome: "all",
    scopeAllScenes: true
  },
  filterQuery: "",
  filterHi: 0,
  unmatchedPrompt: null,
  watched: [],
  scrubbing: false,
  camTiles: [],
  episodeLoadSeq: 0
};

const els = {
  stage: document.getElementById("stage"),
  stage3d: document.getElementById("stage-3d"),
  stageVideo: document.getElementById("stage-video"),
  inputsVideo: document.getElementById("inputs-video"),
  viewLoading: document.getElementById("view-loading"),
  vlTitle: document.getElementById("vl-title"),
  vlDetail: document.getElementById("vl-detail"),
  orbitHint: document.getElementById("orbit-hint"),
  sideBtn: document.getElementById("side-btn"),
  side: document.getElementById("side"),
  sideClose: document.getElementById("side-close"),
  sideBody: document.getElementById("side-body"),
  settingsBtn: document.getElementById("settings-btn"),
  settingsPop: document.getElementById("settings-pop"),
  sceneBtn: document.getElementById("scene-btn"),
  scenePop: document.getElementById("scene-pop"),
  cams: document.getElementById("cams"),
  loadError: document.getElementById("load-error"),
  loadErrorText: document.getElementById("load-error-text"),
  matchTray: document.getElementById("match-tray"),
  activePrompt: document.getElementById("active-prompt"),
  activeScene: document.getElementById("active-scene"),
  activeResult: document.getElementById("active-result"),
  episodeNote: document.getElementById("episode-note"),
  composer: document.getElementById("composer"),
  input: document.getElementById("input"),
  inputClear: document.getElementById("input-clear"),
  barCamsBtn: document.getElementById("bar-cams-btn"),
  resetCamBtn: document.getElementById("reset-cam-btn"),
  scrubWrap: document.getElementById("scrub-wrap"),
  scrubFill: document.getElementById("scrub-fill"),
  scrub: document.getElementById("scrub"),
  timeReadout: document.getElementById("time-readout"),
  playBtn: document.getElementById("play-btn"),
  replayBtn: document.getElementById("replay-btn"),
  statusRate: document.getElementById("status-rate"),
  statusSelectionSep: document.getElementById("status-selection-sep"),
  statusSelection: document.getElementById("status-selection"),
  statusScriptedSep: document.getElementById("status-scripted-sep"),
  statusScripted: document.getElementById("status-scripted"),
  stageNotice: document.getElementById("stage-notice"),
  srStatus: document.getElementById("sr-status")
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
    if (els.vlTitle) els.vlTitle.textContent = title || "Loading scene";
    if (els.vlDetail) els.vlDetail.textContent = detail || "";
  }
}

const TASK_SET_ORDER = {
  pick_and_place: 0,
  pick: 1,
  open: 2,
  close: 3
};

function isFlux(ep) { return ep && ep.policy === "flux"; }
function fmtPct(rate) { return typeof rate === "number" && isFinite(rate) ? (rate * 100).toFixed(1) + "%" : "N/A"; }
function fmtTaskSet(ts) {
  const key = String(ts || "");
  if (key === "pick_and_place") return "Pick & place";
  const plain = key.replace(/_/g, " ").trim();
  return plain ? plain.charAt(0).toUpperCase() + plain.slice(1) : "";
}

function formatFluxRateSummary(stats) {
  if (!stats || !stats.flux_total) {
    return "No recorded FLUX 3 Action runs yet";
  }
  return (
    stats.flux_successes + " of " + stats.flux_total +
    " recorded FLUX 3 Action run" + (stats.flux_total === 1 ? "" : "s") + " completed"
  );
}

function getSceneLabel(sceneId) {
  const sc = getScene(sceneId);
  return sc && sc.label ? sc.label : String(sceneId || "");
}

function getRepeatRunLabel(ep) {
  if (!ep || !state.manifest || !Array.isArray(state.manifest.episodes)) return null;
  const same = state.manifest.episodes.filter(
    (other) => other.scene === ep.scene && other.prompt === ep.prompt
  );
  if (same.length <= 1) return null;
  const idx = same.findIndex((other) => other.episode_id === ep.episode_id);
  return idx >= 0 ? "Run " + (idx + 1) : null;
}

function formatRunLocation(ep) {
  const parts = [getSceneLabel(ep.scene)];
  const rep = getRepeatRunLabel(ep);
  if (rep) parts.push(rep);
  return parts.join(" · ");
}

function fmtTime(sec) {
  if (!isFinite(sec) || sec < 0) sec = 0;
  const s = Math.floor(sec);
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return m + ":" + (rem < 10 ? "0" : "") + rem;
}

function getScene(id) {
  const list = (state.manifest && state.manifest.scenes) || [];
  for (let i = 0; i < list.length; i++) if (list[i].id === id) return list[i];
  return null;
}

function getEpisode(id) {
  const list = (state.manifest && state.manifest.episodes) || [];
  for (let i = 0; i < list.length; i++) if (list[i].episode_id === id) return list[i];
  return null;
}

function episodesInScene(sceneId) {
  return ((state.manifest && state.manifest.episodes) || []).filter((e) => e.scene === sceneId);
}

function hasScene3DForEpisode(ep) {
  return Boolean(ep && ep.scene_3d && ep.scene_3d.glb && ep.scene_3d.meta && ep.scene_3d.poses);
}

function getActiveDuration() {
  const ep = getEpisode(state.episodeId);
  if (state.mode === "3d") {
    return state.timeline.duration > 0 ? state.timeline.duration : (ep ? ep.duration_s : 0);
  }
  const sv = els.stageVideo;
  if (isFinite(sv.duration) && sv.duration > 0) return sv.duration;
  return ep ? ep.duration_s : 0;
}

function getActiveTime() {
  if (state.mode === "3d") {
    return state.timeline.time;
  }
  const sv = els.stageVideo;
  return isFinite(sv.currentTime) ? sv.currentTime : 0;
}

function isActivelyPlaying() {
  if (state.mode === "3d") return state.timeline.playing;
  return !els.stageVideo.paused && !els.stageVideo.ended;
}

/* ---- Synced 3-camera crop tiles (auto-detects 1280x240 side-by-side vs stacked) ---- */
function buildCameraTiles() {
  clearChildren(els.cams);
  state.camTiles = [];

  const bar = h("div", { class: "cams-bar" },
    h("span", { class: "cams-bar-title", text: "Policy inputs · 3 cameras" }),
    h("button", {
      type: "button",
      class: "icon-btn xs",
      "aria-label": "Shrink camera tiles",
      onclick: (ev) => { ev.stopPropagation(); els.cams.classList.remove("big"); }
    }, makeIcon("close"))
  );
  els.cams.appendChild(bar);

  const row = h("div", { class: "cams-row" });

  // Supports both 1280x240 side-by-side [wrist, left, right] (aspect > 3)
  // and legacy stacked composite (wrist top 2/3, left + right bottom 1/3).
  const specs = [
    {
      key: "left",
      label: "Ext Left",
      shortLabel: "Left",
      crop: (w, h) => {
        if (w / Math.max(1, h) > 3.0) {
          const pw = Math.floor(w / 3);
          return [pw + 1, 0, Math.min(pw, w - pw - 1), h];
        }
        const th = Math.round(h * 2 / 3);
        const hw = Math.round(w / 2);
        return [0, th, hw, h - th];
      }
    },
    {
      key: "wrist",
      label: "Wrist",
      shortLabel: "Wrist",
      crop: (w, h) => {
        if (w / Math.max(1, h) > 3.0) {
          const pw = Math.floor(w / 3);
          return [0, 0, pw, h];
        }
        const th = Math.round(h * 2 / 3);
        return [0, 0, w, th];
      }
    },
    {
      key: "right",
      label: "Ext Right",
      shortLabel: "Right",
      crop: (w, h) => {
        if (w / Math.max(1, h) > 3.0) {
          const pw = Math.floor(w / 3);
          const x = Math.min(w - 1, 2 * pw + 2);
          return [x, 0, w - x, h];
        }
        const th = Math.round(h * 2 / 3);
        const hw = Math.round(w / 2);
        return [hw, th, w - hw, h - th];
      }
    }
  ];

  specs.forEach((spec) => {
    const canvas = h("canvas", { width: "320", height: "180" });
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
      }
    }, canvas, tag);
    row.appendChild(tile);
    state.camTiles.push({ spec, tile, canvas, ctx: canvas.getContext("2d") });
  });

  els.cams.appendChild(row);
}

function toggleBigCams() {
  els.cams.classList.toggle("big");
}

function paintCameraTiles() {
  const iv = els.inputsVideo;
  if (!iv || iv.readyState < 2 || !iv.videoWidth || !iv.videoHeight) return;
  const vw = iv.videoWidth;
  const vh = iv.videoHeight;
  for (let i = 0; i < state.camTiles.length; i++) {
    const item = state.camTiles[i];
    const rect = item.spec.crop(vw, vh);
    item.ctx.drawImage(iv, rect[0], rect[1], rect[2], rect[3], 0, 0, item.canvas.width, item.canvas.height);
  }
}

function mapTimelineToVideoTime(targetTime, duration, videoEl) {
  if (!videoEl || !isFinite(videoEl.duration) || videoEl.duration <= 0) return Math.max(0, targetTime);
  const ratio = duration > 0 ? Math.max(0, Math.min(1, targetTime / duration)) : 0;
  return Math.min(ratio * videoEl.duration, Math.max(0, videoEl.duration - 0.02));
}

function syncInputsVideo(forceSeek) {
  const iv = els.inputsVideo;
  if (!iv || !iv.src) return;

  if (iv.playbackRate !== state.speed) iv.playbackRate = state.speed;
  const playing = isActivelyPlaying();
  const dur = getActiveDuration();
  const cur = getActiveTime();

  if (iv.readyState >= 1) {
    const target = mapTimelineToVideoTime(cur, dur, iv);
    const drift = Math.abs((iv.currentTime || 0) - target);
    const nowMs = performance.now();
    const shouldSeek = forceSeek || (playing ? drift > 0.1 : (drift > 0.03 && nowMs - state.timeline.lastVideoSeekMs > 45));
    if (shouldSeek) {
      try {
        iv.currentTime = target;
        state.timeline.lastVideoSeekMs = nowMs;
      } catch (_err) {}
    }
  }

  if (playing && iv.paused) {
    const p = iv.play();
    if (p && typeof p.catch === "function") p.catch(() => {});
  } else if (!playing && !iv.paused) {
    iv.pause();
  }
}

function setTimelineTime(targetSec, forceVideoSeek) {
  const dur = getActiveDuration();
  const clamped = dur > 0 ? Math.max(0, Math.min(dur, targetSec)) : 0;

  if (state.mode === "3d") {
    state.timeline.time = clamped;
    state.timeline.ended = dur > 0 && clamped >= dur - 1e-4;
    if (viewer3d) viewer3d.setTime(clamped);
    syncInputsVideo(Boolean(forceVideoSeek));
    paintCameraTiles();
  } else if (state.mode === "video") {
    const sv = els.stageVideo;
    if (isFinite(sv.duration) && sv.duration > 0) {
      sv.currentTime = Math.min(clamped, sv.duration);
    }
    syncInputsVideo(true);
    paintCameraTiles();
  }
  updateRunProgress();
}

function animLoop(nowMs) {
  const tl = state.timeline;
  if (state.mode === "3d") {
    if (tl.playing && !state.loading3d) {
      const dt = tl.lastFrameMs > 0 ? Math.min(0.1, (nowMs - tl.lastFrameMs) / 1000) : 0;
      tl.time += dt * state.speed;
      if (tl.duration > 0 && tl.time >= tl.duration) {
        if (state.display.loop) {
          tl.time = tl.time % tl.duration;
          syncInputsVideo(true);
        } else {
          tl.time = tl.duration;
          tl.playing = false;
          tl.ended = true;
          syncInputsVideo(true);
          updatePlayButton();
        }
      }
      if (viewer3d) viewer3d.setTime(tl.time);
    }
    tl.lastFrameMs = nowMs;
    if (viewer3d) viewer3d.tick();
  } else {
    tl.lastFrameMs = nowMs;
  }

  if (state.display.cams) {
    syncInputsVideo(false);
    paintCameraTiles();
  }
  updateRunProgress();
  window.requestAnimationFrame(animLoop);
}

/* ---- Quiet single-line episode & honesty metadata below the bar ---- */
function renderMetaLine() {
  const manifest = state.manifest;
  const stats = manifest.stats;
  const ep = getEpisode(state.episodeId);

  if (ep) {
    const loc = formatRunLocation(ep);
    els.activePrompt.textContent = ep.prompt;
    els.activePrompt.title = loc + " — " + ep.prompt;
    if (els.activeScene) {
      els.activeScene.textContent = loc;
    }

    clearChildren(els.activeResult);
    els.activeResult.appendChild(h("span", { class: "dot " + (ep.success ? "ok" : "fail"), "aria-hidden": "true" }));
    els.activeResult.appendChild(h("span", {
      class: "res-label " + (ep.success ? "ok" : "fail"),
      text: ep.success ? "Completed" : "Did not complete"
    }));
  }

  els.statusRate.textContent = formatFluxRateSummary(stats);

  if (stats.is_selection) {
    els.statusSelectionSep.hidden = false;
    els.statusSelection.hidden = false;
    els.statusSelection.textContent =
      "Showing " + stats.displayed_episodes + " of " + stats.total_recorded_episodes + " recorded";
  } else {
    els.statusSelectionSep.hidden = true;
    els.statusSelection.hidden = true;
  }

  const showScripted = (ep && !isFlux(ep)) || manifest.contains_scripted;
  els.statusScriptedSep.hidden = !showScripted;
  els.statusScripted.hidden = !showScripted;

  if (els.episodeNote) {
    const noteText = ep && typeof ep.note === "string" && ep.note.trim() ? ep.note.trim() : null;
    if (noteText) {
      clearChildren(els.episodeNote);
      els.episodeNote.appendChild(h("span", { class: "dot warn", "aria-hidden": "true" }));
      els.episodeNote.appendChild(h("span", { text: noteText }));
      els.episodeNote.hidden = false;
    } else {
      els.episodeNote.hidden = true;
      clearChildren(els.episodeNote);
    }
  }

  renderStageNotice();
}

function renderStageNotice() {
  if (!els.stageNotice) return;
  const reason = state.mode === "video" && state.fallbackReason ? state.fallbackReason : null;
  if (!reason) {
    els.stageNotice.hidden = true;
    clearChildren(els.stageNotice);
    return;
  }
  clearChildren(els.stageNotice);
  els.stageNotice.appendChild(h("span", { class: "dot warn", "aria-hidden": "true" }));
  els.stageNotice.appendChild(h("span", { text: reason }));
  els.stageNotice.hidden = false;
}

function ensureStageVideoLoaded(ep) {
  if (!ep || state.stageVideoEpisodeId === ep.episode_id) return;
  state.stageVideoEpisodeId = ep.episode_id;
  els.stageVideo.loop = state.display.loop;
  els.stageVideo.playbackRate = state.speed;
  els.stageVideo.poster = signUrl(ep.poster);
  els.stageVideo.src = signUrl(ep.video);
  els.stageVideo.load();
}

/* ---- Stage mode coordination (3D primary, video.mp4 fallback) ---- */
function applyStageMode() {
  const ep = getEpisode(state.episodeId);
  const can3d = hasScene3DForEpisode(ep) && webglAvailable;

  if (can3d && state.display.prefer3d && !state.fallbackReason) {
    state.mode = "3d";
  } else {
    state.mode = "video";
  }

  els.stage.classList.toggle("fill-stage", state.display.fill);
  els.stage.classList.toggle("mode-3d", state.mode === "3d");
  els.stage.classList.toggle("loading-3d", state.loading3d);

  els.cams.classList.toggle("off", !state.display.cams);
  els.barCamsBtn.classList.toggle("on", state.display.cams);
  els.barCamsBtn.setAttribute("aria-pressed", String(state.display.cams));

  els.resetCamBtn.hidden = state.mode !== "3d";

  const showHint = state.mode === "3d" && !state.loading3d && !state.orbitInteracted;
  els.orbitHint.hidden = !showHint;

  if (state.mode === "3d") {
    els.stageVideo.pause();
    els.stageVideo.hidden = true;
    els.stage3d.hidden = false;
    if (viewer3d) viewer3d.setVisible(!state.loading3d);
    els.scrubWrap.hidden = false;
  } else {
    state.timeline.playing = false;
    els.stage3d.hidden = true;
    if (viewer3d) viewer3d.setVisible(false);
    ensureStageVideoLoaded(ep);
    els.stageVideo.hidden = false;
    els.scrubWrap.hidden = false;
  }

  renderStageNotice();
  updatePlayButton();
}

function isAtEnd() {
  if (state.mode === "3d") {
    return Boolean(
      state.timeline.ended ||
      (state.timeline.duration > 0 && state.timeline.time >= state.timeline.duration - 1e-3)
    );
  }
  if (state.mode === "video") {
    return Boolean(els.stageVideo.ended);
  }
  return false;
}

function updatePlayButton() {
  const playing = isActivelyPlaying();
  const ended = !playing && isAtEnd();
  const label = playing ? "Pause" : (ended ? "Replay" : "Play");
  const icon = playing ? "pause" : (ended ? "reset" : "play");
  clearChildren(els.playBtn);
  els.playBtn.appendChild(makeIcon(icon));
  els.playBtn.appendChild(h("span", { class: "play-lbl", text: label }));
  els.playBtn.setAttribute("aria-label", label);
}

function startPlayback() {
  if (state.mode === "3d") {
    if (state.loading3d) return;
    if (state.timeline.ended || (state.timeline.duration > 0 && state.timeline.time >= state.timeline.duration - 1e-3)) {
      state.timeline.time = 0;
      state.timeline.ended = false;
      if (viewer3d) viewer3d.setTime(0);
    }
    state.timeline.playing = true;
    state.timeline.lastFrameMs = performance.now();
    syncInputsVideo(true);
    updatePlayButton();
    return;
  }
  const sv = els.stageVideo;
  if (sv.ended) {
    sv.currentTime = 0;
    syncInputsVideo(true);
  }
  const p = sv.play();
  if (p && typeof p.catch === "function") p.catch(() => {});
}

function pausePlayback() {
  if (state.mode === "3d") {
    state.timeline.playing = false;
    syncInputsVideo(false);
    updatePlayButton();
    return;
  }
  els.stageVideo.pause();
}

function togglePlay() {
  if (isActivelyPlaying()) pausePlayback();
  else startPlayback();
}

function replayEpisode() {
  setTimelineTime(0, true);
  startPlayback();
}

function reset3DCamera() {
  if (state.mode === "3d" && viewer3d) {
    viewer3d.resetCamera();
    announce("Reset 3D camera.");
  }
}

function updateRunProgress() {
  const ep = getEpisode(state.episodeId);
  if (!ep) return;
  const dur = getActiveDuration();
  const cur = getActiveTime();
  const ratio = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;

  if (!state.scrubbing) {
    els.scrub.value = String(Math.round(ratio * 1000));
  }
  if (els.scrubFill) {
    els.scrubFill.style.width = (ratio * 100).toFixed(2) + "%";
  }
  els.timeReadout.textContent = fmtTime(cur) + " / " + fmtTime(dur);
}

/* ---- Episode loading & History tracking ---- */
function recordWatched(ep) {
  const now = new Date();
  const hh = String(now.getHours()).padStart(2, "0");
  const mm = String(now.getMinutes()).padStart(2, "0");
  state.watched = state.watched.filter((w) => w.episode_id !== ep.episode_id);
  state.watched.unshift({ episode_id: ep.episode_id, time: hh + ":" + mm });
  if (state.watched.length > 30) state.watched.pop();
}

function loadEpisode(episodeId, options) {
  const opts = options || {};
  const ep = getEpisode(episodeId);
  if (!ep) return;

  const seq = ++state.episodeLoadSeq;
  state.episodeId = ep.episode_id;
  state.sceneId = ep.scene;
  state.unmatchedPrompt = null;
  state.fallbackReason = null;
  state.stageVideoEpisodeId = null;
  state.timeline.time = 0;
  state.timeline.duration = ep.duration_s || 0;
  state.timeline.playing = false;
  state.timeline.ended = false;
  recordWatched(ep);

  // Pause & hide fallback exterior video until/unless 2D fallback mode is active
  els.stageVideo.pause();
  els.stageVideo.hidden = true;

  // Prepare synced 3-camera inputs video
  els.inputsVideo.loop = state.display.loop;
  els.inputsVideo.playbackRate = state.speed;
  els.inputsVideo.src = signUrl(ep.inputs);
  els.inputsVideo.load();

  const wants3d = hasScene3DForEpisode(ep) && state.display.prefer3d;
  if (wants3d && !webglAvailable) {
    state.fallbackReason = "3D unavailable: WebGL is disabled or unsupported (showing 2D video).";
    console.error("[FLUX 3 Action 3D]", state.fallbackReason);
  } else if (!hasScene3DForEpisode(ep)) {
    state.fallbackReason = "3D unavailable: no 3D scene exported for this episode (showing 2D video).";
    console.error("[FLUX 3 Action 3D]", state.fallbackReason, ep.episode_id);
  }

  if (wants3d && webglAvailable) {
    state.loading3d = true;
    applyStageMode();
    setLoadingOverlay(true, "Loading scene", "Fetching geometry & poses");

    if (!viewer3d) {
      try {
        viewer3d = createViewer3D(els.stage3d, {
          theme: state.theme,
          onFirstInteract: () => {
            state.orbitInteracted = true;
            els.orbitHint.classList.add("faded");
            window.setTimeout(() => { els.orbitHint.hidden = true; }, 220);
          },
          onContextLost: () => {
            state.loading3d = false;
            state.fallbackReason = "3D unavailable: WebGL context was lost (showing 2D video).";
            console.error("[FLUX 3 Action 3D]", state.fallbackReason);
            setLoadingOverlay(false);
            applyStageMode();
            renderSettings();
          }
        });
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        state.loading3d = false;
        state.fallbackReason = "3D init failed: " + msg + " (showing 2D video).";
        console.error("[FLUX 3 Action 3D] WebGL initialization failed:", err);
        setLoadingOverlay(false);
        applyStageMode();
        if (opts.autoplay) startPlayback();
      }
    }

    if (viewer3d && state.loading3d) {
      viewer3d.loadEpisodeScene(ep.scene_3d, (msg) => {
        if (seq !== state.episodeLoadSeq) return;
        setLoadingOverlay(true, "Loading scene", msg);
      }).then((info) => {
        if (seq !== state.episodeLoadSeq || !info) return;
        state.loading3d = false;
        state.timeline.duration = info.duration || ep.duration_s || 0;
        state.timeline.time = 0;
        state.timeline.ended = false;
        setLoadingOverlay(false);
        applyStageMode();
        renderSettings();
        syncInputsVideo(true);
        paintCameraTiles();
        updateRunProgress();
        if (opts.autoplay) startPlayback();
      }).catch((err) => {
        if (seq !== state.episodeLoadSeq) return;
        const msg = err && err.message ? err.message : String(err);
        state.loading3d = false;
        state.fallbackReason = "3D load failed: " + msg + " (showing 2D video).";
        console.error("[FLUX 3 Action 3D] Failed to load 3D episode scene:", ep.scene_3d, err);
        setLoadingOverlay(false);
        applyStageMode();
        renderSettings();
        if (opts.autoplay) startPlayback();
      });
    }
  } else {
    state.loading3d = false;
    setLoadingOverlay(false);
    applyStageMode();
    if (opts.autoplay) startPlayback();
  }

  renderMetaLine();
  renderSide();
  renderScenePanel();
  renderSettings();
  updatePlayButton();
  updateRunProgress();

  const targetHash = "#ep=" + encodeURIComponent(ep.episode_id);
  if (window.location.hash !== targetHash && window.history && window.history.replaceState) {
    window.history.replaceState(null, "", targetHash);
  }

  announce(
    "Loaded: " + ep.prompt + ". " +
    (ep.success ? "Completed." : "Did not complete.") +
    (isFlux(ep) ? "" : " " + SCRIPTED_LABEL + ".")
  );
}

/* ---- Instruction search & honest closest-match ranking ---- */
function normalizeText(str) {
  return String(str || "").toLowerCase().replace(/[^a-z0-9\s]+/g, " ").replace(/\s+/g, " ").trim();
}

function tokenize(str) {
  const norm = normalizeText(str);
  return norm ? norm.split(" ") : [];
}

function similarityScore(query, candidate) {
  const qn = normalizeText(query);
  const cn = normalizeText(candidate);
  if (!qn || !cn) return 0;
  if (qn === cn) return 100;
  if (cn.indexOf(qn) !== -1) return 80 - Math.min(20, (cn.length - qn.length) * 0.25);

  const qt = tokenize(qn);
  const ct = tokenize(cn);
  let hits = 0;
  for (let i = 0; i < qt.length; i++) {
    for (let j = 0; j < ct.length; j++) {
      if (ct[j] === qt[i]) { hits += 1.0; break; }
      if (ct[j].indexOf(qt[i]) === 0 || qt[i].indexOf(ct[j]) === 0) { hits += 0.6; break; }
    }
  }
  const tokenScore = qt.length ? (hits / qt.length) * 50 : 0;

  const bigrams = (s) => {
    const out = {};
    for (let k = 0; k < s.length - 1; k++) {
      const bg = s.slice(k, k + 2);
      out[bg] = (out[bg] || 0) + 1;
    }
    return out;
  };
  const qb = bigrams(qn), cb = bigrams(cn);
  let inter = 0;
  const qTotal = Math.max(0, qn.length - 1);
  const cTotal = Math.max(0, cn.length - 1);
  Object.keys(qb).forEach((bg) => {
    if (cb[bg]) inter += Math.min(qb[bg], cb[bg]);
  });
  const dice = (qTotal + cTotal) > 0 ? (2 * inter / (qTotal + cTotal)) * 30 : 0;
  return tokenScore + dice;
}

function findSceneMatches(query) {
  const qn = normalizeText(query);
  const allEps = (state.manifest && state.manifest.episodes) || [];
  if (!qn) return { direct: allEps, closest: [] };

  const qt = tokenize(qn);
  const direct = [];
  allEps.forEach((ep, orderIdx) => {
    const label = getSceneLabel(ep.scene);
    const searchable = normalizeText(ep.prompt + " " + label + " " + fmtTaskSet(ep.task_set));
    const allTokensMatch = qt.length > 0 && qt.every((t) => searchable.indexOf(t) !== -1);
    if (searchable.indexOf(qn) !== -1 || allTokensMatch) {
      const promptScore = similarityScore(qn, ep.prompt);
      const labelScore = similarityScore(qn, label) * 0.7;
      const sameSceneBoost = ep.scene === state.sceneId ? 5 : 0;
      direct.push({
        ep,
        score: Math.max(promptScore, labelScore) + sameSceneBoost,
        orderIdx
      });
    }
  });
  direct.sort((a, b) => (b.score - a.score) || (a.orderIdx - b.orderIdx));

  if (direct.length > 0) {
    return { direct: direct.map((x) => x.ep), closest: [] };
  }

  const ranked = allEps.map((ep, orderIdx) => {
    const label = getSceneLabel(ep.scene);
    return {
      ep,
      score: similarityScore(qn, ep.prompt + " " + label + " " + fmtTaskSet(ep.task_set)) + (ep.scene === state.sceneId ? 4 : 0),
      orderIdx
    };
  });
  ranked.sort((a, b) => (b.score - a.score) || (a.orderIdx - b.orderIdx));

  return { direct: [], closest: ranked.slice(0, 6) };
}

function closeMatchTray() {
  state.filterQuery = "";
  state.unmatchedPrompt = null;
  els.input.value = "";
  els.inputClear.hidden = true;
  els.matchTray.hidden = true;
}

function makeMatchRow(ep, highlighted) {
  const loc = formatRunLocation(ep);
  const dur = ep.duration_s.toFixed(1) + "s";
  return h("button", {
    type: "button",
    class: "match-row" + (highlighted ? " hi" : ""),
    onclick: () => {
      closeMatchTray();
      loadEpisode(ep.episode_id, { autoplay: true });
    }
  },
    h("span", { class: "m-prompt", text: ep.prompt }),
    h("span", { class: "m-scene", text: loc + " · " + dur }),
    !isFlux(ep) ? h("span", { class: "m-warn", text: "Scripted" }) : null,
    h("span", { class: "m-state " + (ep.success ? "ok" : "fail") },
      h("span", { class: "dot " + (ep.success ? "ok" : "fail"), "aria-hidden": "true" }),
      ep.success ? "OK" : "Fail"
    )
  );
}

function renderMatchTray() {
  const q = state.filterQuery.trim();
  els.inputClear.hidden = q.length === 0;
  if (!q) {
    els.matchTray.hidden = true;
    return;
  }

  const res = findSceneMatches(q);
  clearChildren(els.matchTray);

  if (res.direct.length > 0) {
    state.unmatchedPrompt = null;
    if (state.filterHi >= res.direct.length) state.filterHi = 0;

    const distinctScenes = new Set(res.direct.map((ep) => ep.scene));
    const scopeTxt = distinctScenes.size === 1
      ? getSceneLabel(res.direct[0].scene)
      : distinctScenes.size + " scenes";

    els.matchTray.appendChild(h("div", { class: "match-head" },
      h("span", { text: res.direct.length + " match" + (res.direct.length === 1 ? "" : "es") + " · " + scopeTxt }),
      h("span", { text: "Enter to play" })
    ));

    res.direct.forEach((ep, idx) => {
      els.matchTray.appendChild(makeMatchRow(ep, idx === state.filterHi));
    });
  } else {
    els.matchTray.appendChild(h("div", { class: "match-miss" },
      "“" + q + "” has not been recorded. Select a recorded instruction below."
    ));
    els.matchTray.appendChild(h("div", { class: "match-head" },
      h("span", { text: "Closest recorded instructions" }),
      h("span", { text: "Esc to close" })
    ));
    res.closest.forEach((entry) => {
      els.matchTray.appendChild(makeMatchRow(entry.ep, false));
    });
  }

  els.matchTray.hidden = false;
}

/* ---- Panel coordination (solo right panel) ---- */
function soloRight(keepId) {
  const pairs = [
    [els.settingsPop, els.settingsBtn],
    [els.scenePop, els.sceneBtn]
  ];
  pairs.forEach((pair) => {
    if (pair[0].id !== keepId && !pair[0].hidden) {
      pair[0].hidden = true;
      pair[1].classList.remove("on");
      pair[1].setAttribute("aria-expanded", "false");
    }
  });
}

function toggleSide(forceOpen) {
  const open = typeof forceOpen === "boolean" ? forceOpen : !els.side.classList.contains("open");
  els.side.classList.toggle("open", open);
  els.side.setAttribute("aria-hidden", String(!open));
  els.sideBtn.classList.toggle("on", open);
  els.sideBtn.setAttribute("aria-expanded", String(open));
  if (open) renderSide();
}

function toggleSettings(forceOpen) {
  const open = typeof forceOpen === "boolean" ? forceOpen : els.settingsPop.hidden;
  if (open) soloRight("settings-pop");
  els.settingsPop.hidden = !open;
  els.settingsBtn.classList.toggle("on", open);
  els.settingsBtn.setAttribute("aria-expanded", String(open));
  if (open) renderSettings();
}

function toggleScenePanel(forceOpen) {
  const open = typeof forceOpen === "boolean" ? forceOpen : els.scenePop.hidden;
  if (open) soloRight("scene-pop");
  els.scenePop.hidden = !open;
  els.sceneBtn.classList.toggle("on", open);
  els.sceneBtn.setAttribute("aria-expanded", String(open));
  if (open) {
    renderScenePanel();
    const qInput = els.scenePop.querySelector("input");
    if (qInput) qInput.focus();
  }
}

/* ---- History drawer (top left) ---- */
function renderSide() {
  if (!els.side.classList.contains("open") || !state.manifest) return;
  const body = els.sideBody;
  clearChildren(body);

  const makeRow = (ep, stamp) => {
    const dotCls = "dot " + (!isFlux(ep) ? "warn" : (ep.success ? "ok" : "fail"));
    return h("button", {
      type: "button",
      class: "sess-row" + (ep.episode_id === state.episodeId ? " on" : ""),
      onclick: () => {
        loadEpisode(ep.episode_id, { autoplay: true });
        if (window.innerWidth <= 960) toggleSide(false);
      }
    },
      h("span", { class: dotCls, "aria-hidden": "true" }),
      h("b", { text: ep.prompt }),
      h("span", { class: "st", text: stamp || (ep.success ? "OK" : "Fail") }),
      h("small", {
        text: formatRunLocation(ep) + " · " + fmtTaskSet(ep.task_set) + " · " + ep.duration_s.toFixed(1) + "s" +
          (isFlux(ep) ? "" : " · Scripted")
      })
    );
  };

  body.appendChild(h("div", { class: "group" },
    h("span", { text: "Watched this visit" }),
    h("small", { text: String(state.watched.length) })
  ));
  if (state.watched.length) {
    state.watched.forEach((w) => {
      const ep = getEpisode(w.episode_id);
      if (ep) body.appendChild(makeRow(ep, w.time));
    });
  } else {
    body.appendChild(h("p", { class: "empty-note", text: "Episodes you watch appear here." }));
  }

  const allEps = state.manifest.episodes || [];
  body.appendChild(h("div", { class: "group" },
    h("span", { text: "All recorded" }),
    h("small", { text: String(allEps.length) })
  ));
  allEps.forEach((ep) => {
    body.appendChild(makeRow(ep, ep.success ? "OK" : "Fail"));
  });
}

/* ---- Settings popover (top right, BFL label-column grid) ---- */
function makeSection(label, ...children) {
  return h("section", { class: "set-section" },
    h("div", { class: "set-k", text: label }),
    h("div", { class: "set-v" }, children)
  );
}

function renderSettings() {
  if (els.settingsPop.hidden || !state.manifest) return;
  const oldBody = els.settingsPop.querySelector(".set-body");
  const keepScroll = oldBody ? oldBody.scrollTop : 0;
  const ep = getEpisode(state.episodeId);
  const stats = state.manifest.stats;
  const d = state.display;

  const tog = (ic, label, on, onClick, tip) => h("button", {
    type: "button",
    class: "tog-btn" + (on ? " on" : ""),
    "aria-pressed": String(on),
    title: tip || label,
    onclick: () => { onClick(!on); renderSettings(); }
  }, makeIcon(ic), label);

  const displayBtns = [
    tog("cams", "Cameras", d.cams, (v) => { d.cams = v; applyStageMode(); }, "Toggle policy camera tiles"),
    tog("reset", "Loop", d.loop, (v) => {
      d.loop = v;
      els.stageVideo.loop = v;
      els.inputsVideo.loop = v;
    }, "Loop playback")
  ];

  if (hasScene3DForEpisode(ep) && webglAvailable) {
    displayBtns.unshift(
      tog("view", "3D scene", d.prefer3d && !state.fallbackReason, (v) => {
        d.prefer3d = v;
        if (v) {
          state.fallbackReason = null;
          loadEpisode(ep.episode_id, { autoplay: false });
        } else {
          applyStageMode();
        }
      }, "Interactive 3D MuJoCo scene")
    );
    if (state.mode === "3d") {
      displayBtns.push(
        h("button", {
          type: "button",
          class: "tog-btn",
          title: "Reset 3D camera (R)",
          onclick: () => reset3DCamera()
        }, makeIcon("camReset"), "Reset view")
      );
    }
  }
  if (state.mode === "video") {
    displayBtns.push(
      tog("expand", "Fill video", d.fill, (v) => { d.fill = v; applyStageMode(); }, "Crop 2D fallback video to fill viewport")
    );
  }

  const themeSeg = h("div", { class: "seg-track", role: "group", "aria-label": "Theme" },
    [["dark", "Dark"], ["light", "Light"]].map((pair) => h("button", {
      type: "button",
      class: "seg-btn" + (state.theme === pair[0] ? " on" : ""),
      "aria-pressed": String(state.theme === pair[0]),
      text: pair[1],
      onclick: () => { setTheme(pair[0]); renderSettings(); }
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
        els.stageVideo.playbackRate = spd;
        els.inputsVideo.playbackRate = spd;
        renderSettings();
      }
    }))
  );

  const epDlItems = ep ? [
    h("dt", { text: "Scene" }), h("dd", { text: formatRunLocation(ep) }),
    h("dt", { text: "Instruction" }), h("dd", { text: ep.prompt }),
    h("dt", { text: "Policy" }), h("dd", { text: isFlux(ep) ? "FLUX 3 Action" : "Scripted (not FLUX)" }),
    h("dt", { text: "Checkpoint" }), h("dd", { text: ep.checkpoint || "None" }),
    h("dt", { text: "Outcome" }), h("dd", { text: (ep.success ? "Completed" : "Did not complete") + " · " + ep.duration_s.toFixed(1) + "s" }),
    h("dt", { text: "Steps" }), h("dd", { text: ep.steps + " (" + ep.steps_per_prediction + "/chunk)" }),
    h("dt", { text: "Inference" }), h("dd", { text: ep.mean_inference_ms.toFixed(1) + " ms mean" }),
    h("dt", { text: "Simulator" }), h("dd", { text: ep.simulator + " " + ep.simulator_version }),
    h("dt", { text: "Recorded" }), h("dd", { text: ep.created_at.slice(0, 19).replace("T", " ") })
  ] : null;
  if (epDlItems && ep && typeof ep.note === "string" && ep.note.trim()) {
    epDlItems.push(h("dt", { text: "Note" }), h("dd", { text: ep.note.trim() }));
  }
  const epDl = epDlItems ? h("dl", { class: "kv" }, epDlItems) : null;

  const rateStr = formatFluxRateSummary(stats);
  const datasetItems = [
    h("dt", { text: "Mode" }), h("dd", { text: "Recorded simulation" }),
    h("dt", { text: "Stage" }), h("dd", { text: state.mode === "3d" ? "3D MuJoCo (Three.js)" : "2D video fallback" }),
    h("dt", { text: "Runs" }), h("dd", { text: rateStr }),
    h("dt", { text: "Did not complete" }), h("dd", { text: String(stats.flux_failures) }),
    h("dt", { text: "Displayed" }), h("dd", { text: stats.displayed_episodes + " of " + stats.total_recorded_episodes })
  ];
  if (stats.scripted_total > 0) {
    datasetItems.push(
      h("dt", { text: "Scripted" }),
      h("dd", { text: String(stats.scripted_total) + " (excluded)" })
    );
  }
  const datasetDl = h("dl", { class: "kv" }, datasetItems);

  const setBody = h("div", { class: "set-body" },
    makeSection("Display",
      h("div", { class: "tog-grid" }, displayBtns),
      themeSeg,
      state.mode === "3d"
        ? h("p", { class: "set-note", text: "Drag to orbit, right-drag to pan, scroll to zoom, R to reset." })
        : null,
      state.fallbackReason
        ? h("p", { class: "set-note warn", text: state.fallbackReason })
        : null
    ),
    makeSection("Speed", speedSeg),
    ep ? makeSection("Episode", epDl) : null,
    makeSection("Dataset",
      datasetDl,
      h("p", { class: "set-note", text: "Small sample of recorded FLUX 3 Action simulation runs with an added right exterior camera, not a benchmark score." }),
      state.manifest.contains_scripted
        ? h("p", { class: "set-note warn", text: SCRIPTED_LABEL + ". Scripted runs are excluded from the FLUX 3 Action completion count." })
        : null
    ),
    makeSection("About",
      h("p", { class: "set-note", text: "FLUX 3 Action (7B, DROID checkpoint) takes 3 camera views, 7 arm joint angles, gripper state, and a text instruction to predict 32-step joint action chunks at 15 Hz." }),
      h("p", { class: "set-note", text: "This static viewer replays recorded FLUX 3 Action runs from Ai2 MolmoSpaces (MuJoCo) with a simulated Franka FR3 arm and Robotiq 2F-85 gripper in THOR scenes. The 3D view replays recorded body poses synced to the unmodified policy camera renders." }),
      h("p", { class: "set-note", text: "Completed runs end when the simulator counts success (some after 1 to 3 seconds) and hold the last recorded frame; no motion is invented or extended." }),
      h("p", { class: "set-links" },
        h("a", { href: "https://github.com/black-forest-labs/flux-action", target: "_blank", rel: "noopener noreferrer", text: "flux-action (Apache-2.0)" }),
        " · ",
        h("a", { href: "https://huggingface.co/black-forest-labs/flux-3-action-droid", target: "_blank", rel: "noopener noreferrer", text: "DROID weights" }),
        " · ",
        h("a", { href: "https://github.com/allenai/molmospaces", target: "_blank", rel: "noopener noreferrer", text: "MolmoSpaces (Apache-2.0 / CC BY 4.0)" }),
        " · ",
        h("a", { href: "https://github.com/amazon-far/Ora", target: "_blank", rel: "noopener noreferrer", text: "Layout adapted from Ora (Apache-2.0)" }),
        " · ",
        h("a", { href: "https://threejs.org/", target: "_blank", rel: "noopener noreferrer", text: "Three.js r170 (MIT)" }),
        " · ",
        "Instrument Sans & IBM Plex Mono (OFL 1.1)"
      ),
      state.manifest && state.manifest.release_note
        ? h("p", { class: "set-note", text: String(state.manifest.release_note) })
        : null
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

/* ---- Scene & Task panel (top right flank) ---- */
function renderScenePanel() {
  if (els.scenePop.hidden || !state.manifest) return;
  const sc = state.scenePanel;
  const oldStrip = els.scenePop.querySelector(".suite-strip");
  const oldScroll = els.scenePop.querySelector(".scroll");
  const keepX = oldStrip ? oldStrip.scrollLeft : 0;
  const keepY = oldScroll ? oldScroll.scrollTop : 0;
  const activeInputKey = document.activeElement && document.activeElement.getAttribute("data-k");

  const tabs = h("div", { class: "tabs" },
    h("button", {
      type: "button",
      class: sc.tab === "tasks" ? "on" : "",
      text: "Tasks",
      onclick: () => { sc.tab = "tasks"; renderScenePanel(); }
    }),
    h("button", {
      type: "button",
      class: sc.tab === "scenes" ? "on" : "",
      text: "Scenes",
      onclick: () => { sc.tab = "scenes"; renderScenePanel(); }
    })
  );

  const head = h("div", { class: "panel-head" },
    tabs,
    h("button", { type: "button", class: "icon-btn xs", "aria-label": "Close scenes panel", onclick: () => toggleScenePanel(false) }, makeIcon("close"))
  );

  clearChildren(els.scenePop);
  els.scenePop.appendChild(head);

  if (sc.tab === "scenes") {
    renderScenesTab(sc);
  } else {
    renderTasksTab(sc, keepX, keepY);
  }

  if (activeInputKey) {
    const ref = els.scenePop.querySelector('[data-k="' + activeInputKey + '"]');
    if (ref) {
      ref.focus();
      try { ref.setSelectionRange(ref.value.length, ref.value.length); } catch (_e) {}
    }
  }
}

function renderScenesTab(sc) {
  const q = sc.query.trim().toLowerCase();
  const scenes = (state.manifest.scenes || []).filter((s) => (
    !q || (s.label + " " + s.task_sets.map(fmtTaskSet).join(" ")).toLowerCase().indexOf(q) !== -1
  ));

  els.scenePop.appendChild(h("div", { class: "searchbox" },
    makeIcon("search"),
    h("input", {
      type: "text",
      "data-k": "scene-q",
      placeholder: "Search " + state.manifest.scenes.length + " scene" + (state.manifest.scenes.length === 1 ? "" : "s"),
      value: sc.query,
      oninput: (ev) => { sc.query = ev.target.value; renderScenePanel(); }
    })
  ));

  const grid = h("div", { class: "swatches" }, scenes.map((scene) => {
    const eps = episodesInScene(scene.id);
    const poster = eps.length ? eps[0].poster : "";
    const tasksSummary = (scene.task_sets || []).map(fmtTaskSet).join(", ");
    const meta = scene.flux_total > 0
      ? scene.flux_total + " run" + (scene.flux_total === 1 ? "" : "s") +
        " · " + scene.flux_successes + " OK" +
        (tasksSummary ? " · " + tasksSummary : "") +
        (scene.scripted_total > 0 ? " · " + scene.scripted_total + " scripted" : "")
      : scene.displayed_count + " scripted run" + (scene.displayed_count === 1 ? "" : "s");
    return h("button", {
      type: "button",
      class: "swatch" + (scene.id === state.sceneId ? " on" : ""),
      onclick: () => {
        state.sceneId = scene.id;
        sc.scopeAllScenes = false;
        sc.tab = "tasks";
        if (eps.length) loadEpisode(eps[0].episode_id, { autoplay: false });
        else renderScenePanel();
      }
    },
      poster ? h("img", { src: signUrl(poster), alt: scene.label, loading: "lazy" }) : null,
      h("div", { class: "swatch-body" },
        h("b", { text: scene.label }),
        h("small", { text: meta })
      )
    );
  }));

  els.scenePop.appendChild(h("div", { class: "scroll" },
    scenes.length ? grid : h("p", { class: "empty-note", text: "No matching scenes." })
  ));
}

function renderTasksTab(sc, keepX, keepY) {
  const allEps = state.manifest.episodes || [];
  const pool = sc.scopeAllScenes ? allEps : episodesInScene(state.sceneId);

  const suiteCounts = {};
  pool.forEach((ep) => {
    suiteCounts[ep.task_set] = (suiteCounts[ep.task_set] || 0) + 1;
  });
  const suites = Object.keys(suiteCounts).sort((a, b) => {
    const oa = Object.prototype.hasOwnProperty.call(TASK_SET_ORDER, a) ? TASK_SET_ORDER[a] : 99;
    const ob = Object.prototype.hasOwnProperty.call(TASK_SET_ORDER, b) ? TASK_SET_ORDER[b] : 99;
    return oa !== ob ? oa - ob : a.localeCompare(b);
  });
  if (sc.suite && !suiteCounts[sc.suite]) sc.suite = null;

  const q = sc.query.trim().toLowerCase();
  const hits = pool.filter((ep) => {
    if (sc.suite && ep.task_set !== sc.suite) return false;
    if (sc.outcome === "success" && !ep.success) return false;
    if (sc.outcome === "failure" && ep.success) return false;
    if (!q) return true;
    const hay = (ep.prompt + " " + getSceneLabel(ep.scene) + " " + fmtTaskSet(ep.task_set)).toLowerCase();
    return hay.indexOf(q) !== -1;
  });

  els.scenePop.appendChild(h("div", { class: "searchbox" },
    makeIcon("search"),
    h("input", {
      type: "text",
      "data-k": "task-q",
      placeholder: "Filter " + pool.length + " run" + (pool.length === 1 ? "" : "s") + " by task or kitchen",
      value: sc.query,
      oninput: (ev) => { sc.query = ev.target.value; renderScenePanel(); }
    })
  ));

  const strip = h("div", {
    class: "suite-strip",
    onwheel: (ev) => {
      if (Math.abs(ev.deltaY) > Math.abs(ev.deltaX)) {
        ev.currentTarget.scrollLeft += ev.deltaY;
        ev.preventDefault();
      }
    }
  },
    h("button", {
      type: "button",
      class: "suite-btn" + (!sc.suite ? " on" : ""),
      onclick: () => { sc.suite = null; renderScenePanel(); }
    }, "All", h("small", { text: String(pool.length) })),
    suites.map((suiteName) => h("button", {
      type: "button",
      class: "suite-btn" + (sc.suite === suiteName ? " on" : ""),
      onclick: () => { sc.suite = suiteName; renderScenePanel(); }
    }, fmtTaskSet(suiteName), h("small", { text: String(suiteCounts[suiteName]) })))
  );
  els.scenePop.appendChild(strip);

  const scrollEl = h("div", { class: "scroll" },
    hits.length ? hits.map((ep) => {
      const active = ep.episode_id === state.episodeId;
      const hasNote = typeof ep.note === "string" && ep.note.trim().length > 0;
      return h("button", {
        type: "button",
        class: "item" + (active ? " on" : ""),
        "data-ep": ep.episode_id,
        onclick: () => {
          loadEpisode(ep.episode_id, { autoplay: true });
          if (window.innerWidth <= 960) toggleScenePanel(false);
        }
      },
        h("span", { class: "nm", text: ep.prompt }),
        h("span", { class: "outcome " + (ep.success ? "ok" : "fail") },
          h("span", { class: "dot " + (ep.success ? "ok" : "fail"), "aria-hidden": "true" }),
          ep.success ? "OK" : "Fail"
        ),
        h("span", { class: "ds" },
          h("span", { text: formatRunLocation(ep) + " · " + fmtTaskSet(ep.task_set) + " · " + ep.duration_s.toFixed(1) + "s" }),
          hasNote ? h("span", { class: "tag-note", text: "· Note" }) : null,
          !isFlux(ep) ? h("span", { class: "tag-warn", text: "· Scripted" }) : null
        )
      );
    }) : h("p", { class: "empty-note", text: "No recorded instructions match." })
  );
  els.scenePop.appendChild(scrollEl);

  const foot = h("div", { class: "panel-foot" },
    h("div", { class: "seg-track", role: "group", "aria-label": "Outcome filter" },
      [["all", "All"], ["success", "OK"], ["failure", "Fail"]].map((pair) => h("button", {
        type: "button",
        class: "seg-btn" + (sc.outcome === pair[0] ? " on" : ""),
        "aria-pressed": String(sc.outcome === pair[0]),
        text: pair[1],
        onclick: () => { sc.outcome = pair[0]; renderScenePanel(); }
      }))
    ),
    h("button", {
      type: "button",
      class: "ctrl-btn sm" + (sc.scopeAllScenes ? " on" : ""),
      "aria-pressed": String(sc.scopeAllScenes),
      text: sc.scopeAllScenes ? "All scenes" : "This scene",
      onclick: () => { sc.scopeAllScenes = !sc.scopeAllScenes; renderScenePanel(); }
    })
  );
  els.scenePop.appendChild(foot);

  strip.scrollLeft = keepX;
  scrollEl.scrollTop = keepY;
}

/* ---- Bind controls & keyboard shortcuts ---- */
function bindEvents() {
  els.sideBtn.addEventListener("click", () => toggleSide());
  els.sideClose.addEventListener("click", () => toggleSide(false));
  els.settingsBtn.addEventListener("click", () => toggleSettings());
  els.sceneBtn.addEventListener("click", () => toggleScenePanel());

  els.barCamsBtn.addEventListener("click", () => {
    state.display.cams = !state.display.cams;
    applyStageMode();
    renderSettings();
  });

  els.resetCamBtn.addEventListener("click", reset3DCamera);

  els.playBtn.addEventListener("click", togglePlay);
  els.replayBtn.addEventListener("click", replayEpisode);
  els.stageVideo.addEventListener("click", togglePlay);

  els.stageVideo.addEventListener("play", () => {
    syncInputsVideo(true);
    updatePlayButton();
  });
  els.stageVideo.addEventListener("pause", () => {
    syncInputsVideo(false);
    updatePlayButton();
  });
  els.stageVideo.addEventListener("ended", () => {
    syncInputsVideo(false);
    updatePlayButton();
    updateRunProgress();
  });
  els.stageVideo.addEventListener("seeked", () => {
    syncInputsVideo(true);
    paintCameraTiles();
    updateRunProgress();
  });
  els.stageVideo.addEventListener("loadeddata", () => {
    updateRunProgress();
  });
  els.inputsVideo.addEventListener("loadeddata", () => {
    syncInputsVideo(true);
    paintCameraTiles();
  });
  els.inputsVideo.addEventListener("seeked", paintCameraTiles);

  els.scrub.addEventListener("pointerdown", () => { state.scrubbing = true; });
  els.scrub.addEventListener("pointerup", () => {
    state.scrubbing = false;
    syncInputsVideo(true);
    paintCameraTiles();
  });
  els.scrub.addEventListener("change", () => {
    state.scrubbing = false;
    const dur = getActiveDuration();
    if (dur > 0) setTimelineTime((Number(els.scrub.value) / 1000) * dur, true);
  });
  els.scrub.addEventListener("input", () => {
    const dur = getActiveDuration();
    if (dur > 0) setTimelineTime((Number(els.scrub.value) / 1000) * dur, false);
  });

  els.composer.addEventListener("submit", (ev) => ev.preventDefault());
  els.input.addEventListener("input", () => {
    state.filterQuery = els.input.value;
    state.filterHi = 0;
    renderMatchTray();
  });
  els.inputClear.addEventListener("click", () => {
    closeMatchTray();
    els.input.focus();
  });
  els.input.addEventListener("keydown", (ev) => {
    const q = state.filterQuery.trim();
    if (ev.key === "Escape") {
      if (q) { ev.preventDefault(); closeMatchTray(); }
      return;
    }
    if (!q) {
      if (ev.key === "Enter") { ev.preventDefault(); togglePlay(); }
      return;
    }
    const res = findSceneMatches(q);
    if (ev.key === "ArrowDown" && res.direct.length > 0) {
      ev.preventDefault();
      state.filterHi = (state.filterHi + 1) % res.direct.length;
      renderMatchTray();
    } else if (ev.key === "ArrowUp" && res.direct.length > 0) {
      ev.preventDefault();
      state.filterHi = (state.filterHi - 1 + res.direct.length) % res.direct.length;
      renderMatchTray();
    } else if (ev.key === "Enter") {
      ev.preventDefault();
      if (res.direct.length > 0) {
        const chosen = res.direct[state.filterHi] || res.direct[0];
        closeMatchTray();
        loadEpisode(chosen.episode_id, { autoplay: true });
      } else {
        state.unmatchedPrompt = q;
        renderMatchTray();
        announce("Instruction has not been recorded for this scene.");
      }
    }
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
    if (!els.scenePop.hidden && !isEventInside(ev, els.scenePop) && !isEventInside(ev, els.sceneBtn)) {
      toggleScenePanel(false);
    }
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (els.cams.classList.contains("big")) { els.cams.classList.remove("big"); return; }
      if (!els.scenePop.hidden) { toggleScenePanel(false); return; }
      if (!els.settingsPop.hidden) { toggleSettings(false); return; }
      if (els.side.classList.contains("open")) { toggleSide(false); return; }
    }
    const tag = ev.target && ev.target.tagName ? ev.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (ev.code === "Space" && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
      ev.preventDefault();
      togglePlay();
    } else if ((ev.key === "r" || ev.key === "R") && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
      if (state.mode === "3d") {
        ev.preventDefault();
        reset3DCamera();
      }
    }
  });
}

function showLoadError(message) {
  setLoadingOverlay(false);
  els.loadError.hidden = false;
  els.loadErrorText.textContent = message;
  els.statusRate.textContent = "Unable to load manifest.json";
}

function episodeIdFromHash() {
  const hash = window.location.hash || "";
  if (hash.indexOf("#ep=") !== 0) return null;
  try { return decodeURIComponent(hash.slice(4)); } catch (_e) { return null; }
}

function boot() {
  window.__fluxAppBooted = true;
  setTheme("dark");
  hydrateIcons(document);
  buildCameraTiles();
  bindEvents();

  fetch(signUrl("manifest.json"), { cache: "no-cache" })
    .then((resp) => {
      if (!resp.ok) throw new Error("HTTP " + resp.status + " fetching manifest.json");
      return resp.json();
    })
    .then((manifest) => {
      if (!manifest || !Array.isArray(manifest.episodes) || !Array.isArray(manifest.scenes)) {
        throw new Error("manifest.json is missing required 'scenes' or 'episodes' arrays.");
      }
      if (manifest.episodes.length === 0) {
        throw new Error("manifest.json contains no recorded episodes.");
      }
      state.manifest = manifest;

      const hashId = episodeIdFromHash();
      const defaultId = manifest.default_episode || null;
      const initial =
        (hashId && getEpisode(hashId)) ||
        (defaultId && getEpisode(defaultId)) ||
        manifest.episodes[0];
      loadEpisode(initial.episode_id, { autoplay: false });
      window.requestAnimationFrame(animLoop);
    })
    .catch((err) => {
      showLoadError(
        "Could not load recorded episodes (" + err.message + "). " +
        "Serve this folder over HTTP rather than opening index.html directly."
      );
    });
}

boot();
