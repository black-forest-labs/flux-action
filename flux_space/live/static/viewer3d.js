/*
  FLUX 3 Action — Bundled Three.js 3D MuJoCo Scene Viewer (Live Streaming + Replay)
  Renders compressed glTF (.glb.gz) house/robot geometry and animates exact
  per-step MuJoCo body pose tracks streamed live from the simulator.

  Uses locally bundled Three.js r170 (MIT License; see vendor/three/LICENSE-THREE).
  Zero external network requests.
*/

import * as THREE from "./vendor/three/three.module.min.js";
import { OrbitControls } from "./vendor/three/OrbitControls.js";
import { GLTFLoader } from "./vendor/three/GLTFLoader.js";

function signUrl(url) {
  return typeof globalThis !== "undefined" && typeof globalThis.__hfSignUrl === "function"
    ? globalThis.__hfSignUrl(url)
    : url;
}

/* BFL Brand System stage palettes (Deep Charcoal dark default; Soft Fog light) */
const THEME_PALETTES = {
  dark: {
    bg: 0x07130e,
    floor: 0x0b1812,
    gridMajor: 0x26352e,
    gridMinor: 0x15221b,
    gridOpacity: 0.32,
    hemiSky: 0xf3f1e6,
    hemiGround: 0x131b15,
    hemiIntensity: 1.0,
  },
  light: {
    bg: 0xf3f1e6,
    floor: 0xeae7da,
    gridMajor: 0xafaa92,
    gridMinor: 0xdedbc9,
    gridOpacity: 0.55,
    hemiSky: 0xffffff,
    hemiGround: 0x556659,
    hemiIntensity: 1.15,
  },
};

export function isWebGLSupported() {
  try {
    const canvas = document.createElement("canvas");
    const opts = { failIfMajorPerformanceCaveat: false };
    const gl =
      canvas.getContext("webgl2") ||
      canvas.getContext("webgl") ||
      canvas.getContext("experimental-webgl") ||
      canvas.getContext("webgl2", opts) ||
      canvas.getContext("webgl", opts) ||
      canvas.getContext("experimental-webgl", opts);
    if (!gl) return false;
    const lose = typeof gl.getExtension === "function" ? gl.getExtension("WEBGL_lose_context") : null;
    if (lose && typeof lose.loseContext === "function") lose.loseContext();
    return true;
  } catch (_err) {
    return false;
  }
}

async function gunzipUint8(rawBytes) {
  if (typeof DecompressionStream !== "function") {
    throw new Error("Browser does not support DecompressionStream('gzip') for compressed 3D assets");
  }
  const ds = new DecompressionStream("gzip");
  if (typeof Blob === "function" && typeof Blob.prototype.stream === "function") {
    const stream = new Blob([rawBytes]).stream().pipeThrough(ds);
    return await new Response(stream).arrayBuffer();
  }
  const writer = ds.writable.getWriter();
  const writeDone = writer.write(rawBytes).then(() => writer.close());
  const [decompressed] = await Promise.all([
    new Response(ds.readable).arrayBuffer(),
    writeDone,
  ]);
  return decompressed;
}

export async function decodePosesChunkBase64(b64, fmt) {
  if (!b64 || typeof b64 !== "string") return new Float32Array(0);
  const bin = atob(b64);
  const raw = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) raw[i] = bin.charCodeAt(i);

  let ab;
  if (fmt === "f32_gz_b64" || (raw.byteLength >= 2 && raw[0] === 0x1f && raw[1] === 0x8b)) {
    ab = await gunzipUint8(raw);
  } else {
    ab = raw.buffer;
  }
  return new Float32Array(ab);
}

export async function fetchArrayBufferMaybeGunzip(url, onProgress) {
  const resp = await fetch(signUrl(url), { cache: "default" });
  if (!resp.ok) {
    throw new Error("HTTP " + resp.status + " fetching " + url);
  }

  const contentEncoding = (resp.headers && typeof resp.headers.get === "function"
    ? (resp.headers.get("Content-Encoding") || "")
    : "").toLowerCase().trim();
  const rawTotal = Number((resp.headers && typeof resp.headers.get === "function"
    ? resp.headers.get("Content-Length")
    : "0") || "0");
  const totalHeader = (contentEncoding && contentEncoding !== "identity") ? 0 : rawTotal;
  let rawBytes;

  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (onProgress) onProgress(received, totalHeader);
    }
    rawBytes = new Uint8Array(received);
    let offset = 0;
    for (let i = 0; i < chunks.length; i++) {
      rawBytes.set(chunks[i], offset);
      offset += chunks[i].byteLength;
    }
  } else {
    rawBytes = new Uint8Array(await resp.arrayBuffer());
    if (onProgress) onProgress(rawBytes.byteLength, totalHeader || rawBytes.byteLength);
  }

  if (rawBytes.byteLength >= 2 && rawBytes[0] === 0x1f && rawBytes[1] === 0x8b) {
    return await gunzipUint8(rawBytes);
  }

  return rawBytes.byteOffset === 0 && rawBytes.byteLength === rawBytes.buffer.byteLength
    ? rawBytes.buffer
    : rawBytes.buffer.slice(rawBytes.byteOffset, rawBytes.byteOffset + rawBytes.byteLength);
}

export function createViewer3D(container, options) {
  const opts = options || {};
  const initialTheme = opts.theme === "light" ? "light" : "dark";
  let palette = THEME_PALETTES[initialTheme];

  const canvas = document.createElement("canvas");
  canvas.className = "stage-3d-canvas";
  canvas.setAttribute("aria-label", "Interactive 3D MuJoCo scene: drag to orbit, right-drag to pan, scroll to zoom");
  container.appendChild(canvas);

  let renderer = null;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: "high-performance",
    });
  } catch (_primaryErr) {
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: false,
        powerPreference: "default",
        failIfMajorPerformanceCaveat: false,
      });
    } catch (fallbackErr) {
      if (canvas.parentNode === container) container.removeChild(canvas);
      throw fallbackErr;
    }
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.02;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(palette.bg);
  scene.fog = new THREE.Fog(palette.bg, 11, 28);

  const camera = new THREE.PerspectiveCamera(56, 16 / 9, 0.05, 80);
  camera.position.set(1.5, 1.4, 1.5);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enableRotate = true;
  controls.enablePan = true;
  controls.enableZoom = true;
  controls.screenSpacePanning = true;
  controls.minDistance = 0.22;
  controls.maxDistance = 12.0;
  controls.minPolarAngle = 0.08;
  controls.maxPolarAngle = Math.PI * 0.495;

  // Neutral architectural lighting matching BFL Deep Charcoal / Soft Fog register
  const hemiLight = new THREE.HemisphereLight(palette.hemiSky, palette.hemiGround, palette.hemiIntensity);
  hemiLight.position.set(0, 10, 0);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xf3f1e6, 1.25);
  keyLight.position.set(4, 9, 5);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xdedbc9, 0.45);
  fillLight.position.set(-5, 6, -4);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xf3f1e6, 0.35);
  rimLight.position.set(0, 4, -5);
  scene.add(rimLight);

  const headLight = new THREE.DirectionalLight(0xf3f1e6, 0.28);
  headLight.position.set(0, 0, 1);
  headLight.target.position.set(0, 0, -1);
  camera.add(headLight);
  camera.add(headLight.target);
  scene.add(camera);

  // Matte studio catch-floor + subtle architectural hairline grid beneath the THOR room
  const floorMat = new THREE.MeshStandardMaterial({
    color: palette.floor,
    roughness: 0.94,
    metalness: 0.0,
  });
  const catchFloor = new THREE.Mesh(new THREE.PlaneGeometry(56, 56), floorMat);
  catchFloor.rotation.x = -Math.PI / 2;
  catchFloor.position.set(0, -0.008, 0);
  scene.add(catchFloor);

  let floorGrid = null;
  function rebuildFloorGrid(pal, cx, cy, cz) {
    if (floorGrid) {
      scene.remove(floorGrid);
      floorGrid.geometry.dispose();
      if (Array.isArray(floorGrid.material)) {
        floorGrid.material.forEach((m) => m.dispose());
      } else if (floorGrid.material) {
        floorGrid.material.dispose();
      }
    }
    floorGrid = new THREE.GridHelper(32, 32, pal.gridMajor, pal.gridMinor);
    floorGrid.position.set(cx, cy + 0.002, cz);
    const mats = Array.isArray(floorGrid.material) ? floorGrid.material : [floorGrid.material];
    mats.forEach((m) => {
      m.transparent = true;
      m.opacity = pal.gridOpacity;
      m.depthWrite = false;
    });
    scene.add(floorGrid);
  }
  rebuildFloorGrid(palette, 0, -0.008, 0);

  const gltfLoader = new GLTFLoader();
  const houseCache = new Map();

  let activeRoot = null;
  let activeNodesByName = null;
  let activeDynamicBodies = null;
  let activeDynamicNodes = [];
  let activeMinY = 0;
  let initialCam = { pos: [1.5, 1.4, 1.5], target: [0, 0.8, 0], fov: 56 };
  let needsRender = true;
  let visible = false;
  let hasInteracted = false;

  // Dynamic streaming pose buffer: trackPoses[frame * stride + body * 7 .. +6]
  let trackFps = 15.152;
  let trackDt = 1.0 / 15.152;
  let trackCapacity = 0;
  let trackFrames = 0;
  let trackPoses = null;

  const _p0 = new THREE.Vector3();
  const _p1 = new THREE.Vector3();
  const _q0 = new THREE.Quaternion();
  const _q1 = new THREE.Quaternion();

  function markInteracted() {
    if (hasInteracted) return;
    hasInteracted = true;
    if (typeof opts.onFirstInteract === "function") {
      opts.onFirstInteract();
    }
  }
  function handleContextLost(ev) {
    ev.preventDefault();
    if (typeof opts.onContextLost === "function") {
      opts.onContextLost();
    }
  }
  canvas.addEventListener("pointerdown", markInteracted, { passive: true });
  canvas.addEventListener("wheel", markInteracted, { passive: true });
  canvas.addEventListener("webglcontextlost", handleContextLost, false);

  controls.addEventListener("change", () => {
    needsRender = true;
  });

  function setTheme(themeName) {
    const key = themeName === "light" ? "light" : "dark";
    palette = THEME_PALETTES[key];
    scene.background.setHex(palette.bg);
    if (scene.fog) scene.fog.color.setHex(palette.bg);
    hemiLight.color.setHex(palette.hemiSky);
    hemiLight.groundColor.setHex(palette.hemiGround);
    hemiLight.intensity = palette.hemiIntensity;
    floorMat.color.setHex(palette.floor);
    rebuildFloorGrid(
      palette,
      catchFloor.position.x,
      catchFloor.position.y,
      catchFloor.position.z
    );
    needsRender = true;
  }

  function resize() {
    const w = container.clientWidth || window.innerWidth;
    const h = container.clientHeight || window.innerHeight;
    if (w <= 0 || h <= 0) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    needsRender = true;
  }

  const ro = typeof ResizeObserver === "function" ? new ResizeObserver(resize) : null;
  if (ro) ro.observe(container);
  window.addEventListener("resize", resize);
  resize();

  async function ensureHouseLoaded(houseUrl, onStatus) {
    if (houseCache.has(houseUrl)) {
      return houseCache.get(houseUrl);
    }
    const glbBuf = await fetchArrayBufferMaybeGunzip(houseUrl, (loaded, total) => {
      if (!onStatus) return;
      const mb = (loaded / (1024 * 1024)).toFixed(1);
      if (total > 0 && loaded <= total) {
        const totMb = (total / (1024 * 1024)).toFixed(1);
        const pct = Math.min(100, Math.round((loaded / total) * 100));
        onStatus(mb + " / " + totMb + " MB · " + pct + "%");
      } else {
        onStatus(mb + " MB");
      }
    });

    if (onStatus) onStatus("Preparing 3D geometry");

    const gltf = await new Promise((resolve, reject) => {
      gltfLoader.parse(glbBuf, "", resolve, reject);
    });

    const nodesByName = new Map();
    const dynamicBodies = new Map();
    gltf.scene.traverse((obj) => {
      if (obj.userData && obj.userData.mujoco_body) {
        nodesByName.set(obj.userData.mujoco_body, obj);
        dynamicBodies.set(obj.userData.mujoco_body, obj);
      }
      if (obj.userData && obj.userData.name) {
        nodesByName.set(obj.userData.name, obj);
      }
      if (obj.name && !nodesByName.has(obj.name)) {
        nodesByName.set(obj.name, obj);
      }
    });

    const bbox = new THREE.Box3().setFromObject(gltf.scene);
    const minY = isFinite(bbox.min.y) ? bbox.min.y : 0;

    const entry = { root: gltf.scene, nodesByName, dynamicBodies, minY };
    houseCache.set(houseUrl, entry);
    return entry;
  }

  function ensureTrackCapacity(neededFrames) {
    const nBodies = activeDynamicNodes.length;
    if (nBodies <= 0) return;
    const neededFloats = neededFrames * nBodies * 7;
    if (trackPoses && trackCapacity >= neededFrames && trackPoses.length >= neededFloats) return;
    let nextCap = Math.max(720, trackCapacity || 720);
    while (nextCap < neededFrames) nextCap *= 2;
    const nextBuf = new Float32Array(nextCap * nBodies * 7);
    if (trackPoses && trackFrames > 0 && trackPoses.length >= trackFrames * nBodies * 7) {
      nextBuf.set(trackPoses.subarray(0, trackFrames * nBodies * 7), 0);
    }
    trackPoses = nextBuf;
    trackCapacity = nextCap;
  }

  function resetDynamicTrack(initPosesFloat32, fps) {
    trackFps = Number(fps) > 0 ? Number(fps) : 15.152;
    trackDt = 1.0 / trackFps;
    trackFrames = 0;
    const nBodies = activeDynamicNodes.length;
    if (nBodies <= 0) return { numFrames: 0, duration: 0 };
    ensureTrackCapacity(720);
    if (initPosesFloat32 && initPosesFloat32.length >= nBodies * 7) {
      trackPoses.set(initPosesFloat32.subarray(0, nBodies * 7), 0);
      trackFrames = 1;
    }
    setTime(0);
    return { numFrames: trackFrames, duration: 0 };
  }

  function appendPoseChunk(startStep, numSteps, posesFloat32) {
    const nBodies = activeDynamicNodes.length;
    if (nBodies <= 0 || numSteps <= 0 || !posesFloat32) {
      return { numFrames: trackFrames, duration: Math.max(0, (trackFrames - 1) * trackDt) };
    }
    const stride = nBodies * 7;
    const needed = startStep + numSteps;
    ensureTrackCapacity(needed);
    const copyLen = Math.min(posesFloat32.length, numSteps * stride);
    trackPoses.set(posesFloat32.subarray(0, copyLen), startStep * stride);
    if (needed > trackFrames) {
      trackFrames = needed;
    }
    needsRender = true;
    return {
      numFrames: trackFrames,
      duration: Math.max(0, (trackFrames - 1) * trackDt),
    };
  }

  function snapshotTrack() {
    const nBodies = activeDynamicNodes.length;
    const usedLen = trackFrames * nBodies * 7;
    return {
      poses: trackPoses ? trackPoses.slice(0, usedLen) : new Float32Array(0),
      numFrames: trackFrames,
      fps: trackFps,
    };
  }

  function loadRecordedTrack(snapshot) {
    if (!snapshot) return { numFrames: 0, duration: 0 };
    trackFps = Number(snapshot.fps) > 0 ? Number(snapshot.fps) : 15.152;
    trackDt = 1.0 / trackFps;
    trackFrames = Number(snapshot.numFrames) || 0;
    const nBodies = activeDynamicNodes.length;
    ensureTrackCapacity(Math.max(720, trackFrames));
    if (snapshot.poses && snapshot.poses.length > 0 && trackPoses) {
      const len = Math.min(snapshot.poses.length, trackCapacity * nBodies * 7);
      trackPoses.set(snapshot.poses.subarray(0, len), 0);
    }
    setTime(0);
    return {
      numFrames: trackFrames,
      duration: Math.max(0, (trackFrames - 1) * trackDt),
    };
  }

  function setTime(tSec) {
    const nBodies = activeDynamicNodes.length;
    if (!trackPoses || trackFrames <= 0 || nBodies <= 0) return;

    const stride = nBodies * 7;
    let k0 = 0;
    let k1 = 0;
    let alpha = 0;

    if (tSec <= 0 || trackFrames === 1) {
      k0 = 0;
      k1 = 0;
      alpha = 0;
    } else {
      const f = tSec / trackDt;
      if (f >= trackFrames - 1) {
        k0 = trackFrames - 1;
        k1 = trackFrames - 1;
        alpha = 0;
      } else {
        k0 = Math.floor(f);
        k1 = Math.min(trackFrames - 1, k0 + 1);
        alpha = f - k0;
      }
    }

    const off0 = k0 * stride;
    const off1 = k1 * stride;

    for (let i = 0; i < nBodies; i++) {
      const node = activeDynamicNodes[i];
      if (!node) continue;
      const b0 = off0 + i * 7;
      if (alpha <= 1e-5 || k0 === k1) {
        node.position.set(trackPoses[b0], trackPoses[b0 + 1], trackPoses[b0 + 2]);
        node.quaternion.set(trackPoses[b0 + 3], trackPoses[b0 + 4], trackPoses[b0 + 5], trackPoses[b0 + 6]);
      } else {
        const b1 = off1 + i * 7;
        _p0.set(trackPoses[b0], trackPoses[b0 + 1], trackPoses[b0 + 2]);
        _p1.set(trackPoses[b1], trackPoses[b1 + 1], trackPoses[b1 + 2]);
        node.position.lerpVectors(_p0, _p1, alpha);

        _q0.set(trackPoses[b0 + 3], trackPoses[b0 + 4], trackPoses[b0 + 5], trackPoses[b0 + 6]);
        _q1.set(trackPoses[b1 + 3], trackPoses[b1 + 4], trackPoses[b1 + 5], trackPoses[b1 + 6]);
        node.quaternion.slerpQuaternions(_q0, _q1, alpha);
      }
    }
    needsRender = true;
  }

  function resetCamera() {
    camera.fov = initialCam.fov || 52;
    camera.position.set(initialCam.pos[0], initialCam.pos[1], initialCam.pos[2]);
    controls.target.set(initialCam.target[0], initialCam.target[1], initialCam.target[2]);
    camera.updateProjectionMatrix();
    controls.update();
    needsRender = true;
  }

  async function loadLiveScene(glbUrl, sceneMeta, initPosesFloat32, onStatus) {
    const houseEntry = await ensureHouseLoaded(glbUrl, onStatus);

    if (activeRoot && activeRoot !== houseEntry.root) {
      scene.remove(activeRoot);
    }
    if (activeRoot !== houseEntry.root) {
      scene.add(houseEntry.root);
      activeRoot = houseEntry.root;
    }

    activeNodesByName = houseEntry.nodesByName;
    activeDynamicBodies = houseEntry.dynamicBodies || null;
    activeMinY = houseEntry.minY;

    const names = (sceneMeta && sceneMeta.init_body_names) || [];
    if (activeDynamicBodies) {
      const initSet = new Set(names);
      activeDynamicBodies.forEach((node, bname) => {
        node.visible = initSet.has(bname);
      });
    }
    activeDynamicNodes = names.map((name) => activeNodesByName.get(name) || null);
    trackPoses = null;
    trackCapacity = 0;
    trackFrames = 0;

    resetDynamicTrack(initPosesFloat32, sceneMeta && sceneMeta.fps ? sceneMeta.fps : 15.152);

    if (
      sceneMeta &&
      sceneMeta.initial_camera &&
      Array.isArray(sceneMeta.initial_camera.pos) &&
      Array.isArray(sceneMeta.initial_camera.target)
    ) {
      initialCam = {
        pos: sceneMeta.initial_camera.pos.slice(0, 3),
        target: sceneMeta.initial_camera.target.slice(0, 3),
        fov: Number(sceneMeta.initial_camera.fov) || 52,
      };
    }

    const floorY = activeMinY - 0.008;
    const cx = initialCam.target[0];
    const cz = initialCam.target[2];
    catchFloor.position.set(cx, floorY, cz);
    if (floorGrid) {
      floorGrid.position.set(cx, floorY + 0.002, cz);
    }

    resetCamera();
    resize();

    return {
      numBodies: activeDynamicNodes.length,
      houseKey: sceneMeta ? sceneMeta.house_key : "",
    };
  }

  function setVisible(show) {
    visible = Boolean(show);
    canvas.hidden = !visible;
    if (visible) {
      resize();
      needsRender = true;
      controls.update();
      renderer.render(scene, camera);
      needsRender = false;
    }
  }

  function tick() {
    if (!visible) return;
    const damped = controls.update();
    if (damped || needsRender) {
      renderer.render(scene, camera);
      needsRender = false;
    }
  }

  function dispose() {
    if (ro) ro.disconnect();
    window.removeEventListener("resize", resize);
    canvas.removeEventListener("pointerdown", markInteracted);
    canvas.removeEventListener("wheel", markInteracted);
    canvas.removeEventListener("webglcontextlost", handleContextLost);
    controls.dispose();
    renderer.dispose();
    canvas.remove();
  }

  return {
    canvas,
    loadLiveScene,
    resetDynamicTrack,
    appendPoseChunk,
    snapshotTrack,
    loadRecordedTrack,
    setTime,
    setTheme,
    resetCamera,
    setVisible,
    tick,
    resize,
    dispose,
  };
}
