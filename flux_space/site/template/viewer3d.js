/*
  FLUX 3 Action — Bundled Three.js 3D MuJoCo Scene Viewer
  Renders shared gzipped glTF (.glb.gz) house/robot geometry and replays exact
  per-episode MuJoCo body pose tracks (poses.bin.gz) on one unified timeline
  synced with the policy camera tiles.

  Uses locally bundled Three.js r170 (MIT License; see vendor/three/LICENSE-THREE).
  Zero external network requests.
*/

import * as THREE from "./vendor/three/three.module.min.js";
import { OrbitControls } from "./vendor/three/OrbitControls.js";
import { GLTFLoader } from "./vendor/three/GLTFLoader.js";

const POSES_MAGIC = "FLXP";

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
    const gl = canvas.getContext("webgl2") || canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
    if (!gl) return false;
    const lose = typeof gl.getExtension === "function" ? gl.getExtension("WEBGL_lose_context") : null;
    if (lose && typeof lose.loseContext === "function") lose.loseContext();
    return true;
  } catch (_err) {
    return false;
  }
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
  // When a host/CDN adds Content-Encoding: gzip on a .gz file, the browser
  // transparently decompresses the stream, so received bytes exceed Content-Length.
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

  // Detect gzip magic bytes (0x1f 0x8b) and decompress client-side via DecompressionStream.
  // Works whether the host serves .gz as raw bytes (no Content-Encoding), transparently
  // decompressed (Content-Encoding: gzip), or re-compressed over the wire.
  if (rawBytes.byteLength >= 2 && rawBytes[0] === 0x1f && rawBytes[1] === 0x8b) {
    if (typeof DecompressionStream !== "function") {
      throw new Error("Browser does not support DecompressionStream('gzip') for compressed 3D scenes");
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

  return rawBytes.byteOffset === 0 && rawBytes.byteLength === rawBytes.buffer.byteLength
    ? rawBytes.buffer
    : rawBytes.buffer.slice(rawBytes.byteOffset, rawBytes.byteOffset + rawBytes.byteLength);
}

export function decodePosesBin(arrayBuffer) {
  if (arrayBuffer.byteLength < 20) {
    throw new Error("poses.bin is shorter than 20-byte header");
  }
  const view = new DataView(arrayBuffer);
  const magic = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3)
  );
  if (magic !== POSES_MAGIC) {
    throw new Error("Invalid poses.bin magic: " + magic);
  }
  const version = view.getUint32(4, true);
  if (version !== 1) {
    throw new Error("Unsupported poses.bin version: " + version);
  }
  const numInit = view.getUint32(8, true);
  const numMoving = view.getUint32(12, true);
  const numFrames = view.getUint32(16, true);
  const expectedBytes = 20 + (numFrames + numInit * 7 + numFrames * numMoving * 7) * 4;
  if (arrayBuffer.byteLength !== expectedBytes) {
    throw new Error(
      "poses.bin byte length mismatch: got " + arrayBuffer.byteLength + ", expected " + expectedBytes
    );
  }

  let off = 20;
  const times = new Float32Array(arrayBuffer, off, numFrames);
  off += numFrames * 4;
  const initPoses = new Float32Array(arrayBuffer, off, numInit * 7);
  off += numInit * 7 * 4;
  const movingPoses = new Float32Array(arrayBuffer, off, numFrames * numMoving * 7);

  return {
    numInit,
    numMoving,
    numFrames,
    times,
    initPoses,
    movingPoses,
    duration: numFrames > 0 ? times[numFrames - 1] : 0,
  };
}

export function createViewer3D(container, options) {
  const opts = options || {};
  const initialTheme = opts.theme === "light" ? "light" : "dark";
  let palette = THEME_PALETTES[initialTheme];

  const canvas = document.createElement("canvas");
  canvas.className = "stage-3d-canvas";
  canvas.setAttribute("aria-label", "Interactive 3D MuJoCo scene: drag to orbit, right-drag to pan, scroll to zoom");
  container.appendChild(canvas);

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: "high-performance",
  });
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
  const houseCache = new Map(); // houseUrl -> { root, nodesByName, minY }

  let activeHouseUrl = null;
  let activeRoot = null;
  let activeNodesByName = null;
  let activeDynamicBodies = null;
  let activeMeta = null;
  let activePoses = null;
  let activeMovingNodes = [];
  let activeMinY = 0;
  let initialCam = { pos: [1.5, 1.4, 1.5], target: [0, 0.8, 0], fov: 56 };
  let loadSeq = 0;
  let needsRender = true;
  let visible = false;
  let hasInteracted = false;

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

    if (onStatus) onStatus("Preparing geometry");

    const gltf = await new Promise((resolve, reject) => {
      gltfLoader.parse(glbBuf, "", resolve, reject);
    });

    const nodesByName = new Map();
    const dynamicBodies = new Map();
    gltf.scene.traverse((obj) => {
      // GLTFLoader sanitizes obj.name (stripping '/' from robot_0/fr3_link0),
      // while preserving the exact glTF node name on obj.userData.name.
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

  function applyInitPoses() {
    if (!activeMeta || !activePoses || !activeNodesByName) return;
    const names = activeMeta.init_body_names || [];
    if (activeDynamicBodies) {
      const initSet = new Set(names);
      activeDynamicBodies.forEach((node, bname) => {
        node.visible = initSet.has(bname);
      });
    }
    const arr = activePoses.initPoses;
    for (let i = 0; i < names.length; i++) {
      const node = activeNodesByName.get(names[i]);
      if (!node) continue;
      const base = i * 7;
      node.position.set(arr[base], arr[base + 1], arr[base + 2]);
      node.quaternion.set(arr[base + 3], arr[base + 4], arr[base + 5], arr[base + 6]);
    }
  }

  function setTime(tSec) {
    if (!activePoses || activePoses.numFrames === 0 || activeMovingNodes.length === 0) return;
    const times = activePoses.times;
    const nFrames = activePoses.numFrames;
    const nMov = activePoses.numMoving;
    const arr = activePoses.movingPoses;

    let k0 = 0;
    let k1 = 0;
    let alpha = 0;

    if (tSec <= times[0] || nFrames === 1) {
      k0 = 0;
      k1 = 0;
      alpha = 0;
    } else if (tSec >= times[nFrames - 1]) {
      k0 = nFrames - 1;
      k1 = nFrames - 1;
      alpha = 0;
    } else {
      // Binary search for bracketing frame interval
      let lo = 0;
      let hi = nFrames - 1;
      while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (times[mid] <= tSec) lo = mid;
        else hi = mid;
      }
      k0 = lo;
      k1 = hi;
      const span = times[k1] - times[k0];
      alpha = span > 1e-6 ? Math.max(0, Math.min(1, (tSec - times[k0]) / span)) : 0;
    }

    const frameStride = nMov * 7;
    const off0 = k0 * frameStride;
    const off1 = k1 * frameStride;

    for (let i = 0; i < nMov; i++) {
      const node = activeMovingNodes[i];
      if (!node) continue;
      const b0 = off0 + i * 7;
      if (alpha <= 1e-5 || k0 === k1) {
        node.position.set(arr[b0], arr[b0 + 1], arr[b0 + 2]);
        node.quaternion.set(arr[b0 + 3], arr[b0 + 4], arr[b0 + 5], arr[b0 + 6]);
      } else {
        const b1 = off1 + i * 7;
        _p0.set(arr[b0], arr[b0 + 1], arr[b0 + 2]);
        _p1.set(arr[b1], arr[b1 + 1], arr[b1 + 2]);
        node.position.lerpVectors(_p0, _p1, alpha);

        _q0.set(arr[b0 + 3], arr[b0 + 4], arr[b0 + 5], arr[b0 + 6]);
        _q1.set(arr[b1 + 3], arr[b1 + 4], arr[b1 + 5], arr[b1 + 6]);
        node.quaternion.slerpQuaternions(_q0, _q1, alpha);
      }
    }
    needsRender = true;
  }

  function resetCamera() {
    camera.fov = initialCam.fov || 56;
    camera.position.set(initialCam.pos[0], initialCam.pos[1], initialCam.pos[2]);
    controls.target.set(initialCam.target[0], initialCam.target[1], initialCam.target[2]);
    camera.updateProjectionMatrix();
    controls.update();
    needsRender = true;
  }

  async function loadEpisodeScene(scene3dSpec, onStatus) {
    const seq = ++loadSeq;
    if (onStatus) onStatus("Loading metadata");

    const [metaResp, posesBuf] = await Promise.all([
      fetch(signUrl(scene3dSpec.meta), { cache: "default" }).then((r) => {
        if (!r.ok) throw new Error("HTTP " + r.status + " fetching " + scene3dSpec.meta);
        return r.json();
      }),
      fetchArrayBufferMaybeGunzip(scene3dSpec.poses, null),
    ]);
    if (seq !== loadSeq) return null;

    const poses = decodePosesBin(posesBuf);
    const houseEntry = await ensureHouseLoaded(scene3dSpec.glb, onStatus);
    if (seq !== loadSeq) return null;

    if (activeRoot && activeRoot !== houseEntry.root) {
      scene.remove(activeRoot);
    }
    if (activeRoot !== houseEntry.root) {
      scene.add(houseEntry.root);
      activeRoot = houseEntry.root;
      activeHouseUrl = scene3dSpec.glb;
    }

    activeNodesByName = houseEntry.nodesByName;
    activeDynamicBodies = houseEntry.dynamicBodies || null;
    activeMeta = metaResp;
    activePoses = poses;
    activeMinY = houseEntry.minY;

    const movNames = metaResp.moving_body_names || [];
    activeMovingNodes = movNames.map((name) => activeNodesByName.get(name) || null);

    applyInitPoses();
    setTime(0);

    if (metaResp.initial_camera && Array.isArray(metaResp.initial_camera.pos) && Array.isArray(metaResp.initial_camera.target)) {
      initialCam = {
        pos: metaResp.initial_camera.pos.slice(0, 3),
        target: metaResp.initial_camera.target.slice(0, 3),
        fov: Number(metaResp.initial_camera.fov) || 56,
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
      duration: poses.duration || Number(metaResp.duration_s) || 0,
      numFrames: poses.numFrames,
      houseKey: metaResp.house_key,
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
    loadEpisodeScene,
    setTime,
    setTheme,
    resetCamera,
    setVisible,
    tick,
    resize,
    dispose,
  };
}
