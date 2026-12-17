# FLUX 3 Action static site (`flux_space/site/`)

Full-window static viewer for a Hugging Face Static Space (`sdk: static`) showing
pre-recorded MuJoCo (Ai2 MolmoSpaces) rollouts of FLUX 3 Action, styled with Black
Forest Labs' Brand System (Deep Charcoal `#07130E` default, Soft Fog `#f3f1e6`,
Deep Moss `#556659`, Silver Lilac `#b9b5d0`, locally bundled Instrument Sans and
IBM Plex Mono under SIL OFL 1.1) on top of Ora's spatial panel arrangement.

- **Interactive 3D MuJoCo main view**: locally bundled Three.js r170 (`vendor/three/`,
  MIT licence, zero external network requests) with orbit, pan, zoom, and reset camera
  (`R`), playing shared compressed per-house geometry (`scenes/<house_key>/scene.glb.gz`)
  and small per-episode moving-body pose tracks (`poses.bin.gz`).
- **One unified timeline**: play, pause, scrub, action-chunk jump, loop, and playback
  speed (`0.5× / 1× / 1.5× / 2×`) keep the 3D robot/scene and the three policy camera
  tiles (`Exterior Left`, `Wrist`, `Exterior Right`) in sync.
- **Graceful fallback**: automatically falls back to `video.mp4` when WebGL is
  unavailable or an episode has no exported 3D scene, with a loading overlay while
  fetching 3D assets.
- **Honest labelling always visible**: `Recorded simulation`, overall FLUX success rate
  across all recorded FLUX episodes including failures, selection counts when
  `--max-episodes` is used, and `Scripted test motion, not FLUX` on scripted runs
  (refused by default without `--allow-scripted`).
- UI adapted from `amazon-far/Ora` (`ora/playground/static/`, Apache-2.0, pinned commit
  `a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da`); see `../live/static/LICENSE-ORA`.
- The fonts, Three.js modules and `LICENSE-ORA` are shared with the live Space and copied from
  `../live/static/` at build time. The Three.js modules are not in git: fetch them first with
  `python flux_space/live/tools/fetch_assets.py`.

## Why Bundled Three.js Over Viser / MuJoCo WASM

- **Stock Viser static playback** (`FilePlayback.tsx`) runs an independent timeline bar
  inside an iframe with no parent sync API (cannot sync with the three MP4 camera tiles),
  embeds full geometry per `.viser` file rather than sharing house geometry across
  episodes, and replays from message 0 when scrubbing backwards.
- **MuJoCo WebAssembly** would require shipping raw MJCF assets and running physics/FK
  client-side instead of replaying recorded `xpos`/`xquat` poses.
- **Bundled Three.js (`three.module.min.js` + `OrbitControls.js` + `GLTFLoader.js`, ~830 KB
  total)** gives one shared timeline synced to the camera tiles, shared per-house
  compressed GLB geometry cached across episodes, O(1) random-access scrubbing with
  LERP/SLERP interpolation, and zero external requests.

## Expected Input Layout

One subfolder per episode under `<episodes_dir>`, plus optional shared `_scenes/`:

```text
<episodes_dir>/
  _scenes/
    <house_key>/
      scene.glb.gz    # Shared gzipped glTF 2.0 binary house + robot geometry
  <episode_folder>/
    video.mp4         # Required: exterior camera view (fallback)
    inputs.mp4        # Required: 3-camera composite (1280x240 side-by-side or stacked)
    poster.jpg        # Required: video poster / scene preview thumbnail
    result.json       # Required: episode metadata (15 fields)
    scene_3d.json     # Optional: 3D scene metadata, camera framing, body lists
    poses.bin.gz      # Optional: gzipped FLXP binary pose track (moving bodies only)
```

## Commands

### 1. Export recorded MuJoCo episodes to compressed 3D web scenes

From the repo root, with the simulator venv from [`../sim/README.md`](../sim/README.md):

```bash
flux_space/sim/.venv/bin/python -m flux_space.site.export_batch \
  --input flux_space/sim/data/outputs/flux_40 \
  --output flux_space/site/flux_40_episodes
```

For a single episode, use `python -m flux_space.sim.export_scene`.

### 2. Build a real site from FLUX episodes (refuses scripted episodes)

```bash
python3 flux_space/site/build.py --input flux_space/site/flux_40_episodes --output flux_space/site/dist
```

`--output` must be a new or empty directory, or one written by an earlier build (it carries a
`.flux_site_build` marker); the build clears and rewrites it. `--release-note "..."` adds a one-line
release status to the README and the Settings panel (none by default).

### 3. Build the local scripted preview (`dist-preview`)

Generate a few small placeholder episodes (all marked `policy: "scripted"`; needs `ffmpeg` on the
PATH) into the git-ignored `flux_space/site/sample_episodes/`, then build them:

```bash
python3 flux_space/site/generate_placeholders.py
python3 flux_space/site/build.py \
  --input flux_space/site/sample_episodes \
  --output flux_space/site/dist-preview \
  --allow-scripted
```

### 4. Serve the built site locally

```bash
python3 flux_space/site/serve.py --dir flux_space/site/dist-preview --port 8080
```

### 5. Run tests

```bash
python3 -m unittest discover -s flux_space/site/tests -v
```

The tests use only the standard library and generate their own episodes and placeholder Three.js
modules under `flux_space/site/.test_tmp/`, so they pass on a fresh checkout without fetched assets
or `sample_episodes/`. They also run under the repo's `uv run pytest -q`.
