---
title: FLUX 3 Action
emoji: 🤖
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
startup_duration_timeout: 1h
pinned: false
short_description: Live 3D robot rollouts with FLUX 3 Action
---

# FLUX 3 Action — Live 3D Simulation

Runs [`black-forest-labs/flux-3-action-droid`](https://huggingface.co/black-forest-labs/flux-3-action-droid)
(`variants/gd-fp8r`, eager / `compile=False`) live in pure `mujoco==3.5.0` (isolated CPU OSMesa
subprocess) across 7 MolmoSpaces THOR scenes: 4 kitchens, Pick & Place (`pick_and_place_ep003`,
`pick_and_place_ep015`), Open (`open_ep008`) and Close (`close_ep001`), and 3 living rooms,
Pick & Place (`pick_and_place_ep033`), Close (`close_ep120`) and Open (`open_ep330`), plus 2
workbench scenes built from robosuite models (`robosuite_bins`: put the can in the red bin;
`robosuite_pegs`: put the square nut on the square peg). The workbench scenes are outside the
policy's household/office training data and are tagged that way in the picker.

- Pick a scene from **Scenes** (top right), edit or keep the prefilled instruction, and press **Run**
  to watch the robot move live in the interactive Three.js 3D MuJoCo scene (or live 2D camera view
  when WebGL is unavailable) while the three policy camera tiles (`Ext Left`, `Wrist`, `Ext Right`)
  update as the policy runs.
- Switching scenes resets the CPU MuJoCo simulator cleanly without reloading the FLUX 3 Action policy.
- Uses ZeroGPU (`@spaces.GPU`) strictly for policy predictions while MuJoCo physics and camera
  rendering run on CPU in an isolated worker process.
- Requires Space secret `HF_TOKEN` (set in Space Settings) to download the gated model weights.

The code lives in the [`flux_space/live/`](https://github.com/black-forest-labs/flux-action/tree/main/flux_space/live)
folder of [flux-action](https://github.com/black-forest-labs/flux-action); this file is also the
Space card.

## How it works

- `app.py`: Gradio app with custom static routes for the page in `static/`. It never imports
  MuJoCo or OpenGL: Mesa's LLVM and Triton's LLVM crash when both load in one process.
- `policy_runner.py`: loads the policy and runs each prediction under `@spaces.GPU`.
- `sim_worker.py` + `sim.py`: MuJoCo physics, success checks and the 3-camera DROID rig in a
  subprocess; scenes come from `scenes_bundle.tar.gz` (extracted to `_scene_cache/`).
- `static/`: the page (`index.html`, `app.js`, `viewer3d.js`, `styles.css`) and
  `static/scenes/catalog.json` with per-scene `scene_3d.json`.
- `tools/`: `fetch_assets.py` and `publish.py` (below); `export_bundle.py` and
  `build_robosuite_scenes.py` rebuild the scenes with the MolmoSpaces harness in
  [`flux_space/sim/`](https://github.com/black-forest-labs/flux-action/tree/main/flux_space/sim) (see its README for the venv and the recorded runs).

## Files kept on Hugging Face

Binaries and large files are not in git; the Space repo holds them. Fetch them into `flux_space/live/`
(they are git-ignored) before running locally:

```bash
python flux_space/live/tools/fetch_assets.py                                   # black-forest-labs/flux-3-action-space
python flux_space/live/tools/fetch_assets.py --repo-id OTHER/SPACE --revision COMMIT
```

This fetches `scenes_bundle.tar.gz`, `static/scenes/*.glb.gz`, the scene thumbnails, the robosuite
meshes and textures, and the Three.js modules in `static/vendor/three/`, then checks that every file
in its manifest (`required_assets()` in `tools/fetch_assets.py`) is present. A private Space needs a
read token (`hf auth login` or `HF_TOKEN`).

To rebuild the scenes, fetch first (so a later fetch cannot overwrite your rebuilt files), then
unpack the bundle, rebuild in place and repack it, using the same directory for `--out-root`:

```bash
python flux_space/live/tools/fetch_assets.py
mkdir -p flux_space/sim/data/bundle && tar xzf flux_space/live/scenes_bundle.tar.gz -C flux_space/sim/data/bundle
flux_space/sim/.venv/bin/python flux_space/live/tools/build_robosuite_scenes.py \
    --out-root flux_space/sim/data/bundle --web-out flux_space/sim/data/web
tar czf flux_space/live/scenes_bundle.tar.gz -C flux_space/sim/data/bundle assets scenes
```

`build_robosuite_scenes.py` reuses the robot from `scenes/pick_and_place_ep003/` of the unpacked
bundle; copy the browser files it writes to `--web-out` into `static/scenes/`. `tools/export_bundle.py --out-root flux_space/sim/data/bundle` adds or replaces a THOR scene
the same way. Update `static/scenes/catalog.json` if you add a scene.

## Run locally

`FLUX_STUB_POLICY=1` replaces the policy with a CPU stub (no GPU, no weights), so you can check the
page, the stream, scene switching and Stop on a laptop. Python 3.12:

```bash
uv venv --python 3.12 flux_space/live/.venv
uv pip install --python flux_space/live/.venv gradio==6.33.1 mujoco==3.5.0 torch "numpy>=2.0,<2.3" \
    scipy opencv-python-headless imageio huggingface_hub
flux_space/live/.venv/bin/python flux_space/live/tools/fetch_assets.py
cd flux_space/live && FLUX_STUB_POLICY=1 .venv/bin/python app.py         # http://127.0.0.1:7860
```

To run the real policy (CUDA GPU, `pip install -r flux_space/live/requirements.txt` plus `gradio==6.33.1`),
put the repo's `src/` on the path (`PYTHONPATH=../../src` from `flux_space/live/`) and drop `FLUX_STUB_POLICY`.
`FLUX_MODEL_REPO` and `FLUX_MODEL_SUBFOLDER` select other weights.

## Publish to the Space

The Space imports `flux_action` from its root. `tools/publish.py` stages the files git tracks in this
folder, a copy of the tracked `src/flux_action` files and the repo's `LICENSE` and `NOTICE` in
`flux_space/live/.publish/` and prints the upload command (`hf` is the `huggingface_hub` CLI):

```bash
python flux_space/live/tools/publish.py --dry-run          # list what would be uploaded
python flux_space/live/tools/publish.py                    # --repo-id OTHER/SPACE for another Space
hf upload black-forest-labs/flux-3-action-space flux_space/live/.publish . --repo-type space \
    --delete 'flux_action/**' --commit-message "Sync from flux-action <commit>"
```

Files kept on Hugging Face stay as they are on the Space. After rebuilding one of them (fetch first,
see above), pass `--with-assets` to `publish.py` to upload the local copies of the manifest files too. Remove `flux_space/live/.publish/`
afterwards.

## Credits

The kitchen and living-room scenes are built from [AI2-THOR](https://ai2thor.allenai.org/) iTHOR and
ProcTHOR-10k houses (Allen Institute for AI) as packaged by
[MolmoSpaces](https://github.com/allenai/molmospaces), with the `franka_droid` robot from
MolmoSpaces. The scene and object assets are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (MolmoSpaces code: Apache-2.0).
Changes made here: each episode's house is flattened into one MuJoCo scene
(`scenes_bundle.tar.gz`, `tools/export_bundle.py`). For the browser, collision-only, ceiling and
distant geometry (more than 5.5 m from the workspace) is removed, textures are downsized to at most
512 px, and the result is converted to glTF (`static/scenes/*.glb.gz`) and rendered to thumbnails.

The workbench, bins, pegs, nuts, can, milk carton and cereal box in `robosuite_bins` and
`robosuite_pegs` are adapted from [robosuite](https://github.com/ARISE-Initiative/robosuite) v1.5.1
(MIT licence, Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and
Learning Lab; full text in `tools/robosuite_assets/LICENSE`). Changes: the nuts are scaled 1.5x and the
pegs 1.5x in width so the DROID gripper can handle them, the can is scaled 1.3x, and the textures are
downsized to at most 512 px. The scenes are rebuilt with `tools/build_robosuite_scenes.py`.

The page layout is adapted from [amazon-far/Ora](https://github.com/amazon-far/Ora) (Apache-2.0;
`static/LICENSE-ORA`). It bundles [Three.js](https://threejs.org/) r170 (MIT;
`static/vendor/three/LICENSE-THREE`) and the Instrument Sans and IBM Plex Mono fonts (SIL OFL 1.1;
`static/fonts/OFL-*.txt`).
