---
title: FLUX 3 Action
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: false
---

# FLUX 3 Action (Recorded Simulation Runs)

This Hugging Face Static Space hosts a static viewer for pre-recorded MuJoCo simulation
runs of **FLUX 3 Action** controlling a simulated Franka FR3 arm with a Robotiq 2F-85
gripper.

## Status and Honest Labelling

<!-- release-note -->
- **Recorded runs, not live**: every clip is a recorded FLUX 3 Action simulation episode,
  not live GPU inference. Typing in the instruction bar filters recorded instructions for
  the active scene and explicitly tells the visitor if an instruction has not been
  recorded.
- **Failures included**: the page displays the count of completed runs across all
  recorded FLUX 3 Action runs and includes failed episodes alongside completed ones (this
  is a small sample with an added right exterior camera, not a benchmark score). If only
  a selection of episodes is displayed, the full recorded count is shown explicitly.
- **Short completed runs**: completed runs stop the moment the simulator counts success
  (sometimes after 1 to 3 seconds) and hold the last recorded frame; no motion is
  invented or extended.
- **Scripted test episodes**: any episode whose policy is not `flux` is refused by the
  build script unless `--allow-scripted` is passed for local testing; when present, it is
  labelled `Scripted test motion, not FLUX` and excluded from the FLUX 3 Action
  completion count.

## Model and Code

- **Standalone code (Apache-2.0)**: https://github.com/black-forest-labs/flux-action
- **FLUX 3 Action weights collection**: https://huggingface.co/collections/black-forest-labs/flux-3-action
- **DROID policy checkpoint**: https://huggingface.co/black-forest-labs/flux-3-action-droid
- **Shared base encoders**: https://huggingface.co/black-forest-labs/flux-3-action-base
- **Model overview**: https://bfl.ai/models/flux-3-action
- **Documentation**: https://docs.bfl.ai/flux_3/flux3_action_overview

## Third-Party Credits & Licences

- **Playground UI adapted from amazon-far/Ora** — https://github.com/amazon-far/Ora
  - Pinned commit: `a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da`
  - Files adapted: `ora/playground/static/{index.html,app.css,app.js,icons.js}`
  - Licence: **Apache-2.0** (full licence, upstream `NOTICE` (`Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.`), and statement of changes included in `LICENSE-ORA`).
- **Ai2 MolmoSpaces (v0.2.9)** — https://github.com/allenai/molmospaces
  - Code licence: **Apache-2.0**
  - Note: the MolmoSpaces repository README includes an advisory stating that its
    artifacts are intended for research and educational use in accordance with Ai2's
    Responsible Use Guidelines.
- **AI2-THOR iTHOR and ProcTHOR-10k scenes and objects** (Allen Institute for AI, as packaged by
  MolmoSpaces for the MS-Bench v1 THOR task sets) — https://ai2thor.allenai.org/
  - Asset licence: **CC BY 4.0** — https://creativecommons.org/licenses/by/4.0/
  - Changes: the scenes were simulated in MuJoCo and rendered to the recorded videos and camera
    views; for the 3D view each house was converted to glTF (`scenes/*/scene.glb.gz`) with
    collision-only, ceiling and distant geometry (more than 5.5 m from the workspace) removed and
    textures downsized to at most 512 px.
- **MuJoCo** — https://mujoco.org/
  - Licence: **Apache-2.0**
- **Three.js (r170)** (bundled locally in `vendor/three/` for interactive 3D MuJoCo scene viewing) — https://threejs.org/
  - Licence: **MIT** (full licence text included in `vendor/three/LICENSE-THREE`).
- **Instrument Sans** (bundled locally in `fonts/` for UI typography) — https://github.com/Instrument/instrument-sans
  - Licence: **SIL Open Font License 1.1** (full licence text included in `fonts/OFL-InstrumentSans.txt`).
- **IBM Plex Mono** (bundled locally in `fonts/` for uppercase labels and telemetry) — https://github.com/IBM/plex
  - Licence: **SIL Open Font License 1.1** (full licence text included in `fonts/OFL-IBMPlexMono.txt`).
