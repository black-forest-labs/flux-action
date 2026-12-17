# FLUX 3 Action Space

The code behind the [FLUX 3 Action live demo](https://huggingface.co/spaces/black-forest-labs/flux-3-action-space):
FLUX 3 Action drives a simulated Franka arm in MuJoCo, and the page streams the rollout as a 3D scene.

| Folder | What it is |
|---|---|
| [`live/`](live) | The live Hugging Face Space: Gradio app, ZeroGPU policy runner, MuJoCo worker and the web page. Its `README.md` is also the Space card. |
| [`site/`](site) | A static viewer (`sdk: static` Space) that plays back recorded episodes in 3D, synced with the three camera views. |
| [`sim/`](sim) | The MolmoSpaces (MuJoCo) harness that records closed-loop episodes against a `flux-action serve-robolab` server and exports them as compact web scenes. |

`site/` shares the fonts, Three.js modules and the Ora notice in `live/static/`.

Large files are kept on Hugging Face, not in git:

- the Space's scene bundle, 3D scenes, thumbnails and robosuite meshes and textures stay in the Space repo
  `black-forest-labs/flux-3-action-space`; `python flux_space/live/tools/fetch_assets.py` downloads them;
- the 40 recorded FLUX closed-loop runs (MS-Bench v1 THOR) are the dataset `black-forest-labs/flux-3-action-runs`.

## Common tasks

- Run the page locally without a GPU: see [Run locally](live/README.md#run-locally) (`FLUX_STUB_POLICY=1`).
- Publish to the Space: `python flux_space/live/tools/publish.py`, then the `hf upload` command it prints;
  see [Publish to the Space](live/README.md#publish-to-the-space).
- Record episodes or rebuild scenes: set up the simulator venv in [`sim/README.md`](sim/README.md), then
  `flux_space/live/tools/export_bundle.py` and `flux_space/live/tools/build_robosuite_scenes.py` rebuild
  `scenes_bundle.tar.gz` and the per-scene files.
- Build the static site from recorded runs: `python -m flux_space.site.export_batch`, then `site/build.py`; see
  [`site/README.md`](site/README.md).

## Credits

- Scenes: [AI2-THOR](https://ai2thor.allenai.org/) iTHOR and ProcTHOR-10k houses and the `franka_droid` robot as
  packaged by [MolmoSpaces](https://github.com/allenai/molmospaces) (assets CC BY 4.0, code Apache-2.0).
- Workbench, bins, pegs and objects adapted from [robosuite](https://github.com/ARISE-Initiative/robosuite) v1.5.1
  (MIT; `live/tools/robosuite_assets/LICENSE`).
- Page layout adapted from [amazon-far/Ora](https://github.com/amazon-far/Ora) (Apache-2.0); the notice and the
  statement of changes are in `live/static/LICENSE-ORA`.
- [Three.js](https://threejs.org/) r170 (MIT) and the Instrument Sans and IBM Plex Mono fonts (SIL OFL 1.1).
