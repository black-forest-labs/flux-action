# FLUX 3 Action simulator harness (MolmoSpaces / MuJoCo)

The simulator half of the FLUX 3 Action demo. It runs Ai2 MolmoSpaces `v0.2.9` (`franka_droid`: Franka FR3 + Robotiq 2F-85) in THOR-only (`ithor` / `procthor-10k`) MuJoCo scenes, driven over the OpenPI msgpack-over-WebSocket protocol of `src/flux_action/serving/robolab.py` and `src/flux_action/serving/protocol.py`. It records episodes, and `export_scene.py` turns them into the compact web scenes used by the live demo in [`../live`](../live).

It is a Python package (`flux_space.sim`) with its own Python 3.11 venv. Run every command from the repo root as `python -m flux_space.sim.<module>`. Downloaded assets, caches and outputs go to `flux_space/sim/data/` (git-ignored), or to `$FLUX_SIM_DATA_DIR` if set.

## 1. Setup (macOS arm64 / Linux CPU, Python 3.11)

Create the venv with MolmoSpaces `v0.2.9` pinned (`mujoco-warp<3.6` keeps `mujoco-warp` matched to `mujoco~=3.5.0`, so `mujoco-core>=4` does not replace `mujoco` on macOS):

```sh
uv venv --python 3.11 flux_space/sim/.venv
mkdir -p flux_space/sim/data/.tmp
TMPDIR="$PWD/flux_space/sim/data/.tmp" uv pip install --python flux_space/sim/.venv/bin/python \
  "molmo-spaces[mujoco] @ git+https://github.com/allenai/molmospaces.git@v0.2.9" \
  "mujoco~=3.5.0" "mujoco-warp<3.6" websockets msgpack-numpy imageio imageio-ffmpeg pytest
```

Check the THOR-only download size and fetch assets for the 4 MS-Bench v1 task sets (no Objaverse):

```sh
flux_space/sim/.venv/bin/python -m flux_space.sim.assets --check-size
flux_space/sim/.venv/bin/python -m flux_space.sim.assets --fetch --prefetch-episodes 10
```

Assets are stored under `flux_space/sim/data/cache/` and symlinked into `flux_space/sim/data/assets/` (~2.7 GB compressed download, ~10.3 GB extracted, no Objaverse).

## 2. One-Command Demo (Scripted Stand-In Server — NOT FLUX)

Runs a `franka_droid` Pick episode over real WebSocket msgpack against the clearly-labeled **scripted stand-in policy server (NOT FLUX)** and writes an episode folder `<output>/<episode_id>/` containing `video.mp4`, `inputs.mp4`, `poster.jpg`, `trajectory.npz`, and `result.json`:

```sh
flux_space/sim/.venv/bin/python -m flux_space.sim.run_episode \
  --with-standin \
  --task-set pick \
  --episode 0 \
  --max-steps 96 \
  --extract-frames \
  --output-dir flux_space/sim/data/outputs/pick_ep000_standin
```

### Episode Folder Output Format & 3D Scene Replay

Each recorded episode folder (`<output>/<episode_id>/`) contains:
- `video.mp4`: exterior view (`exo_camera_1`, `640x360`, H.264, `yuv420p`, `+faststart`)
- `inputs.mp4`: the three policy camera inputs (`1280x240`, H.264, `yuv420p`, `+faststart`)
- `poster.jpg`: poster frame from `video.mp4`
- `trajectory.npz`: `time (T,)`, `qpos (T, nq)`, `mocap_pos (T, nmocap, 3)`, `mocap_quat (T, nmocap, 4)`, `action (T-1, 8)`, `sim_ctrl_arm`, `sim_ctrl_gripper`
- `result.json`: web-page metadata (`episode_id`, `scene`, `task_set`, `prompt`, `seed`, `success`, `duration_s`, `steps`, `steps_per_prediction`, `policy`, `checkpoint`, `mean_inference_ms`, `simulator`, `simulator_version`, `created_at`) plus `scene_rebuild` and `model_geometry`

To reload the exact compiled MuJoCo model for 3D scene export or replay:

```python
import mujoco
from flux_space.sim.replay import load_episode_model

model, data, ctx = load_episode_model("flux_space/sim/data/outputs/pick_ep000_standin")
traj = ctx["trajectory"]
data.qpos[:] = traj["qpos"][24]
if model.nmocap > 0:
    data.mocap_pos[:] = traj["mocap_pos"][24]
    data.mocap_quat[:] = traj["mocap_quat"][24]
mujoco.mj_forward(model, data)
# ... inspect model meshes/textures/geoms & data.xpos/data.xmat ...
ctx["task"].close()
```

Or run the stand-in server in a separate terminal and connect with `--server-url`:

```sh
# Terminal 1 (scripted stand-in — NOT FLUX)
flux_space/sim/.venv/bin/python -m flux_space.sim.scripted_server --host 127.0.0.1 --port 8000

# Terminal 2
flux_space/sim/.venv/bin/python -m flux_space.sim.run_episode \
  --server-url ws://127.0.0.1:8000 \
  --checkpoint black-forest-labs/flux-3-action-droid:variants/gd-fp8r \
  --task-set pick \
  --episode 0 \
  --max-steps 96 \
  --output-dir flux_space/sim/data/outputs/pick_ep000_ws
```

## 3. Pointing at a Real `flux-action serve-robolab` Server (GPU)

On the GPU host (in the main `flux-action` environment), serve the DROID checkpoint (e.g. `variants/gd-fp8r` or `variants/sd-fp8r`):

```sh
uv run --extra serve flux-action serve-robolab \
  --checkpoint black-forest-labs/flux-3-action-droid \
  --subfolder variants/gd-fp8r \
  --port 8000
```

(If running on a remote GPU machine, forward port 8000 with `ssh -L 8000:127.0.0.1:8000 <gpu-host>`.)

Then run `flux_space.sim.run_episode` **unchanged** against that WebSocket URL (default `--steps-per-chunk 32`, 15 Hz, full benchmark horizon). `--checkpoint` names the served checkpoint in `result.json`; the FLUX RoboLab server does not report it, and a run without it is refused rather than recorded as FLUX:

```sh
flux_space/sim/.venv/bin/python -m flux_space.sim.run_episode \
  --server-url ws://127.0.0.1:8000 \
  --checkpoint black-forest-labs/flux-3-action-droid:variants/gd-fp8r \
  --task-set pick \
  --episode 0 \
  --end-on-success \
  --output-dir flux_space/sim/data/outputs/flux_pick_ep000
```

Override the instruction with `--prompt "pick up the kettle."`, change open-loop chunk execution length with `--steps-per-chunk 16`, or switch task sets (`pick`, `pick_and_place`, `close`, `open`).

## 4. 40-Episode Closed-Loop Test (MS-Bench v1 THOR)

4 MS-Bench v1 THOR task sets (`pick`, `pick_and_place`, `close`, `open`) × 10 episodes each = 40 episodes at 15 Hz (`policy_dt_ms=66.0`), 32-step chunks, 46s (`690`-step) horizon:

```sh
SERVER_URL="ws://127.0.0.1:8000"
CHECKPOINT="black-forest-labs/flux-3-action-droid:variants/gd-fp8r"  # must match the served checkpoint
OUT_ROOT="flux_space/sim/data/outputs/closed_loop_40"

for task_set in pick pick_and_place close open; do
  for ep in 0 1 2 3 4 5 6 7 8 9; do
    flux_space/sim/.venv/bin/python -m flux_space.sim.run_episode \
      --server-url "$SERVER_URL" \
      --checkpoint "$CHECKPOINT" \
      --task-set "$task_set" \
      --episode "$ep" \
      --steps-per-chunk 32 \
      --max-steps 690 \
      --end-on-success \
      --seed "$ep" \
      --output-dir "$OUT_ROOT/${task_set}_ep$(printf '%03d' "$ep")"
  done
done
```

Summarize success rates across all 40 episodes:

```sh
flux_space/sim/.venv/bin/python -c '
import glob, json
from collections import defaultdict
by_set = defaultdict(list)
for p in sorted(glob.glob("flux_space/sim/data/outputs/closed_loop_40/*/result.json")):
    r = json.load(open(p))
    by_set[r["task_set"]].append(bool(r["success"]))
total_ok, total_n = 0, 0
for ts, vals in sorted(by_set.items()):
    ok, n = sum(vals), len(vals)
    total_ok += ok; total_n += n
    print(f"{ts:15s}: {ok}/{n} ({100*ok/n:.1f}%)")
print(f"OVERALL        : {total_ok}/{total_n} ({100*total_ok/total_n:.1f}%)")
'
```

Optional 10-episode Pick ablation duplicating `exo_camera_1` into `observation/exterior_image_2_left`:

```sh
for ep in 0 1 2 3 4 5 6 7 8 9; do
  flux_space/sim/.venv/bin/python -m flux_space.sim.run_episode \
    --server-url "ws://127.0.0.1:8000" \
    --checkpoint black-forest-labs/flux-3-action-droid:variants/gd-fp8r \
    --task-set pick \
    --episode "$ep" \
    --steps-per-chunk 32 \
    --max-steps 690 \
    --end-on-success \
    --duplicate-exo1 \
    --seed "$ep" \
    --output-dir "flux_space/sim/data/outputs/ablation_dup_exo1/pick_ep$(printf '%03d' "$ep")"
done
```

## 5. Recorded Runs

The 40 FLUX closed-loop episodes behind the live demo are published as the Hugging Face dataset `black-forest-labs/flux-3-action-runs`, in the episode folder format above. To rebuild the web scenes from them:

```sh
hf download black-forest-labs/flux-3-action-runs --repo-type dataset \
  --local-dir flux_space/sim/data/outputs/flux_40
flux_space/sim/.venv/bin/python -m flux_space.sim.export_scene \
  --episode flux_space/sim/data/outputs/flux_40/pick_and_place_ep003 \
  --output flux_space/sim/data/web_export
```

See [`../live/README.md`](../live/README.md) for how the exported scenes become the live demo bundle.

## 6. Run Tests

```sh
flux_space/sim/.venv/bin/python -m pytest -q flux_space/sim/tests
```

The whole module skips when `cv2`, `mujoco`, `scipy` or `imageio` is not installed, so the repo's
`uv run pytest -q` (and CI) collects it but runs nothing. In the simulator venv, the physics and
replay tests skip unless MolmoSpaces and its `franka_droid` robot (plus the `pick`/`open` benchmark
assets) are present under `FLUX_SIM_DATA_DIR`; fetch them with `python -m flux_space.sim.assets --fetch`.

## Contract Summary

| Field | Value |
|---|---|
| Policy views | `observation/wrist_image_left`, `observation/exterior_image_1_left`, `observation/exterior_image_2_left` — uint8 RGB `(360, 640, 3)` |
| Composite | `(540, 640, 3)` (wrist top `360x640`; left + right exteriors half-res `180x320` below) |
| Arm joints | `observation/joint_position` float32 `(7,)` absolute radians, `fr3_joint1`..`fr3_joint7`, clamped to FR3 MJCF limits |
| Gripper | `observation/gripper_position` float32 `(1,)` closed fraction (`0.0 = open`, `1.0 = closed`); maps `qpos[0] / 0.824033` ↔ `ctrl = closed_fraction * 255.0` |
| Response key | Accepts both `"action"` (`src/flux_action/serving/robolab.py`) and `"actions"` (standard OpenPI) |
| Control | 15 Hz (`policy_dt_ms = 66.0`), default `steps_per_chunk = 32` |
