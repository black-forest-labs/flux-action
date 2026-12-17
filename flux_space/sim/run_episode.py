"""Run a MolmoSpaces ``franka_droid`` episode against an OpenPI/RoboLab policy server.

Works unchanged against:
  1. A real ``flux-action serve-robolab`` WebSocket URL (``--server-url ws://host:8000``), or
  2. The local scripted stand-in server (``--with-standin`` or ``--server-url`` pointing at
     ``flux_space.sim.scripted_server``).

Outputs (one folder per episode: ``<output>/<episode_id>/``):
  - ``video.mp4``: Exterior view (``exo_camera_1``), H.264, ``yuv420p``, ``+faststart``.
  - ``inputs.mp4``: The three policy input views (wrist, left, right), H.264, ``yuv420p``, ``+faststart``.
  - ``poster.jpg``: Poster frame from ``video.mp4``.
  - ``trajectory.npz``: Simulation ``time``, full ``qpos``, ``mocap_pos``, ``mocap_quat``, and
    applied ``action`` at every control step for 3D scene replay/export.
  - ``result.json``: Episode metadata, success flag, timings, and scene-rebuild details.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from .adapter import (
    ARM_DOF,
    DEFAULT_STEPS_PER_CHUNK,
    FR3_JOINT_NAMES,
    VIEW_HW,
    FluxRoboLabAdapter,
    OpenPIWebSocketClient,
    sim_gripper_qpos_to_closed_fraction,
)
from .assets import (
    ASSETS_DIR,
    OUTPUTS_DIR,
    TASK_SET_REL_DIRS,
    THOR_ONLY_VERSIONS,
)
from .replay import (
    EXO_CAMERA_2_SPEC,
    POLICY_DT_MS,
    build_episode_task,
    inspect_model_geometry,
)

log = logging.getLogger(__name__)

MOLMOSPACES_PINNED_VERSION = "0.2.9"
VIDEO_FPS = 15


def _draw_label(img: np.ndarray, text: str, *, bg_color=(18, 20, 26)) -> np.ndarray:
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(out, (0, 0), (tw + 14, th + baseline + 10), bg_color, -1)
    cv2.putText(out, text, (7, th + 5), font, scale, (240, 244, 248), thickness, cv2.LINE_AA)
    return out


def compose_inputs_frame(
    policy_views: dict[str, np.ndarray],
    *,
    duplicate_exo1: bool = False,
) -> np.ndarray:
    """Build a 1280x240 RGB frame showing the 3 policy camera inputs side-by-side."""
    panel_w, panel_h = 426, 240
    canvas = np.full((panel_h, 1280, 3), 16, dtype=np.uint8)
    right_lbl = "exterior_image_2_left (dup exo1)" if duplicate_exo1 else "exterior_image_2_left (right)"
    panels = [
        ("wrist_image_left (360x640)", policy_views["wrist"]),
        ("exterior_image_1_left (left)", policy_views["left"]),
        (right_lbl, policy_views["right"]),
    ]
    for idx, (label, img) in enumerate(panels):
        p = cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
        p = _draw_label(p, label)
        px = idx * (panel_w + 1)
        canvas[:, px : px + panel_w] = p
    return canvas


def _write_browser_mp4(path: Path, frames: list[np.ndarray], *, fps: int = VIDEO_FPS) -> None:
    """Write H.264 / yuv420p / faststart MP4 playable directly in web browsers."""
    with imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    ) as writer:
        for fr in frames:
            writer.append_data(fr)


class _BackgroundStandInServer:
    """Runs ``flux_space.sim.scripted_server`` in a background thread on an ephemeral localhost port."""

    def __init__(self, *, chunk_size: int = 32, response_key: str = "action") -> None:
        self.chunk_size = chunk_size
        self.response_key = response_key
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self.url: str = ""

    def start(self) -> str:
        from .scripted_server import serve_async

        bound_ports: list[int] = []

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)

            async def _main() -> None:
                ready = asyncio.Event()
                server_task = asyncio.create_task(
                    serve_async(
                        host="127.0.0.1",
                        port=0,
                        chunk_size=self.chunk_size,
                        response_key=self.response_key,
                        ready=ready,
                        bound_port_out=bound_ports,
                    )
                )
                self._task = server_task
                await ready.wait()
                self.url = f"ws://127.0.0.1:{bound_ports[0]}"
                self._ready.set()
                try:
                    await server_task
                except asyncio.CancelledError:
                    pass

            try:
                loop.run_until_complete(_main())
            except BaseException as exc:
                self._error = exc
                self._ready.set()
            finally:
                loop.close()

        self._thread = threading.Thread(target=_runner, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=15.0)
        if self._error is not None:
            raise RuntimeError(f"Stand-in server failed to start: {self._error}") from self._error
        if not self.url:
            raise RuntimeError("Stand-in server did not bind within 15s")
        return self.url

    def stop(self) -> None:
        if self._loop is not None and self._task is not None:
            self._loop.call_soon_threadsafe(self._task.cancel)
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def _extract_fr3_joint_limits(task) -> np.ndarray:
    """Read exact FR3 joint limits directly from the loaded MuJoCo model in canonical order."""
    model = task.env.current_model
    ns = task.config.robot_config.robot_namespace
    limits = np.zeros((ARM_DOF, 2), dtype=np.float32)
    for i, jname in enumerate(FR3_JOINT_NAMES):
        jid = model.joint(f"{ns}{jname}").id
        limits[i] = model.jnt_range[jid]
    return limits


def _resolve_policy_identity(
    server_meta: dict[str, Any],
    *,
    is_standin_flag: bool,
    checkpoint_override: str | None,
) -> tuple[str, str | None]:
    """Return ``(policy_label, checkpoint)`` where stand-in runs can NEVER be labeled ``'flux'``.

    A run only counts as FLUX when a checkpoint is known (``--checkpoint`` or the server's
    metadata); an unidentified policy raises instead of being recorded as FLUX.
    """
    is_scripted = (
        is_standin_flag
        or bool(server_meta.get("scripted"))
        or server_meta.get("is_flux") is False
        or "scripted" in str(server_meta.get("policy_name", "")).lower()
    )
    if is_scripted:
        return "scripted", None
    checkpoint = (
        checkpoint_override
        or server_meta.get("checkpoint")
        or (
            server_meta.get("serving_setup", {}).get("checkpoint")
            if isinstance(server_meta.get("serving_setup"), dict)
            else None
        )
    )
    if not checkpoint:
        raise ValueError(
            "Cannot identify the policy: the server sent no checkpoint and --checkpoint was not given. "
            "Pass --checkpoint (e.g. black-forest-labs/flux-3-action-droid:variants/gd-fp8r) for a FLUX "
            "server, or --with-standin for the scripted stand-in."
        )
    return "flux", str(checkpoint)


def _snapshot_sim_state(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    mocap_pos = data.mocap_pos.copy() if model.nmocap > 0 else np.zeros((0, 3), dtype=np.float64)
    mocap_quat = data.mocap_quat.copy() if model.nmocap > 0 else np.zeros((0, 4), dtype=np.float64)
    return float(data.time), data.qpos.copy(), mocap_pos, mocap_quat


def run_episode(
    *,
    task_set: str,
    episode_idx: int,
    server_url: str,
    output_dir: Path,
    episode_id: str | None = None,
    prompt_override: str | None = None,
    seed: int = 0,
    steps_per_chunk: int = DEFAULT_STEPS_PER_CHUNK,
    max_steps: int | None = None,
    duplicate_exo1: bool = False,
    auto_exo2_camera: bool = True,
    send_composite: bool = False,
    binary_gripper_threshold: float | None = None,
    end_on_success: bool = False,
    extract_frames: bool = False,
    is_standin: bool = False,
    checkpoint_override: str | None = None,
) -> dict[str, Any]:
    """Execute one MolmoSpaces ``franka_droid`` episode against ``server_url``."""
    t_total_start = time.perf_counter()

    t_setup_start = time.perf_counter()
    task, obs, ep, resolved_max_steps = build_episode_task(
        task_set=task_set,
        episode_idx=episode_idx,
        seed=seed,
        policy_dt_ms=POLICY_DT_MS,
        img_resolution=(VIEW_HW[1], VIEW_HW[0]),
        duplicate_exo1=duplicate_exo1,
        exo_camera_2_spec=None if auto_exo2_camera else EXO_CAMERA_2_SPEC,
        auto_select_exo2=auto_exo2_camera,
        max_steps=max_steps,
    )
    chosen_exo2_spec = getattr(task, "_exo_camera_2_spec", None) or dict(EXO_CAMERA_2_SPEC)
    exo2_selection = getattr(task, "_exo_camera_2_selection", None)
    setup_s = time.perf_counter() - t_setup_start

    prompt = prompt_override if prompt_override is not None else task.get_task_description()
    joint_limits = _extract_fr3_joint_limits(task)
    model = task.env.current_model
    data = task.env.current_data
    geom_stats = inspect_model_geometry(model)

    scene_xml_path = getattr(task.env, "current_scene_path", None)
    scene_xml_rel = None
    if scene_xml_path:
        try:
            scene_xml_rel = str(Path(scene_xml_path).resolve().relative_to(ASSETS_DIR.resolve()))
        except ValueError:
            scene_xml_rel = str(scene_xml_path)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_episode_id = episode_id or output_dir.name

    video_path = output_dir / "video.mp4"
    inputs_path = output_dir / "inputs.mp4"
    poster_path = output_dir / "poster.jpg"
    trajectory_path = output_dir / "trajectory.npz"
    result_path = output_dir / "result.json"

    exterior_frames: list[np.ndarray] = []
    input_frames: list[np.ndarray] = []
    traj_times: list[float] = []
    traj_qpos: list[np.ndarray] = []
    traj_mocap_pos: list[np.ndarray] = []
    traj_mocap_quat: list[np.ndarray] = []
    traj_actions: list[np.ndarray] = []
    traj_ctrl_arm: list[np.ndarray] = []
    traj_ctrl_grip: list[np.ndarray] = []

    step_ms_list: list[float] = []
    frame_compose_ms_list: list[float] = []
    init_arm = np.asarray(obs["qpos"]["arm"][:ARM_DOF], dtype=np.float32)
    min_arm = init_arm.copy()
    max_arm = init_arm.copy()
    grip_history: list[float] = [sim_gripper_qpos_to_closed_fraction(obs["qpos"]["gripper"])]
    success = bool(task.judge_success())
    steps_executed = 0

    try:
        with OpenPIWebSocketClient(server_url) as client:
            server_meta = dict(client.server_metadata)
            policy_name, checkpoint_val = _resolve_policy_identity(
                server_meta,
                is_standin_flag=is_standin,
                checkpoint_override=checkpoint_override,
            )
            adapter = FluxRoboLabAdapter(
                client,
                steps_per_chunk=steps_per_chunk,
                joint_limits=joint_limits,
                duplicate_exo1=duplicate_exo1,
                send_composite=send_composite,
                binary_gripper_threshold=binary_gripper_threshold,
            )

            for _step_idx in range(resolved_max_steps):
                # Record exact simulation state aligned with frame _step_idx.
                t_sim, qpos_snap, mpos_snap, mquat_snap = _snapshot_sim_state(model, data)
                traj_times.append(t_sim)
                traj_qpos.append(qpos_snap)
                traj_mocap_pos.append(mpos_snap)
                traj_mocap_quat.append(mquat_snap)

                sim_action, policy_views, _did_query = adapter.step(obs, prompt)

                t_frame = time.perf_counter()
                exterior_frames.append(policy_views["left"].copy())
                input_frames.append(compose_inputs_frame(policy_views, duplicate_exo1=duplicate_exo1))
                frame_compose_ms_list.append((time.perf_counter() - t_frame) * 1000.0)

                applied_action = np.concatenate(
                    [
                        sim_action["arm"].astype(np.float32),
                        (sim_action["gripper"].astype(np.float32) / 255.0),
                    ]
                )
                traj_actions.append(applied_action)
                traj_ctrl_arm.append(sim_action["arm"].astype(np.float32))
                traj_ctrl_grip.append(sim_action["gripper"].astype(np.float32))

                t_step = time.perf_counter()
                obs_raw, _reward, terminated, truncated, _info = task.step(sim_action)
                step_ms_list.append((time.perf_counter() - t_step) * 1000.0)

                obs = obs_raw[0] if isinstance(obs_raw, (list, tuple)) else obs_raw
                cur_arm = np.asarray(obs["qpos"]["arm"][:ARM_DOF], dtype=np.float32)
                min_arm = np.minimum(min_arm, cur_arm)
                max_arm = np.maximum(max_arm, cur_arm)
                grip_history.append(sim_gripper_qpos_to_closed_fraction(obs["qpos"]["gripper"]))
                steps_executed += 1
                success = bool(task.judge_success())

                if end_on_success and success:
                    break
                if bool(terminated) or bool(truncated):
                    break

            # Record terminal state + frame after the last control step.
            t_sim, qpos_snap, mpos_snap, mquat_snap = _snapshot_sim_state(model, data)
            traj_times.append(t_sim)
            traj_qpos.append(qpos_snap)
            traj_mocap_pos.append(mpos_snap)
            traj_mocap_quat.append(mquat_snap)

            final_views = {
                "wrist": obs["wrist_camera"],
                "left": obs["exo_camera_1"],
                "right": obs["exo_camera_1"] if duplicate_exo1 else obs["exo_camera_2"],
            }
            exterior_frames.append(final_views["left"].copy())
            input_frames.append(compose_inputs_frame(final_views, duplicate_exo1=duplicate_exo1))

            query_rtts_ms = [q.rtt_ms for q in adapter.queries]
            server_infer_ms = [q.server_infer_ms for q in adapter.queries if q.server_infer_ms is not None]
    finally:
        task.close()

    t_encode = time.perf_counter()
    _write_browser_mp4(video_path, exterior_frames, fps=VIDEO_FPS)
    _write_browser_mp4(inputs_path, input_frames, fps=VIDEO_FPS)
    imageio.imwrite(str(poster_path), exterior_frames[0], quality=90)
    np.savez_compressed(
        trajectory_path,
        time=np.asarray(traj_times, dtype=np.float64),
        qpos=np.asarray(traj_qpos, dtype=np.float64),
        mocap_pos=np.asarray(traj_mocap_pos, dtype=np.float64),
        mocap_quat=np.asarray(traj_mocap_quat, dtype=np.float64),
        action=np.asarray(traj_actions, dtype=np.float32),
        sim_ctrl_arm=np.asarray(traj_ctrl_arm, dtype=np.float32),
        sim_ctrl_gripper=np.asarray(traj_ctrl_grip, dtype=np.float32),
        control_hz=np.asarray(1000.0 / POLICY_DT_MS, dtype=np.float64),
        policy_dt_ms=np.asarray(POLICY_DT_MS, dtype=np.float64),
    )
    encode_s = time.perf_counter() - t_encode

    extracted_frame_paths: list[str] = []
    if extract_frames and exterior_frames:
        keyframes_dir = output_dir / "frames"
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        indices = sorted(
            {
                0,
                len(exterior_frames) // 4,
                len(exterior_frames) // 2,
                (3 * len(exterior_frames)) // 4,
                len(exterior_frames) - 1,
            }
        )
        for idx in indices:
            # Stack exterior (top) + inputs (bottom) for convenient visual inspection.
            ext_up = cv2.resize(exterior_frames[idx], (1280, 720), interpolation=cv2.INTER_LINEAR)
            combined = np.concatenate([ext_up, input_frames[idx]], axis=0)
            fpath = keyframes_dir / f"frame_{idx:04d}.png"
            imageio.imwrite(str(fpath), combined)
            extracted_frame_paths.append(str(fpath))

    total_s = time.perf_counter() - t_total_start
    step_ms_mean = float(np.mean(step_ms_list)) if step_ms_list else 0.0
    sim_fps = (1000.0 / step_ms_mean) if step_ms_mean > 0 else 0.0
    num_cameras = 2 if duplicate_exo1 else 3
    mean_infer_ms = (
        float(np.mean(server_infer_ms))
        if server_infer_ms
        else (float(np.mean(query_rtts_ms)) if query_rtts_ms else 0.0)
    )
    scene_id = f"{ep.scene_dataset}/{ep.data_split}/house_{int(ep.house_index)}"
    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    result: dict[str, Any] = {
        # Required demo web page contract fields:
        "episode_id": resolved_episode_id,
        "scene": scene_id,
        "task_set": task_set,
        "prompt": prompt,
        "seed": int(seed),
        "success": success,
        "duration_s": round(steps_executed * POLICY_DT_MS / 1000.0, 3),
        "steps": steps_executed,
        "steps_per_prediction": int(steps_per_chunk),
        "policy": policy_name,
        "checkpoint": checkpoint_val,
        "mean_inference_ms": round(mean_infer_ms, 3),
        "simulator": "molmospaces",
        "simulator_version": MOLMOSPACES_PINNED_VERSION,
        "mujoco_version": str(mujoco.__version__),
        "created_at": created_at,
        # Exact scene-rebuild specification for 3D replay/export:
        "scene_rebuild": {
            "molmospaces_version": MOLMOSPACES_PINNED_VERSION,
            "mujoco_version": str(mujoco.__version__),
            "asset_versions": THOR_ONLY_VERSIONS,
            "task_set": task_set,
            "benchmark_rel_dir": TASK_SET_REL_DIRS[task_set],
            "episode_idx": int(episode_idx),
            "house_index": int(ep.house_index),
            "scene_dataset": ep.scene_dataset,
            "data_split": ep.data_split,
            "scene_xml_rel": scene_xml_rel,
            "robot_name": "franka_droid",
            "robot_asset_version": THOR_ONLY_VERSIONS["robots"]["franka_droid"],
            "robot_namespace": "robot_0/",
            "seed": int(seed),
            "policy_dt_ms": POLICY_DT_MS,
            "img_resolution": [VIEW_HW[1], VIEW_HW[0]],
            "duplicate_exo1": duplicate_exo1,
            "exo_camera_2_spec": chosen_exo2_spec,
        },
        "exo_camera_2_selection": exo2_selection,
        "files": {
            "video": "video.mp4",
            "inputs": "inputs.mp4",
            "poster": "poster.jpg",
            "trajectory": "trajectory.npz",
            "result": "result.json",
        },
        "model_geometry": geom_stats,
        "episode_idx": int(episode_idx),
        "house_index": int(ep.house_index),
        "server_url": server_url,
        "server_metadata": server_meta,
        "max_steps": resolved_max_steps,
        "num_policy_queries": len(query_rtts_ms),
        "motion": {
            "joint_span_rad": [round(float(x), 4) for x in (max_arm - min_arm)],
            "joint_span_max_rad": round(float(np.max(max_arm - min_arm)), 4),
            "gripper_closed_min": round(float(min(grip_history)), 4),
            "gripper_closed_max": round(float(max(grip_history)), 4),
            "gripper_closed_span": round(float(max(grip_history) - min(grip_history)), 4),
        },
        "timings": {
            "total_s": round(total_s, 3),
            "setup_s": round(setup_s, 3),
            "sim_render_step_ms_mean": round(step_ms_mean, 2),
            "sim_render_steps_per_sec": round(sim_fps, 3),
            "camera_renders_per_sec": round(sim_fps * num_cameras, 3),
            "frame_compose_ms_mean": round(
                float(np.mean(frame_compose_ms_list)) if frame_compose_ms_list else 0.0, 2
            ),
            "policy_rtt_ms_mean": round(float(np.mean(query_rtts_ms)) if query_rtts_ms else 0.0, 2),
            "server_infer_ms_mean": round(mean_infer_ms, 3),
            "video_and_traj_write_s": round(encode_s, 3),
        },
        "episode_dir": output_dir.name,
        "extracted_frames": extracted_frame_paths,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a MolmoSpaces franka_droid episode against a FLUX RoboLab or stand-in WS server."
    )
    parser.add_argument(
        "--task-set",
        default="pick",
        choices=sorted(TASK_SET_REL_DIRS.keys()),
        help="MS-Bench v1 THOR task set",
    )
    parser.add_argument("--episode", type=int, default=0, help="Episode index in the task set")
    parser.add_argument("--episode-id", type=str, default=None, help="Episode folder/record ID")
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional prompt override (defaults to benchmark episode description)",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=None,
        help="OpenPI/RoboLab WebSocket URL (e.g. ws://127.0.0.1:8000). Works unchanged with serve-robolab.",
    )
    parser.add_argument(
        "--with-standin",
        action="store_true",
        help="Start the local SCRIPTED STAND-IN server (NOT FLUX) on localhost and connect to it.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Checkpoint recorded in result.json for real FLUX runs, required unless the server reports one "
            "(e.g. black-forest-labs/flux-3-action-droid:variants/gd-fp8r; ignored/null for scripted)"
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--steps-per-chunk",
        type=int,
        default=DEFAULT_STEPS_PER_CHUNK,
        help="Actions executed per policy prediction (default: 32)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override episode horizon in 15 Hz steps (default: benchmark task_horizon_sec)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Episode output folder (defaults to $FLUX_SIM_DATA_DIR/outputs/<episode_id>)",
    )
    parser.add_argument(
        "--duplicate-exo1",
        action="store_true",
        help="Duplicate exo_camera_1 into exterior_image_2_left (ablation mode)",
    )
    parser.add_argument(
        "--fixed-exo2-camera",
        action="store_true",
        help="Disable geometry-based exo_camera_2 occlusion fallback and always use default EXO_CAMERA_2_SPEC",
    )
    parser.add_argument(
        "--send-composite",
        action="store_true",
        help="Send pre-composed 540x640 observation/image instead of 3 separate views",
    )
    parser.add_argument(
        "--binary-gripper-threshold",
        type=float,
        default=None,
        help="Optional binary gripper threshold in [0, 1] (default: continuous)",
    )
    parser.add_argument(
        "--end-on-success",
        action="store_true",
        help="Terminate episode early once task.judge_success() is True",
    )
    parser.add_argument(
        "--extract-frames",
        action="store_true",
        help="Also save keyframe PNGs under <output-dir>/frames/",
    )
    args = parser.parse_args()

    if not args.server_url and not args.with_standin:
        parser.error("Provide --server-url ws://host:port or pass --with-standin")

    default_id = f"{args.task_set}_ep{args.episode:03d}" + ("_standin" if args.with_standin else "")
    episode_id = args.episode_id or (args.output_dir.name if args.output_dir else default_id)
    output_dir = args.output_dir or (OUTPUTS_DIR / episode_id)

    bg_server: _BackgroundStandInServer | None = None
    server_url = args.server_url
    using_standin = bool(args.with_standin and not server_url)
    if using_standin:
        bg_server = _BackgroundStandInServer(chunk_size=max(32, args.steps_per_chunk))
        server_url = bg_server.start()

    try:
        assert server_url is not None
        result = run_episode(
            task_set=args.task_set,
            episode_idx=args.episode,
            server_url=server_url,
            output_dir=output_dir,
            episode_id=episode_id,
            prompt_override=args.prompt,
            seed=args.seed,
            steps_per_chunk=args.steps_per_chunk,
            max_steps=args.max_steps,
            duplicate_exo1=args.duplicate_exo1,
            auto_exo2_camera=not args.fixed_exo2_camera,
            send_composite=args.send_composite,
            binary_gripper_threshold=args.binary_gripper_threshold,
            end_on_success=args.end_on_success,
            extract_frames=args.extract_frames,
            is_standin=using_standin,
            checkpoint_override=args.checkpoint,
        )
        print(json.dumps(result, indent=2))
    finally:
        if bg_server is not None:
            bg_server.stop()


if __name__ == "__main__":
    main()
