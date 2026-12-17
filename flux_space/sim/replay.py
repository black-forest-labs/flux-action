"""Rebuild a compiled MolmoSpaces MuJoCo model from a recorded episode folder and verify qpos replay.

Usage for the 3D scene exporter::

    from flux_space.sim.replay import load_episode_model, inspect_model_geometry

    model, data, ctx = load_episode_model("flux_space/sim/data/outputs/flux_40/pick_and_place_ep003")
    traj = ctx["trajectory"]  # np.load(episode_dir / "trajectory.npz")
    # Replay step k:
    data.qpos[:] = traj["qpos"][k]
    if model.nmocap > 0:
        data.mocap_pos[:] = traj["mocap_pos"][k]
        data.mocap_quat[:] = traj["mocap_quat"][k]
    mujoco.mj_forward(model, data)
    # When finished:
    ctx["task"].close()
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np

from .assets import get_benchmark_dir, setup_thor_resource_manager
from .cameras import (
    EXO_CAMERA_2_DEFAULT_SPEC,
    apply_exo_camera_2_spec,
    select_exo_camera_2,
)

POLICY_DT_MS = 66.0

# Symmetric right-shoulder DROID camera mirroring exo_camera_1 across the robot y=0 plane.
# Note: MolmoSpaces camera_configs.py:428 (commented out) had the x,y signs negated, which
# inverted the camera; this wxyz quaternion is the exact right-handed y-mirror of exo_camera_1.
EXO_CAMERA_2_SPEC: dict[str, Any] = dict(EXO_CAMERA_2_DEFAULT_SPEC)


def build_episode_task(
    *,
    task_set: str,
    episode_idx: int,
    seed: int = 0,
    policy_dt_ms: float = POLICY_DT_MS,
    img_resolution: tuple[int, int] = (640, 360),
    duplicate_exo1: bool = False,
    exo_camera_2_spec: dict[str, Any] | None = None,
    auto_select_exo2: bool = False,
    max_steps: int | None = None,
):
    """Build and reset a MolmoSpaces ``franka_droid`` task for ``(task_set, episode_idx)``.

    Returns ``(task, obs0, episode_spec, resolved_max_steps)``.
    """
    np.random.seed(seed)
    setup_thor_resource_manager(install_benchmarks=True)

    from molmo_spaces.configs.policy_configs import DummyPolicyConfig
    from molmo_spaces.configs.robot_configs import ActionNoiseConfig, FrankaRobotConfig
    from molmo_spaces.env.data_views import MlSpacesArticulationObject
    from molmo_spaces.evaluation.benchmark_schema import RobotMountedCameraSpec, load_all_episodes
    from molmo_spaces.evaluation.configs.evaluation_configs import JsonBenchmarkEvalConfig
    from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler

    class _TryFluxEvalConfig(JsonBenchmarkEvalConfig):
        robot_config: FrankaRobotConfig = FrankaRobotConfig()
        policy_config: DummyPolicyConfig = DummyPolicyConfig()
        policy_dt_ms: float = POLICY_DT_MS

    class _TryFluxEvalTaskSampler(JsonEvalTaskSampler):
        """Sets articulated joint start positions directly from episode_spec without Objaverse grasp lookups."""

        def set_joint_values(self, env) -> None:
            if "pickup_obj_name" not in self.episode_spec.task:
                return
            om = env.object_managers[env.current_batch_index]
            pickup_obj = om.get_object_by_name(self.episode_spec.task["pickup_obj_name"])
            if not isinstance(pickup_obj, MlSpacesArticulationObject):
                return
            target_joint_name = self.episode_spec.task.get("joint_name")
            if target_joint_name is None:
                return
            joint_names = list(pickup_obj.joint_names)
            target_joint_index = joint_names.index(target_joint_name)
            joint_start_position = self.episode_spec.task["joint_start_position"][0]
            pickup_obj.set_joint_position(target_joint_index, joint_start_position)

    benchmark_dir = get_benchmark_dir(task_set)
    episodes = load_all_episodes(benchmark_dir)
    if episode_idx < 0 or episode_idx >= len(episodes):
        raise IndexError(
            f"episode_idx={episode_idx} out of range for task_set={task_set!r} (0..{len(episodes) - 1})"
        )

    ep = episodes[episode_idx].model_copy(deep=True)
    ep.img_resolution = (int(img_resolution[0]), int(img_resolution[1]))
    cam_names = {c["name"] if isinstance(c, dict) else c.name for c in ep.cameras}
    active_exo2_spec: dict[str, Any] | None = None
    if not duplicate_exo1 and "exo_camera_2" not in cam_names:
        active_exo2_spec = (
            dict(exo_camera_2_spec) if exo_camera_2_spec is not None else dict(EXO_CAMERA_2_SPEC)
        )
        ep.cameras = list(ep.cameras) + [RobotMountedCameraSpec(**active_exo2_spec)]

    horizon_sec = float(ep.task.get("task_horizon_sec") or 30.0)
    resolved_max_steps = (
        int(max_steps) if max_steps is not None else int(round(horizon_sec * 1000.0 / policy_dt_ms))
    )

    cfg = _TryFluxEvalConfig()
    cfg.policy_dt_ms = float(policy_dt_ms)
    cfg.seed = int(seed)
    cfg.task_horizon = resolved_max_steps
    cfg.robot_config.action_noise_config = ActionNoiseConfig(enabled=False)

    sampler = _TryFluxEvalTaskSampler(cfg, ep)
    task = sampler.sample_task()
    obs_raw, _reset_info = task.reset()
    obs0 = obs_raw[0] if isinstance(obs_raw, (list, tuple)) else obs_raw

    exo2_selection: dict[str, Any] | None = None
    if auto_select_exo2 and not duplicate_exo1 and exo_camera_2_spec is None:
        _cname, chosen_spec, exo2_selection = select_exo_camera_2(task.env, ep.task)
        active_exo2_spec = chosen_spec
        if exo2_selection["changed_from_default"]:
            apply_exo_camera_2_spec(task.env, chosen_spec)
            ep.cameras = [
                RobotMountedCameraSpec(**chosen_spec)
                if (c["name"] if isinstance(c, dict) else c.name) == "exo_camera_2"
                else c
                for c in ep.cameras
            ]
            obs_refreshed = task.sensor_suite.get_observations(env=task.env, task=task)
            obs0 = obs_refreshed[0] if isinstance(obs_refreshed, (list, tuple)) else obs_refreshed

    task._exo_camera_2_spec = active_exo2_spec
    task._exo_camera_2_selection = exo2_selection
    return task, obs0, ep, resolved_max_steps


def load_episode_model(
    episode_dir: str | Path,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Rebuild the compiled MuJoCo ``(model, data, ctx)`` for a recorded episode folder.

    Reads ``<episode_dir>/result.json`` (and loads ``trajectory.npz`` if present) so an external
    3D scene exporter can inspect meshes/textures/geoms and replay ``qpos`` + ``mocap`` poses.
    Call ``ctx["task"].close()`` when done.
    """
    ep_dir = Path(episode_dir).resolve()
    result_path = ep_dir / "result.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"Missing result.json in episode directory: {ep_dir}")
    result = json.loads(result_path.read_text())
    rebuild = result["scene_rebuild"]

    task, _obs0, ep_spec, _max_steps = build_episode_task(
        task_set=str(rebuild["task_set"]),
        episode_idx=int(rebuild["episode_idx"]),
        seed=int(rebuild.get("seed", result.get("seed", 0))),
        policy_dt_ms=float(rebuild.get("policy_dt_ms", POLICY_DT_MS)),
        img_resolution=tuple(rebuild.get("img_resolution", [640, 360])),
        duplicate_exo1=bool(rebuild.get("duplicate_exo1", False)),
        exo_camera_2_spec=rebuild.get("exo_camera_2_spec"),
        max_steps=int(result.get("steps", 1)) or 1,
    )
    model = task.env.current_model
    data = task.env.current_data

    traj_path = ep_dir / "trajectory.npz"
    trajectory = dict(np.load(traj_path, allow_pickle=False)) if traj_path.is_file() else None
    ctx: dict[str, Any] = {
        "task": task,
        "episode_dir": ep_dir,
        "result": result,
        "episode_spec": ep_spec,
        "trajectory": trajectory,
    }
    return model, data, ctx


def inspect_model_geometry(model: mujoco.MjModel) -> dict[str, Any]:
    """Summarize compiled MuJoCo model mesh, texture, material, and body/geom sizes."""
    mesh_vert_bytes = int(model.mesh_vert.nbytes)
    mesh_normal_bytes = int(model.mesh_normal.nbytes)
    mesh_texcoord_bytes = int(model.mesh_texcoord.nbytes)
    mesh_face_bytes = int(model.mesh_face.nbytes)
    mesh_total_bytes = mesh_vert_bytes + mesh_normal_bytes + mesh_texcoord_bytes + mesh_face_bytes
    tex_data_bytes = int(model.tex_data.nbytes)
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nmocap": int(model.nmocap),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "nmat": int(model.nmat),
        "nmesh": int(model.nmesh),
        "nmeshvert": int(model.nmeshvert),
        "nmeshface": int(model.nmeshface),
        "mesh_bytes_total": mesh_total_bytes,
        "mesh_mb_total": round(mesh_total_bytes / (1024 * 1024), 2),
        "ntex": int(model.ntex),
        "tex_data_bytes": tex_data_bytes,
        "tex_data_mb": round(tex_data_bytes / (1024 * 1024), 2),
    }


def verify_trajectory_replay(
    episode_dir: str | Path,
    *,
    frame_idx: int = 24,
    camera_name: str = "exo_camera_1",
) -> dict[str, Any]:
    """Replay saved ``qpos``/``mocap`` at ``frame_idx`` and compare rendered frame against ``video.mp4``."""
    ep_dir = Path(episode_dir).resolve()
    model, data, ctx = load_episode_model(ep_dir)
    try:
        traj = ctx["trajectory"]
        assert traj is not None, f"Missing trajectory.npz in {ep_dir}"
        n_frames = int(traj["qpos"].shape[0])
        idx = max(0, min(frame_idx, n_frames - 1))

        data.qpos[:] = traj["qpos"][idx]
        if model.nmocap > 0 and traj["mocap_pos"].shape[1] == model.nmocap:
            data.mocap_pos[:] = traj["mocap_pos"][idx]
            data.mocap_quat[:] = traj["mocap_quat"][idx]
        mujoco.mj_forward(model, data)

        replayed_obs = ctx["task"].sensor_suite.get_observations(env=ctx["task"].env, task=ctx["task"])
        replayed_rgb = np.asarray(replayed_obs[camera_name], dtype=np.uint8)

        reader = imageio.get_reader(str(ep_dir / "video.mp4"))
        try:
            video_rgb = reader.get_data(idx)
        finally:
            reader.close()

        diff = np.abs(replayed_rgb.astype(np.float32) - video_rgb.astype(np.float32))
        geom_stats = inspect_model_geometry(model)
        return {
            "episode_dir": str(ep_dir),
            "frame_idx": idx,
            "camera_name": camera_name,
            "replayed_shape": list(replayed_rgb.shape),
            "video_shape": list(video_rgb.shape),
            "mean_abs_pixel_diff": round(float(diff.mean()), 3),
            "p95_abs_pixel_diff": round(float(np.percentile(diff, 95)), 3),
            "psnr_db": round(float(10.0 * np.log10((255.0**2) / max(float(np.mean(diff**2)), 1e-6))), 2),
            "geometry": geom_stats,
        }
    finally:
        ctx["task"].close()
