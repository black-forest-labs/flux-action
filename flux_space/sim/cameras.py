"""Geometry-only right-side exterior camera (exo_camera_2) audit and fallback selection.

Written geometric clear rule applied identically to all episodes (no policy results used):
A right-side camera view is considered CLEAR iff ALL of the following hold on the initial
(reset) MuJoCo scene geometry:
  1. Near-camera occlusion: fraction of non-robot pixels with depth < 0.35 m is <= 0.20.
  2. Central near occlusion: fraction of non-robot pixels with depth < 0.45 m in the
     central 60% x 60% crop is <= 0.25.
  3. Target visibility: primary task target (articulated moving part for open/close,
     pickup object for pick/pick_and_place) occupies >= 0.0005 (0.05%) of pixels.
  4. Gripper visibility: robot gripper geoms occupy >= 0.005 (0.5%) of pixels.
  5. Receptacle visibility (pick_and_place only): place receptacle occupies >= 0.001 (0.1%).
  6. Shoulder line-of-sight: ray from robot shoulder (fr3_link0 + [0, 0, 0.35]) to the
     camera center does not hit a non-robot geom before reaching the camera.

If the default EXO_CAMERA_2_SPEC is clear, it is kept unchanged. Otherwise a short
fixed-order list of plausible DROID right-side camera positions (all y < 0 in fr3_link0
frame, looking at the workspace center [0.58, 0.0, 0.09]) is checked and the first clear
position is selected. If none is clear, the default spec is kept and flagged unresolved.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

# Default symmetric right-shoulder DROID camera mirroring exo_camera_1 across y=0.
EXO_CAMERA_2_DEFAULT_SPEC: dict[str, Any] = {
    "name": "exo_camera_2",
    "type": "robot_mounted",
    "reference_body_names": ["robot_0/fr3_link0"],
    "camera_offset": [0.1, -0.57, 0.66],
    "lookat_offset": [0.0, 0.0, 0.08],
    "camera_quaternion": [0.8190819, 0.4262906, -0.1240973, -0.363292],
    "fov": 71.0,
    "record_depth": False,
}

# Workspace center intersected by exo_camera_1 and default exo_camera_2 in fr3_link0 frame.
WORKSPACE_LOOKAT_LOCAL: tuple[float, float, float] = (0.58, 0.0, 0.09)

# Written clear-rule thresholds.
MAX_NEAR_BLOCKER_035: float = 0.20
MAX_CENTER_NEAR_045: float = 0.25
MIN_TARGET_VIS: float = 0.0005
MIN_GRIPPER_VIS: float = 0.005
MIN_RECEPTACLE_VIS: float = 0.001


def make_exo_camera_2_spec(
    camera_offset: tuple[float, float, float] | list[float],
    *,
    lookat_local: tuple[float, float, float] = WORKSPACE_LOOKAT_LOCAL,
    fov: float = 71.0,
) -> dict[str, Any]:
    """Build a right-handed RobotMountedCameraSpec dict aimed at ``lookat_local`` with Z-up."""
    off = np.asarray(camera_offset, dtype=np.float64)
    target = np.asarray(lookat_local, dtype=np.float64)
    fwd = target - off
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-6:
        raise ValueError("camera_offset and lookat_local must be distinct")
    fwd = fwd / fwd_norm

    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-6:
        raise ValueError("camera forward vector is collinear with Z-up")
    right = right / right_norm
    up = np.cross(right, fwd)

    # MolmoSpaces camera convention: forward = -Z, up = +Y, right = +X.
    rot_mat = np.column_stack([right, up, -fwd])
    quat_wxyz = R.from_matrix(rot_mat).as_quat(scalar_first=True)
    return {
        "name": "exo_camera_2",
        "type": "robot_mounted",
        "reference_body_names": ["robot_0/fr3_link0"],
        "camera_offset": [round(float(x), 4) for x in off],
        "lookat_offset": [0.0, 0.0, 0.08],
        "camera_quaternion": [round(float(x), 7) for x in quat_wxyz],
        "fov": float(fov),
        "record_depth": False,
    }


# Short fixed-order candidate list (default first, then 6 plausible DROID right-side positions).
EXO_CAMERA_2_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", dict(EXO_CAMERA_2_DEFAULT_SPEC)),
    ("right_inward", make_exo_camera_2_spec([0.10, -0.38, 0.66])),
    ("right_back_inward", make_exo_camera_2_spec([-0.12, -0.38, 0.66])),
    ("right_high_inward", make_exo_camera_2_spec([0.05, -0.36, 0.82])),
    ("right_back_high", make_exo_camera_2_spec([-0.18, -0.32, 0.82])),
    ("right_tight_back", make_exo_camera_2_spec([-0.25, -0.22, 0.72])),
    ("right_front_inward", make_exo_camera_2_spec([0.25, -0.35, 0.72])),
)


def _body_descendant_geom_ids(model: mujoco.MjModel, body_id: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for b in range(model.nbody):
        p = int(model.body_parentid[b])
        if p != b:
            children.setdefault(p, []).append(b)
    bodies: set[int] = set()
    stack = [body_id]
    while stack:
        b = stack.pop()
        if b in bodies:
            continue
        bodies.add(b)
        stack.extend(children.get(b, []))
    return {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies}


def _geom_mask_from_seg(seg: np.ndarray, geom_ids: set[int]) -> np.ndarray:
    is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    if not geom_ids:
        return np.zeros(seg.shape[:2], dtype=bool)
    return is_geom & np.isin(seg[..., 0], np.fromiter(geom_ids, dtype=np.int32))


def _robot_and_gripper_geom_ids(
    model: mujoco.MjModel, robot_namespace: str = "robot_0/"
) -> tuple[set[int], set[int]]:
    robot_gids: set[int] = set()
    gripper_gids: set[int] = set()
    grip_prefix = f"{robot_namespace}gripper/"
    for g in range(model.ngeom):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
        if bname.startswith(robot_namespace):
            robot_gids.add(g)
            if bname.startswith(grip_prefix):
                gripper_gids.add(g)
    return robot_gids, gripper_gids


def _resolve_target_geom_ids(
    model: mujoco.MjModel, ep_task: dict[str, Any]
) -> tuple[set[int], set[int] | None]:
    primary_bid = None
    if ep_task.get("joint_name"):
        try:
            primary_bid = int(model.jnt_bodyid[model.joint(ep_task["joint_name"]).id])
        except KeyError:
            pass
    if primary_bid is None and ep_task.get("pickup_obj_name"):
        try:
            primary_bid = int(model.body(ep_task["pickup_obj_name"]).id)
        except KeyError:
            pass
    primary_gids = _body_descendant_geom_ids(model, primary_bid) if primary_bid is not None else set()

    rec_gids = None
    if ep_task.get("place_receptacle_name"):
        try:
            rec_bid = int(model.body(ep_task["place_receptacle_name"]).id)
            rec_gids = _body_descendant_geom_ids(model, rec_bid)
        except KeyError:
            pass
    return primary_gids, rec_gids


def evaluate_camera_clear(
    env,
    ep_task: dict[str, Any],
    cam_name: str,
    *,
    robot_namespace: str = "robot_0/",
) -> dict[str, Any]:
    """Evaluate the written geometric clear rule on ``cam_name`` at the current sim state."""
    model = env.current_model
    data = env.current_data
    robot_gids, gripper_gids = _robot_and_gripper_geom_ids(model, robot_namespace)
    target_gids, rec_gids = _resolve_target_geom_ids(model, ep_task)

    cam = env.camera_manager.registry[cam_name]
    cam_pos = np.asarray(cam.pos, dtype=np.float64)
    depth = env.render_depth_frame(cam_name)
    seg = env.render_segmentation_frame(cam_name)

    robot_mask = _geom_mask_from_seg(seg, robot_gids)
    gripper_mask = _geom_mask_from_seg(seg, gripper_gids)
    target_mask = _geom_mask_from_seg(seg, target_gids)
    non_robot_valid = (~robot_mask) & np.isfinite(depth) & (depth > 0.0)

    near_035 = float(np.mean(non_robot_valid & (depth < 0.35)))
    h, w = depth.shape
    ch0, ch1 = int(h * 0.2), int(h * 0.8)
    cw0, cw1 = int(w * 0.2), int(w * 0.8)
    center_near_045 = float(np.mean(non_robot_valid[ch0:ch1, cw0:cw1] & (depth[ch0:ch1, cw0:cw1] < 0.45)))

    target_vis = float(np.mean(target_mask))
    gripper_vis = float(np.mean(gripper_mask))
    rec_vis = float(np.mean(_geom_mask_from_seg(seg, rec_gids))) if rec_gids is not None else None

    base_bid = model.body(f"{robot_namespace}fr3_link0").id
    shoulder_pos = data.xpos[base_bid] + data.xmat[base_bid].reshape(3, 3) @ np.array([0.0, 0.0, 0.35])
    vec = cam_pos - shoulder_pos
    dist = float(np.linalg.norm(vec))
    los_blocked = False
    los_hit_body = "clear"
    if dist > 1e-4:
        direction = vec / dist
        geomid = np.array([-1], dtype=np.int32)
        hit_d = float(mujoco.mj_ray(model, data, shoulder_pos, direction, None, 1, -1, geomid))
        hit_gid = int(geomid[0])
        if 0.0 < hit_d < dist - 0.03 and hit_gid not in robot_gids:
            los_blocked = True
            if 0 <= hit_gid < model.ngeom:
                los_hit_body = (
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[hit_gid]))
                    or f"geom_{hit_gid}"
                )

    reasons: list[str] = []
    if near_035 > MAX_NEAR_BLOCKER_035:
        reasons.append(f"near_035={near_035:.3f}>{MAX_NEAR_BLOCKER_035:.2f}")
    if center_near_045 > MAX_CENTER_NEAR_045:
        reasons.append(f"center_near_045={center_near_045:.3f}>{MAX_CENTER_NEAR_045:.2f}")
    if target_vis < MIN_TARGET_VIS:
        reasons.append(f"target_vis={target_vis:.5f}<{MIN_TARGET_VIS}")
    if gripper_vis < MIN_GRIPPER_VIS:
        reasons.append(f"gripper_vis={gripper_vis:.5f}<{MIN_GRIPPER_VIS}")
    if rec_vis is not None and rec_vis < MIN_RECEPTACLE_VIS:
        reasons.append(f"rec_vis={rec_vis:.5f}<{MIN_RECEPTACLE_VIS}")
    if los_blocked:
        reasons.append(f"los_blocked({los_hit_body})")

    return {
        "clear": len(reasons) == 0,
        "reasons": reasons,
        "near_035": round(near_035, 4),
        "center_near_045": round(center_near_045, 4),
        "target_vis": round(target_vis, 5),
        "gripper_vis": round(gripper_vis, 5),
        "rec_vis": round(rec_vis, 5) if rec_vis is not None else None,
        "los_blocked": los_blocked,
        "los_hit_body": los_hit_body,
    }


def apply_exo_camera_2_spec(env, spec: dict[str, Any]) -> None:
    """Register or replace ``exo_camera_2`` in ``env.camera_manager`` with ``spec``."""
    env.camera_manager.add_robot_mounted_camera_with_quaternion(
        env,
        camera_name=str(spec.get("name", "exo_camera_2")),
        reference_body_names=list(spec["reference_body_names"]),
        camera_offset=np.asarray(spec["camera_offset"], dtype=np.float32),
        camera_quaternion=np.asarray(spec["camera_quaternion"], dtype=np.float32),
        camera_fov=float(spec.get("fov", 71.0)),
    )


def select_exo_camera_2(
    env,
    ep_task: dict[str, Any],
    *,
    candidates: tuple[tuple[str, dict[str, Any]], ...] = EXO_CAMERA_2_CANDIDATES,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Select the first geometrically clear ``exo_camera_2`` spec from ``candidates``.

    Always evaluates ``candidates[0]`` (default) first. If no candidate is clear, returns
    ``candidates[0]`` with ``info["resolved"] = False``.
    """
    default_name, default_spec = candidates[0]
    default_metrics: dict[str, Any] | None = None
    temp_cam = "_exo_camera_2_probe"

    try:
        for idx, (cname, cspec) in enumerate(candidates):
            probe_spec = dict(cspec, name=temp_cam)
            apply_exo_camera_2_spec(env, probe_spec)
            metrics = evaluate_camera_clear(env, ep_task, temp_cam)
            if idx == 0:
                default_metrics = metrics
            if metrics["clear"]:
                chosen_spec = dict(cspec)
                info = {
                    "candidate_name": cname,
                    "changed_from_default": idx > 0,
                    "resolved": True,
                    "default_metrics": default_metrics,
                    "chosen_metrics": metrics,
                }
                return cname, chosen_spec, info
    finally:
        if temp_cam in env.camera_manager.registry.cameras:
            del env.camera_manager.registry.cameras[temp_cam]

    assert default_metrics is not None
    return (
        default_name,
        dict(default_spec),
        {
            "candidate_name": default_name,
            "changed_from_default": False,
            "resolved": False,
            "default_metrics": default_metrics,
            "chosen_metrics": default_metrics,
        },
    )
