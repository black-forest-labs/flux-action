"""Standalone pure-MuJoCo simulator for MolmoSpaces pick_and_place_ep003.

Zero dependency on ``molmo-spaces``: loads the exported ``scene_bundle.tar.gz``
(XML + meshes + textures + initial state + camera specs) directly with ``mujoco``.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Any

# Use OSMesa CPU software rendering on headless Linux (HF ZeroGPU Space).
# On macOS (local dev), MuJoCo uses native CGL automatically.
if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "osmesa"

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

SPACE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = SPACE_DIR / "scenes_bundle.tar.gz"
SCENE_CACHE_DIR = SPACE_DIR / "_scene_cache"
DEFAULT_SCENE_ID = "pick_and_place_ep003"

VIEW_HW: tuple[int, int] = (360, 640)
COMPOSITE_HW: tuple[int, int] = (540, 640)
ROBOTIQ_MAX_QPOS: float = 0.824033
ROBOTIQ_MAX_CTRL: float = 255.0
VIDEO_FPS: int = 15

FR3_JOINT_LIMITS: np.ndarray = np.array(
    [
        [-2.7437, 2.7437],
        [-1.7837, 1.7837],
        [-2.9007, 2.9007],
        [-3.0421, -0.1518],
        [-2.8065, 2.8065],
        [0.5445, 4.5169],
        [-3.0159, 3.0159],
    ],
    dtype=np.float32,
)


def ensure_scene_extracted(
    bundle_path: Path = BUNDLE_PATH,
    cache_dir: Path = SCENE_CACHE_DIR,
) -> Path:
    """Extract ``scenes_bundle.tar.gz`` into a local cache directory once."""
    marker = cache_dir / ".extracted_v3"
    stamp = f"ok {bundle_path.stat().st_size}\n" if bundle_path.is_file() else None
    if (
        marker.is_file()
        and (stamp is None or marker.read_text() == stamp)
        and (cache_dir / "scenes" / DEFAULT_SCENE_ID / "scene.xml").is_file()
    ):
        return cache_dir
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Scene bundle not found: {bundle_path}")
    if cache_dir.exists():
        import shutil

        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tf:
        tf.extractall(cache_dir, filter="data")
    marker.write_text(stamp or "ok\n")
    return cache_dir


def compose_droid_views(wrist: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Compose three (360, 640, 3) RGB uint8 views into the (540, 640, 3) DROID composite."""
    half_w, half_h = VIEW_HW[1] // 2, VIEW_HW[0] // 2
    left_half = cv2.resize(left, (half_w, half_h), interpolation=cv2.INTER_LINEAR)
    right_half = cv2.resize(right, (half_w, half_h), interpolation=cv2.INTER_LINEAR)
    bottom = np.concatenate([left_half, right_half], axis=1)
    return np.ascontiguousarray(np.concatenate([wrist, bottom], axis=0), dtype=np.uint8)


def encode_views_jpeg_b64(
    views: dict[str, np.ndarray],
    *,
    width: int = 480,
    height: int = 270,
    quality: int = 80,
) -> dict[str, str]:
    """Encode left/wrist/right RGB uint8 views into compact JPEG data URLs for browser tiles."""
    out: dict[str, str] = {}
    for key in ("left", "wrist", "right"):
        rgb = views[key]
        if rgb.shape[1] != width or rgb.shape[0] != height:
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError(f"Failed to JPEG-encode camera view {key!r}")
        out[key] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return out


def _body_world_pose(data: mujoco.MjData, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pos (3,), rot_mat (3, 3))`` in world coordinates."""
    pos = data.xpos[body_id].copy()
    rot = data.xmat[body_id].reshape(3, 3).copy()
    return pos, rot


def _camera_world_vectors(
    data: mujoco.MjData,
    ref_body_id: int,
    camera_offset: np.ndarray,
    camera_quaternion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute world ``(pos, forward, up)`` matching MolmoSpaces ``CameraManager``."""
    ref_pos, ref_rot = _body_world_pose(data, ref_body_id)
    pos_world = ref_rot @ camera_offset + ref_pos
    q = camera_quaternion / np.linalg.norm(camera_quaternion)
    cam_rot = R.from_quat(q, scalar_first=True).as_matrix()
    world_rot = ref_rot @ cam_rot
    forward = -world_rot[:, 2]
    up = world_rot[:, 1]
    return pos_world, forward, up


def _pos_quat_to_mat(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 3] = pos
    mat[:3, :3] = R.from_quat(quat_wxyz, scalar_first=True).as_matrix()
    return mat


def _body_descendant_ids(model: mujoco.MjModel, root_body_id: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for b in range(model.nbody):
        p = int(model.body_parentid[b])
        if p != b:
            children.setdefault(p, []).append(b)
    out: set[int] = set()
    stack = [root_body_id]
    while stack:
        b = stack.pop()
        if b in out:
            continue
        out.add(b)
        stack.extend(children.get(b, []))
    return out


class StandaloneKitchenSim:
    """Pure-MuJoCo simulation environment supporting pick_and_place, pick, open, close and place_on_peg scenes."""

    def __init__(self, scene_id: str = DEFAULT_SCENE_ID, scene_dir: Path | None = None) -> None:
        self.scene_id = str(scene_id or DEFAULT_SCENE_ID)
        if scene_dir is not None:
            self.scene_dir = Path(scene_dir)
        else:
            root = ensure_scene_extracted()
            self.scene_dir = root / "scenes" / self.scene_id
        if not (self.scene_dir / "scene.xml").is_file():
            raise FileNotFoundError(
                f"Unknown scene_id {self.scene_id!r} (missing {self.scene_dir / 'scene.xml'})"
            )

        self.meta: dict[str, Any] = json.loads((self.scene_dir / "scene_meta.json").read_text())
        self.task_type: str = str(self.meta.get("task_type", "pick_and_place"))
        self.init_state = dict(np.load(self.scene_dir / "init_state.npz"))

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_dir / "scene.xml"))
        self.data = mujoco.MjData(self.model)

        self.n_substeps = int(self.meta["n_ctrl_steps_per_policy"]) * int(self.meta["n_sim_steps_per_ctrl"])
        self.arm_qpos_adr = np.array(self.meta["arm_qpos_adr"], dtype=np.int32)
        self.gripper_qpos_adr = int(self.meta["gripper_qpos_adr"])

        self.cameras: dict[str, dict[str, Any]] = {}
        for cam in self.meta["cameras"]:
            bid = int(self.model.body(cam["reference_body_name"]).id)
            self.cameras[cam["name"]] = {
                "ref_body_id": bid,
                "offset": np.array(cam["camera_offset"], dtype=np.float64),
                "quat": np.array(cam["camera_quaternion"], dtype=np.float64),
                "fov": float(cam["fov"]),
            }

        self.robot_root_body_id = int(self.model.body(self.meta["robot_root_body_name"]).id)
        self.pickup_body_id: int = -1
        self.receptacle_body_id: int = -1
        self._pickup_bodies: set[int] = set()
        self._receptacle_bodies: set[int] = set()
        self._pickup_weight: float = 0.0
        self._receptacle_start_pose: np.ndarray = np.eye(4, dtype=np.float64)
        self._supported_rel_poses: list[np.ndarray] = []
        self._pickup_start_z: float = 0.0
        self._succ_pos_threshold: float = 0.05
        self._open_joints: list[tuple[int, float]] = []
        self._close_joint: tuple[int, float] | None = None
        self._task_success_threshold: float = 0.15
        self._nut_body_id: int = -1
        self._nut_bodies: set[int] = set()

        if self.task_type == "pick_and_place":
            self.pickup_body_id = int(self.model.body(self.meta["pickup_obj_name"]).id)
            self.receptacle_body_id = int(self.model.body(self.meta["place_receptacle_name"]).id)
            self._pickup_bodies = _body_descendant_ids(self.model, self.pickup_body_id)
            self._receptacle_bodies = _body_descendant_ids(self.model, self.receptacle_body_id)
            self._pickup_weight = float(
                sum(self.model.body_mass[b] for b in self._pickup_bodies) * abs(self.model.opt.gravity[2])
            )
            sp = np.array(self.meta["place_receptacle_start_pose"], dtype=np.float64)
            self._receptacle_start_pose = _pos_quat_to_mat(sp[:3], sp[3:7])
        elif self.task_type == "pick":
            self.pickup_body_id = int(self.model.body(self.meta["pickup_obj_name"]).id)
            self._pickup_start_z = float(self.meta.get("pickup_obj_start_z", 0.0))
            self._succ_pos_threshold = float(self.meta.get("succ_pos_threshold", 0.05))
        elif self.task_type == "open":
            self._task_success_threshold = float(self.meta.get("task_success_threshold", 0.15))
            for jc in self.meta.get("open_joints", []):
                r0, r1 = float(jc["range"][0]), float(jc["range"][1])
                span = abs(r1 - r0)
                if span > 1e-9:
                    self._open_joints.append((int(jc["qpos_adr"]), span))
        elif self.task_type == "place_on_peg":
            self._nut_body_id = int(self.model.body(self.meta["nut_obj_name"]).id)
            self._nut_bodies = _body_descendant_ids(self.model, self._nut_body_id)
        elif self.task_type == "close":
            self._task_success_threshold = float(self.meta.get("task_success_threshold", 0.85))
            jc = self.meta.get("close_joint")
            if jc:
                r0, r1 = float(jc["range"][0]), float(jc["range"][1])
                span = abs(r1 - r0)
                if span > 1e-9:
                    self._close_joint = (int(jc["qpos_adr"]), span)

        self._renderer: mujoco.Renderer | None = None
        self._scene_option = mujoco.MjvOption()
        self._scene_option.sitegroup[:] = 0
        self.reset()

    @property
    def default_prompt(self) -> str:
        return str(self.meta["default_prompt"])

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_state["qpos"]
        self.data.qvel[:] = self.init_state["qvel"]
        self.data.ctrl[:] = self.init_state["ctrl"]
        if self.model.nmocap > 0:
            self.data.mocap_pos[:] = self.init_state["mocap_pos"]
            self.data.mocap_quat[:] = self.init_state["mocap_quat"]
        mujoco.mj_forward(self.model, self.data)
        self._supported_rel_poses.clear()

    def get_robot_state(self) -> np.ndarray:
        """Return 8D float32 DROID state ``[arm_qpos (7, rad), gripper_closed_frac (1)]``."""
        arm = self.data.qpos[self.arm_qpos_adr].astype(np.float32)
        grip_q = float(self.data.qpos[self.gripper_qpos_adr])
        grip_frac = np.float32(np.clip(grip_q / ROBOTIQ_MAX_QPOS, 0.0, 1.0))
        return np.concatenate([arm, np.array([grip_frac], dtype=np.float32)])

    def resolve_body_ids(self, body_names: list[str]) -> np.ndarray:
        """Map MuJoCo body names to integer body IDs for fast per-step pose extraction."""
        ids: list[int] = []
        missing: list[str] = []
        for name in body_names:
            bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))
            if bid < 0:
                missing.append(name)
            else:
                ids.append(bid)
        if missing:
            raise KeyError(f"Unknown MuJoCo body name(s) in scene: {missing[:5]}")
        return np.asarray(ids, dtype=np.int32)

    def get_body_poses(self, body_ids: np.ndarray) -> np.ndarray:
        """Return ``(N, 7)`` float32 ``[x, y, z, qx, qy, qz, qw]`` world poses for ``body_ids``."""
        n = len(body_ids)
        out = np.empty((n, 7), dtype=np.float32)
        if n == 0:
            return out
        pos = self.data.xpos[body_ids]
        qwxyz = self.data.xquat[body_ids]
        norm = np.linalg.norm(qwxyz, axis=1, keepdims=True)
        safe_q = np.where(norm > 1e-12, qwxyz / np.maximum(norm, 1e-12), np.array([[1.0, 0.0, 0.0, 0.0]]))
        out[:, :3] = pos
        out[:, 3] = safe_q[:, 1]
        out[:, 4] = safe_q[:, 2]
        out[:, 5] = safe_q[:, 3]
        out[:, 6] = safe_q[:, 0]
        return out

    def step_action(self, action_8d: np.ndarray) -> None:
        """Apply one 8D DROID policy action ``[7 arm rad, 1 gripper closed_frac]`` for 1 policy step."""
        act = np.asarray(action_8d, dtype=np.float32).reshape(8)
        arm_ctrl = np.clip(act[:7], FR3_JOINT_LIMITS[:, 0], FR3_JOINT_LIMITS[:, 1])
        grip_ctrl = float(np.clip(act[7], 0.0, 1.0)) * ROBOTIQ_MAX_CTRL
        self.data.ctrl[:7] = arm_ctrl
        self.data.ctrl[7] = grip_ctrl
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)

    def _ensure_renderer(self, width: int = VIEW_HW[1], height: int = VIEW_HW[0]) -> mujoco.Renderer:
        if self._renderer is None or self._renderer.width != width or self._renderer.height != height:
            self.close_renderer()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width, max_geom=10000)
        return self._renderer

    def close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def render_camera(
        self,
        camera_name: str,
        *,
        width: int = VIEW_HW[1],
        height: int = VIEW_HW[0],
    ) -> np.ndarray:
        """Render RGB uint8 ``(height, width, 3)`` from one of the 3 robot-mounted cameras."""
        cam_cfg = self.cameras[camera_name]
        pos, forward, up = _camera_world_vectors(
            self.data, cam_cfg["ref_body_id"], cam_cfg["offset"], cam_cfg["quat"]
        )
        renderer = self._ensure_renderer(width=width, height=height)
        prev_fov = float(self.model.vis.global_.fovy)
        self.model.vis.global_.fovy = cam_cfg["fov"]
        try:
            mjv_cam = mujoco.MjvCamera()
            mjv_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            renderer.update_scene(self.data, camera=mjv_cam, scene_option=self._scene_option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
            for gl_cam in renderer.scene.camera:
                gl_cam.pos = pos
                gl_cam.forward = forward
                gl_cam.up = up
            frame = renderer.render()
        finally:
            self.model.vis.global_.fovy = prev_fov
        return np.ascontiguousarray(frame, dtype=np.uint8)

    def render_policy_views(self) -> dict[str, np.ndarray]:
        """Render all three DROID policy cameras at (360, 640, 3)."""
        return {
            "wrist": self.render_camera("wrist_camera"),
            "left": self.render_camera("exo_camera_1"),
            "right": self.render_camera("exo_camera_2"),
        }

    def check_success(self) -> dict[str, Any]:
        """Dispatch task-specific MolmoSpaces success check."""
        if self.task_type == "pick_and_place":
            return self._check_pick_and_place_success()
        if self.task_type == "pick":
            return self._check_pick_success()
        if self.task_type == "open":
            return self._check_open_success()
        if self.task_type == "close":
            return self._check_close_success()
        if self.task_type == "place_on_peg":
            return self._check_place_on_peg_success()
        return {"success": False}

    def _check_pick_success(self) -> dict[str, Any]:
        """Check PickTask success (robot-only contact + lift height >= succ_pos_threshold)."""
        robot_collision = False
        non_robot_collision = False
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            r1 = int(self.model.body_rootid[int(self.model.geom_bodyid[con.geom1])])
            r2 = int(self.model.body_rootid[int(self.model.geom_bodyid[con.geom2])])
            if (r1 == self.pickup_body_id) ^ (r2 == self.pickup_body_id):
                other = r1 if r1 != self.pickup_body_id else r2
                if other == self.robot_root_body_id:
                    robot_collision = True
                else:
                    non_robot_collision = True
                    break
        only_robot = robot_collision and not non_robot_collision
        lift_height = float(self.data.xpos[self.pickup_body_id][2] - self._pickup_start_z)
        success = bool(only_robot and lift_height >= self._succ_pos_threshold)
        return {
            "success": success,
            "only_robot_collision": bool(only_robot),
            "lift_height_m": round(lift_height, 4),
            "threshold_m": self._succ_pos_threshold,
        }

    def _check_open_success(self) -> dict[str, Any]:
        """Check OpeningTask ('open') success: max joint opening fraction >= threshold."""
        best = 0.0
        for qadr, span in self._open_joints:
            pct = abs(float(self.data.qpos[qadr])) / span
            if pct > best:
                best = pct
        success = bool(best >= self._task_success_threshold)
        return {
            "success": success,
            "percent_open": round(best, 4),
            "threshold": self._task_success_threshold,
        }

    def _check_close_success(self) -> dict[str, Any]:
        """Check OpeningTask ('close') success: 1 - joint opening fraction >= threshold."""
        if self._close_joint is None:
            return {"success": False}
        qadr, span = self._close_joint
        pct_open = abs(float(self.data.qpos[qadr])) / span
        reward = 1.0 - pct_open
        success = bool(reward >= self._task_success_threshold)
        return {
            "success": success,
            "percent_closed": round(reward, 4),
            "threshold": self._task_success_threshold,
        }

    def _check_place_on_peg_success(self) -> dict[str, Any]:
        """Nut is around the peg and resting low on it, and the robot has let go.

        Around the peg: the nut ring centre is within ``peg_xy_tolerance_m`` of the peg axis
        (closer than the ring's inner radius, so the peg passes through the hole). Resting low:
        the ring centre is at most ``peg_max_rest_height_m`` above the table and the nut is
        roughly flat (tilt <= ``peg_max_tilt_rad``).
        """
        robot_contact = False
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if (b1 in self._nut_bodies) ^ (b2 in self._nut_bodies):
                other = b2 if b1 in self._nut_bodies else b1
                if int(self.model.body_rootid[other]) == self.robot_root_body_id:
                    robot_contact = True
                    break
        pos, rot = _body_world_pose(self.data, self._nut_body_id)
        peg_xy = np.asarray(self.meta["peg_xy"], dtype=np.float64)
        xy_dist = float(np.linalg.norm(pos[:2] - peg_xy))
        height = float(pos[2] - float(self.meta["table_top_z"]))
        tilt = float(np.arccos(np.clip(rot[2, 2], -1.0, 1.0)))
        around = xy_dist <= float(self.meta["peg_xy_tolerance_m"])
        low = height <= float(self.meta["peg_max_rest_height_m"]) and tilt <= float(
            self.meta["peg_max_tilt_rad"]
        )
        success = bool(around and low and not robot_contact)
        return {
            "success": success,
            "around_peg": bool(around),
            "resting_low": bool(low),
            "robot_contact": bool(robot_contact),
            "xy_dist_m": round(xy_dist, 4),
            "height_above_table_m": round(height, 4),
            "tilt_rad": round(tilt, 4),
        }

    def _check_pick_and_place_success(self) -> dict[str, Any]:
        """Check PickAndPlaceTask success (object supported by receptacle, released, upright)."""
        # 1. Contact-force support check
        upward_force = 0.0
        robot_contact = False
        c_force = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            r1 = int(self.model.body_rootid[b1])
            r2 = int(self.model.body_rootid[b2])

            # Robot-object contact check
            if (r1 == self.pickup_body_id) ^ (r2 == self.pickup_body_id):
                other = r1 if r1 != self.pickup_body_id else r2
                if other == self.robot_root_body_id:
                    robot_contact = True

            # Pickup-receptacle support force check
            if (b1 in self._pickup_bodies and b2 in self._receptacle_bodies) or (
                b2 in self._pickup_bodies and b1 in self._receptacle_bodies
            ):
                mujoco.mj_contactForce(self.model, self.data, ci, c_force)
                # Contact normal points from geom1 to geom2 in world frame (con.frame[0:3])
                normal = con.frame[:3]
                # Force on geom2 is +c_force[0]*normal; force on pickup body:
                sign = 1.0 if b2 in self._pickup_bodies else -1.0
                f_world_z = sign * c_force[0] * normal[2]
                if f_world_z > 0.0:
                    upward_force += f_world_z

        weight_thresh = float(self.meta["receptacle_supported_weight_frac"]) * self._pickup_weight
        supported = upward_force >= weight_thresh if self._pickup_weight > 0 else False

        # Geometric fallback: potato center close above bowl center in XY & Z
        p_pos, p_rot = _body_world_pose(self.data, self.pickup_body_id)
        r_pos, r_rot = _body_world_pose(self.data, self.receptacle_body_id)
        xy_dist = float(np.linalg.norm(p_pos[:2] - r_pos[:2]))
        z_diff = float(p_pos[2] - r_pos[2])
        if not supported and xy_dist < 0.09 and -0.02 <= z_diff <= 0.12:
            supported = True

        # Relative-pose carry-forward
        p_mat = np.eye(4, dtype=np.float64)
        p_mat[:3, :3], p_mat[:3, 3] = p_rot, p_pos
        r_mat = np.eye(4, dtype=np.float64)
        r_mat[:3, :3], r_mat[:3, 3] = r_rot, r_pos
        rel_pose = np.linalg.solve(r_mat, p_mat)

        if supported:
            self._supported_rel_poses.append(rel_pose.copy())
        elif self._supported_rel_poses:
            pos_thr = float(self.meta["carry_forward_rel_pos_threshold"])
            rot_thr = float(self.meta["carry_forward_rel_rot_threshold"])
            for stored in self._supported_rel_poses:
                pd = float(np.linalg.norm(rel_pose[:3, 3] - stored[:3, 3]))
                rd = float(R.from_matrix(rel_pose[:3, :3] @ stored[:3, :3].T).magnitude())
                if pd <= pos_thr and rd <= rot_thr:
                    supported = True
                    break

        # Receptacle displacement & tilt
        disp = np.linalg.inv(self._receptacle_start_pose) @ r_mat
        pos_disp = float(np.linalg.norm(disp[:3, 3]))
        r_diff_world = r_mat[:3, :3] @ self._receptacle_start_pose[:3, :3].T
        diff_up = r_diff_world @ np.array([0.0, 0.0, 1.0])
        tilt = float(np.arccos(np.clip(diff_up[2], -1.0, 1.0)))

        success = bool(
            supported
            and not robot_contact
            and pos_disp <= float(self.meta["max_place_receptacle_pos_displacement"])
            and tilt <= float(self.meta["max_place_receptacle_rot_displacement"])
        )
        return {
            "success": success,
            "supported": bool(supported),
            "robot_contact": bool(robot_contact),
            "xy_dist_m": xy_dist,
            "receptacle_pos_disp_m": pos_disp,
            "receptacle_tilt_rad": tilt,
        }


def write_browser_mp4(path: Path, frames: list[np.ndarray], *, fps: int = VIDEO_FPS) -> None:
    """Write H.264 / yuv420p / faststart MP4 playable directly in web browsers."""
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    ) as writer:
        for frame in frames:
            writer.append_data(frame)


def render_trajectory_mp4(
    qpos_traj: np.ndarray,
    mocap_pos_traj: np.ndarray,
    mocap_quat_traj: np.ndarray,
    out_path: Path,
    *,
    sim: StandaloneKitchenSim | None = None,
    include_wrist_pip: bool = True,
    fps: int = VIDEO_FPS,
) -> Path:
    """Render an episode trajectory to an H.264 MP4 on CPU (outside @spaces.GPU)."""
    owned = sim is None
    if sim is None:
        sim = StandaloneKitchenSim()
    frames: list[np.ndarray] = []
    try:
        n_frames = len(qpos_traj)
        for i in range(n_frames):
            sim.data.qpos[:] = qpos_traj[i]
            if sim.model.nmocap > 0:
                sim.data.mocap_pos[:] = mocap_pos_traj[i]
                sim.data.mocap_quat[:] = mocap_quat_traj[i]
            mujoco.mj_forward(sim.model, sim.data)
            exo1 = sim.render_camera("exo_camera_1")
            if include_wrist_pip:
                wrist = sim.render_camera("wrist_camera")
                # Picture-in-picture wrist view in bottom-right corner
                pip_w, pip_h = 208, 117
                pip = cv2.resize(wrist, (pip_w, pip_h), interpolation=cv2.INTER_LINEAR)
                frame = exo1.copy()
                h, w = frame.shape[:2]
                pad = 8
                y0, y1 = h - pip_h - pad, h - pad
                x0, x1 = w - pip_w - pad, w - pad
                cv2.rectangle(frame, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (240, 244, 248), 2)
                frame[y0:y1, x0:x1] = pip
                frames.append(frame)
            else:
                frames.append(exo1)
        write_browser_mp4(out_path, frames, fps=fps)
    finally:
        if owned:
            sim.close_renderer()
    return out_path
