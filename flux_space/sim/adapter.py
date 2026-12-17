"""Client adapter bridging MolmoSpaces ``franka_droid`` and flux-action's RoboLab OpenPI-WS server.

Contract (verified against ``src/flux_action/serving/robolab.py`` and ``src/flux_action/data/schema.py``):
- Cameras: 3 uint8 RGB views of shape ``(360, 640, 3)``:
    * ``observation/wrist_image_left``
    * ``observation/exterior_image_1_left`` (left exterior)
    * ``observation/exterior_image_2_left`` (right exterior)
  which ``robolab.py:compose_views`` stacks into ``(540, 640, 3)`` (wrist full-res top,
  left + right exteriors half-res ``(180, 320)`` bottom).
- State:
    * ``observation/joint_position``: float32 ``(7,)`` absolute Franka FR3 joints in radians
      in canonical order ``fr3_joint1``..``fr3_joint7``.
    * ``observation/gripper_position``: float32 ``(1,)`` closed fraction in ``[0, 1]`` where
      ``0.0 = open`` and ``1.0 = closed`` (DROID dataset convention; the server flips internally).
- Prompt: task instruction string under ``prompt``.
- Response: ``{"action": float32 (chunk_size, 8)}`` (``robolab.py``) or
  ``{"actions": float32 (chunk_size, 8)}`` (standard OpenPI). Both keys are accepted.
- Control: absolute joint targets at 15 Hz, executing ``steps_per_chunk`` (default 32) steps
  per prediction before querying again.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .protocol_loader import load_repo_protocol

VIEW_HW: tuple[int, int] = (360, 640)
COMPOSITE_HW: tuple[int, int] = (540, 640)
ACTION_DIM: int = 8
ARM_DOF: int = 7
DEFAULT_CONTROL_HZ: float = 15.0
DEFAULT_STEPS_PER_CHUNK: int = 32

IMAGE_KEY = "observation/image"
VIEW_KEYS: tuple[str, str, str] = (
    "observation/wrist_image_left",
    "observation/exterior_image_1_left",
    "observation/exterior_image_2_left",
)

# Robotiq 2F-85 in MolmoSpaces franka_droid (pi_policy.py:127,163; franka_droid_view.py:40):
#   qpos["gripper"][0] ~ 0.003 (open) .. 0.824033 (closed)
#   ctrl["gripper"][0] = 0.0 (open) .. 255.0 (closed)
ROBOTIQ_MAX_QPOS: float = 0.824033
ROBOTIQ_MAX_CTRL: float = 255.0

FR3_JOINT_NAMES: tuple[str, ...] = tuple(f"fr3_joint{i + 1}" for i in range(ARM_DOF))

# Franka FR3 joint limits in radians (verified against MolmoSpaces franka_droid model.xml).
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


def resize_rgb_uint8(image: Any, hw: tuple[int, int] = VIEW_HW) -> np.ndarray:
    """Validate an RGB image and resize to ``(H, W, 3)`` contiguous uint8."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    target_h, target_w = hw
    if arr.shape[0] != target_h or arr.shape[1] != target_w:
        arr = cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def compose_droid_views(wrist: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Compose three ``(360, 640, 3)`` views into the ``(540, 640, 3)`` DROID composite.

    Layout matches ``src/flux_action/serving/robolab.py:compose_views``:
    wrist full-res ``(360, 640)`` on top; left and right exteriors half-res ``(180, 320)``
    side by side below.
    """
    wrist = resize_rgb_uint8(wrist, VIEW_HW)
    left = resize_rgb_uint8(left, VIEW_HW)
    right = resize_rgb_uint8(right, VIEW_HW)
    half_hw = (VIEW_HW[0] // 2, VIEW_HW[1] // 2)
    left_half = resize_rgb_uint8(left, half_hw)
    right_half = resize_rgb_uint8(right, half_hw)
    bottom = np.concatenate([left_half, right_half], axis=1)
    composite = np.concatenate([wrist, bottom], axis=0)
    assert composite.shape == (*COMPOSITE_HW, 3)
    return composite


def sim_gripper_qpos_to_closed_fraction(qpos_gripper: Any) -> float:
    """Convert MolmoSpaces Robotiq 2F-85 driver ``qpos`` -> DROID ``closed_fraction`` in ``[0, 1]``.

    ``0.0`` means fully open (``qpos == 0``), ``1.0`` means fully closed (``qpos >= 0.824033``).
    """
    arr = np.asarray(qpos_gripper, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Empty gripper qpos")
    val = float(arr[0])
    if not np.isfinite(val):
        raise ValueError(f"Non-finite gripper qpos: {val}")
    return float(np.clip(val / ROBOTIQ_MAX_QPOS, 0.0, 1.0))


def closed_fraction_to_sim_gripper_ctrl(
    closed_fraction: float,
    *,
    binary_threshold: float | None = None,
) -> np.ndarray:
    """Convert DROID ``closed_fraction`` (``0=open, 1=closed``) -> Robotiq 2F-85 ``ctrl`` in ``[0, 255]``.

    ``ctrl == 0.0`` opens the gripper; ``ctrl == 255.0`` closes it (``franka_droid_view.py:40``).
    """
    val = float(closed_fraction)
    if not np.isfinite(val):
        raise ValueError(f"Non-finite gripper closed_fraction: {val}")
    clipped = float(np.clip(val, 0.0, 1.0))
    if binary_threshold is not None:
        ctrl = ROBOTIQ_MAX_CTRL if clipped > binary_threshold else 0.0
    else:
        ctrl = clipped * ROBOTIQ_MAX_CTRL
    return np.array([ctrl], dtype=np.float32)


def clamp_arm_joints(
    joints: Any,
    *,
    joint_limits: np.ndarray = FR3_JOINT_LIMITS,
) -> np.ndarray:
    """Validate and clamp a 7D Franka FR3 joint vector to ``joint_limits``."""
    arr = np.asarray(joints, dtype=np.float32).reshape(-1)
    if arr.shape != (ARM_DOF,):
        raise ValueError(f"Expected {ARM_DOF} arm joints, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite arm joints: {arr}")
    limits = np.asarray(joint_limits, dtype=np.float32)
    if limits.shape != (ARM_DOF, 2):
        raise ValueError(f"Expected joint_limits shape ({ARM_DOF}, 2), got {limits.shape}")
    return np.clip(arr, limits[:, 0], limits[:, 1]).astype(np.float32)


def extract_action_chunk(
    response: dict[str, Any],
    *,
    expected_action_dim: int = ACTION_DIM,
) -> np.ndarray:
    """Extract float32 ``(chunk_size, 8)`` actions from either ``'action'`` or ``'actions'``."""
    if not isinstance(response, dict):
        raise TypeError(f"Policy response must be a dict, got {type(response).__name__}")
    if "action" in response:
        raw = response["action"]
    elif "actions" in response:
        raw = response["actions"]
    else:
        raise KeyError(f"Policy response missing 'action' or 'actions' key; keys present: {sorted(response)}")
    chunk = np.asarray(raw, dtype=np.float32)
    if chunk.ndim != 2 or chunk.shape[0] < 1 or chunk.shape[1] != expected_action_dim:
        raise ValueError(f"Expected action chunk shape (T>=1, {expected_action_dim}), got {chunk.shape}")
    if not np.isfinite(chunk).all():
        raise ValueError("Policy returned non-finite actions")
    return np.ascontiguousarray(chunk, dtype=np.float32)


def _select_camera_key(obs: dict[str, Any], candidates: tuple[str, ...]) -> str:
    for key in candidates:
        if key in obs:
            return key
    raise KeyError(f"None of camera keys {candidates} found in observation keys {sorted(obs)}")


def build_policy_observation(
    sim_obs: dict[str, Any],
    prompt: str,
    *,
    wrist_key: str | None = None,
    left_key: str | None = None,
    right_key: str | None = None,
    duplicate_exo1: bool = False,
    send_composite: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Convert a MolmoSpaces ``franka_droid`` observation dict into a RoboLab OpenPI request.

    Returns ``(request_dict, policy_views)`` where ``policy_views`` has keys
    ``"wrist"``, ``"left"``, ``"right"`` at ``(360, 640, 3)`` uint8 RGB for video logging.
    """
    if isinstance(sim_obs, (list, tuple)):
        sim_obs = sim_obs[0]

    w_key = wrist_key or _select_camera_key(sim_obs, ("wrist_camera", "wrist_camera_zed_mini"))
    l_key = left_key or _select_camera_key(sim_obs, ("exo_camera_1", "droid_shoulder_light_randomization"))
    if duplicate_exo1:
        r_key = l_key
    else:
        r_key = right_key or ("exo_camera_2" if "exo_camera_2" in sim_obs else l_key)

    wrist = resize_rgb_uint8(sim_obs[w_key], VIEW_HW)
    left = resize_rgb_uint8(sim_obs[l_key], VIEW_HW)
    right = resize_rgb_uint8(sim_obs[r_key], VIEW_HW)

    qpos = sim_obs["qpos"]
    joints = np.asarray(qpos["arm"][:ARM_DOF], dtype=np.float32).reshape(ARM_DOF)
    if not np.isfinite(joints).all():
        raise ValueError(f"Non-finite observed arm joints: {joints}")
    grip_closed = sim_gripper_qpos_to_closed_fraction(qpos["gripper"])

    request: dict[str, Any] = {
        "observation/joint_position": joints,
        "observation/gripper_position": np.array([grip_closed], dtype=np.float32),
        "prompt": str(prompt),
    }
    if send_composite:
        request[IMAGE_KEY] = compose_droid_views(wrist, left, right)
    else:
        request[VIEW_KEYS[0]] = wrist
        request[VIEW_KEYS[1]] = left
        request[VIEW_KEYS[2]] = right

    return request, {"wrist": wrist, "left": left, "right": right}


def action_vec_to_sim_action(
    action_vec: np.ndarray,
    *,
    joint_limits: np.ndarray = FR3_JOINT_LIMITS,
    binary_gripper_threshold: float | None = None,
) -> dict[str, np.ndarray]:
    """Convert one 8D policy action ``[7 arm joints (rad), 1 gripper closed_fraction]`` to sim dict."""
    arr = np.asarray(action_vec, dtype=np.float32).reshape(-1)
    if arr.shape != (ACTION_DIM,):
        raise ValueError(f"Expected {ACTION_DIM}D action vector, got shape {arr.shape}")
    arm = clamp_arm_joints(arr[:ARM_DOF], joint_limits=joint_limits)
    gripper = closed_fraction_to_sim_gripper_ctrl(float(arr[7]), binary_threshold=binary_gripper_threshold)
    return {"arm": arm, "gripper": gripper}


class OpenPIWebSocketClient:
    """Synchronous OpenPI msgpack-over-WebSocket client reusing ``src/flux_action/serving/protocol.py``."""

    def __init__(self, url: str, *, connect_timeout_s: float = 15.0) -> None:
        self.url = url if "://" in url else f"ws://{url}"
        self.connect_timeout_s = connect_timeout_s
        self._protocol = load_repo_protocol()
        self._packer = self._protocol.Packer()
        self._ws_cm = None
        self._ws = None
        self.server_metadata: dict[str, Any] = {}

    def connect(self) -> dict[str, Any]:
        from websockets.sync.client import connect

        if self._ws is not None:
            return self.server_metadata
        self._ws_cm = connect(
            self.url,
            open_timeout=self.connect_timeout_s,
            compression=None,
            max_size=None,
        )
        self._ws = self._ws_cm.__enter__()
        raw_meta = self._ws.recv()
        if isinstance(raw_meta, str):
            raise RuntimeError(f"Server sent text error on connect: {raw_meta}")
        meta = self._protocol.unpackb(raw_meta)
        self.server_metadata = dict(meta) if isinstance(meta, dict) else {"raw_metadata": meta}
        return self.server_metadata

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self._ws is None:
            self.connect()
        assert self._ws is not None
        self._ws.send(self._packer.pack(obs))
        reply = self._ws.recv()
        if isinstance(reply, str):
            raise RuntimeError(f"Policy server returned error frame:\n{reply}")
        return self._protocol.unpackb(reply)

    def close(self) -> None:
        if self._ws_cm is not None:
            try:
                self._ws_cm.__exit__(None, None, None)
            finally:
                self._ws_cm = None
                self._ws = None

    def __enter__(self) -> OpenPIWebSocketClient:
        self.connect()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


@dataclass
class QueryTelemetry:
    rtt_ms: float
    server_infer_ms: float | None
    chunk_len: int


class FluxRoboLabAdapter:
    """Stateful chunked client adapter driving a MolmoSpaces ``franka_droid`` episode."""

    def __init__(
        self,
        client: OpenPIWebSocketClient,
        *,
        steps_per_chunk: int = DEFAULT_STEPS_PER_CHUNK,
        joint_limits: np.ndarray = FR3_JOINT_LIMITS,
        duplicate_exo1: bool = False,
        send_composite: bool = False,
        binary_gripper_threshold: float | None = None,
    ) -> None:
        if steps_per_chunk < 1:
            raise ValueError(f"steps_per_chunk must be >= 1, got {steps_per_chunk}")
        self.client = client
        self.steps_per_chunk = int(steps_per_chunk)
        self.joint_limits = np.asarray(joint_limits, dtype=np.float32)
        self.duplicate_exo1 = duplicate_exo1
        self.send_composite = send_composite
        self.binary_gripper_threshold = binary_gripper_threshold
        self._buffer: np.ndarray | None = None
        self._buffer_idx: int = 0
        self.queries: list[QueryTelemetry] = []
        self.last_policy_views: dict[str, np.ndarray] | None = None

    def reset(self) -> None:
        self._buffer = None
        self._buffer_idx = 0
        self.queries.clear()
        self.last_policy_views = None

    def step(
        self, sim_obs: dict[str, Any], prompt: str
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], bool]:
        """Consume next action from chunk (querying server if needed).

        Returns ``(sim_action, policy_views, did_query_server)``.
        """
        request, policy_views = build_policy_observation(
            sim_obs,
            prompt,
            duplicate_exo1=self.duplicate_exo1,
            send_composite=self.send_composite,
        )
        self.last_policy_views = policy_views

        did_query = False
        effective_horizon = min(self.steps_per_chunk, len(self._buffer)) if self._buffer is not None else 0
        if self._buffer is None or self._buffer_idx >= effective_horizon:
            t0 = time.perf_counter()
            response = self.client.infer(request)
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            chunk = extract_action_chunk(response, expected_action_dim=ACTION_DIM)
            if self.steps_per_chunk > len(chunk):
                raise ValueError(
                    f"steps_per_chunk={self.steps_per_chunk} exceeds returned chunk length {len(chunk)}"
                )
            server_timing = response.get("server_timing") or {}
            server_infer_ms = float(server_timing["infer_ms"]) if "infer_ms" in server_timing else None
            self.queries.append(
                QueryTelemetry(rtt_ms=rtt_ms, server_infer_ms=server_infer_ms, chunk_len=len(chunk))
            )
            self._buffer = chunk
            self._buffer_idx = 0
            did_query = True

        assert self._buffer is not None
        action_vec = self._buffer[self._buffer_idx]
        self._buffer_idx += 1
        sim_action = action_vec_to_sim_action(
            action_vec,
            joint_limits=self.joint_limits,
            binary_gripper_threshold=self.binary_gripper_threshold,
        )
        return sim_action, policy_views, did_query
