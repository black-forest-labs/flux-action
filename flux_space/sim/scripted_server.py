"""SCRIPTED STAND-IN POLICY SERVER (NOT FLUX 3 ACTION).

Speaks the exact OpenPI msgpack-over-WebSocket wire protocol of
``src/flux_action/serving/robolab.py`` and ``src/flux_action/serving/protocol.py``,
validating every incoming observation against the FLUX 3 Action DROID contract and
returning smooth, joint-limit-safe scripted arm + gripper motion so the simulator
plumbing can be verified locally without model weights or a GPU.

This is a scripted stand-in ONLY — it does not run FLUX 3 Action or any learned model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import time
import traceback
from typing import Any

import numpy as np

from .adapter import (
    ACTION_DIM,
    ARM_DOF,
    COMPOSITE_HW,
    DEFAULT_CONTROL_HZ,
    FR3_JOINT_LIMITS,
    IMAGE_KEY,
    VIEW_HW,
    VIEW_KEYS,
    clamp_arm_joints,
)
from .protocol_loader import load_repo_protocol

log = logging.getLogger(__name__)

INTERNAL_ERROR = 1011
SCRIPTED_BANNER = "SCRIPTED STAND-IN POLICY — NOT FLUX 3 ACTION"


def validate_robolab_observation(obs: dict[str, Any]) -> tuple[np.ndarray, float, str]:
    """Validate an incoming observation dict against ``robolab.py``'s exact contract.

    Returns ``(joints_7d, gripper_closed_fraction, prompt)``.
    """
    if not isinstance(obs, dict):
        raise TypeError(f"Expected dict observation, got {type(obs).__name__}")

    if IMAGE_KEY in obs:
        img = np.asarray(obs[IMAGE_KEY])
        if img.ndim != 3 or img.shape != (*COMPOSITE_HW, 3):
            raise ValueError(f"Expected {IMAGE_KEY} shape {(*COMPOSITE_HW, 3)}, got {img.shape}")
    elif all(k in obs for k in VIEW_KEYS):
        for k in VIEW_KEYS:
            img = np.asarray(obs[k])
            if img.ndim != 3 or img.shape != (*VIEW_HW, 3):
                raise ValueError(f"Expected {k} shape {(*VIEW_HW, 3)}, got {img.shape}")
    else:
        raise KeyError(f"Observation must contain {IMAGE_KEY!r} or all of {VIEW_KEYS}; got {sorted(obs)}")

    joints = np.asarray(obs["observation/joint_position"], dtype=np.float32)
    if joints.ndim == 2:
        joints = joints[-1]
    joints = joints.reshape(-1)
    if joints.shape != (ARM_DOF,) or not np.isfinite(joints).all():
        raise ValueError(f"Invalid observation/joint_position: shape={joints.shape}")

    gripper = np.asarray(obs["observation/gripper_position"], dtype=np.float32).reshape(-1)
    if gripper.size < 1 or not np.isfinite(gripper[-1]):
        raise ValueError(f"Invalid observation/gripper_position: {gripper}")

    prompt = str(obs.get("prompt", "") or "")
    return joints, float(gripper[-1]), prompt


class ScriptedStandInPolicy:
    """Smooth, safe scripted joint + gripper motion generator (NOT FLUX).

    Anchors to the first observed arm joint configuration of each connection/episode
    and generates smooth multi-joint sinusoidal trajectories (clamped strictly inside
    FR3 joint limits) plus clear gripper close/open cycles (``0.0 -> 1.0 -> 0.0``).
    """

    def __init__(
        self,
        *,
        chunk_size: int = 32,
        control_hz: float = DEFAULT_CONTROL_HZ,
        response_key: str = "action",
        joint_limits: np.ndarray = FR3_JOINT_LIMITS,
    ) -> None:
        if response_key not in ("action", "actions"):
            raise ValueError(f"response_key must be 'action' or 'actions', got {response_key!r}")
        self.chunk_size = int(chunk_size)
        self.control_hz = float(control_hz)
        self.response_key = response_key
        self.joint_limits = np.asarray(joint_limits, dtype=np.float32)
        # Keep a 0.08 rad safety margin away from hard joint stops.
        self._safe_limits = np.column_stack(
            [self.joint_limits[:, 0] + 0.08, self.joint_limits[:, 1] - 0.08]
        ).astype(np.float32)
        self._anchor_joints: np.ndarray | None = None
        self._step_cursor: int = 0
        self.queries: int = 0

    def reset(self) -> None:
        self._anchor_joints = None
        self._step_cursor = 0

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        joints, _gripper, _prompt = validate_robolab_observation(obs)
        if self._anchor_joints is None:
            self._anchor_joints = joints.copy()
        self.queries += 1

        # Smooth, visibly unmistakable arm sweep + gripper open/close cycle over ~8 seconds.
        amplitudes = np.array([0.45, 0.28, 0.30, 0.35, 0.35, 0.30, 0.50], dtype=np.float32)
        freqs_hz = np.array([0.16, 0.20, 0.14, 0.22, 0.18, 0.25, 0.30], dtype=np.float32)
        phases = np.array([0.0, 0.5, 1.0, 0.25, 0.75, 1.2, 0.0], dtype=np.float32)

        chunk = np.zeros((self.chunk_size, ACTION_DIM), dtype=np.float32)
        for k in range(self.chunk_size):
            t = (self._step_cursor + k + 1) / self.control_hz
            # Ramp smoothly from 0 over the first 0.5s so there is no initial jerk.
            ramp = min(1.0, t / 0.5)
            delta = ramp * amplitudes * np.sin(2.0 * math.pi * freqs_hz * t + phases)
            target_arm = clamp_arm_joints(self._anchor_joints + delta, joint_limits=self._safe_limits)
            # Clear gripper cycle: open (0.0) -> close (1.0) -> open (0.0) every ~3.2s.
            grip_wave = 0.5 * (1.0 - math.cos(2.0 * math.pi * 0.32 * t))
            # Push toward full open/close dwells so finger motion is unmistakable in video.
            grip_closed = float(np.clip((grip_wave - 0.15) / 0.70, 0.0, 1.0))
            chunk[k, :ARM_DOF] = target_arm
            chunk[k, 7] = grip_closed

        self._step_cursor += self.chunk_size
        return {self.response_key: chunk}


def scripted_metadata(*, response_key: str = "action", chunk_size: int = 32) -> dict[str, Any]:
    return {
        "policy_name": "scripted_standin_not_flux",
        "is_flux": False,
        "scripted": True,
        "warning": SCRIPTED_BANNER,
        "chunk_size": chunk_size,
        "action_dim": ACTION_DIM,
        "response_key": response_key,
    }


async def _handle_connection(
    websocket,
    *,
    chunk_size: int,
    control_hz: float,
    response_key: str,
) -> None:
    import websockets

    protocol = load_repo_protocol()
    packer = protocol.Packer()
    policy = ScriptedStandInPolicy(
        chunk_size=chunk_size,
        control_hz=control_hz,
        response_key=response_key,
    )
    metadata = scripted_metadata(response_key=response_key, chunk_size=chunk_size)
    await websocket.send(packer.pack(metadata))
    prev_total = None
    while True:
        try:
            started = time.monotonic()
            obs = protocol.unpackb(await websocket.recv())
            infer_started = time.monotonic()
            response = policy.infer(obs)
            response["server_timing"] = {"infer_ms": (time.monotonic() - infer_started) * 1000.0}
            if prev_total is not None:
                response["server_timing"]["prev_total_ms"] = prev_total * 1000.0
            await websocket.send(packer.pack(response))
            prev_total = time.monotonic() - started
        except websockets.ConnectionClosed:
            break
        except Exception:
            await websocket.send(traceback.format_exc())
            await websocket.close(
                code=INTERNAL_ERROR,
                reason="Internal server error. Traceback included in previous frame.",
            )
            raise


async def serve_async(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    chunk_size: int = 32,
    control_hz: float = DEFAULT_CONTROL_HZ,
    response_key: str = "action",
    ready: asyncio.Event | None = None,
    bound_port_out: list[int] | None = None,
) -> None:
    """Serve the scripted stand-in policy over OpenPI msgpack WebSocket until cancelled."""
    import websockets.asyncio.server

    async def handler(websocket):
        await _handle_connection(
            websocket,
            chunk_size=chunk_size,
            control_hz=control_hz,
            response_key=response_key,
        )

    async with websockets.asyncio.server.serve(
        handler, host, port, compression=None, max_size=None
    ) as server:
        actual_port = server.sockets[0].getsockname()[1]
        if bound_port_out is not None:
            bound_port_out.append(actual_port)
        if ready is not None:
            ready.set()
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"{SCRIPTED_BANNER}. Speaks the OpenPI msgpack WebSocket protocol of robolab.py."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--control-hz", type=float, default=DEFAULT_CONTROL_HZ)
    parser.add_argument("--response-key", choices=("action", "actions"), default="action")
    args = parser.parse_args()

    print(
        json.dumps(
            {
                "banner": SCRIPTED_BANNER,
                "url": f"ws://{args.host}:{args.port}",
                **scripted_metadata(response_key=args.response_key, chunk_size=args.chunk_size),
            },
            indent=2,
        ),
        flush=True,
    )
    try:
        asyncio.run(
            serve_async(
                host=args.host,
                port=args.port,
                chunk_size=args.chunk_size,
                control_hz=args.control_hz,
                response_key=args.response_key,
            )
        )
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
