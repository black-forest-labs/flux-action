"""Process-isolated MuJoCo + OSMesa simulation worker.

Why a separate process?
On Linux ZeroGPU Spaces, MuJoCo's OSMesa renderer loads ``libOSMesa.so`` (Mesa's ``libLLVM``),
while ``torch._dynamo`` / ``triton`` loads ``libtriton.so`` (a different LLVM). Loading both
in the same process causes an immediate LLVM symbol-collision ``SIGSEGV`` on ``dlopen``.

This module has TWO cleanly separated halves:
- ``SimWorkerClient``: stdlib-only RPC client safe to import in the main ZeroGPU/PyTorch process
  (never imports ``mujoco``, ``OpenGL``, or ``sim``).
- ``_serve_stdio()``: runs ONLY when executed as a standalone subprocess
  (``python sim_worker.py``), importing ``sim``/``mujoco``/OSMesa with zero PyTorch/Triton.
"""

from __future__ import annotations

import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SPACE_DIR = Path(__file__).resolve().parent


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("sim_worker pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(stream, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<I", len(payload)))
    stream.write(payload)
    stream.flush()


def _recv_msg(stream) -> Any:
    header = _read_exact(stream, 4)
    (length,) = struct.unpack("<I", header)
    payload = _read_exact(stream, length)
    return pickle.loads(payload)


class SimWorkerClient:
    """Thread-safe RPC handle to a clean MuJoCo+OSMesa subprocess (no LLVM clash with Triton)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._scene_id: str | None = None
        self._body_names: list[str] | None = None

    def _ensure_started(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            env = os.environ.copy()
            if sys.platform.startswith("linux"):
                env.setdefault("MUJOCO_GL", "osmesa")
            self._proc = subprocess.Popen(
                [sys.executable, "-u", str(SPACE_DIR / "sim_worker.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,  # inherit container stderr so worker logs show in Space logs
                env=env,
            )
            if self._scene_id is not None or self._body_names is not None:
                assert self._proc.stdin is not None and self._proc.stdout is not None
                _send_msg(
                    self._proc.stdin,
                    {
                        "op": "select_scene",
                        "kwargs": {
                            "scene_id": self._scene_id,
                            "body_names": self._body_names,
                        },
                    },
                )
                resp = _recv_msg(self._proc.stdout)
                if not resp.get("ok"):
                    raise RuntimeError(
                        f"sim_worker select_scene failed:\n{resp.get('traceback', resp.get('error'))}"
                    )
        return self._proc

    def call(self, op: str, **kwargs: Any) -> Any:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            _send_msg(proc.stdin, {"op": op, "kwargs": kwargs})
            resp = _recv_msg(proc.stdout)
            if not resp.get("ok"):
                raise RuntimeError(f"sim_worker {op!r} failed:\n{resp.get('traceback', resp.get('error'))}")
            return resp["result"]

    def init_scene(
        self,
        *,
        scene_id: str | None = None,
        body_names: list[str] | None = None,
    ) -> dict[str, Any]:
        if scene_id is not None:
            self._scene_id = str(scene_id)
        if body_names is not None:
            self._body_names = list(body_names)
        return self.call("init_scene", scene_id=self._scene_id, body_names=self._body_names)

    def select_scene(
        self,
        *,
        scene_id: str,
        body_names: list[str] | None = None,
    ) -> dict[str, Any]:
        self._scene_id = str(scene_id)
        if body_names is not None:
            self._body_names = list(body_names)
        return self.call("select_scene", scene_id=self._scene_id, body_names=self._body_names)

    def reset_episode(self, *, skip_render: bool = False) -> dict[str, Any]:
        return self.call("reset_episode", skip_render=bool(skip_render))

    def step_subchunk(
        self,
        actions: Any,
        *,
        stop_on_success: bool,
    ) -> dict[str, Any]:
        return self.call(
            "step_subchunk",
            actions=actions,
            stop_on_success=bool(stop_on_success),
        )

    def render_obs(self, *, close_after: bool = False) -> dict[str, Any]:
        return self.call("render_obs", close_after=bool(close_after))

    def close_renderer(self) -> None:
        self.call("close_renderer")

    def step_chunk(
        self,
        actions: Any,
        *,
        stop_on_success: bool,
        need_next_obs: bool,
    ) -> dict[str, Any]:
        return self.call(
            "step_chunk",
            actions=actions,
            stop_on_success=bool(stop_on_success),
            need_next_obs=bool(need_next_obs),
        )

    def close(self) -> None:
        with self._lock:
            if self._proc is None:
                return
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    _send_msg(self._proc.stdin, {"op": "quit", "kwargs": {}})
                    self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                self._proc = None


def _serve_stdio() -> None:
    """Subprocess entrypoint: owns MuJoCo + OSMesa exclusively (never imports torch/triton)."""
    import traceback

    # Keep binary RPC protocol on raw fd 1; redirect any accidental print() to stderr.
    proto_in = sys.stdin.buffer
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "osmesa"

    import numpy as np
    from sim import (
        DEFAULT_SCENE_ID,
        StandaloneKitchenSim,
        compose_droid_views,
        encode_views_jpeg_b64,
        ensure_scene_extracted,
    )

    sim: StandaloneKitchenSim | None = None
    current_scene_id: str | None = None
    tracked_body_ids: np.ndarray | None = None

    def ensure_sim(scene_id: str | None = None) -> StandaloneKitchenSim:
        nonlocal sim, current_scene_id, tracked_body_ids
        target = str(scene_id or current_scene_id or DEFAULT_SCENE_ID)
        if sim is None or current_scene_id != target:
            if sim is not None:
                sim.close_renderer()
            ensure_scene_extracted()
            sim = StandaloneKitchenSim(scene_id=target)
            current_scene_id = target
            tracked_body_ids = None
        return sim

    def set_tracked_bodies(s: StandaloneKitchenSim, body_names: list[str] | None) -> np.ndarray | None:
        nonlocal tracked_body_ids
        if body_names is not None:
            tracked_body_ids = s.resolve_body_ids(list(body_names))
        return tracked_body_ids

    while True:
        try:
            req = _recv_msg(proto_in)
        except EOFError:
            break

        op = req.get("op")
        kwargs = req.get("kwargs", {})
        if op == "quit":
            if sim is not None:
                sim.close_renderer()
            break

        try:
            if op == "set_body_names":
                s = ensure_sim()
                ids = set_tracked_bodies(s, kwargs.get("body_names"))
                result: Any = {"count": int(len(ids)) if ids is not None else 0}

            elif op == "select_scene":
                s = ensure_sim(kwargs.get("scene_id"))
                ids = set_tracked_bodies(s, kwargs.get("body_names"))
                s.reset()
                result = {
                    "scene_id": s.scene_id,
                    "task_type": s.task_type,
                    "count": int(len(ids)) if ids is not None else 0,
                }

            elif op == "init_scene":
                t0 = time.perf_counter()
                s = ensure_sim(kwargs.get("scene_id"))
                ids = set_tracked_bodies(s, kwargs.get("body_names"))
                s.reset()
                views = s.render_policy_views()
                init_composite = compose_droid_views(views["wrist"], views["left"], views["right"])
                views_b64 = encode_views_jpeg_b64(views)
                init_poses = s.get_body_poses(ids) if ids is not None else np.zeros((0, 7), dtype=np.float32)
                init_state_vec = s.get_robot_state()
                s.close_renderer()
                result = {
                    "scene_id": s.scene_id,
                    "task_type": s.task_type,
                    "default_prompt": s.default_prompt,
                    "policy_dt_ms": float(s.meta.get("policy_dt_ms", 66.0)),
                    "init_poses": init_poses,
                    "init_views_b64": views_b64,
                    "init_composite": init_composite,
                    "init_state_vec": init_state_vec,
                    "scene_boot_s": round(time.perf_counter() - t0, 3),
                }

            elif op == "reset_episode":
                s = ensure_sim()
                s.reset()
                init_poses = (
                    s.get_body_poses(tracked_body_ids)
                    if tracked_body_ids is not None
                    else np.zeros((0, 7), dtype=np.float32)
                )
                state = s.get_robot_state()
                if kwargs.get("skip_render", False):
                    result = {
                        "composite": None,
                        "state": state,
                        "init_poses": init_poses,
                        "views_b64": None,
                        "query_render_s": 0.0,
                    }
                else:
                    t_r0 = time.perf_counter()
                    views = s.render_policy_views()
                    composite = compose_droid_views(views["wrist"], views["left"], views["right"])
                    views_b64 = encode_views_jpeg_b64(views)
                    query_render_s = time.perf_counter() - t_r0
                    result = {
                        "composite": composite,
                        "state": state,
                        "init_poses": init_poses,
                        "views_b64": views_b64,
                        "query_render_s": query_render_s,
                    }

            elif op == "step_subchunk":
                s = ensure_sim()
                actions = np.asarray(kwargs["actions"], dtype=np.float32)
                stop_on_success = bool(kwargs["stop_on_success"])
                n_bodies = int(len(tracked_body_ids)) if tracked_body_ids is not None else 0
                poses_buf = np.empty((len(actions), n_bodies, 7), dtype=np.float32)

                t_s0 = time.perf_counter()
                steps_executed = 0
                success_info: dict[str, Any] = {"success": False}
                for k in range(len(actions)):
                    s.step_action(actions[k])
                    if tracked_body_ids is not None:
                        poses_buf[steps_executed] = s.get_body_poses(tracked_body_ids)
                    steps_executed += 1
                    success_info = s.check_success()
                    if stop_on_success and success_info["success"]:
                        break
                sim_step_s = time.perf_counter() - t_s0

                result = {
                    "steps_executed": steps_executed,
                    "poses": np.ascontiguousarray(poses_buf[:steps_executed], dtype=np.float32),
                    "success_info": success_info,
                    "sim_step_s": sim_step_s,
                }

            elif op == "render_obs":
                s = ensure_sim()
                close_after = bool(kwargs.get("close_after", False))
                t_r0 = time.perf_counter()
                views = s.render_policy_views()
                composite = compose_droid_views(views["wrist"], views["left"], views["right"])
                views_b64 = encode_views_jpeg_b64(views)
                query_render_s = time.perf_counter() - t_r0
                state = s.get_robot_state()
                if close_after:
                    s.close_renderer()
                result = {
                    "composite": composite,
                    "state": state,
                    "views_b64": views_b64,
                    "query_render_s": query_render_s,
                }

            elif op == "close_renderer":
                if sim is not None:
                    sim.close_renderer()
                result = {"closed": True}

            elif op == "step_chunk":
                s = ensure_sim()
                actions = np.asarray(kwargs["actions"], dtype=np.float32)
                stop_on_success = bool(kwargs["stop_on_success"])
                need_next_obs = bool(kwargs["need_next_obs"])
                n_bodies = int(len(tracked_body_ids)) if tracked_body_ids is not None else 0
                poses_buf = np.empty((len(actions), n_bodies, 7), dtype=np.float32)

                t_s0 = time.perf_counter()
                steps_executed = 0
                success_info = {"success": False}
                for k in range(len(actions)):
                    s.step_action(actions[k])
                    if tracked_body_ids is not None:
                        poses_buf[steps_executed] = s.get_body_poses(tracked_body_ids)
                    steps_executed += 1
                    success_info = s.check_success()
                    if stop_on_success and success_info["success"]:
                        break
                sim_step_s = time.perf_counter() - t_s0

                next_composite = None
                next_state = None
                next_views_b64 = None
                query_render_s = 0.0
                if need_next_obs and not (stop_on_success and success_info["success"]):
                    t_r0 = time.perf_counter()
                    views = s.render_policy_views()
                    next_composite = compose_droid_views(views["wrist"], views["left"], views["right"])
                    next_views_b64 = encode_views_jpeg_b64(views)
                    query_render_s = time.perf_counter() - t_r0
                    next_state = s.get_robot_state()
                else:
                    s.close_renderer()

                result = {
                    "steps_executed": steps_executed,
                    "poses": np.ascontiguousarray(poses_buf[:steps_executed], dtype=np.float32),
                    "success_info": success_info,
                    "composite": next_composite,
                    "state": next_state,
                    "views_b64": next_views_b64,
                    "sim_step_s": sim_step_s,
                    "query_render_s": query_render_s,
                }

            else:
                raise ValueError(f"Unknown sim_worker op: {op!r}")

            _send_msg(proto_out, {"ok": True, "result": result})
        except Exception as exc:
            _send_msg(
                proto_out,
                {"ok": False, "error": str(exc), "traceback": traceback.format_exc()},
            )


if __name__ == "__main__":
    _serve_stdio()
