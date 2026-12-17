"""ZeroGPU-safe FLUX 3 Action DROID policy runner (with CPU stub mode for local testing).

IMPORTANT: ``import spaces`` must run before ``import torch`` on Hugging Face ZeroGPU.
"""

from __future__ import annotations

import base64
import faulthandler
import gzip
import logging
import os
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

faulthandler.enable(file=sys.stderr, all_threads=True)

try:
    import spaces
except ImportError:  # Local CPU dev without HF `spaces` installed

    class _DummySpaces:
        @staticmethod
        def GPU(fn=None, *, duration: int = 60):
            if fn is None:
                return lambda f: f
            return fn

    spaces = _DummySpaces()  # type: ignore[assignment]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sim_worker import SimWorkerClient  # noqa: E402

logger = logging.getLogger(__name__)

MODEL_REPO_ID = os.environ.get("FLUX_MODEL_REPO", "black-forest-labs/flux-3-action-droid")
MODEL_SUBFOLDER = os.environ.get("FLUX_MODEL_SUBFOLDER", "variants/gd-fp8r")
STUB_MODE = os.environ.get("FLUX_STUB_POLICY", "0") == "1"

# ZeroGPU daily visitor quotas in GPU-seconds (HF docs, Dec 2026)
ZEROGPU_QUOTAS_S: dict[str, int] = {
    "signed_out": 120,
    "free": 300,
    "pro": 2400,
    "enterprise": 3600,
}

# Module-level policy state (loaded on CPU at Space startup; moved to CUDA safely)
_POLICY: Any = None
_STARTUP_INFO: dict[str, Any] = {
    "stub_mode": STUB_MODE,
    "model_repo": MODEL_REPO_ID,
    "model_subfolder": MODEL_SUBFOLDER,
    "cpu_load_s": None,
    "module_to_cuda_ok": False,
    "module_to_cuda_s": None,
    "module_to_cuda_error": None,
}


def load_policy_at_startup() -> dict[str, Any]:
    """Load FLUX 3 Action weights on CPU (avoiding safetensors 0.8 CUDA pin_memory crash).

    Optionally stages weights to ZeroGPU emulated CUDA at module startup; falls back
    gracefully to moving inside ``@spaces.GPU`` if emulation rejects FP8r tensors.
    """
    global _POLICY
    if STUB_MODE:
        logger.info("FLUX_STUB_POLICY=1: skipping model download/load (CPU stub mode).")
        _STARTUP_INFO["cpu_load_s"] = 0.0
        return dict(_STARTUP_INFO)

    if _POLICY is not None:
        return dict(_STARTUP_INFO)

    import json

    from flux_action.config import PolicyConfig
    from flux_action.hub import resolve_policy_directory
    from flux_action.models.text_encoder import load_text_encoder
    from flux_action.models.video_vae import load_video_vae
    from flux_action.policy import FluxActionPolicy

    logger.info(
        "Step 1/4: Resolving %s (%s) [HF_HUB_DISABLE_XET=%s]...",
        MODEL_REPO_ID,
        MODEL_SUBFOLDER,
        os.environ.get("HF_HUB_DISABLE_XET"),
    )
    t0 = time.perf_counter()
    pkg_dir = resolve_policy_directory(MODEL_REPO_ID, subfolder=MODEL_SUBFOLDER)
    t_dl = time.perf_counter() - t0
    _STARTUP_INFO["download_policy_s"] = round(t_dl, 3)
    logger.info("Step 1/4 done: resolved policy package at %s in %.2fs", pkg_dir, t_dl)

    cfg_name = "config.native.json" if (pkg_dir / "config.native.json").is_file() else "config.json"
    cfg = PolicyConfig(**json.loads((pkg_dir / cfg_name).read_text()))

    logger.info("Step 2/4: Loading Video VAE (%s) on CPU...", cfg.video_vae_id)
    t_vae0 = time.perf_counter()
    video_vae = load_video_vae(cfg.video_vae_id, compile_model=False)
    t_vae = time.perf_counter() - t_vae0
    _STARTUP_INFO["load_vae_s"] = round(t_vae, 3)
    logger.info("Step 2/4 done: loaded Video VAE on CPU in %.2fs", t_vae)

    logger.info("Step 3/4: Loading Text Encoder (%s) on CPU...", cfg.text_encoder_id)
    t_txt0 = time.perf_counter()
    text_encoder = load_text_encoder(cfg.text_encoder_id, compile_model=False)
    t_txt = time.perf_counter() - t_txt0
    _STARTUP_INFO["load_text_encoder_s"] = round(t_txt, 3)
    logger.info("Step 3/4 done: loaded Text Encoder on CPU in %.2fs", t_txt)

    logger.info("Step 4/4: Loading FP8r DiT weights & verifying manifest on CPU...")
    t_dit0 = time.perf_counter()
    policy = FluxActionPolicy.from_pretrained(
        pkg_dir,
        video_vae=video_vae,
        text_encoder=text_encoder,
        device="cpu",
    )
    t_dit = time.perf_counter() - t_dit0
    _STARTUP_INFO["load_dit_s"] = round(t_dit, 3)
    t_cpu = time.perf_counter() - t0
    _STARTUP_INFO["cpu_load_s"] = round(t_cpu, 3)
    logger.info("Step 4/4 done: loaded DiT in %.2fs (total CPU load %.2fs)", t_dit, t_cpu)

    # ZeroGPU recommends `.to("cuda")` at module startup via CUDA emulation for fast GPU entry.
    # Wrap in try/except in case fake-CUDA emulation rejects float8_e4m3fn buffers.
    if os.environ.get("FLUX_SKIP_STARTUP_TO_CUDA", "0") != "1":
        t1 = time.perf_counter()
        try:
            policy.to("cuda")
            _STARTUP_INFO["module_to_cuda_ok"] = True
            _STARTUP_INFO["module_to_cuda_s"] = round(time.perf_counter() - t1, 3)
            logger.info(
                "Staged policy via .to('cuda') at startup in %.2fs", _STARTUP_INFO["module_to_cuda_s"]
            )
        except Exception as exc:
            _STARTUP_INFO["module_to_cuda_ok"] = False
            _STARTUP_INFO["module_to_cuda_s"] = round(time.perf_counter() - t1, 3)
            _STARTUP_INFO["module_to_cuda_error"] = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Module-level .to('cuda') fell back to on-demand GPU move: %s",
                _STARTUP_INFO["module_to_cuda_error"],
            )
            try:
                policy.to("cpu")
            except Exception:
                pass

    _POLICY = policy
    return dict(_STARTUP_INFO)


def get_startup_info() -> dict[str, Any]:
    return dict(_STARTUP_INFO)


def _stub_predict_chunk(state_f32: np.ndarray, chunk_size: int = 32, seed: int = 1) -> np.ndarray:
    """Deterministic smooth arm motion for CPU-only testing without model weights."""
    base = np.asarray(state_f32, dtype=np.float32).reshape(8)
    t = np.linspace(0.0, 1.0, chunk_size, dtype=np.float32)
    chunk = np.repeat(base[None, :], chunk_size, axis=0)
    phase = 0.25 * float(seed)
    chunk[:, 0] += 0.12 * np.sin(np.pi * t + phase)
    chunk[:, 1] += 0.08 * np.sin(np.pi * t)
    chunk[:, 3] -= 0.08 * np.sin(np.pi * t)
    chunk[:, 7] = 0.5 * (1.0 - np.cos(np.pi * t))
    return np.ascontiguousarray(chunk, dtype=np.float32)


def _ensure_policy_ready_on_gpu() -> tuple[Any, float, str, str]:
    """Ensure policy is on real CUDA and prepared (compile=False) inside @spaces.GPU."""
    if _POLICY is None:
        load_policy_at_startup()
    policy = _POLICY
    t0 = time.perf_counter()
    if policy.device.type != "cuda":
        policy.to("cuda")
    if not policy._inference_prepared:
        policy.prepare_inference(compile=False)
    torch.cuda.synchronize()
    prepare_s = time.perf_counter() - t0
    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    return policy, prepare_s, gpu_name, f"SM{cap[0]}{cap[1]}"


def _get_natten_backends_str() -> str:
    try:
        from flux_action.models import video_vae

        if video_vae._natten_backends:
            return ", ".join(f"{k - 3}D:{v}" for k, v in sorted(video_vae._natten_backends.items()))
    except Exception:
        pass
    return os.environ.get("F3_NATTEN_BACKEND", "auto")


@spaces.GPU(duration=30)
def predict_chunk_gpu(
    composite_u8: np.ndarray,
    state_f32: np.ndarray,
    prompt: str,
    seed: int,
    cached_ctx: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Run ONE FLUX 3 Action chunk prediction inside @spaces.GPU.

    Only plain NumPy / Python objects cross the @spaces.GPU boundary (never MjData).
    Returns ``(actions_32x8, timing_dict, ctx_cache_cpu)``.
    """
    t_gpu_enter = time.perf_counter()

    if STUB_MODE:
        t0 = time.perf_counter()
        actions = _stub_predict_chunk(state_f32, chunk_size=32, seed=seed)
        pred_s = time.perf_counter() - t0
        return (
            actions,
            {
                "prepare_s": 0.0,
                "pred_s": pred_s,
                "gpu_call_s": time.perf_counter() - t_gpu_enter,
                "peak_vram_gb": 0.0,
                "gpu_name": "CPU (FLUX_STUB_POLICY=1)",
                "gpu_sm": "stub",
                "natten_backend": "stub",
            },
            {},
        )

    torch.cuda.reset_peak_memory_stats()
    policy, prepare_s, gpu_name, gpu_sm = _ensure_policy_ready_on_gpu()

    # Re-inject cached text embeddings from query 1 so queries 2..N skip Qwen3-VL encoding
    if cached_ctx:
        for key, (ctx_u16, ids_np) in cached_ctx.items():
            if key not in policy._ctx_cache or policy._ctx_cache[key][0].device != policy.device:
                policy._ctx_cache[key] = (
                    torch.from_numpy(ctx_u16)
                    .view(torch.bfloat16)
                    .to(device=policy.device, dtype=policy.dtype_),
                    torch.from_numpy(ids_np).to(device=policy.device),
                )

    t_pred0 = time.perf_counter()
    comp_t = torch.from_numpy(np.ascontiguousarray(composite_u8, dtype=np.uint8))
    state_t = torch.from_numpy(np.ascontiguousarray(state_f32, dtype=np.float32))
    actions_t = policy.predict_from_composite(comp_t, state_t, prompt, seed=int(seed))
    torch.cuda.synchronize()
    pred_s = time.perf_counter() - t_pred0

    actions_np = actions_t.detach().cpu().float().numpy()
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    # Export prompt embeddings back to CPU once (bit-exact bf16 via uint16 view, ~3.3 MB)
    out_ctx: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not cached_ctx:
        for k, (ctx_t, ids_t) in policy._ctx_cache.items():
            if isinstance(k, str):
                out_ctx[k] = (
                    ctx_t.detach().to(device="cpu", dtype=torch.bfloat16).view(torch.uint16).numpy(),
                    ids_t.detach().cpu().numpy(),
                )

    gpu_call_s = time.perf_counter() - t_gpu_enter
    return (
        actions_np,
        {
            "prepare_s": prepare_s,
            "pred_s": pred_s,
            "gpu_call_s": gpu_call_s,
            "peak_vram_gb": peak_vram_gb,
            "gpu_name": gpu_name,
            "gpu_sm": gpu_sm,
            "natten_backend": _get_natten_backends_str(),
        },
        out_ctx,
    )


@spaces.GPU(duration=90)
def run_episode_single_gpu(
    prompt: str,
    max_steps: int,
    steps_per_chunk: int,
    seed: int,
    stop_on_success: bool,
) -> dict[str, Any]:
    """Run the entire episode rollout inside ONE @spaces.GPU call.

    MuJoCo + OSMesa runs in an isolated subprocess (never loads libOSMesa/Mesa LLVM into
    the PyTorch/Triton process, and never pickles MjData across @spaces.GPU).
    Only the saved qpos/mocap trajectory + metrics return to CPU for MP4 rendering.
    """
    t_gpu_enter = time.perf_counter()
    sim_client = SimWorkerClient()

    if STUB_MODE:
        prepare_s = 0.0
        gpu_name = "CPU (FLUX_STUB_POLICY=1)"
        gpu_sm = "stub"
        policy = None
    else:
        torch.cuda.reset_peak_memory_stats()
        policy, prepare_s, gpu_name, gpu_sm = _ensure_policy_ready_on_gpu()
        policy.reset()

    pred_latencies_s: list[float] = []
    sim_step_s = 0.0
    query_render_s = 0.0
    first_composite: np.ndarray | None = None
    success_info: dict[str, Any] = {"success": False}
    steps_done = 0
    query_idx = 0

    try:
        obs = sim_client.reset_episode()
        composite = obs["composite"]
        state = obs["state"]
        query_render_s += float(obs["query_render_s"])
        first_composite = composite.copy()

        while steps_done < max_steps:
            query_idx += 1
            q_seed = int(seed) + query_idx

            t_p0 = time.perf_counter()
            if STUB_MODE:
                actions = _stub_predict_chunk(state, chunk_size=32, seed=q_seed)
            else:
                comp_t = torch.from_numpy(composite)
                state_t = torch.from_numpy(state)
                actions_t = policy.predict_from_composite(comp_t, state_t, prompt, seed=q_seed)
                torch.cuda.synchronize()
                actions = actions_t.detach().cpu().float().numpy()
            pred_latencies_s.append(time.perf_counter() - t_p0)

            n_exec = min(int(steps_per_chunk), len(actions), int(max_steps) - steps_done)
            need_next = (steps_done + n_exec) < int(max_steps)
            step_res = sim_client.step_chunk(
                actions[:n_exec],
                stop_on_success=bool(stop_on_success),
                need_next_obs=need_next,
            )
            steps_done += int(step_res["steps_executed"])
            sim_step_s += float(step_res["sim_step_s"])
            query_render_s += float(step_res["query_render_s"])
            success_info = step_res["success_info"]
            if stop_on_success and success_info["success"]:
                break
            if step_res["composite"] is None:
                break
            composite = step_res["composite"]
            state = step_res["state"]

        traj = sim_client.get_trajectory()
    finally:
        sim_client.close()

    peak_vram_gb = 0.0 if STUB_MODE else torch.cuda.max_memory_allocated() / (1024**3)
    gpu_call_s = time.perf_counter() - t_gpu_enter

    return {
        "qpos_traj": traj["qpos_traj"],
        "mocap_pos_traj": traj["mocap_pos_traj"],
        "mocap_quat_traj": traj["mocap_quat_traj"],
        "first_composite": first_composite,
        "steps_done": steps_done,
        "policy_queries": query_idx,
        "success_info": success_info,
        "prepare_s": prepare_s,
        "pred_latencies_s": pred_latencies_s,
        "sim_step_s": sim_step_s,
        "query_render_s": query_render_s,
        "gpu_wall_s": gpu_call_s,
        "gpu_inner_s": gpu_call_s,
        "peak_vram_gb": peak_vram_gb,
        "gpu_name": gpu_name,
        "gpu_sm": gpu_sm,
        "natten_backend": "stub" if STUB_MODE else _get_natten_backends_str(),
    }


def run_episode_per_prediction(
    sim_client: SimWorkerClient,
    *,
    prompt: str,
    max_steps: int,
    steps_per_chunk: int,
    seed: int,
    stop_on_success: bool,
) -> dict[str, Any]:
    """Run MuJoCo sim & OSMesa rendering in CPU subprocess; invoke @spaces.GPU ONLY for predictions."""
    obs = sim_client.reset_episode()
    composite = obs["composite"]
    state = obs["state"]
    query_render_s = float(obs["query_render_s"])
    first_composite = composite.copy()

    pred_latencies_s: list[float] = []
    prepare_latencies_s: list[float] = []
    gpu_inner_latencies_s: list[float] = []
    gpu_outer_latencies_s: list[float] = []
    sim_step_s = 0.0
    peak_vram_gb = 0.0
    gpu_name = "unknown"
    gpu_sm = "unknown"
    natten_backend = "unknown"
    success_info: dict[str, Any] = {"success": False}
    cached_ctx: dict[str, tuple[np.ndarray, np.ndarray]] | None = None

    steps_done = 0
    query_idx = 0
    while steps_done < max_steps:
        query_idx += 1
        q_seed = int(seed) + query_idx

        t_outer0 = time.perf_counter()
        actions, info, out_ctx = predict_chunk_gpu(composite, state, prompt, q_seed, cached_ctx)
        gpu_outer_latencies_s.append(time.perf_counter() - t_outer0)
        if cached_ctx is None and out_ctx:
            cached_ctx = out_ctx

        pred_latencies_s.append(float(info["pred_s"]))
        prepare_latencies_s.append(float(info["prepare_s"]))
        gpu_inner_latencies_s.append(float(info["gpu_call_s"]))
        peak_vram_gb = max(peak_vram_gb, float(info["peak_vram_gb"]))
        gpu_name = str(info["gpu_name"])
        gpu_sm = str(info["gpu_sm"])
        natten_backend = str(info["natten_backend"])

        n_exec = min(int(steps_per_chunk), len(actions), int(max_steps) - steps_done)
        need_next = (steps_done + n_exec) < int(max_steps)
        step_res = sim_client.step_chunk(
            actions[:n_exec],
            stop_on_success=bool(stop_on_success),
            need_next_obs=need_next,
        )
        steps_done += int(step_res["steps_executed"])
        sim_step_s += float(step_res["sim_step_s"])
        query_render_s += float(step_res["query_render_s"])
        success_info = step_res["success_info"]
        if stop_on_success and success_info["success"]:
            break
        if step_res["composite"] is None:
            break
        composite = step_res["composite"]
        state = step_res["state"]

    return {
        "qpos_traj": None,  # already buffered inside sim_client for render_current_mp4
        "mocap_pos_traj": None,
        "mocap_quat_traj": None,
        "first_composite": first_composite,
        "steps_done": steps_done,
        "policy_queries": query_idx,
        "success_info": success_info,
        "prepare_s": sum(prepare_latencies_s),
        "prepare_first_s": prepare_latencies_s[0] if prepare_latencies_s else 0.0,
        "pred_latencies_s": pred_latencies_s,
        "gpu_outer_latencies_s": gpu_outer_latencies_s,
        "gpu_inner_latencies_s": gpu_inner_latencies_s,
        "sim_step_s": sim_step_s,
        "query_render_s": query_render_s,
        "gpu_wall_s": sum(gpu_outer_latencies_s),
        "gpu_inner_s": sum(gpu_inner_latencies_s),
        "peak_vram_gb": peak_vram_gb,
        "gpu_name": gpu_name,
        "gpu_sm": gpu_sm,
        "natten_backend": natten_backend,
    }


def encode_poses_gz_b64(poses: np.ndarray) -> str:
    """Pack float32 body poses ``(..., 7)`` as little-endian gzipped base64."""
    raw = np.ascontiguousarray(poses, dtype="<f4").tobytes()
    gz = gzip.compress(raw, compresslevel=1)
    return base64.b64encode(gz).decode("ascii")


def iter_episode_per_prediction(
    sim_client: SimWorkerClient,
    *,
    run_id: str,
    prompt: str,
    max_steps: int,
    steps_per_chunk: int,
    seed: int,
    stop_on_success: bool,
    policy_dt_ms: float = 66.0,
    subchunk_size: int = 8,
    cached_init_obs: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
    scene_boot_s: float | None = None,
    stream_subchunk_views: bool = False,
    scene_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream a live episode: MuJoCo+OSMesa in CPU subprocess, @spaces.GPU only for predictions.

    Yields JSON-serializable event dicts:
      - ``started``    (step 0 init poses + initial 3 camera tiles)
      - ``predicting`` (before entering @spaces.GPU for query n)
      - ``poses``      (per-subchunk 3D body poses for smooth live animation)
      - ``cameras``    (updated 3 policy camera tiles at prediction boundaries & episode end)
      - ``done``       (final status + full timing/ZeroGPU metrics)
    """
    t_total0 = time.perf_counter()
    seq = 0
    dt_s = float(policy_dt_ms) / 1000.0
    fps = round(1000.0 / float(policy_dt_ms), 3) if policy_dt_ms > 0 else 15.152
    subchunk_size = max(1, int(subchunk_size))

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    if cached_init_obs is not None:
        obs = sim_client.reset_episode(skip_render=True)
        composite = cached_init_obs["composite"]
        state = obs["state"]
        init_poses = obs["init_poses"]
        views_b64 = cached_init_obs["views_b64"]
        query_render_s = 0.0
    else:
        obs = sim_client.reset_episode(skip_render=False)
        composite = obs["composite"]
        state = obs["state"]
        init_poses = obs["init_poses"]
        views_b64 = obs["views_b64"]
        query_render_s = float(obs["query_render_s"])

    yield {
        "type": "started",
        "run_id": run_id,
        "scene_id": scene_id,
        "seq": seq,
        "prompt": prompt,
        "max_steps": int(max_steps),
        "steps_per_chunk": int(steps_per_chunk),
        "seed": int(seed),
        "stop_on_success": bool(stop_on_success),
        "fps": fps,
        "dt_s": round(dt_s, 6),
        "step": 0,
        "prediction": 0,
        "init_poses_b64": encode_poses_gz_b64(init_poses),
        "poses_fmt": "f32_gz_b64",
        "views": views_b64,
        "wall_s": round(time.perf_counter() - t_total0, 3),
    }

    pred_latencies_s: list[float] = []
    prepare_latencies_s: list[float] = []
    gpu_inner_latencies_s: list[float] = []
    gpu_outer_latencies_s: list[float] = []
    sim_step_s = 0.0
    peak_vram_gb = 0.0
    gpu_name = "unknown"
    gpu_sm = "unknown"
    natten_backend = "unknown"
    success_info: dict[str, Any] = {"success": False}
    cached_ctx: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    time_to_first_motion_s: float | None = None

    steps_done = 0
    query_idx = 0
    stopped = False
    reset_poses_b64: str | None = None
    sim_was_reset = False

    try:
        while steps_done < max_steps:
            if _is_cancelled():
                stopped = True
                break

            query_idx += 1
            q_seed = int(seed) + query_idx

            seq += 1
            yield {
                "type": "predicting",
                "run_id": run_id,
                "seq": seq,
                "prediction": query_idx,
                "step": steps_done,
                "max_steps": int(max_steps),
                "wall_s": round(time.perf_counter() - t_total0, 3),
            }

            t_outer0 = time.perf_counter()
            actions, info, out_ctx = predict_chunk_gpu(composite, state, prompt, q_seed, cached_ctx)
            gpu_outer_latencies_s.append(time.perf_counter() - t_outer0)
            if cached_ctx is None and out_ctx:
                cached_ctx = out_ctx

            pred_s = float(info["pred_s"])
            pred_latencies_s.append(pred_s)
            prepare_latencies_s.append(float(info["prepare_s"]))
            gpu_inner_latencies_s.append(float(info["gpu_call_s"]))
            peak_vram_gb = max(peak_vram_gb, float(info["peak_vram_gb"]))
            gpu_name = str(info["gpu_name"])
            gpu_sm = str(info["gpu_sm"])
            natten_backend = str(info["natten_backend"])

            if _is_cancelled():
                stopped = True
                break

            n_exec = min(int(steps_per_chunk), len(actions), int(max_steps) - steps_done)
            chunk_done = 0
            reached_success = False
            while chunk_done < n_exec:
                if _is_cancelled():
                    stopped = True
                    break
                sub_n = min(subchunk_size, n_exec - chunk_done)
                sub_actions = actions[chunk_done : chunk_done + sub_n]
                start_step = steps_done + 1
                sub_res = sim_client.step_subchunk(
                    sub_actions,
                    stop_on_success=bool(stop_on_success),
                )
                n_stepped = int(sub_res["steps_executed"])
                steps_done += n_stepped
                chunk_done += n_stepped
                sim_step_s += float(sub_res["sim_step_s"])
                success_info = sub_res["success_info"]
                wall_now = time.perf_counter() - t_total0
                if time_to_first_motion_s is None and n_stepped > 0:
                    time_to_first_motion_s = wall_now

                seq += 1
                yield {
                    "type": "poses",
                    "run_id": run_id,
                    "seq": seq,
                    "prediction": query_idx,
                    "pred_ms": round(pred_s * 1000.0, 1)
                    if start_step == (steps_done - n_stepped + 1)
                    else None,
                    "start_step": start_step,
                    "num_steps": n_stepped,
                    "steps_done": steps_done,
                    "max_steps": int(max_steps),
                    "poses_b64": encode_poses_gz_b64(sub_res["poses"]),
                    "poses_fmt": "f32_gz_b64",
                    "success_info": success_info,
                    "wall_s": round(wall_now, 3),
                }

                if stop_on_success and success_info["success"]:
                    reached_success = True
                    break

                if stream_subchunk_views and chunk_done < n_exec and not _is_cancelled():
                    sub_obs = sim_client.render_obs(close_after=False)
                    query_render_s += float(sub_obs["query_render_s"])
                    seq += 1
                    yield {
                        "type": "cameras",
                        "run_id": run_id,
                        "seq": seq,
                        "prediction": query_idx,
                        "step": steps_done,
                        "views": sub_obs["views_b64"],
                        "wall_s": round(time.perf_counter() - t_total0, 3),
                    }

            if stopped or _is_cancelled():
                stopped = True
                break

            is_final = reached_success or (steps_done >= max_steps)
            obs_res = sim_client.render_obs(close_after=is_final)
            query_render_s += float(obs_res["query_render_s"])
            composite = obs_res["composite"]
            state = obs_res["state"]

            seq += 1
            yield {
                "type": "cameras",
                "run_id": run_id,
                "seq": seq,
                "prediction": query_idx,
                "step": steps_done,
                "views": obs_res["views_b64"],
                "wall_s": round(time.perf_counter() - t_total0, 3),
            }

            if is_final:
                break
    finally:
        if stopped or _is_cancelled():
            stopped = True
            try:
                reset_obs = sim_client.reset_episode(skip_render=True)
                reset_poses_b64 = encode_poses_gz_b64(reset_obs["init_poses"])
                sim_was_reset = True
            except Exception:
                pass
        try:
            sim_client.close_renderer()
        except Exception:
            pass

    total_wall_s = time.perf_counter() - t_total0
    raw = {
        "steps_done": steps_done,
        "policy_queries": query_idx,
        "success_info": success_info,
        "prepare_s": sum(prepare_latencies_s),
        "prepare_first_s": prepare_latencies_s[0] if prepare_latencies_s else 0.0,
        "pred_latencies_s": pred_latencies_s,
        "gpu_outer_latencies_s": gpu_outer_latencies_s,
        "gpu_inner_latencies_s": gpu_inner_latencies_s,
        "sim_step_s": sim_step_s,
        "query_render_s": query_render_s,
        "gpu_wall_s": sum(gpu_outer_latencies_s),
        "gpu_inner_s": sum(gpu_inner_latencies_s),
        "peak_vram_gb": peak_vram_gb,
        "gpu_name": gpu_name,
        "gpu_sm": gpu_sm,
        "natten_backend": natten_backend,
        "time_to_first_motion_s": time_to_first_motion_s,
        "stopped": stopped,
    }
    metrics = summarize_metrics(
        raw,
        mode="live_3d_per_prediction",
        prompt=prompt,
        video_render_s=0.0,
        total_wall_s=total_wall_s,
        steps_per_chunk=steps_per_chunk,
        max_steps=max_steps,
    )
    if scene_boot_s is not None:
        metrics["startup"]["scene_boot_s"] = scene_boot_s
    if scene_id is not None:
        metrics["scene_id"] = scene_id

    seq += 1
    done_ev: dict[str, Any] = {
        "type": "done",
        "run_id": run_id,
        "scene_id": scene_id,
        "seq": seq,
        "stopped": stopped,
        "reset": sim_was_reset,
        "success": bool(success_info.get("success", False)),
        "steps_done": steps_done,
        "max_steps": int(max_steps),
        "policy_queries": query_idx,
        "wall_s": round(total_wall_s, 3),
        "metrics": metrics,
    }
    if sim_was_reset and reset_poses_b64 is not None:
        done_ev["init_poses_b64"] = reset_poses_b64
        done_ev["poses_fmt"] = "f32_gz_b64"
        done_ev["views"] = views_b64
    yield done_ev


def summarize_metrics(
    raw: dict[str, Any],
    *,
    mode: str,
    prompt: str,
    video_render_s: float,
    total_wall_s: float,
    steps_per_chunk: int,
    max_steps: int,
) -> dict[str, Any]:
    """Build clean timing + ZeroGPU quota summary dict."""
    preds_ms = [round(x * 1000.0, 1) for x in raw["pred_latencies_s"]]
    warm_ms = preds_ms[1:] if len(preds_ms) > 1 else preds_ms
    gpu_s = float(raw["gpu_wall_s"])
    gpu_inner_s = float(raw["gpu_inner_s"])
    dispatch_overhead_s = max(0.0, gpu_s - gpu_inner_s)

    episodes_per_day = {
        tier: int(quota // gpu_s) if gpu_s > 0 else 0 for tier, quota in ZEROGPU_QUOTAS_S.items()
    }
    ttfm = raw.get("time_to_first_motion_s")

    return {
        "mode": mode,
        "prompt": prompt,
        "stopped": bool(raw.get("stopped", False)),
        "steps_done": int(raw["steps_done"]),
        "max_steps": int(max_steps),
        "steps_per_chunk": int(steps_per_chunk),
        "policy_queries": int(raw["policy_queries"]),
        "success": bool(raw["success_info"].get("success", False)),
        "success_details": raw["success_info"],
        "gpu_name": raw["gpu_name"],
        "gpu_sm": raw["gpu_sm"],
        "natten_backend": raw["natten_backend"],
        "peak_vram_gb": round(float(raw["peak_vram_gb"]), 2),
        "startup": get_startup_info(),
        "gpu_prepare_total_s": round(float(raw["prepare_s"]), 3),
        "time_to_first_motion_s": round(float(ttfm), 3) if ttfm is not None else None,
        "first_pred_ms": preds_ms[0] if preds_ms else 0.0,
        "warm_pred_median_ms": round(float(np.median(warm_ms)), 1) if warm_ms else 0.0,
        "pred_mean_ms": round(float(np.mean(preds_ms)), 1) if preds_ms else 0.0,
        "pred_latencies_ms": preds_ms,
        "gpu_seconds_episode": round(gpu_s, 3),
        "gpu_inner_seconds": round(gpu_inner_s, 3),
        "zerogpu_dispatch_overhead_s": round(dispatch_overhead_s, 3),
        "sim_step_s": round(float(raw["sim_step_s"]), 3),
        "query_render_s": round(float(raw["query_render_s"]), 3),
        "video_render_cpu_s": round(float(video_render_s), 3),
        "total_wall_s": round(float(total_wall_s), 3),
        "episodes_per_day": episodes_per_day,
    }
