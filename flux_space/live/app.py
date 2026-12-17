"""ZeroGPU Space: live FLUX 3 Action DROID rollout in the 3D FLUX 3 Action layout."""

from __future__ import annotations

import faulthandler
import json
import logging
import mimetypes
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

faulthandler.enable(file=sys.stderr, all_threads=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("flux_3_action_space")

# Must import spaces (via policy_runner) before torch / gradio.
# IMPORTANT: Never import mujoco/OpenGL/sim in this process — libOSMesa's libLLVM
# collides with triton's libtriton.so LLVM symbols on Linux and causes SIGSEGV.
# All MuJoCo/OSMesa work runs inside the isolated subprocess sim_worker.py.
# isort: off
import policy_runner  # noqa: E402
import gradio as gr  # noqa: E402
from fastapi import HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from sim_worker import SPACE_DIR, SimWorkerClient  # noqa: E402
# isort: on

STATIC_DIR = SPACE_DIR / "static"
SCENES_DIR = STATIC_DIR / "scenes"
SCENES_CATALOG_DATA: dict[str, Any] = json.loads((SCENES_DIR / "catalog.json").read_text(encoding="utf-8"))
SCENES_CATALOG: list[dict[str, Any]] = list(SCENES_CATALOG_DATA["scenes"])
SCENES_BY_ID: dict[str, dict[str, Any]] = {str(s["scene_id"]): s for s in SCENES_CATALOG}
DEFAULT_SCENE_ID: str = str(SCENES_CATALOG_DATA.get("default_scene_id") or SCENES_CATALOG[0]["scene_id"])
SCENES_3D_BY_ID: dict[str, dict[str, Any]] = {
    sid: json.loads((STATIC_DIR / str(entry["scene_3d_url"])).read_text(encoding="utf-8"))
    for sid, entry in SCENES_BY_ID.items()
}
DEFAULT_PROMPT = str(SCENES_BY_ID[DEFAULT_SCENE_ID]["default_prompt"])

# 1. Load FLUX 3 Action policy weights on CPU at startup (never load_file(..., device='cuda'))
STARTUP_INFO = policy_runner.load_policy_at_startup()

# 2. Extract multi-scene bundle & pre-cache step-0 views/poses for all scenes in isolated CPU worker (0 GPU-s).
#    Warm DEFAULT_SCENE_ID last so the worker ends startup positioned on the default scene.
_CPU_SIM = SimWorkerClient()
_SIM_LOCK = threading.Lock()
_SCENE_INIT_CACHE: dict[str, dict[str, Any]] = {}


def _init_scene_locked(scene_id: str) -> dict[str, Any]:
    cached = _SCENE_INIT_CACHE.get(scene_id)
    if cached is not None:
        return cached
    body_names = list(SCENES_3D_BY_ID[scene_id]["init_body_names"])
    res = _CPU_SIM.init_scene(scene_id=scene_id, body_names=body_names)
    entry = {
        "scene_id": scene_id,
        "task_type": str(res.get("task_type") or SCENES_BY_ID[scene_id]["task_type"]),
        "default_prompt": str(res["default_prompt"]),
        "policy_dt_ms": float(res["policy_dt_ms"]),
        "init_poses_b64": policy_runner.encode_poses_gz_b64(res["init_poses"]),
        "init_views_b64": dict(res["init_views_b64"]),
        "init_composite": res["init_composite"],
        "scene_boot_s": float(res["scene_boot_s"]),
    }
    _SCENE_INIT_CACHE[scene_id] = entry
    return entry


_warm_order = [sid for sid in SCENES_BY_ID if sid != DEFAULT_SCENE_ID] + [DEFAULT_SCENE_ID]
_total_scene_boot_s = 0.0
with _SIM_LOCK:
    for _sid in _warm_order:
        _init_entry = _init_scene_locked(_sid)
        _total_scene_boot_s += float(_init_entry["scene_boot_s"])

SCENE_BOOT_S = round(_total_scene_boot_s, 3)
POLICY_DT_MS = float(_SCENE_INIT_CACHE[DEFAULT_SCENE_ID]["policy_dt_ms"])
STARTUP_INFO["scene_boot_s"] = SCENE_BOOT_S
STARTUP_INFO["num_scenes"] = len(SCENES_CATALOG)

logger.info(
    "Scene bundle ready in isolated CPU worker in %.2fs (%d scenes, default=%r, %d dynamic bodies)",
    SCENE_BOOT_S,
    len(SCENES_CATALOG),
    DEFAULT_SCENE_ID,
    len(SCENES_3D_BY_ID[DEFAULT_SCENE_ID]["init_body_names"]),
)
logger.info("STARTUP_INFO_JSON: %s", json.dumps(STARTUP_INFO))

# Stop/cancel is scoped to one run: the browser makes an unguessable run id (128 random bits) and
# only a request naming exactly that id can cancel it. A cancel for a run that has not started yet
# (still waiting in the Gradio queue) is remembered briefly so the run ends before any GPU work.
RUN_ID_RE = re.compile(r"run_[0-9a-f]{32}")
_PENDING_CANCEL_TTL_S = 900.0
_PENDING_CANCEL_MAX = 256
_CANCEL_LOCK = threading.Lock()
_ACTIVE_RUN_ID: str | None = None
_ACTIVE_CANCEL_EVENT: threading.Event | None = None
_PENDING_CANCELS: OrderedDict[str, float] = OrderedDict()


def _valid_run_id(value: Any) -> str | None:
    return value if isinstance(value, str) and RUN_ID_RE.fullmatch(value) else None


def _prune_pending_cancels_locked(now: float) -> None:
    while _PENDING_CANCELS:
        rid, t = next(iter(_PENDING_CANCELS.items()))
        if now - t <= _PENDING_CANCEL_TTL_S and len(_PENDING_CANCELS) <= _PENDING_CANCEL_MAX:
            break
        del _PENDING_CANCELS[rid]


_MIME_OVERRIDES: dict[str, str] = {
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".woff2": "font/woff2",
    ".gz": "application/gzip",
    ".txt": "text/plain; charset=utf-8",
}


def _safe_file_response(base_dir: Path, rel_path: str, *, cache_control: str) -> FileResponse:
    base = base_dir.resolve()
    target = (base / rel_path).resolve()
    if target != base and base not in target.parents:
        raise HTTPException(status_code=403, detail="Forbidden")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    suffix = target.suffix.lower()
    media_type = (
        _MIME_OVERRIDES.get(suffix) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    )
    return FileResponse(target, media_type=media_type, headers={"Cache-Control": cache_control})


app = gr.Server(title="FLUX 3 Action — Live Simulation")


@app.head("/")
@app.get("/")
async def index_page() -> FileResponse:
    return _safe_file_response(STATIC_DIR, "index.html", cache_control="no-cache")


@app.get("/styles.css")
async def styles_css() -> FileResponse:
    return _safe_file_response(STATIC_DIR, "styles.css", cache_control="no-cache")


@app.get("/app.js")
async def app_js() -> FileResponse:
    return _safe_file_response(STATIC_DIR, "app.js", cache_control="no-cache")


@app.get("/viewer3d.js")
async def viewer3d_js() -> FileResponse:
    return _safe_file_response(STATIC_DIR, "viewer3d.js", cache_control="no-cache")


@app.get("/LICENSE-ORA")
async def license_ora() -> FileResponse:
    return _safe_file_response(STATIC_DIR, "LICENSE-ORA", cache_control="public, max-age=86400")


@app.get("/fonts/{file_path:path}")
async def serve_fonts(file_path: str) -> FileResponse:
    return _safe_file_response(STATIC_DIR / "fonts", file_path, cache_control="public, max-age=86400")


@app.get("/vendor/{file_path:path}")
async def serve_vendor(file_path: str) -> FileResponse:
    return _safe_file_response(STATIC_DIR / "vendor", file_path, cache_control="public, max-age=86400")


@app.get("/scenes/{file_path:path}")
async def serve_scenes(file_path: str) -> FileResponse:
    return _safe_file_response(SCENES_DIR, file_path, cache_control="public, max-age=86400")


@app.get("/api/scene-info")
async def api_scene_info(scene_id: str | None = None) -> JSONResponse:
    sid = (scene_id or DEFAULT_SCENE_ID).strip() or DEFAULT_SCENE_ID
    if sid not in SCENES_BY_ID:
        raise HTTPException(status_code=404, detail=f"Unknown scene_id: {sid!r}")

    init_data = _SCENE_INIT_CACHE.get(sid)
    if init_data is None:
        if not _SIM_LOCK.acquire(blocking=False):
            raise HTTPException(
                status_code=409,
                detail="A live rollout is currently running. Stop it or wait for it to finish before switching scenes.",
            )
        try:
            init_data = _init_scene_locked(sid)
        finally:
            _SIM_LOCK.release()

    scene_entry = SCENES_BY_ID[sid]
    dt_ms = float(init_data["policy_dt_ms"])
    payload = {
        "mode": "live",
        "scene_id": sid,
        "default_scene_id": DEFAULT_SCENE_ID,
        "catalog": SCENES_CATALOG,
        "scene": scene_entry,
        "scene_3d": SCENES_3D_BY_ID[sid],
        "default_prompt": str(scene_entry["default_prompt"]),
        "example_prompts": list(scene_entry.get("example_prompts") or [scene_entry["default_prompt"]]),
        "init_poses_b64": init_data["init_poses_b64"],
        "poses_fmt": "f32_gz_b64",
        "init_views": init_data["init_views_b64"],
        "policy": {
            "name": "FLUX 3 Action",
            "repo": policy_runner.MODEL_REPO_ID,
            "variant": policy_runner.MODEL_SUBFOLDER,
            "stub_mode": policy_runner.STUB_MODE,
        },
        "simulator": {
            "name": "MolmoSpaces / MuJoCo",
            "mujoco_version": "3.5.0",
            "policy_dt_ms": dt_ms,
            "fps": round(1000.0 / dt_ms, 3) if dt_ms > 0 else 15.152,
        },
        "defaults": {
            "max_steps": 256,
            "steps_per_chunk": 32,
            "stop_on_success": True,
            "seed": 1,
        },
        "startup": STARTUP_INFO,
    }
    return JSONResponse(payload, headers={"Cache-Control": "no-cache"})


@app.post("/api/cancel")
async def api_cancel(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        body = None
    rid = _valid_run_id(body.get("run_id")) if isinstance(body, dict) else None
    if rid is None:
        raise HTTPException(status_code=400, detail="run_id is required and must be the id of your own run")
    cancelled = False
    with _CANCEL_LOCK:
        if _ACTIVE_CANCEL_EVENT is not None and rid == _ACTIVE_RUN_ID:
            _ACTIVE_CANCEL_EVENT.set()
            cancelled = True
            logger.info("Cancellation requested for live run %s", rid)
        else:
            now = time.monotonic()
            _PENDING_CANCELS[rid] = now
            _PENDING_CANCELS.move_to_end(rid)
            _prune_pending_cancels_locked(now)
    return JSONResponse({"ok": True, "cancelled": cancelled, "pending": not cancelled})


@app.api(name="run_episode", concurrency_limit=1)
def run_episode(
    prompt: str = DEFAULT_PROMPT,
    max_steps: int = 256,
    steps_per_chunk: int = 32,
    stop_on_success: bool = True,
    seed: int = 1,
    run_id: str = "",
    stream_subchunk_views: bool = False,
    scene_id: str = DEFAULT_SCENE_ID,
) -> dict[str, Any]:
    """Stream a live FLUX 3 Action rollout over Gradio's queued SSE API."""
    global _ACTIVE_RUN_ID, _ACTIVE_CANCEL_EVENT

    sid = (scene_id or "").strip() or DEFAULT_SCENE_ID
    if sid not in SCENES_BY_ID:
        raise ValueError(f"Unknown scene_id: {sid!r}")

    scene_entry = SCENES_BY_ID[sid]
    clean_prompt = (prompt or "").strip() or str(scene_entry["default_prompt"])
    clean_max_steps = int(max(32, min(690, int(max_steps))))
    clean_chunk = int(max(8, min(32, int(steps_per_chunk))))
    clean_seed = int(seed)
    clean_stop = bool(stop_on_success)
    requested_rid = (run_id or "").strip()
    rid = _valid_run_id(requested_rid) if requested_rid else f"run_{uuid.uuid4().hex}"
    if rid is None:
        raise ValueError("run_id must be 'run_' followed by 32 lowercase hex digits (or empty)")

    cancel_ev = threading.Event()
    with _CANCEL_LOCK:
        _prune_pending_cancels_locked(time.monotonic())
        if _PENDING_CANCELS.pop(rid, None) is not None:
            # Stopped while still queued: the runner sees the event before its first GPU call.
            cancel_ev.set()
            logger.info("Live run %s was cancelled while queued; skipping the rollout", rid)
        _ACTIVE_RUN_ID = rid
        _ACTIVE_CANCEL_EVENT = cancel_ev

    logger.info(
        "Starting live streamed episode %s: scene=%s prompt=%r max_steps=%d chunk=%d stop_on_success=%s seed=%d",
        rid,
        sid,
        clean_prompt,
        clean_max_steps,
        clean_chunk,
        clean_stop,
        clean_seed,
    )

    try:
        with _SIM_LOCK:
            init_data = _init_scene_locked(sid)
            body_names = list(SCENES_3D_BY_ID[sid]["init_body_names"])
            _CPU_SIM.select_scene(scene_id=sid, body_names=body_names)
            cached_init_obs = {
                "composite": init_data["init_composite"],
                "views_b64": init_data["init_views_b64"],
            }
            for event in policy_runner.iter_episode_per_prediction(
                _CPU_SIM,
                run_id=rid,
                scene_id=sid,
                prompt=clean_prompt,
                max_steps=clean_max_steps,
                steps_per_chunk=clean_chunk,
                seed=clean_seed,
                stop_on_success=clean_stop,
                policy_dt_ms=float(init_data["policy_dt_ms"]),
                subchunk_size=8,
                cached_init_obs=cached_init_obs,
                cancel_event=cancel_ev,
                scene_boot_s=float(init_data["scene_boot_s"]),
                stream_subchunk_views=bool(stream_subchunk_views),
            ):
                if event.get("type") == "done":
                    logger.info("EPISODE_METRICS_JSON: %s", json.dumps(event["metrics"]))
                yield event
    finally:
        with _CANCEL_LOCK:
            if _ACTIVE_RUN_ID == rid:
                _ACTIVE_RUN_ID = None
                _ACTIVE_CANCEL_EVENT = None


if __name__ == "__main__":
    app.launch(show_error=True)
