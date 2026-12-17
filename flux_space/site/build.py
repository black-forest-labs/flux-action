"""Build and validate the static FLUX 3 Action site from a folder of recorded episodes.

Standard library only (Python 3.9+).

Input directory layout (one subfolder per episode):
    <episodes_dir>/
      <episode_folder>/
        video.mp4       # Exterior view
        inputs.mp4      # Three policy camera views composite
        poster.jpg      # Video poster frame
        result.json     # Episode metadata and outcome

Refuses any episode whose ``policy`` is not ``"flux"`` unless ``--allow-scripted``
is passed explicitly for local testing.
"""

from __future__ import annotations

import argparse
import getpass
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import socket
import struct
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SITE_ROOT = Path(__file__).resolve().parent
TEMPLATE_DIR = SITE_ROOT / "template"
# Fonts, Three.js and the Ora notice are shared with the live Space (../live/static); the Three.js
# modules are fetched with ../live/tools/fetch_assets.py.
SHARED_STATIC_DIR = SITE_ROOT.parent / "live" / "static"
DEFAULT_OUTPUT_DIR = SITE_ROOT / "dist"

TEMPLATE_FILES: tuple[str, ...] = (
    "index.html",
    "styles.css",
    "app.js",
    "viewer3d.js",
    "README.md",
)

SHARED_FILES: tuple[str, ...] = ("LICENSE-ORA",)

SHARED_DIRS: tuple[str, ...] = (
    "vendor",
    "fonts",
)

# Files that must exist (non-empty) under the shared dir before a build: the four Three.js modules
# are git-ignored and come from ../live/tools/fetch_assets.py, so a missing fetch fails loudly.
REQUIRED_SHARED_FILES: tuple[str, ...] = (
    "LICENSE-ORA",
    "vendor/three/LICENSE-THREE",
    "vendor/three/three.module.min.js",
    "vendor/three/GLTFLoader.js",
    "vendor/three/OrbitControls.js",
    "vendor/three/BufferGeometryUtils.js",
    "fonts/fonts.css",
    "fonts/OFL-InstrumentSans.txt",
    "fonts/OFL-IBMPlexMono.txt",
    "fonts/instrument-sans-latin.woff2",
    "fonts/instrument-sans-latin-ext.woff2",
    "fonts/ibm-plex-mono-400-latin.woff2",
    "fonts/ibm-plex-mono-400-latin-ext.woff2",
    "fonts/ibm-plex-mono-500-latin.woff2",
    "fonts/ibm-plex-mono-500-latin-ext.woff2",
)

# Marker written into every built site. An existing output directory is only cleared when it is
# empty or carries this marker, so a mistyped --output never wipes unrelated files.
BUILD_MARKER = ".flux_site_build"

# Optional one-line release status shown in the README and the Settings panel (--release-note).
README_RELEASE_PLACEHOLDER = "<!-- release-note -->"

REQUIRED_MEDIA_FILES: tuple[str, ...] = (
    "video.mp4",
    "inputs.mp4",
    "poster.jpg",
)

OPTIONAL_SCENE_3D_META = "scene_3d.json"
GZIP_MAGIC = b"\x1f\x8b"
POSES_MAGIC = b"FLXP"
GLB_MAGIC = b"glTF"

REQUIRED_RESULT_FIELDS: tuple[str, ...] = (
    "episode_id",
    "scene",
    "task_set",
    "prompt",
    "seed",
    "success",
    "duration_s",
    "steps",
    "steps_per_prediction",
    "policy",
    "checkpoint",
    "mean_inference_ms",
    "simulator",
    "simulator_version",
    "created_at",
)

PUBLIC_RESULT_OPTIONAL_FIELDS: tuple[str, ...] = (
    "mujoco_version",
    "exo_camera_2_moved",
    "exo_camera_2_placement",
    "camera_resolution",
    "note",
)

PUBLIC_RESULT_FIELDS: frozenset[str] = frozenset((*REQUIRED_RESULT_FIELDS, *PUBLIC_RESULT_OPTIONAL_FIELDS))

PUBLIC_SCENE_3D_FIELDS: frozenset[str] = frozenset(
    (
        "schema_version",
        "episode_id",
        "house_key",
        "poses_file",
        "num_frames",
        "duration_s",
        "fps",
        "init_body_names",
        "moving_body_names",
        "initial_camera",
    )
)

PUBLIC_CAMERA_FIELDS: frozenset[str] = frozenset(("pos", "target", "fov"))

PUBLIC_MANIFEST_FIELDS: frozenset[str] = frozenset(
    (
        "schema_version",
        "generated_at",
        "allow_scripted",
        "contains_scripted",
        "default_episode",
        "shared_scenes",
        "stats",
        "scenes",
        "episodes",
        "release_note",
    )
)

HF_STATIC_ALLOWED_COLORS: frozenset[str] = frozenset(
    ("red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray")
)

ALLOWED_POLICIES: tuple[str, ...] = ("flux", "scripted")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SAFE_PLACEMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class BuildError(Exception):
    """Base error raised when building the FLUX 3 Action static site fails."""


class ValidationError(BuildError):
    """Raised when one or more episode files or result.json fields are invalid."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        joined = "\n".join(f"  - {err}" for err in self.errors)
        super().__init__(f"Episode validation failed ({len(self.errors)} error(s)):\n{joined}")


class ScriptedEpisodeError(BuildError):
    """Raised when scripted/non-FLUX episodes are present without --allow-scripted."""

    def __init__(self, episode_ids: list[str]) -> None:
        self.episode_ids = list(episode_ids)
        ids_str = ", ".join(self.episode_ids)
        super().__init__(
            f"Refusing to build: found {len(self.episode_ids)} non-FLUX (scripted) episode(s): "
            f"{ids_str}. Remove scripted episodes for a real build, or pass --allow-scripted "
            "for a clearly labelled local test build."
        )


@dataclass(frozen=True)
class ValidatedScene3D:
    house_key: str
    glb_source: Path
    glb_filename: str
    glb_bytes: int
    public_meta: dict[str, Any]
    poses_source: Path
    poses_filename: str
    poses_bytes: int


@dataclass(frozen=True)
class ValidatedEpisode:
    source_dir: Path
    record: dict[str, Any]
    media_bytes: dict[str, int]
    scene_3d: ValidatedScene3D | None = None


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value.strip()) > 0


def _validate_iso8601(value: str) -> bool:
    text = value.strip()
    if len(text) < 10:
        return False
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        datetime.fromisoformat(text)
    except ValueError:
        return False
    return True


def _validate_media_file(path: Path, filename: str) -> tuple[int, str | None]:
    if not path.exists():
        return 0, f"missing required file '{filename}'"
    if not path.is_file():
        return 0, f"'{filename}' is not a regular file"
    size = path.stat().st_size
    if size <= 0:
        return 0, f"'{filename}' is empty (0 bytes)"
    with path.open("rb") as fh:
        header = fh.read(16)
    if filename.endswith(".mp4"):
        if len(header) < 12 or header[4:8] != b"ftyp":
            return 0, f"'{filename}' does not have a valid MP4 header (missing 'ftyp' box)"
    elif filename.endswith(".jpg"):
        if len(header) < 3 or header[:3] != b"\xff\xd8\xff":
            return 0, f"'{filename}' does not have a valid JPEG header"
    return size, None


PLAIN_SCENE_LABELS: dict[str, str] = {
    "ithor/val/house_13": "Kitchen (House 13)",
    "procthor-10k/val/house_0": "Kitchen (House 0)",
    "procthor-10k/val/house_1": "Bedroom (House 1)",
    "procthor-10k/val/house_10": "House 10",
    "procthor-10k/val/house_100": "Kitchen (House 100)",
    "procthor-10k/val/house_101": "Kitchen (House 101)",
    "procthor-10k/val/house_102": "Kitchen (House 102)",
    "procthor-10k/val/house_103": "Kitchen (House 103)",
    "procthor-10k/val/house_104": "Kitchen & Dining (House 104)",
    "procthor-10k/val/house_110": "Kitchen (House 110)",
    "procthor-10k/val/house_114": "Kitchen (House 114)",
    "procthor-10k/val/house_118": "Kitchen (House 118)",
    "procthor-10k/val/house_121": "Bathroom (House 121)",
    "procthor-10k/val/house_124": "Living Room (House 124)",
    "procthor-10k/val/house_127": "Kitchen (House 127)",
    "procthor-10k/val/house_128": "Bedroom (House 128)",
    "procthor-10k/val/house_156": "Bathroom (House 156)",
}

_TASK_SET_ORDER: dict[str, int] = {
    "pick_and_place": 0,
    "pick": 1,
    "open": 2,
    "close": 3,
}

_SCENE_JARGON_TOKENS: frozenset[str] = frozenset(
    {"ithor", "procthor", "10k", "val", "train", "test", "droid"}
)


def format_scene_label(scene_id: str) -> str:
    """Turn a scene identifier like 'procthor-10k/val/house_0' into a plain readable label."""
    key = scene_id.strip()
    if key in PLAIN_SCENE_LABELS:
        return PLAIN_SCENE_LABELS[key]
    cleaned = key.replace("/", " ").replace("-", " ").replace("_", " ").strip()
    if not cleaned:
        return scene_id
    tokens = cleaned.split()
    plain_tokens = [tok for tok in tokens if tok.lower() not in _SCENE_JARGON_TOKENS]
    if not plain_tokens:
        plain_tokens = tokens
    out: list[str] = []
    for tok in plain_tokens:
        if tok.isdigit():
            out.append(str(int(tok)))
        else:
            out.append(tok.capitalize())
    return " ".join(out)


def format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"
    return f"{num_bytes / (1024.0 * 1024.0 * 1024.0):.2f} GB"


def _read_maybe_gunzip_prefix(path: Path, max_bytes: int | None = None) -> tuple[bytes | None, str | None]:
    """Read raw bytes from ``path``, gunzipping transparently if gzip-compressed."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, f"cannot read '{path.name}': {exc}"
    if not raw:
        return None, f"'{path.name}' is empty (0 bytes)"
    if raw[:2] == GZIP_MAGIC:
        try:
            if max_bytes is None:
                data = gzip.decompress(raw)
            else:
                with gzip.GzipFile(fileobj=__import__("io").BytesIO(raw), mode="rb") as gz:
                    data = gz.read(max_bytes)
        except OSError as exc:
            return None, f"'{path.name}' is not a valid gzip stream: {exc}"
        return data, None
    return (raw if max_bytes is None else raw[:max_bytes]), None


def _validate_scene_3d(
    episode_dir: Path,
    prefix: str,
    scenes_dir: Path | None,
    episode_id: str | None = None,
) -> tuple[ValidatedScene3D | None, list[str]]:
    """Validate optional Three.js 3D scene metadata, poses track, and shared house GLB."""
    meta_path = episode_dir / OPTIONAL_SCENE_3D_META
    if not meta_path.exists():
        return None, []
    errors: list[str] = []
    if not meta_path.is_file():
        return None, [f"{prefix}: '{OPTIONAL_SCENE_3D_META}' is not a regular file"]
    meta_bytes = meta_path.stat().st_size
    if meta_bytes <= 0:
        return None, [f"{prefix}: '{OPTIONAL_SCENE_3D_META}' is empty"]

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"{prefix}: invalid JSON in '{OPTIONAL_SCENE_3D_META}': {exc}"]

    if not isinstance(meta, dict):
        return None, [f"{prefix}: '{OPTIONAL_SCENE_3D_META}' must contain a JSON object"]

    house_key = meta.get("house_key")
    if not _is_non_empty_str(house_key) or not SAFE_ID_RE.match(house_key) or ".." in house_key:
        errors.append(f"{prefix}: '{OPTIONAL_SCENE_3D_META}' has invalid 'house_key'")

    poses_file = meta.get("poses_file")
    if not _is_non_empty_str(poses_file) or "/" in poses_file or "\\" in poses_file or ".." in poses_file:
        errors.append(f"{prefix}: '{OPTIONAL_SCENE_3D_META}' has invalid 'poses_file'")

    init_names = meta.get("init_body_names")
    moving_names = meta.get("moving_body_names")
    if not isinstance(init_names, list) or not all(isinstance(x, str) for x in init_names):
        errors.append(f"{prefix}: '{OPTIONAL_SCENE_3D_META}' 'init_body_names' must be a list of strings")
    if not isinstance(moving_names, list) or not all(isinstance(x, str) for x in moving_names):
        errors.append(f"{prefix}: '{OPTIONAL_SCENE_3D_META}' 'moving_body_names' must be a list of strings")

    num_frames = meta.get("num_frames")
    if not _is_strict_int(num_frames) or num_frames < 1:
        errors.append(f"{prefix}: '{OPTIONAL_SCENE_3D_META}' 'num_frames' must be an integer >= 1")

    cam = meta.get("initial_camera")
    if (
        not isinstance(cam, dict)
        or not isinstance(cam.get("pos"), list)
        or len(cam["pos"]) != 3
        or not all(_is_finite_number(v) for v in cam["pos"])
        or not isinstance(cam.get("target"), list)
        or len(cam["target"]) != 3
        or not all(_is_finite_number(v) for v in cam["target"])
    ):
        errors.append(f"{prefix}: '{OPTIONAL_SCENE_3D_META}' missing valid 'initial_camera' pos/target")

    if errors:
        return None, errors

    assert isinstance(house_key, str) and isinstance(poses_file, str)
    assert isinstance(init_names, list) and isinstance(moving_names, list) and isinstance(num_frames, int)
    assert isinstance(cam, dict)

    # Validate poses binary
    poses_path = episode_dir / poses_file
    if not poses_path.is_file():
        errors.append(f"{prefix}: missing poses file '{poses_file}' referenced by '{OPTIONAL_SCENE_3D_META}'")
    else:
        poses_raw, p_err = _read_maybe_gunzip_prefix(poses_path)
        if p_err is not None or poses_raw is None:
            errors.append(f"{prefix}: {p_err}")
        elif len(poses_raw) < 20:
            errors.append(f"{prefix}: '{poses_file}' is shorter than 20-byte FLXP header")
        else:
            magic, ver, n_init, n_mov, n_fr = struct.unpack("<4sIIII", poses_raw[:20])
            expected_len = 20 + (n_fr + n_init * 7 + n_fr * n_mov * 7) * 4
            if magic != POSES_MAGIC or ver != 1:
                errors.append(f"{prefix}: '{poses_file}' has invalid FLXP header ({magic!r}, v={ver})")
            elif len(poses_raw) != expected_len:
                errors.append(
                    f"{prefix}: '{poses_file}' length mismatch ({len(poses_raw)} != {expected_len})"
                )
            elif n_init != len(init_names) or n_mov != len(moving_names) or n_fr != num_frames:
                errors.append(
                    f"{prefix}: '{poses_file}' counts ({n_init}, {n_mov}, {n_fr}) do not match "
                    f"'{OPTIONAL_SCENE_3D_META}' ({len(init_names)}, {len(moving_names)}, {num_frames})"
                )

    # Locate and validate shared house GLB (.glb.gz or .glb)
    glb_candidates: list[Path] = []
    if scenes_dir is not None:
        glb_candidates.extend([scenes_dir / house_key / "scene.glb.gz", scenes_dir / house_key / "scene.glb"])
    parent_scenes = episode_dir.parent / "_scenes"
    glb_candidates.extend(
        [parent_scenes / house_key / "scene.glb.gz", parent_scenes / house_key / "scene.glb"]
    )
    glb_candidates.extend([episode_dir / "scene.glb.gz", episode_dir / "scene.glb"])

    glb_source = next((p for p in glb_candidates if p.is_file()), None)
    if glb_source is None:
        errors.append(
            f"{prefix}: missing shared house GLB for house_key={house_key!r} "
            "(expected scene.glb.gz or scene.glb under --scenes-dir or _scenes/)"
        )
    else:
        glb_head, g_err = _read_maybe_gunzip_prefix(glb_source, max_bytes=12)
        if g_err is not None or glb_head is None:
            errors.append(f"{prefix}: {g_err}")
        elif len(glb_head) < 12 or glb_head[:4] != GLB_MAGIC:
            errors.append(f"{prefix}: '{glb_source.name}' does not have a valid glTF binary (GLB) header")
        else:
            glb_ver = struct.unpack("<I", glb_head[4:8])[0]
            if glb_ver != 2:
                errors.append(f"{prefix}: '{glb_source.name}' has unsupported glTF version {glb_ver}")

    if errors or glb_source is None:
        return None, errors

    # Allowlisted public scene_3d.json: drop export_stats, verification, raw MuJoCo check fields, etc.
    cam_fov = float(cam["fov"]) if _is_finite_number(cam.get("fov")) and float(cam["fov"]) > 0.0 else 56.0
    resolved_ep_id = (
        episode_id
        if _is_non_empty_str(episode_id)
        else (meta["episode_id"].strip() if _is_non_empty_str(meta.get("episode_id")) else prefix)
    )
    public_meta: dict[str, Any] = {
        "schema_version": 1,
        "episode_id": resolved_ep_id,
        "house_key": house_key.strip(),
        "poses_file": poses_file.strip(),
        "num_frames": num_frames,
    }
    if _is_finite_number(meta.get("duration_s")) and float(meta["duration_s"]) >= 0.0:
        public_meta["duration_s"] = round(float(meta["duration_s"]), 3)
    if _is_finite_number(meta.get("fps")) and float(meta["fps"]) > 0.0:
        public_meta["fps"] = round(float(meta["fps"]), 3)
    public_meta["init_body_names"] = list(init_names)
    public_meta["moving_body_names"] = list(moving_names)
    public_meta["initial_camera"] = {
        "pos": [round(float(v), 6) for v in cam["pos"]],
        "target": [round(float(v), 6) for v in cam["target"]],
        "fov": round(cam_fov, 3),
    }

    return (
        ValidatedScene3D(
            house_key=house_key.strip(),
            glb_source=glb_source,
            glb_filename=glb_source.name,
            glb_bytes=glb_source.stat().st_size,
            public_meta=public_meta,
            poses_source=poses_path,
            poses_filename=poses_file.strip(),
            poses_bytes=poses_path.stat().st_size,
        ),
        [],
    )


def validate_episode_dir(
    episode_dir: Path,
    *,
    scenes_dir: Path | None = None,
) -> tuple[ValidatedEpisode | None, list[str]]:
    """Validate a single episode directory and return (ValidatedEpisode | None, errors)."""
    errors: list[str] = []
    prefix = episode_dir.name

    result_path = episode_dir / "result.json"
    record: dict[str, Any] | None = None
    result_bytes = 0

    if not result_path.exists():
        errors.append(f"{prefix}: missing required file 'result.json'")
    elif not result_path.is_file():
        errors.append(f"{prefix}: 'result.json' is not a regular file")
    else:
        result_bytes = result_path.stat().st_size
        if result_bytes <= 0:
            errors.append(f"{prefix}: 'result.json' is empty")
        else:
            try:
                parsed = json.loads(result_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f"{prefix}: invalid JSON in 'result.json': {exc}")
            else:
                if not isinstance(parsed, dict):
                    errors.append(f"{prefix}: 'result.json' must contain a JSON object")
                else:
                    record = parsed

    if record is not None:
        missing = [field for field in REQUIRED_RESULT_FIELDS if field not in record]
        if missing:
            errors.append(f"{prefix}: 'result.json' missing required field(s): {', '.join(missing)}")
        else:
            ep_id = record["episode_id"]
            if not _is_non_empty_str(ep_id):
                errors.append(f"{prefix}: 'episode_id' must be a non-empty string")
            elif not SAFE_ID_RE.match(ep_id) or ".." in ep_id:
                errors.append(
                    f"{prefix}: 'episode_id' {ep_id!r} contains unsafe characters "
                    "(use letters, digits, '.', '_', '-'; no '..' or slashes)"
                )

            for str_field in ("scene", "task_set", "prompt", "simulator", "simulator_version"):
                if not _is_non_empty_str(record[str_field]):
                    errors.append(f"{prefix}: '{str_field}' must be a non-empty string")

            created_at = record["created_at"]
            if not _is_non_empty_str(created_at) or not _validate_iso8601(created_at):
                errors.append(f"{prefix}: 'created_at' must be a valid ISO-8601 timestamp string")

            if not _is_strict_int(record["seed"]):
                errors.append(f"{prefix}: 'seed' must be an integer")

            if not isinstance(record["success"], bool):
                errors.append(f"{prefix}: 'success' must be a boolean")

            if not _is_finite_number(record["duration_s"]) or float(record["duration_s"]) < 0.0:
                errors.append(f"{prefix}: 'duration_s' must be a finite number >= 0")

            if not _is_strict_int(record["steps"]) or record["steps"] < 0:
                errors.append(f"{prefix}: 'steps' must be an integer >= 0")

            if not _is_strict_int(record["steps_per_prediction"]) or record["steps_per_prediction"] < 1:
                errors.append(f"{prefix}: 'steps_per_prediction' must be an integer >= 1")

            policy = record["policy"]
            if not isinstance(policy, str) or policy not in ALLOWED_POLICIES:
                errors.append(f"{prefix}: 'policy' must be one of {list(ALLOWED_POLICIES)}, got {policy!r}")
            else:
                checkpoint = record["checkpoint"]
                if policy == "flux":
                    if not _is_non_empty_str(checkpoint):
                        errors.append(
                            f"{prefix}: 'checkpoint' must be a non-empty string when policy is 'flux'"
                        )
                else:
                    if checkpoint is not None and not isinstance(checkpoint, str):
                        errors.append(
                            f"{prefix}: 'checkpoint' must be a string or null when policy is 'scripted'"
                        )

            if not _is_finite_number(record["mean_inference_ms"]) or float(record["mean_inference_ms"]) < 0.0:
                errors.append(f"{prefix}: 'mean_inference_ms' must be a finite number >= 0")

    media_bytes: dict[str, int] = {}
    for fname in REQUIRED_MEDIA_FILES:
        size, err = _validate_media_file(episode_dir / fname, fname)
        if err is not None:
            errors.append(f"{prefix}: {err}")
        else:
            media_bytes[fname] = size

    ep_id_hint = (
        record["episode_id"].strip()
        if isinstance(record, dict) and _is_non_empty_str(record.get("episode_id"))
        else None
    )
    scene_3d, s3d_errs = _validate_scene_3d(episode_dir, prefix, scenes_dir, episode_id=ep_id_hint)
    if s3d_errs:
        errors.extend(s3d_errs)

    if errors or record is None:
        return None, errors

    # Allowlisted public result.json record: drop local paths, server URLs, ports,
    # usernames, hostnames, internal task ids, timings, and raw scene_rebuild data.
    normalized: dict[str, Any] = {
        "episode_id": record["episode_id"].strip(),
        "scene": record["scene"].strip(),
        "task_set": record["task_set"].strip(),
        "prompt": record["prompt"].strip(),
        "seed": int(record["seed"]),
        "success": bool(record["success"]),
        "duration_s": round(float(record["duration_s"]), 3),
        "steps": int(record["steps"]),
        "steps_per_prediction": int(record["steps_per_prediction"]),
        "policy": record["policy"],
        "checkpoint": record["checkpoint"].strip() if isinstance(record["checkpoint"], str) else None,
        "mean_inference_ms": round(float(record["mean_inference_ms"]), 3),
        "simulator": record["simulator"].strip(),
        "simulator_version": record["simulator_version"].strip(),
        "created_at": record["created_at"].strip(),
    }
    raw_mj_ver = record.get("mujoco_version")
    if _is_non_empty_str(raw_mj_ver):
        normalized["mujoco_version"] = raw_mj_ver.strip()

    cam_sel = record.get("exo_camera_2_selection")
    if isinstance(cam_sel, dict):
        if isinstance(cam_sel.get("changed_from_default"), bool):
            normalized["exo_camera_2_moved"] = cam_sel["changed_from_default"]
        cand = cam_sel.get("candidate_name")
        if _is_non_empty_str(cand) and SAFE_PLACEMENT_RE.match(cand.strip()):
            normalized["exo_camera_2_placement"] = cand.strip()
    else:
        if isinstance(record.get("exo_camera_2_moved"), bool):
            normalized["exo_camera_2_moved"] = record["exo_camera_2_moved"]
        cand = record.get("exo_camera_2_placement")
        if _is_non_empty_str(cand) and SAFE_PLACEMENT_RE.match(cand.strip()):
            normalized["exo_camera_2_placement"] = cand.strip()

    raw_res: Any = record.get("camera_resolution")
    if raw_res is None and isinstance(record.get("scene_rebuild"), dict):
        raw_res = record["scene_rebuild"].get("img_resolution")
    if isinstance(raw_res, list) and len(raw_res) == 2 and all(_is_strict_int(v) and v > 0 for v in raw_res):
        normalized["camera_resolution"] = [int(raw_res[0]), int(raw_res[1])]

    raw_note = record.get("note")
    if _is_non_empty_str(raw_note):
        normalized["note"] = raw_note.strip()

    return (
        ValidatedEpisode(
            source_dir=episode_dir,
            record=normalized,
            media_bytes=media_bytes,
            scene_3d=scene_3d,
        ),
        [],
    )


def load_and_validate_episodes(
    input_dir: Path,
    *,
    scenes_dir: Path | None = None,
) -> list[ValidatedEpisode]:
    """Discover and validate all episode subdirectories under ``input_dir``."""
    if not input_dir.exists():
        raise ValidationError([f"Input directory does not exist: {input_dir}"])
    if not input_dir.is_dir():
        raise ValidationError([f"Input path is not a directory: {input_dir}"])

    subdirs = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_dir() and not p.name.startswith((".", "_")) and p.name != "__pycache__"
    )
    if not subdirs:
        raise ValidationError([f"No episode subdirectories found in {input_dir}"])

    all_errors: list[str] = []
    episodes: list[ValidatedEpisode] = []
    seen_ids: dict[str, str] = {}

    for subdir in subdirs:
        ep, errs = validate_episode_dir(subdir, scenes_dir=scenes_dir)
        if errs:
            all_errors.extend(errs)
            continue
        assert ep is not None
        ep_id = ep.record["episode_id"]
        if ep_id in seen_ids:
            all_errors.append(
                f"{subdir.name}: duplicate episode_id {ep_id!r} (already seen in '{seen_ids[ep_id]}')"
            )
            continue
        seen_ids[ep_id] = subdir.name
        episodes.append(ep)

    if all_errors:
        raise ValidationError(all_errors)

    episodes.sort(
        key=lambda e: (
            e.record["scene"],
            e.record["task_set"],
            e.record["prompt"],
            e.record["seed"],
            e.record["episode_id"],
        )
    )
    return episodes


def _select_episodes(
    all_episodes: list[ValidatedEpisode], max_episodes: int | None
) -> list[ValidatedEpisode]:
    """Select up to ``max_episodes`` deterministically, preserving scene spread and failures."""
    if max_episodes is None or max_episodes >= len(all_episodes):
        return list(all_episodes)
    if max_episodes < 1:
        raise ValidationError(["--max-episodes must be >= 1 when provided"])

    by_scene: dict[str, list[ValidatedEpisode]] = {}
    for ep in all_episodes:
        by_scene.setdefault(ep.record["scene"], []).append(ep)

    # Interleave failures and successes within each scene so a selection never hides failures.
    queues: list[list[ValidatedEpisode]] = []
    for scene in sorted(by_scene):
        eps = by_scene[scene]
        succ = [e for e in eps if e.record["success"]]
        fail = [e for e in eps if not e.record["success"]]
        interleaved: list[ValidatedEpisode] = []
        while succ or fail:
            if succ:
                interleaved.append(succ.pop(0))
            if fail:
                interleaved.append(fail.pop(0))
        queues.append(interleaved)

    selected: list[ValidatedEpisode] = []
    while len(selected) < max_episodes and any(queues):
        for q in queues:
            if q and len(selected) < max_episodes:
                selected.append(q.pop(0))

    selected.sort(
        key=lambda e: (
            e.record["scene"],
            e.record["task_set"],
            e.record["prompt"],
            e.record["seed"],
            e.record["episode_id"],
        )
    )
    return selected


def _compute_stats(
    all_episodes: list[ValidatedEpisode],
    displayed: list[ValidatedEpisode],
) -> dict[str, Any]:
    flux_all = [e for e in all_episodes if e.record["policy"] == "flux"]
    flux_successes = sum(1 for e in flux_all if e.record["success"])
    flux_total = len(flux_all)
    flux_failures = flux_total - flux_successes
    flux_rate = round(flux_successes / flux_total, 6) if flux_total > 0 else None

    flux_disp = [e for e in displayed if e.record["policy"] == "flux"]
    disp_flux_successes = sum(1 for e in flux_disp if e.record["success"])
    disp_flux_total = len(flux_disp)
    disp_flux_failures = disp_flux_total - disp_flux_successes

    scripted_all = len(all_episodes) - flux_total
    scripted_disp = len(displayed) - disp_flux_total

    return {
        "total_recorded_episodes": len(all_episodes),
        "displayed_episodes": len(displayed),
        "is_selection": len(displayed) < len(all_episodes),
        "flux_total": flux_total,
        "flux_successes": flux_successes,
        "flux_failures": flux_failures,
        "flux_success_rate": flux_rate,
        "displayed_flux_total": disp_flux_total,
        "displayed_flux_successes": disp_flux_successes,
        "displayed_flux_failures": disp_flux_failures,
        "scripted_total": scripted_all,
        "displayed_scripted_total": scripted_disp,
    }


def _compute_scenes(
    all_episodes: list[ValidatedEpisode],
    displayed: list[ValidatedEpisode],
    *,
    preserve_display_order: bool = False,
) -> list[dict[str, Any]]:
    all_by_scene: dict[str, list[ValidatedEpisode]] = {}
    for ep in all_episodes:
        all_by_scene.setdefault(ep.record["scene"], []).append(ep)

    disp_by_scene: dict[str, list[ValidatedEpisode]] = {}
    scene_order: list[str] = []
    for ep in displayed:
        sid = ep.record["scene"]
        if sid not in disp_by_scene:
            disp_by_scene[sid] = []
            scene_order.append(sid)
        disp_by_scene[sid].append(ep)

    ordered_scene_ids = scene_order if preserve_display_order else sorted(disp_by_scene)
    scenes: list[dict[str, Any]] = []
    for scene_id in ordered_scene_ids:
        disp_eps = disp_by_scene[scene_id]
        all_eps = all_by_scene[scene_id]
        flux_eps = [e for e in all_eps if e.record["policy"] == "flux"]
        flux_total = len(flux_eps)
        flux_succ = sum(1 for e in flux_eps if e.record["success"])
        flux_fail = flux_total - flux_succ
        scenes.append(
            {
                "id": scene_id,
                "label": format_scene_label(scene_id),
                "task_sets": sorted(
                    {e.record["task_set"] for e in disp_eps},
                    key=lambda ts: (_TASK_SET_ORDER.get(ts, 99), ts),
                ),
                "displayed_count": len(disp_eps),
                "total_recorded_count": len(all_eps),
                "flux_total": flux_total,
                "flux_successes": flux_succ,
                "flux_failures": flux_fail,
                "flux_success_rate": round(flux_succ / flux_total, 6) if flux_total > 0 else None,
                "scripted_total": len(all_eps) - flux_total,
            }
        )
    return scenes


def _dir_inventory(path: Path) -> tuple[int, int, tuple[str, int] | None]:
    total = 0
    count = 0
    largest: tuple[str, int] | None = None
    for item in path.rglob("*"):
        if item.is_file():
            sz = item.stat().st_size
            total += sz
            count += 1
            if largest is None or sz > largest[1]:
                largest = (item.relative_to(path).as_posix(), sz)
    return total, count, largest


def _dir_size_bytes(path: Path) -> int:
    total, _, _ = _dir_inventory(path)
    return total


def _check_output_dir(directory: Path) -> None:
    """Refuse to reuse an output directory that is not empty and was not written by this script."""
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise BuildError(f"Output path {directory} is not a directory")
    if directory.exists() and any(directory.iterdir()) and not (directory / BUILD_MARKER).is_file():
        raise BuildError(
            f"Output directory {directory} is not empty and has no {BUILD_MARKER} marker from an earlier "
            "build; choose an empty or new directory"
        )


def _clear_directory_contents(directory: Path) -> None:
    """Remove all children inside ``directory`` without replacing its own inode."""
    for child in directory.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def _order_displayed_episodes(
    displayed: list[ValidatedEpisode],
    featured_episodes: list[str] | None,
) -> list[ValidatedEpisode]:
    """Place requested featured episodes first without dropping or hiding any runs."""
    if not featured_episodes:
        return list(displayed)
    by_id = {ep.record["episode_id"]: ep for ep in displayed}
    unknown = [eid for eid in featured_episodes if eid not in by_id]
    if unknown:
        raise ValidationError(
            [f"--featured episode_id(s) not found in displayed episodes: {', '.join(unknown)}"]
        )
    featured_rank = {eid: idx for idx, eid in enumerate(featured_episodes)}
    return sorted(
        displayed,
        key=lambda e: (
            0 if e.record["episode_id"] in featured_rank else 1,
            featured_rank.get(e.record["episode_id"], 0),
            _TASK_SET_ORDER.get(e.record["task_set"], 99),
            e.record["task_set"],
            e.record["episode_id"],
        ),
    )


def build_site(
    input_dir: Path,
    output_dir: Path,
    *,
    allow_scripted: bool = False,
    max_episodes: int | None = None,
    default_episode: str | None = None,
    featured_episodes: list[str] | None = None,
    episode_notes: dict[str, str] | None = None,
    template_dir: Path = TEMPLATE_DIR,
    shared_dir: Path | None = None,
    scenes_dir: Path | None = None,
    upload_manifest_path: Path | None = None,
    release_note: str | None = None,
) -> dict[str, Any]:
    """Validate episodes, enforce the scripted guard, and write the static site."""
    if shared_dir is None:
        shared_dir = SHARED_STATIC_DIR
    input_resolved = input_dir.resolve()
    output_resolved = output_dir.resolve()
    if release_note is not None:
        release_note = " ".join(release_note.split())
        if not release_note:
            release_note = None

    if input_resolved == output_resolved:
        raise BuildError("Output directory must be different from input directory")
    if input_resolved in output_resolved.parents or output_resolved in input_resolved.parents:
        raise BuildError("Input and output directories must not be nested inside each other")

    upload_manifest_resolved: Path | None = None
    if upload_manifest_path is not None:
        upload_manifest_resolved = upload_manifest_path.resolve()
        if upload_manifest_resolved == output_resolved or output_resolved in upload_manifest_resolved.parents:
            raise BuildError("Upload manifest path must be outside the output directory")

    for tfile in TEMPLATE_FILES:
        if not (template_dir / tfile).is_file():
            raise BuildError(f"Missing template file: {template_dir / tfile}")
    for sfile in SHARED_FILES:
        if not (shared_dir / sfile).is_file():
            raise BuildError(f"Missing shared file: {shared_dir / sfile}")
    for sdir in SHARED_DIRS:
        if not (shared_dir / sdir).is_dir():
            raise BuildError(f"Missing shared directory: {shared_dir / sdir}")
    missing_shared = [
        rel
        for rel in REQUIRED_SHARED_FILES
        if not (shared_dir / rel).is_file() or (shared_dir / rel).stat().st_size == 0
    ]
    if missing_shared:
        raise BuildError(
            f"Missing shared files in {shared_dir}: {', '.join(missing_shared)} "
            "(fetch the Three.js modules with flux_space/live/tools/fetch_assets.py)"
        )
    _check_output_dir(output_resolved)

    scenes_resolved = scenes_dir.resolve() if scenes_dir is not None else None
    all_episodes = load_and_validate_episodes(input_resolved, scenes_dir=scenes_resolved)

    scripted_ids = [ep.record["episode_id"] for ep in all_episodes if ep.record["policy"] != "flux"]
    if scripted_ids and not allow_scripted:
        raise ScriptedEpisodeError(scripted_ids)

    displayed = _select_episodes(all_episodes, max_episodes)
    displayed = _order_displayed_episodes(displayed, featured_episodes)
    displayed_ids = [ep.record["episode_id"] for ep in displayed]

    validated_notes: dict[str, str] = {}
    if episode_notes is not None:
        if not isinstance(episode_notes, dict):
            raise ValidationError(["episode_notes must be a JSON object mapping episode_id -> note string"])
        for k, v in episode_notes.items():
            if not _is_non_empty_str(k) or not _is_non_empty_str(v):
                raise ValidationError(
                    [f"Invalid episode note entry for {k!r}: key and value must be non-empty strings"]
                )
            if k.strip() not in displayed_ids:
                raise ValidationError([f"Episode note key {k!r} not found in displayed episodes"])
            validated_notes[k.strip()] = v.strip()

    resolved_default_episode: str | None = None
    if default_episode is not None:
        if default_episode not in displayed_ids:
            raise ValidationError(
                [
                    f"--default-episode {default_episode!r} not found in displayed episodes "
                    f"({', '.join(displayed_ids)})"
                ]
            )
        resolved_default_episode = default_episode
    elif displayed_ids:
        resolved_default_episode = displayed_ids[0]

    stats = _compute_stats(all_episodes, displayed)
    scenes = _compute_scenes(
        all_episodes,
        displayed,
        preserve_display_order=bool(featured_episodes),
    )

    # All validation passed; now write the output directory cleanly while preserving its inode.
    _check_output_dir(output_resolved)
    if output_resolved.exists():
        _clear_directory_contents(output_resolved)
    else:
        output_resolved.mkdir(parents=True, exist_ok=True)
    (output_resolved / BUILD_MARKER).write_text("Built by flux_space/site/build.py\n", encoding="utf-8")

    for tfile in TEMPLATE_FILES:
        if tfile == "README.md":
            readme = (template_dir / tfile).read_text(encoding="utf-8")
            status = f"- **Release status**: {release_note}" if release_note else ""
            readme = readme.replace(README_RELEASE_PLACEHOLDER + "\n", status + "\n" if status else "")
            (output_resolved / tfile).write_text(readme, encoding="utf-8")
            continue
        shutil.copy2(template_dir / tfile, output_resolved / tfile)
    for sfile in SHARED_FILES:
        shutil.copy2(shared_dir / sfile, output_resolved / sfile)
    for sdir in SHARED_DIRS:
        shutil.copytree(shared_dir / sdir, output_resolved / sdir)

    episodes_out = output_resolved / "episodes"
    episodes_out.mkdir(parents=True, exist_ok=True)

    manifest_episodes: list[dict[str, Any]] = []
    copied_houses: dict[str, tuple[str, int]] = {}  # house_key -> (rel_path, bytes)
    episodes_bytes = 0
    shared_scenes_bytes = 0

    for ep in displayed:
        ep_id = ep.record["episode_id"]
        dest_dir = episodes_out / ep_id
        dest_dir.mkdir(parents=True, exist_ok=True)

        for fname in REQUIRED_MEDIA_FILES:
            shutil.copy2(ep.source_dir / fname, dest_dir / fname)

        # Write allowlisted public result.json (never copy raw source result.json)
        public_result = {k: v for k, v in ep.record.items() if k in PUBLIC_RESULT_FIELDS}
        if ep_id in validated_notes:
            public_result["note"] = validated_notes[ep_id]
        result_bytes_raw = (json.dumps(public_result, indent=2) + "\n").encode("utf-8")
        (dest_dir / "result.json").write_bytes(result_bytes_raw)
        public_result_bytes = len(result_bytes_raw)

        ep_total_bytes = sum(ep.media_bytes.values()) + public_result_bytes

        scene_3d_entry: dict[str, Any] | None = None
        if ep.scene_3d is not None:
            s3d = ep.scene_3d
            if s3d.house_key not in copied_houses:
                house_out = output_resolved / "scenes" / s3d.house_key
                house_out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s3d.glb_source, house_out / s3d.glb_filename)
                rel_glb = f"scenes/{s3d.house_key}/{s3d.glb_filename}"
                copied_houses[s3d.house_key] = (rel_glb, s3d.glb_bytes)
                shared_scenes_bytes += s3d.glb_bytes
            else:
                rel_glb, _ = copied_houses[s3d.house_key]

            # Write allowlisted public scene_3d.json (never copy raw source scene_3d.json)
            public_meta = {k: v for k, v in s3d.public_meta.items() if k in PUBLIC_SCENE_3D_FIELDS}
            meta_bytes_raw = (json.dumps(public_meta, indent=2) + "\n").encode("utf-8")
            (dest_dir / OPTIONAL_SCENE_3D_META).write_bytes(meta_bytes_raw)
            shutil.copy2(s3d.poses_source, dest_dir / s3d.poses_filename)
            ep_total_bytes += len(meta_bytes_raw) + s3d.poses_bytes

            scene_3d_entry = {
                "house_key": s3d.house_key,
                "glb": rel_glb,
                "meta": f"episodes/{ep_id}/{OPTIONAL_SCENE_3D_META}",
                "poses": f"episodes/{ep_id}/{s3d.poses_filename}",
                "glb_bytes": s3d.glb_bytes,
                "poses_bytes": s3d.poses_bytes,
            }

        episodes_bytes += ep_total_bytes

        entry = dict(public_result)
        entry["video"] = f"episodes/{ep_id}/video.mp4"
        entry["inputs"] = f"episodes/{ep_id}/inputs.mp4"
        entry["poster"] = f"episodes/{ep_id}/poster.jpg"
        entry["result"] = f"episodes/{ep_id}/result.json"
        entry["scene_3d"] = scene_3d_entry
        entry["files_bytes"] = {
            "video": ep.media_bytes["video.mp4"],
            "inputs": ep.media_bytes["inputs.mp4"],
            "poster": ep.media_bytes["poster.jpg"],
            "result": public_result_bytes,
            "scene_3d_poses": ep.scene_3d.poses_bytes if ep.scene_3d else 0,
            "total": ep_total_bytes,
        }
        manifest_episodes.append(entry)

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "allow_scripted": bool(allow_scripted),
        "contains_scripted": stats["displayed_scripted_total"] > 0 or stats["scripted_total"] > 0,
        "default_episode": resolved_default_episode,
        "shared_scenes": {hk: {"glb": rel, "bytes": bsz} for hk, (rel, bsz) in sorted(copied_houses.items())},
        "stats": stats,
        "scenes": scenes,
        "episodes": manifest_episodes,
    }
    if release_note:
        manifest["release_note"] = release_note
    manifest = {k: v for k, v in manifest.items() if k in PUBLIC_MANIFEST_FIELDS}

    manifest_path = output_resolved / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if upload_manifest_resolved is not None:
        write_upload_manifest(output_resolved, upload_manifest_resolved)

    total_site_bytes, total_file_count, largest_file = _dir_inventory(output_resolved)
    static_bytes = total_site_bytes - episodes_bytes - shared_scenes_bytes

    return {
        "output_dir": str(output_resolved),
        "manifest_path": str(manifest_path),
        "upload_manifest_path": str(upload_manifest_resolved) if upload_manifest_resolved else None,
        "stats": stats,
        "scene_count": len(scenes),
        "shared_3d_scenes_count": len(copied_houses),
        "contains_scripted": manifest["contains_scripted"],
        "episodes_bytes": episodes_bytes,
        "shared_scenes_bytes": shared_scenes_bytes,
        "static_bytes": static_bytes,
        "total_site_bytes": total_site_bytes,
        "total_site_human": format_bytes(total_site_bytes),
        "file_count": total_file_count,
        "largest_file": (
            {"path": largest_file[0], "bytes": largest_file[1], "human": format_bytes(largest_file[1])}
            if largest_file is not None
            else None
        ),
    }


def write_upload_manifest(site_dir: Path, manifest_path: Path) -> list[dict[str, Any]]:
    """Write a sorted ``path<TAB>size<TAB>sha256`` inventory outside ``site_dir``."""
    site_resolved = site_dir.resolve()
    out_resolved = manifest_path.resolve()
    if out_resolved == site_resolved or site_resolved in out_resolved.parents:
        raise BuildError("Upload manifest must be written outside the upload directory")

    entries: list[dict[str, Any]] = []
    for item in sorted(p for p in site_resolved.rglob("*") if p.is_file()):
        rel = item.relative_to(site_resolved).as_posix()
        h = hashlib.sha256()
        size = 0
        with item.open("rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                size += len(chunk)
        entries.append({"path": rel, "size": size, "sha256": h.hexdigest()})

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# path\tsize_bytes\tsha256\n"]
    for ent in entries:
        lines.append(f"{ent['path']}\t{ent['size']}\t{ent['sha256']}\n")
    out_resolved.write_text("".join(lines), encoding="utf-8")
    return entries


def _extract_gzip_header_strings(raw: bytes) -> list[str]:
    """Return any FNAME / FCOMMENT strings embedded in a gzip header."""
    if len(raw) < 10 or raw[:2] != GZIP_MAGIC:
        return []
    flg = raw[3]
    pos = 10
    if flg & 0x04:  # FEXTRA
        if pos + 2 > len(raw):
            return []
        xlen = struct.unpack("<H", raw[pos : pos + 2])[0]
        pos += 2 + xlen
    found: list[str] = []
    if flg & 0x08:  # FNAME
        end = raw.find(b"\x00", pos)
        if end != -1:
            name = raw[pos:end].decode("latin1", errors="replace")
            if name:
                found.append(f"FNAME={name}")
            pos = end + 1
    if flg & 0x10:  # FCOMMENT
        end = raw.find(b"\x00", pos)
        if end != -1:
            comment = raw[pos:end].decode("latin1", errors="replace")
            if comment:
                found.append(f"FCOMMENT={comment}")
    return found


def _extract_mp4_metadata_text(data: bytes) -> str:
    """Extract printable ASCII strings from non-mdat MP4 container boxes."""
    pos = 0
    chunks: list[bytes] = []
    n = len(data)
    while pos + 8 <= n:
        sz, btype = struct.unpack(">I4s", data[pos : pos + 8])
        hdr_len = 8
        if sz == 1 and pos + 16 <= n:
            sz = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            hdr_len = 16
        elif sz == 0:
            sz = n - pos
        if sz < hdr_len or pos + sz > n:
            break
        if btype != b"mdat":
            chunks.append(btype)
            chunks.append(data[pos + hdr_len : pos + sz])
        pos += sz
    joined = b"\n".join(chunks)
    return "\n".join(s.decode("ascii") for s in re.findall(rb"[ -~]{4,}", joined))


def _extract_jpeg_metadata_text(data: bytes) -> str:
    """Extract printable ASCII strings from JPEG APP0-APP15 and COM segments."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return ""
    pos = 2
    chunks: list[bytes] = []
    n = len(data)
    while pos + 4 <= n and data[pos] == 0xFF:
        marker = data[pos + 1]
        if marker in (0xDA, 0xD9):  # SOS or EOI
            break
        seg_len = struct.unpack(">H", data[pos + 2 : pos + 4])[0]
        if seg_len < 2 or pos + 2 + seg_len > n:
            break
        if 0xE0 <= marker <= 0xEF or marker == 0xFE:
            chunks.append(data[pos + 4 : pos + 2 + seg_len])
        pos += 2 + seg_len
    joined = b"\n".join(chunks)
    return "\n".join(s.decode("ascii") for s in re.findall(rb"[ -~]{4,}", joined))


def _default_leak_patterns() -> dict[str, re.Pattern[str]]:
    patterns: dict[str, re.Pattern[str]] = {
        "users_path": re.compile(r"/Users/", re.I),
        "home_path": re.compile(r"/home/", re.I),
        "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "hostname_local": re.compile(r"\bMacBook\b|\.local\b", re.I),
        "localhost_or_loopback": re.compile(
            r"\b127\.0\.0\.1\b|\blocalhost\b|\b0\.0\.0\.0\b|ws://|wss://", re.I
        ),
        "private_ip": re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
        "token_or_key": re.compile(
            r"(?<![A-Za-z0-9])(?:hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|gho_[A-Za-z0-9]{10,}|"
            r"sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|AKIA[0-9A-Z]{16}|"
            r"xox[baprs]-[A-Za-z0-9-]+)(?![A-Za-z0-9])|BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"
        ),
        "unused_third_party": re.compile(r"\b(?:objaverse|viser)\b", re.I),
    }
    # Extra comma-separated words to refuse (host names, internal ids), e.g. FLUX_SITE_LEAK_TERMS=gpu7,acme
    terms = [t.strip() for t in os.environ.get("FLUX_SITE_LEAK_TERMS", "").split(",") if t.strip()]
    if terms:
        patterns["leak_term"] = re.compile(
            r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, terms)) + r")(?![A-Za-z0-9])", re.I
        )
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    if user and len(user) >= 3:
        patterns["current_username"] = re.compile(re.escape(user), re.I)
    try:
        host = socket.gethostname()
    except Exception:
        host = ""
    if host and len(host) >= 4:
        patterns["current_hostname"] = re.compile(re.escape(host), re.I)
    return patterns


def scan_site_dir(
    site_dir: Path,
    *,
    extra_patterns: dict[str, re.Pattern[str]] | None = None,
) -> list[dict[str, str]]:
    """Scan every file in ``site_dir`` (including decompressed .gz, GLB JSON, MP4/JPEG metadata).

    Returns a list of finding dicts ``{"rule", "path", "match", "snippet"}``.
    """
    site_resolved = site_dir.resolve()
    patterns = _default_leak_patterns()
    if extra_patterns:
        patterns.update(extra_patterns)

    # Rules safe to run on raw binary buffers (unambiguous signatures, not 3-byte ASCII coincidences)
    binary_safe_rules = {
        "users_path",
        "home_path",
        "hostname_local",
        "localhost_or_loopback",
        "token_or_key",
        "current_username",
        "current_hostname",
    }
    if extra_patterns:
        binary_safe_rules.update(extra_patterns.keys())

    findings: list[dict[str, str]] = []

    def _scan_text(label: str, text: str, rule_subset: set[str] | None = None) -> None:
        for rule, pat in patterns.items():
            if rule_subset is not None and rule not in rule_subset:
                continue
            for m in pat.finditer(text):
                start = max(0, m.start() - 32)
                end = min(len(text), m.end() + 32)
                snippet = text[start:end].replace("\n", "\\n")
                findings.append(
                    {
                        "rule": rule,
                        "path": label,
                        "match": m.group(0),
                        "snippet": snippet,
                    }
                )

    for item in sorted(p for p in site_resolved.rglob("*") if p.is_file()):
        rel = item.relative_to(site_resolved).as_posix()
        lower = rel.lower()

        if lower.endswith(".glb.gz"):
            raw_gz = item.read_bytes()
            for hdr_str in _extract_gzip_header_strings(raw_gz):
                findings.append(
                    {
                        "rule": "gzip_header_metadata",
                        "path": rel,
                        "match": hdr_str,
                        "snippet": hdr_str,
                    }
                )
            raw = gzip.decompress(raw_gz)
            if len(raw) >= 20 and raw[:4] == GLB_MAGIC:
                clen, _ctype = struct.unpack("<II", raw[12:20])
                jtext = raw[20 : 20 + clen].decode("utf-8", errors="replace")
                _scan_text(f"{rel}[glb-json]", jtext)
                bin_tail = raw[20 + clen :].decode("latin1")
                _scan_text(f"{rel}[glb-bin]", bin_tail, rule_subset=binary_safe_rules)
            else:
                _scan_text(f"{rel}[gz]", raw.decode("utf-8", errors="replace"))
        elif lower.endswith(".gz"):
            raw_gz = item.read_bytes()
            for hdr_str in _extract_gzip_header_strings(raw_gz):
                findings.append(
                    {
                        "rule": "gzip_header_metadata",
                        "path": rel,
                        "match": hdr_str,
                        "snippet": hdr_str,
                    }
                )
            raw = gzip.decompress(raw_gz)
            if lower.endswith(".bin.gz"):
                _scan_text(f"{rel}[bin-raw]", raw.decode("latin1"), rule_subset=binary_safe_rules)
            else:
                _scan_text(f"{rel}[gz]", raw.decode("utf-8", errors="replace"))
        elif lower.endswith(".mp4"):
            meta_txt = _extract_mp4_metadata_text(item.read_bytes())
            _scan_text(f"{rel}[mp4-meta]", meta_txt)
        elif lower.endswith((".jpg", ".jpeg")):
            meta_txt = _extract_jpeg_metadata_text(item.read_bytes())
            _scan_text(f"{rel}[jpg-meta]", meta_txt)
        elif lower.endswith(".woff2"):
            data = item.read_bytes()
            ascii_runs = "\n".join(s.decode("ascii") for s in re.findall(rb"[ -~]{5,}", data))
            _scan_text(f"{rel}[woff2]", ascii_runs)
        else:
            _scan_text(rel, item.read_text(encoding="utf-8", errors="replace"))

    return findings


def _format_summary(report: dict[str, Any]) -> str:
    stats = report["stats"]
    lines = [
        f"Built FLUX 3 Action static site -> {report['output_dir']}",
        f"  Scenes: {report['scene_count']}",
        f"  Episodes: {stats['displayed_episodes']} displayed / {stats['total_recorded_episodes']} recorded"
        + (" (selection)" if stats["is_selection"] else ""),
    ]
    if stats["flux_total"] > 0:
        pct = stats["flux_success_rate"] * 100.0
        lines.append(
            f"  FLUX success rate: {stats['flux_successes']} / {stats['flux_total']} "
            f"({pct:.1f}% — {stats['flux_successes']} completed, {stats['flux_failures']} failed)"
        )
    else:
        lines.append("  FLUX success rate: N/A (0 FLUX episodes)")

    if stats["scripted_total"] > 0:
        lines.append(
            f"  Scripted test episodes: {stats['scripted_total']} "
            "(labelled 'Scripted test motion, not FLUX', excluded from FLUX success rate)"
        )

    lines.append(
        f"  Total site size: {report['total_site_human']} ({report['total_site_bytes']} bytes; "
        f"{report['file_count']} files; "
        f"shared 3D scenes {format_bytes(report['shared_scenes_bytes'])}, "
        f"episodes {format_bytes(report['episodes_bytes'])}, "
        f"static {format_bytes(report['static_bytes'])})"
    )
    if report.get("largest_file"):
        lf = report["largest_file"]
        lines.append(f"  Largest file: {lf['path']} ({lf['human']}, {lf['bytes']} bytes)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate recorded episodes and build the static FLUX 3 Action site."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Directory containing one subfolder per recorded episode.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for the built static site (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--allow-scripted",
        action="store_true",
        help="Allow episodes with policy='scripted' (for local testing only; labelled in UI).",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optionally display only a selection of N episodes while reporting full success rate.",
    )
    parser.add_argument(
        "--default-episode",
        type=str,
        default=None,
        help="Optional episode_id to show first when the page opens without a #ep= hash.",
    )
    parser.add_argument(
        "--featured",
        type=str,
        default=None,
        help="Optional comma-separated episode_ids to place first in lists (without hiding any runs).",
    )
    parser.add_argument(
        "--notes-file",
        type=Path,
        default=None,
        help="Optional JSON file mapping episode_id to a short plain note shown on that run.",
    )
    parser.add_argument(
        "--scenes-dir",
        type=Path,
        default=None,
        help="Optional directory containing shared house 3D GLB assets (<scenes-dir>/<house_key>/scene.glb.gz).",
    )
    parser.add_argument(
        "--upload-manifest",
        type=Path,
        default=None,
        help="Optional path outside --output to write a sorted path/size/sha256 upload manifest.",
    )
    parser.add_argument(
        "--release-note",
        type=str,
        default=None,
        help="Optional one-line release status shown in the README and the Settings panel (default: none).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print build summary as JSON.",
    )
    args = parser.parse_args(argv)

    featured_list: list[str] | None = None
    if args.featured:
        featured_list = [x.strip() for x in args.featured.split(",") if x.strip()]

    notes_map: dict[str, str] | None = None
    if args.notes_file is not None:
        try:
            notes_map = json.loads(args.notes_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: Could not read --notes-file {args.notes_file}: {exc}", file=sys.stderr)
            return 1

    try:
        report = build_site(
            args.input,
            args.output,
            allow_scripted=args.allow_scripted,
            max_episodes=args.max_episodes,
            default_episode=args.default_episode,
            featured_episodes=featured_list,
            episode_notes=notes_map,
            scenes_dir=args.scenes_dir,
            upload_manifest_path=args.upload_manifest,
            release_note=args.release_note,
        )
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
