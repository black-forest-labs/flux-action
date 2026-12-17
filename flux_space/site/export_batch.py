"""Resumable batch exporter for recorded MolmoSpaces episodes.

Groups episodes by house so each house produces ONE shared compressed GLB
(`_scenes/<house_key>/scene.glb.gz`) covering the union of robot/target workspaces
for every episode in that house, exports per-episode pose tracks (`poses.bin.gz`)
and raycast-checked initial cameras (`scene_3d.json`), verifies each episode
numerically against MuJoCo, and skips already-verified episodes on resume.

Resume is keyed by the export settings and the source files: an episode is only skipped when its
output was verified, was exported with the same ``--cull-radius``/``--max-tex-dim``/``--jpeg-quality``
from an unchanged ``result.json``/``trajectory.npz`` (recorded in ``<output>/_export_keys.json``),
and its house GLB was built with the same settings. A house whose GLB is stale, or every house with
``--force``, is rebuilt once and all of its episodes are re-exported.

Usage (from the repo root, with the simulator venv, see flux_space/sim/README.md)::

    flux_space/sim/.venv/bin/python -m flux_space.site.export_batch \\
        --input flux_space/sim/data/outputs/flux_40 --output flux_space/site/flux_40_episodes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from flux_space.sim import export_scene

FIRST_LOAD_LIMIT_BYTES = 25 * 1024 * 1024
EXPORT_KEYS_FILE = "_export_keys.json"
SOURCE_FILES = ("result.json", "trajectory.npz")


def _export_settings(args: argparse.Namespace) -> dict[str, Any]:
    """The settings recorded by export_scene under ``export_stats.removed``."""
    return {
        "cull_radius_m": float(args.cull_radius),
        "max_tex_dim": int(args.max_tex_dim),
        "jpeg_quality": int(args.jpeg_quality),
    }


def _settings_match(stats: Any, settings: dict[str, Any]) -> bool:
    removed = stats.get("removed") if isinstance(stats, dict) else None
    return isinstance(removed, dict) and all(removed.get(k) == v for k, v in settings.items())


def _export_key(ep_dir: Path, settings: dict[str, Any]) -> dict[str, Any]:
    sources = {name: hashlib.sha256((ep_dir / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    return {"settings": settings, "sources": sources}


def _house_is_current(scenes_root: Path, house_key: str, settings: dict[str, Any]) -> bool:
    meta_path = scenes_root / house_key / "scene_meta.json"
    if not (scenes_root / house_key / "scene.glb.gz").is_file() or not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return _settings_match(meta.get("stats"), settings)


def _is_already_verified(ep_out: Path, scenes_root: Path) -> dict[str, Any] | None:
    meta_path = ep_out / "scene_3d.json"
    if not meta_path.is_file():
        return None
    for req in ("poses.bin.gz", "video.mp4", "inputs.mp4", "poster.jpg", "result.json"):
        if not (ep_out / req).is_file():
            return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    house_key = meta.get("house_key")
    if not house_key or not (scenes_root / house_key / "scene.glb.gz").is_file():
        return None
    ver = meta.get("verification")
    if not isinstance(ver, dict):
        return None
    if (
        ver.get("max_pos_err_m", 1.0) > 1e-3
        or ver.get("max_ang_err_deg", 1.0) > 0.05
        or ver.get("max_vert_err_m", 1.0) > 1e-3
    ):
        return None
    return meta


def _collect_house_anchors(
    episode_dirs: list[Path],
) -> dict[str, list[np.ndarray]]:
    """Collect robot + target world anchor points per scene from benchmark specs."""
    from molmo_spaces.evaluation.benchmark_schema import load_all_episodes

    from flux_space.sim.assets import get_benchmark_dir, setup_thor_resource_manager

    setup_thor_resource_manager(install_benchmarks=True)
    bench_cache: dict[str, list[Any]] = {}
    anchors_by_scene: dict[str, list[np.ndarray]] = defaultdict(list)

    for ep_dir in episode_dirs:
        res = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
        scene = str(res["scene"])
        rb = res["scene_rebuild"]
        ts = str(rb["task_set"])
        idx = int(rb["episode_idx"])
        if ts not in bench_cache:
            bench_cache[ts] = load_all_episodes(get_benchmark_dir(ts))
        ep_spec = bench_cache[ts][idx]
        task = ep_spec.task if isinstance(ep_spec.task, dict) else {}
        for pose_key in ("robot_base_pose", "pickup_obj_start_pose", "place_receptacle_start_pose"):
            pose = task.get(pose_key)
            if isinstance(pose, (list, tuple)) and len(pose) >= 3:
                anchors_by_scene[scene].append(np.asarray(pose[:3], dtype=np.float64))
    return anchors_by_scene


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable batch 3D exporter for recorded FLUX episodes.")
    parser.add_argument(
        "--input", required=True, type=Path, help="Input directory containing episode subfolders."
    )
    parser.add_argument("--output", required=True, type=Path, help="Output episodes directory.")
    parser.add_argument("--cull-radius", type=float, default=5.5)
    parser.add_argument("--max-tex-dim", type=int, default=512)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument(
        "--force", action="store_true", help="Rebuild every house GLB once and re-export every episode."
    )
    args = parser.parse_args(argv)

    in_root = args.input.resolve()
    out_root = args.output.resolve()
    scenes_root = out_root / "_scenes"
    settings = _export_settings(args)

    ep_dirs = sorted(
        d
        for d in in_root.iterdir()
        if d.is_dir() and (d / "result.json").is_file() and (d / "trajectory.npz").is_file()
    )
    if not ep_dirs:
        print(f"ERROR: No recorded episodes found in {in_root}", file=sys.stderr)
        return 1

    # Group by scene; order pick_and_place first in each scene so dynamically added receptacles
    # (e.g. place_receptacle/Bowl_27 in house_100) are included in the shared house GLB.
    # Episode ids come from the (downloaded) result.json files: validate them all before any output IO.
    by_scene: dict[str, list[tuple[int, str, Path]]] = defaultdict(list)
    seen_ids: dict[str, Path] = {}
    for d in ep_dirs:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        try:
            ep_id = export_scene.validate_episode_id(res.get("episode_id"))
        except ValueError as exc:
            print(f"ERROR: {d / 'result.json'}: {exc}", file=sys.stderr)
            return 1
        if ep_id in seen_ids:
            print(f"ERROR: episode_id {ep_id!r} appears in both {seen_ids[ep_id]} and {d}", file=sys.stderr)
            return 1
        seen_ids[ep_id] = d
        priority = 0 if res.get("task_set") == "pick_and_place" else 1
        by_scene[str(res["scene"])].append((priority, ep_id, d))

    out_root.mkdir(parents=True, exist_ok=True)
    scenes_root.mkdir(parents=True, exist_ok=True)
    keys_path = out_root / EXPORT_KEYS_FILE
    try:
        export_keys: dict[str, Any] = json.loads(keys_path.read_text(encoding="utf-8"))
        if not isinstance(export_keys, dict):
            export_keys = {}
    except (OSError, json.JSONDecodeError):
        export_keys = {}

    # Houses to rebuild once in this run: all with --force, else those whose GLB is missing or was
    # built with other settings. Every episode in a rebuilt house is re-exported against the new GLB.
    rebuild_houses = {
        scene
        for scene in by_scene
        if args.force
        or not _house_is_current(scenes_root, export_scene.house_key_for(scene, args.cull_radius), settings)
    }
    house_built: set[str] = set()

    ordered_jobs: list[tuple[str, str, Path]] = []
    for scene in sorted(by_scene):
        for _prio, ep_id, d in sorted(by_scene[scene]):
            ordered_jobs.append((scene, ep_id, d))

    anchors_by_scene = _collect_house_anchors(ep_dirs)
    print(
        f"Batch export: {len(ordered_jobs)} episodes across {len(by_scene)} houses -> {out_root}", flush=True
    )

    t_start = time.perf_counter()
    summaries: list[dict[str, Any]] = []
    failures: list[str] = []

    for i, (scene, ep_id, ep_dir) in enumerate(ordered_jobs, start=1):
        ep_out = export_scene.safe_child_dir(out_root, ep_id)
        key = _export_key(ep_dir, settings)
        if scene not in rebuild_houses and export_keys.get(ep_id) == key:
            existing = _is_already_verified(ep_out, scenes_root)
            if existing is not None and _settings_match(existing.get("export_stats"), settings):
                st = existing["export_stats"]["after"]
                ver = existing["verification"]
                cam_chk = existing["initial_camera"].get("check", {})
                print(
                    f"[{i:02d}/{len(ordered_jobs)}] SKIP {ep_id:22s} "
                    f"({scene}) first_load={st['first_load_bytes'] / (1024 * 1024):.2f}MB "
                    f"cam={cam_chk.get('method')} pos={ver['max_pos_err_m']:.2e}",
                    flush=True,
                )
                summaries.append(
                    {
                        "episode_id": ep_id,
                        "scene": scene,
                        "house_key": existing["house_key"],
                        "glb_gz_bytes": st["glb_gz_bytes"],
                        "poses_gz_bytes": st["poses_gz_bytes"],
                        "first_load_bytes": st["first_load_bytes"],
                        "reused_house_glb": existing["export_stats"].get("reused_house_glb", False),
                        "camera_check": cam_chk,
                        "max_pos_err_m": ver["max_pos_err_m"],
                        "max_ang_err_deg": ver["max_ang_err_deg"],
                        "max_vert_err_m": ver["max_vert_err_m"],
                    }
                )
                continue

        extra = anchors_by_scene.get(scene, [])
        try:
            rep = export_scene.export_episode_scene(
                ep_dir,
                out_root,
                scenes_dir=scenes_root,
                cull_radius=args.cull_radius,
                max_tex_dim=args.max_tex_dim,
                jpeg_quality=args.jpeg_quality,
                force_house=scene in rebuild_houses and scene not in house_built,
                verify=True,
                copy_media=True,
                extra_anchors=extra if len(by_scene[scene]) > 1 else None,
            )
            house_built.add(scene)
            export_keys[ep_id] = key
            keys_path.write_text(json.dumps(export_keys, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            st = rep["stats"]["after"]
            ver = rep["verification"]
            meta = json.loads((ep_out / "scene_3d.json").read_text(encoding="utf-8"))
            cam_chk = meta["initial_camera"].get("check", {})
            first_mb = st["first_load_bytes"] / (1024 * 1024)
            reused = "reused" if rep["stats"]["reused_house_glb"] else "built "
            print(
                f"[{i:02d}/{len(ordered_jobs)}] OK   {ep_id:22s} ({reused} {rep['house_key']}) "
                f"glb={st['glb_gz_bytes'] / (1024 * 1024):.2f}MB poses={st['poses_gz_bytes'] / 1024:.1f}KB "
                f"first={first_mb:.2f}MB cam={cam_chk.get('method')}(occ={cam_chk.get('occlusions')},clr={cam_chk.get('clearance_m')}) "
                f"pos={ver['max_pos_err_m']:.2e} ang={ver['max_ang_err_deg']:.2e} vert={ver['max_vert_err_m']:.2e}",
                flush=True,
            )
            if st["first_load_bytes"] >= FIRST_LOAD_LIMIT_BYTES:
                failures.append(f"{ep_id}: first_load {first_mb:.2f}MB >= 25MB")
            summaries.append(
                {
                    "episode_id": ep_id,
                    "scene": scene,
                    "house_key": rep["house_key"],
                    "glb_gz_bytes": st["glb_gz_bytes"],
                    "poses_gz_bytes": st["poses_gz_bytes"],
                    "first_load_bytes": st["first_load_bytes"],
                    "reused_house_glb": rep["stats"]["reused_house_glb"],
                    "camera_check": cam_chk,
                    "max_pos_err_m": ver["max_pos_err_m"],
                    "max_ang_err_deg": ver["max_ang_err_deg"],
                    "max_vert_err_m": ver["max_vert_err_m"],
                }
            )
        except Exception as exc:
            print(f"[{i:02d}/{len(ordered_jobs)}] FAIL {ep_id}: {exc}", file=sys.stderr, flush=True)
            failures.append(f"{ep_id}: {exc}")

    report_path = out_root / "_export_report.json"
    report_obj = {
        "total_episodes": len(ordered_jobs),
        "exported_count": len(summaries),
        "failures": failures,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "episodes": summaries,
    }
    report_path.write_text(json.dumps(report_obj, indent=2) + "\n", encoding="utf-8")
    print(
        f"Done in {report_obj['elapsed_s']}s: {len(summaries)}/{len(ordered_jobs)} exported, "
        f"{len(failures)} failures. Report -> {report_path}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
