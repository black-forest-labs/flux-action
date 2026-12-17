"""THOR-only MolmoSpaces v0.2.9 asset manager for the FLUX 3 Action simulator demo.

Downloads and links ONLY the assets needed for the 4 MS-Bench v1 Franka DROID task sets
(ithor Close/Open, procthor-10k Pick/Pick&Place):
  - robots/franka_droid
  - objects/thor + objects/objathor_metadata
  - grasps/droid
  - benchmarks/molmospaces-bench-v1 (ithor + procthor-10k only, skipping holodeck-objaverse)
  - scenes/refs + on-demand scenes/ithor and scenes/procthor-10k-{train,val,test}

Never downloads Objaverse objects, Objaverse scenes, other robots, or MS-Bench v2.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

SIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = SIM_DIR.parents[1]
# Local-only data (MolmoSpaces cache and assets, episode outputs, temp files); never in git.
DATA_DIR = Path(os.environ.get("FLUX_SIM_DATA_DIR", SIM_DIR / "data")).expanduser().resolve()
CACHE_DIR = DATA_DIR / "cache"
ASSETS_DIR = DATA_DIR / "assets"
OUTPUTS_DIR = DATA_DIR / "outputs"
TMP_DIR = DATA_DIR / ".tmp"

# Pinned THOR-only versions matching MolmoSpaces v0.2.9 molmo_spaces_constants.py.
THOR_ONLY_VERSIONS: dict[str, dict[str, str]] = {
    "robots": {
        "franka_droid": "20260127",
    },
    "scenes": {
        "ithor": "20251217_with_occupancy",
        "refs": "20250923",
        "procthor-10k-train": "20251122_with_occupancy",
        "procthor-10k-val": "20251217_with_occupancy",
        "procthor-10k-test": "20251121_with_occupancy",
    },
    "objects": {
        "thor": "20251117",
        "objathor_metadata": "20260129",
    },
    "grasps": {
        "droid": "20251116",
    },
    "benchmarks": {
        "molmospaces-bench-v1": "20260408",
    },
}

# The 4 MS-Bench v1 THOR task sets (see molmo_spaces/evaluation/ms-bench.md in MolmoSpaces).
TASK_SET_REL_DIRS: dict[str, str] = {
    "pick": (
        "benchmarks/molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/"
        "FrankaPickDroidMiniBench_json_benchmark_20251231"
    ),
    "pick_and_place": (
        "benchmarks/molmospaces-bench-v1/procthor-10k/FrankaPickandPlaceDroidMiniBench/"
        "FrankaPickandPlaceDroidMiniBench_20260111_json_benchmark"
    ),
    "close": (
        "benchmarks/molmospaces-bench-v1/ithor/FrankaCloseDataGenConfig/"
        "FrankaCloseDataGenConfig_20260123_json_benchmark"
    ),
    "open": (
        "benchmarks/molmospaces-bench-v1/ithor/FrankaOpenDataGenConfig/"
        "FrankaOpenDataGenConfig_20260123_json_benchmark"
    ),
}

THOR_BENCHMARK_ARCHIVES = (
    "molmospaces-bench-v1_mjthor_resource.tar.zst",
    "molmospaces-bench-v1_ithor.tar.zst",
    "molmospaces-bench-v1_procthor-.tar.zst",
)


def configure_environment() -> None:
    """Point MolmoSpaces cache, assets, and temp dirs inside DATA_DIR before importing it."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLSPACES_CACHE_DIR", str(CACHE_DIR))
    os.environ.setdefault("MLSPACES_ASSETS_DIR", str(ASSETS_DIR))
    os.environ.setdefault("MLSPACES_FORCE_INSTALL", "True")
    os.environ.setdefault("TMPDIR", str(TMP_DIR))
    # macOS uses native CGL offscreen rendering; never force Linux EGL.
    if sys.platform == "darwin" and os.environ.get("MUJOCO_GL") == "egl":
        os.environ.pop("MUJOCO_GL", None)


def estimate_download_size_mb() -> dict[str, Any]:
    """Query R2 manifests to compute exact THOR-only download sizes before fetching."""
    import requests
    from molmospaces_resources import R2RemoteStorage

    r2 = R2RemoteStorage("mujoco-thor-resources")
    breakdown: dict[str, float] = {}
    eager_mb = 0.0
    for dt, sources in THOR_ONLY_VERSIONS.items():
        for src, ver in sources.items():
            url = f"{r2.base_url}/{dt}/{src}/{ver}/mjthor_resource_file_to_size_mb.json"
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            manifest = resp.json()
            if (dt, src) == ("benchmarks", "molmospaces-bench-v1"):
                mb = sum(v for k, v in manifest.items() if k in THOR_BENCHMARK_ARCHIVES)
            else:
                mb = sum(manifest.values())
            key = f"{dt}/{src}"
            breakdown[key] = round(mb, 2)
            if dt != "scenes" or src == "refs":
                eager_mb += mb
    free_gb = shutil.disk_usage(DATA_DIR).free / (1024**3)
    return {
        "eager_mb": round(eager_mb, 2),
        "eager_gb": round(eager_mb / 1024.0, 3),
        "free_disk_gb": round(free_gb, 2),
        "breakdown_mb": breakdown,
    }


def setup_thor_resource_manager(*, install_benchmarks: bool = True):
    """Install/bind the THOR-only ResourceManager into molmo_spaces_constants."""
    configure_environment()
    import molmo_spaces.molmo_spaces_constants as msc
    from molmospaces_resources import R2RemoteStorage, ResourceManager
    from molmospaces_resources.behaviors import (
        DATA_TYPE_DEFAULTS,
        SOURCE_OVERRIDES,
        InstallMode,
    )
    from molmospaces_resources.setup_utils import _get_current_install, _needs_install

    if msc._RESOURCE_MANAGER is not None:
        return msc._RESOURCE_MANAGER

    overrides = dict(SOURCE_OVERRIDES)
    overrides[("benchmarks", "molmospaces-bench-v1")] = {"install_mode": InstallMode.ON_DEMAND}

    class _ThorOnlyResourceManager(ResourceManager):
        """ResourceManager restricted to THOR assets (ignores Objaverse lookup probes)."""

        def index_lookup(self, data_type: str, source: str, query: str) -> list[str]:
            if source not in self.versions.get(data_type, {}):
                return []
            return super().index_lookup(data_type, source, query)

    manager = _ThorOnlyResourceManager(
        remote_storage=R2RemoteStorage("mujoco-thor-resources"),
        data_type_to_source_to_version=THOR_ONLY_VERSIONS,
        symlink_dir=ASSETS_DIR,
        cache_dir=CACHE_DIR,
        data_type_defaults=DATA_TYPE_DEFAULTS,
        source_overrides=overrides,
        force_install=True,
        cache_lock=True,
    )

    current = _get_current_install(ASSETS_DIR, THOR_ONLY_VERSIONS)
    if _needs_install(current, THOR_ONLY_VERSIONS):
        manager.setup()
        # Install small scene refs & unindexed archives (matching molmo_spaces_constants post_setup).
        to_install = {}
        for scene_source in THOR_ONLY_VERSIONS["scenes"]:
            source_packages = manager.find_all_packages_for_source("scenes", scene_source)
            if len(source_packages) < 10:
                packages = source_packages
            else:
                packages = manager.unindexed_archives("scenes", scene_source)
            if packages:
                to_install[scene_source] = packages
        if to_install:
            manager.install_packages("scenes", to_install)

    if install_benchmarks:
        avail = set(manager.find_all_packages_for_source("benchmarks", "molmospaces-bench-v1"))
        wanted = [a for a in THOR_BENCHMARK_ARCHIVES if a in avail]
        if wanted:
            manager.install_packages("benchmarks", {"molmospaces-bench-v1": wanted})

    msc._RESOURCE_MANAGER = manager
    return manager


def get_benchmark_dir(task_set: str) -> Path:
    if task_set not in TASK_SET_REL_DIRS:
        raise ValueError(f"Unknown task_set {task_set!r}; expected one of {sorted(TASK_SET_REL_DIRS)}")
    path = ASSETS_DIR / TASK_SET_REL_DIRS[task_set]
    if not path.exists():
        raise FileNotFoundError(
            f"Benchmark directory not found: {path}. Run `python -m flux_space.sim.assets --fetch` first."
        )
    return path


def prefetch_scenes_for_task_sets(task_sets: list[str], max_episodes_per_set: int = 10) -> dict[str, int]:
    """Ensure the scenes referenced by the first `max_episodes_per_set` episodes are installed."""
    manager = setup_thor_resource_manager(install_benchmarks=True)
    from molmo_spaces.evaluation.benchmark_schema import load_all_episodes
    from molmo_spaces.molmo_spaces_constants import get_scenes
    from molmo_spaces.utils.lazy_loading_utils import install_scene_from_path

    counts: dict[str, int] = {}
    for ts in task_sets:
        bdir = get_benchmark_dir(ts)
        episodes = load_all_episodes(bdir)[:max_episodes_per_set]
        installed_houses: set[tuple[str, str, int]] = set()
        for ep in episodes:
            key = (ep.scene_dataset, ep.data_split, ep.house_index)
            if key in installed_houses:
                continue
            scenes = get_scenes(ep.scene_dataset, ep.data_split)[ep.data_split]
            scene_entry = scenes[ep.house_index]
            if isinstance(scene_entry, dict):
                xml_path = (
                    scene_entry.get("ceiling")
                    or scene_entry.get("base")
                    or next(v for v in scene_entry.values() if v)
                )
            else:
                xml_path = scene_entry
            install_scene_from_path(xml_path)
            installed_houses.add(key)
        counts[ts] = len(installed_houses)
    _ = manager
    return counts


def disk_usage_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            if not fpath.is_symlink():
                try:
                    total += fpath.stat().st_size
                except OSError:
                    pass
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch THOR-only MolmoSpaces assets for the simulator demo")
    parser.add_argument("--check-size", action="store_true", help="Print manifest sizes and free disk")
    parser.add_argument("--fetch", action="store_true", help="Download and link THOR-only base assets")
    parser.add_argument(
        "--prefetch-episodes",
        type=int,
        default=10,
        help="Also pre-fetch scenes for the first N episodes of each of the 4 MS-Bench v1 task sets (0 to skip)",
    )
    parser.add_argument(
        "--task-sets",
        nargs="+",
        default=list(TASK_SET_REL_DIRS.keys()),
        choices=list(TASK_SET_REL_DIRS.keys()),
    )
    args = parser.parse_args()

    if args.check_size or not args.fetch:
        info = estimate_download_size_mb()
        print(json.dumps(info, indent=2))
        if not args.fetch:
            return
        if info["eager_gb"] > 20.0:
            raise SystemExit(f"Aborting: eager download {info['eager_gb']:.2f} GB exceeds 20 GB limit")

    setup_thor_resource_manager(install_benchmarks=True)
    scene_counts = {}
    if args.prefetch_episodes > 0:
        scene_counts = prefetch_scenes_for_task_sets(args.task_sets, args.prefetch_episodes)

    cache_gb = disk_usage_bytes(CACHE_DIR) / (1024**3)
    print(
        json.dumps(
            {
                "assets_dir": str(ASSETS_DIR),
                "cache_dir": str(CACHE_DIR),
                "cache_size_gb": round(cache_gb, 3),
                "prefetched_scenes_per_task_set": scene_counts,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
