"""Download the Space files kept on Hugging Face rather than in git (binaries and large files).

Fetches into the ``flux_space/live/`` folder (the paths ``.gitignore`` excludes)::

    scenes_bundle.tar.gz                    MuJoCo scenes, meshes and textures for the simulator
    static/scenes/*.glb.gz                  browser 3D scenes
    static/scenes/<scene_id>/thumb.jpg      scene picker thumbnails
    tools/robosuite_assets/{meshes,textures}/  robosuite inputs for tools/build_robosuite_scenes.py
    static/vendor/three/*.js                Three.js r170 (MIT, licence in static/vendor/three/LICENSE-THREE)

Usage (from the repo root; needs ``huggingface_hub``)::

    python flux_space/live/tools/fetch_assets.py
    python flux_space/live/tools/fetch_assets.py --repo-id OTHER/SPACE --revision COMMIT

The exact files are listed by ``required_assets()`` (scene files from ``static/scenes/catalog.json``
plus fixed lists); the script fails unless every one of them is present and non-empty afterwards.
A private Space needs a token with read access: ``hf auth login`` on your machine or ``HF_TOKEN``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SPACE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "black-forest-labs/flux-3-action-space"
THREE_MODULES = [
    "static/vendor/three/three.module.min.js",
    "static/vendor/three/GLTFLoader.js",
    "static/vendor/three/OrbitControls.js",
    "static/vendor/three/BufferGeometryUtils.js",
]
ROBOSUITE_ASSETS = [f"tools/robosuite_assets/meshes/{name}.msh" for name in ("can", "cereal", "milk")] + [
    f"tools/robosuite_assets/textures/{name}.png"
    for name in (
        "brass-ambra",
        "ceramic",
        "cereal",
        "light-gray-floor-tile",
        "light-gray-plaster",
        "light-wood",
        "soda",
        "steel-brushed",
        "steel-scratched",
    )
]


def _scene_asset_path(url: str) -> str:
    """``static/``-relative catalog URL -> Space-relative path, refusing anything outside static/scenes/."""
    rel = Path("static") / url
    if rel.is_absolute() or ".." in rel.parts or rel.parts[:2] != ("static", "scenes"):
        raise ValueError(f"unexpected asset URL in catalog.json: {url!r}")
    return rel.as_posix()


def required_assets(space_dir: Path = SPACE_DIR) -> list[str]:
    """Space-relative paths of every file kept on Hugging Face instead of git (the asset allowlist)."""
    catalog = json.loads((space_dir / "static" / "scenes" / "catalog.json").read_text(encoding="utf-8"))
    scene_files = {
        _scene_asset_path(str(scene[key])) for scene in catalog["scenes"] for key in ("glb_url", "thumb_url")
    }
    return ["scenes_bundle.tar.gz", *sorted(scene_files), *THREE_MODULES, *ROBOSUITE_ASSETS]


def missing_assets(root: Path, required: list[str]) -> list[str]:
    """Required files that are absent, empty or not regular files (symlinks count as missing)."""
    missing = []
    for rel in required:
        path = root / rel
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            missing.append(rel)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--repo-id", default=DEFAULT_REPO_ID, help=f"Space repo id (default: {DEFAULT_REPO_ID})"
    )
    parser.add_argument("--revision", default=None, help="Space commit, branch or tag (default: main)")
    parser.add_argument(
        "--local-dir", type=Path, default=SPACE_DIR, help="target folder (default: flux_space/live/)"
    )
    args = parser.parse_args()

    required = required_assets()

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=args.repo_id,
        repo_type="space",
        revision=args.revision,
        allow_patterns=required,
        local_dir=args.local_dir,
    )
    missing = missing_assets(args.local_dir, required)
    if missing:
        sys.exit(
            f"{len(missing)} of {len(required)} required asset files missing after fetching from "
            f"{args.repo_id}: " + ", ".join(missing)
        )
    size_mb = sum((args.local_dir / rel).stat().st_size for rel in required) / 1e6
    print(f"Fetched {len(required)} asset files ({size_mb:.1f} MB) from {args.repo_id} into {args.local_dir}")


if __name__ == "__main__":
    main()
