"""Stage the Space upload: this folder's git-tracked files plus a copy of the repo's ``src/flux_action``.

The Space imports ``flux_action`` from its root, so the package is copied in from ``src/`` here
rather than kept as a second copy in git. Only files git tracks (``git ls-files``) are staged, so
untracked or ignored files such as ``.env`` or local experiments never reach the Space; symlinks are
refused. The repo's ``LICENSE`` and ``NOTICE`` are added at the Space root. Writes
``flux_space/live/.publish/`` (git-ignored) and prints the ``hf upload`` command that publishes it in
one commit. Files kept only on Hugging Face (``tools/fetch_assets.py``) are left untouched on the
Space unless ``--with-assets`` adds the local copies of exactly the files ``fetch_assets.py`` lists,
e.g. after rebuilding ``scenes_bundle.tar.gz``. ``--dry-run`` only lists what would be staged.

Usage (from anywhere; needs git)::

    python flux_space/live/tools/publish.py [--repo-id black-forest-labs/flux-3-action-space] [--with-assets] [--dry-run]
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from fetch_assets import DEFAULT_REPO_ID, missing_assets, required_assets

SPACE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SPACE_DIR.parents[1]
SPACE_REL = SPACE_DIR.relative_to(REPO_ROOT).as_posix()  # flux_space/live
PACKAGE_REL = "src/flux_action"
STAGE_DIR = SPACE_DIR / ".publish"
SKIP = {".gitignore"}
REPO_FILES = ["LICENSE", "NOTICE"]


def tracked_files(rel_dir: str) -> list[str]:
    """Paths (relative to ``REPO_ROOT / rel_dir``) that git tracks, refusing symlinks and secrets."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "-z", "--", rel_dir],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    files = []
    for path in sorted(p for p in out.split("\0") if p):
        rel = Path(path).relative_to(rel_dir).as_posix()
        src = REPO_ROOT / path
        name = src.name
        if name in SKIP or "__pycache__" in src.parts:
            continue
        if name == ".env" or name.startswith(".env."):
            sys.exit(f"refusing to publish {path}: environment files may hold secrets")
        if src.is_symlink():
            sys.exit(f"refusing to publish symlink {path}")
        if not src.is_file():
            continue  # tracked but deleted in the working tree
        files.append(rel)
    return files


def copy(src: Path, rel: str) -> None:
    if src.is_symlink():
        sys.exit(f"refusing to publish symlink {src}")
    dst = STAGE_DIR / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--repo-id", default=DEFAULT_REPO_ID, help=f"Space repo id (default: {DEFAULT_REPO_ID})"
    )
    parser.add_argument(
        "--with-assets", action="store_true", help="also upload local Hugging Face-only files"
    )
    parser.add_argument("--message", default=None, help="commit message (default: the repo's HEAD commit)")
    parser.add_argument("--dry-run", action="store_true", help="list the files that would be staged and stop")
    args = parser.parse_args()

    # (source, path in the Space)
    plan: list[tuple[Path, str]] = [(SPACE_DIR / rel, rel) for rel in tracked_files(SPACE_REL)]
    package = [rel for rel in tracked_files(PACKAGE_REL) if rel.endswith(".py")]
    if not package:
        sys.exit(f"no tracked Python files under {PACKAGE_REL}")
    plan += [(REPO_ROOT / PACKAGE_REL / rel, f"flux_action/{rel}") for rel in package]
    for name in REPO_FILES:
        if not (REPO_ROOT / name).is_file():
            sys.exit(f"missing {name} at the repo root")
        plan.append((REPO_ROOT / name, name))
    assets: list[str] = []
    if args.with_assets:
        assets = required_assets()
        missing = missing_assets(SPACE_DIR, assets)
        if missing:
            sys.exit("missing local asset files (run tools/fetch_assets.py first): " + ", ".join(missing))
        plan += [(SPACE_DIR / rel, rel) for rel in assets]
    targets = [dst for _, dst in plan]
    if len(set(targets)) != len(targets):
        sys.exit("two staged files map to the same Space path")

    if args.dry_run:
        for src, dst in plan:
            print(f"{dst}\t{src.stat().st_size}")
        print(f"{len(plan)} files would be staged in {STAGE_DIR}")
        return

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    for src, dst in plan:
        copy(src, dst)

    head = subprocess.run(
        ["git", "log", "-1", "--format=%h %s"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", SPACE_REL, PACKAGE_REL],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    message = args.message or f"Sync from flux-action {head}" + (" (uncommitted changes)" if dirty else "")
    n_space = len(plan) - len(package) - len(REPO_FILES) - len(assets)
    print(
        f"Staged {n_space} Space files, {len(package)} flux_action files, {len(REPO_FILES)} licence files "
        f"and {len(assets)} assets in {STAGE_DIR}"
    )
    print("Publish with:")
    command = [
        "hf", "upload", args.repo_id, str(STAGE_DIR), ".", "--repo-type", "space",
        "--delete", "flux_action/**", "--commit-message", message,
    ]  # fmt: skip
    print("  " + shlex.join(command))


if __name__ == "__main__":
    main()
