"""Tests for the flux_space/site build validation, success rate, scripted guard, and HTTP serving.

Uses only Python standard library and keeps all scratch files under
``flux_space/site/.test_tmp/`` (never /tmp). Every test builds from episodes and shared static files
generated here (placeholder Three.js modules, scripted sample episodes), so the suite passes on a
fresh checkout without ``sample_episodes/`` or the assets fetched by ``live/tools/fetch_assets.py``.
"""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import re
import shutil
import struct
import sys
import threading
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from unittest import mock

SITE_ROOT = Path(__file__).resolve().parent.parent
if str(SITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SITE_ROOT))

import build as site_build  # noqa: E402
import serve as site_serve  # noqa: E402

TEST_TMP_ROOT = SITE_ROOT / ".test_tmp"
REAL_SHARED_DIR = site_build.SHARED_STATIC_DIR
# Git-ignored Three.js modules (fetched from the Space); tests use small placeholders instead.
THREE_MODULES = (
    "vendor/three/three.module.min.js",
    "vendor/three/GLTFLoader.js",
    "vendor/three/OrbitControls.js",
    "vendor/three/BufferGeometryUtils.js",
)

# Minimal valid binary headers for unit-test synthetic episodes.
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64
FAKE_JPG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def make_fake_glb_gz(extra_json: dict | None = None) -> bytes:
    payload: dict = {"asset": {"version": "2.0"}}
    if extra_json:
        payload.update(extra_json)
    json_chunk = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    pad = (-len(json_chunk)) % 4
    json_chunk += b" " * pad
    bin_chunk = b"\x00\x00\x00\x00"
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    raw = (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
        + struct.pack("<II", len(bin_chunk), 0x004E4942)
        + bin_chunk
    )
    return gzip.compress(raw)


def make_fake_poses_gz(n_init: int = 2, n_moving: int = 1, n_frames: int = 3) -> bytes:
    header = struct.pack("<4sIIII", b"FLXP", 1, n_init, n_moving, n_frames)
    floats = [0.0] * (n_frames + n_init * 7 + n_frames * n_moving * 7)
    raw = header + struct.pack(f"<{len(floats)}f", *floats)
    return gzip.compress(raw)


def make_fake_scene_3d_meta(house_key: str = "house_test", n_frames: int = 3) -> dict:
    return {
        "schema_version": 1,
        "house_key": house_key,
        "poses_file": "poses.bin.gz",
        "num_frames": n_frames,
        "duration_s": 0.2,
        "fps": 15.0,
        "init_body_names": ["robot_0/fr3_link0", "kettle"],
        "moving_body_names": ["robot_0/fr3_link0"],
        "initial_camera": {"pos": [1.0, 1.5, 1.0], "target": [0.0, 0.8, 0.0], "fov": 56.0},
    }


def make_result(
    episode_id: str,
    *,
    scene: str = "ithor_kitchen_01",
    task_set: str = "pick",
    prompt: str = "pick up the mug",
    seed: int = 0,
    success: bool = True,
    duration_s: float = 12.5,
    steps: int = 188,
    steps_per_prediction: int = 32,
    policy: str = "flux",
    checkpoint: str | None = "variants/gd-fp8r",
    mean_inference_ms: float = 84.2,
    simulator: str = "MolmoSpaces (MuJoCo)",
    simulator_version: str = "0.2.9",
    created_at: str = "2026-12-16T15:00:00Z",
) -> dict:
    return {
        "episode_id": episode_id,
        "scene": scene,
        "task_set": task_set,
        "prompt": prompt,
        "seed": seed,
        "success": success,
        "duration_s": duration_s,
        "steps": steps,
        "steps_per_prediction": steps_per_prediction,
        "policy": policy,
        "checkpoint": checkpoint,
        "mean_inference_ms": mean_inference_ms,
        "simulator": simulator,
        "simulator_version": simulator_version,
        "created_at": created_at,
    }


def write_episode(
    root: Path,
    folder_name: str,
    result: dict | str | None,
    *,
    video: bytes | None = FAKE_MP4,
    inputs: bytes | None = FAKE_MP4,
    poster: bytes | None = FAKE_JPG,
) -> Path:
    ep_dir = root / folder_name
    ep_dir.mkdir(parents=True, exist_ok=True)
    if result is not None:
        if isinstance(result, str):
            (ep_dir / "result.json").write_text(result, encoding="utf-8")
        else:
            (ep_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if video is not None:
        (ep_dir / "video.mp4").write_bytes(video)
    if inputs is not None:
        (ep_dir / "inputs.mp4").write_bytes(inputs)
    if poster is not None:
        (ep_dir / "poster.jpg").write_bytes(poster)
    return ep_dir


def make_shared_dir(root: Path) -> Path:
    """Copy the git-tracked shared static files and add placeholder Three.js modules."""
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_SHARED_DIR / "LICENSE-ORA", root / "LICENSE-ORA")
    shutil.copytree(REAL_SHARED_DIR / "fonts", root / "fonts")
    (root / "vendor" / "three").mkdir(parents=True)
    shutil.copy2(REAL_SHARED_DIR / "vendor/three/LICENSE-THREE", root / "vendor/three/LICENSE-THREE")
    for rel in THREE_MODULES:
        (root / rel).write_text("// placeholder Three.js module for tests\nexport {};\n", encoding="utf-8")
    return root


def make_sample_episodes(root: Path) -> Path:
    """Small scripted episodes standing in for generate_placeholders.py output (no ffmpeg needed)."""
    specs = (
        ("sample_pick_ep000", "pick", "ithor_kitchen_01", "pick up the mug", True),
        ("sample_pick_ep001", "pick", "ithor_kitchen_01", "pick up the apple", False),
        ("sample_open_ep000", "open", "procthor_house_02", "open the fridge", True),
    )
    for eid, task_set, scene, prompt, success in specs:
        write_episode(
            root,
            eid,
            make_result(
                eid,
                scene=scene,
                task_set=task_set,
                prompt=prompt,
                success=success,
                policy="scripted",
                checkpoint=None,
            ),
        )
    return root


class WorkspaceTempTestCase(unittest.TestCase):
    def setUp(self) -> None:
        TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.workdir = TEST_TMP_ROOT / f"run_{uuid.uuid4().hex[:10]}"
        self.workdir.mkdir(parents=True, exist_ok=True)
        # Fixtures live beside (not inside) workdir so tests that scan workdir never see them.
        self.fixtures = TEST_TMP_ROOT / f"{self.workdir.name}_fixtures"
        self.shared_dir = make_shared_dir(self.fixtures / "shared_static")
        patcher = mock.patch.object(site_build, "SHARED_STATIC_DIR", self.shared_dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sample_dir = make_sample_episodes(self.fixtures / "sample_episodes")

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)
        shutil.rmtree(self.fixtures, ignore_errors=True)
        # Clean parent dir if empty
        if TEST_TMP_ROOT.exists() and not any(TEST_TMP_ROOT.iterdir()):
            TEST_TMP_ROOT.rmdir()


class TestValidationFailures(WorkspaceTempTestCase):
    def test_missing_input_dir_fails(self) -> None:
        with self.assertRaises(site_build.ValidationError):
            site_build.build_site(self.workdir / "does_not_exist", self.workdir / "out")

    def test_empty_input_dir_fails(self) -> None:
        in_dir = self.workdir / "empty"
        in_dir.mkdir()
        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, self.workdir / "out")
        self.assertIn("No episode subdirectories", str(ctx.exception))

    def test_missing_result_json_fails_without_writing_output(self) -> None:
        in_dir = self.workdir / "eps"
        out_dir = self.workdir / "out"
        write_episode(in_dir, "ep_1", None)
        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, out_dir)
        self.assertIn("missing required file 'result.json'", str(ctx.exception))
        self.assertFalse(out_dir.exists())

    def test_invalid_json_fails(self) -> None:
        in_dir = self.workdir / "eps"
        write_episode(in_dir, "ep_bad", "{not valid json")
        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, self.workdir / "out")
        self.assertIn("invalid JSON", str(ctx.exception))

    def test_missing_required_field_fails(self) -> None:
        in_dir = self.workdir / "eps"
        rec = make_result("ep_missing")
        del rec["steps_per_prediction"]
        del rec["prompt"]
        write_episode(in_dir, "ep_missing", rec)
        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, self.workdir / "out")
        msg = str(ctx.exception)
        self.assertIn("prompt", msg)
        self.assertIn("steps_per_prediction", msg)

    def test_bad_field_types_and_bounds_fail(self) -> None:
        in_dir = self.workdir / "eps"
        rec = make_result(
            "../escape",
            seed=True,  # type: ignore[arg-type]
            success="yes",  # type: ignore[arg-type]
            duration_s=-1.0,
            steps=-5,
            steps_per_prediction=0,
            policy="unknown_policy",
            mean_inference_ms=-2.5,
            created_at="not-a-date",
        )
        write_episode(in_dir, "ep_bad_types", rec)
        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, self.workdir / "out")
        msg = str(ctx.exception)
        for expected in (
            "unsafe characters",
            "'seed' must be an integer",
            "'success' must be a boolean",
            "'duration_s'",
            "'steps'",
            "'steps_per_prediction'",
            "'policy'",
            "'mean_inference_ms'",
            "'created_at'",
        ):
            self.assertIn(expected, msg)

    def test_flux_requires_non_empty_checkpoint(self) -> None:
        in_dir = self.workdir / "eps"
        write_episode(in_dir, "ep_no_ckpt", make_result("ep_no_ckpt", policy="flux", checkpoint=""))
        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, self.workdir / "out")
        self.assertIn("checkpoint", str(ctx.exception))

    def test_duplicate_episode_id_fails(self) -> None:
        in_dir = self.workdir / "eps"
        write_episode(in_dir, "folder_a", make_result("dup_id"))
        write_episode(in_dir, "folder_b", make_result("dup_id"))
        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, self.workdir / "out")
        self.assertIn("duplicate episode_id", str(ctx.exception))

    def test_missing_or_corrupt_media_files_fail(self) -> None:
        in_dir = self.workdir / "eps"
        write_episode(
            in_dir,
            "ep_bad_media",
            make_result("ep_bad_media"),
            video=b"not an mp4 file at all",
            inputs=None,
            poster=b"not a jpeg",
        )
        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, self.workdir / "out")
        msg = str(ctx.exception)
        self.assertIn("video.mp4", msg)
        self.assertIn("missing required file 'inputs.mp4'", msg)
        self.assertIn("poster.jpg", msg)

    def test_empty_media_file_fails(self) -> None:
        in_dir = self.workdir / "eps"
        write_episode(in_dir, "ep_empty_mp4", make_result("ep_empty_mp4"), video=b"")
        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, self.workdir / "out")
        self.assertIn("empty (0 bytes)", str(ctx.exception))


class TestOutputAndSharedFiles(WorkspaceTempTestCase):
    def test_refuses_to_clear_unrelated_non_empty_output_dir(self) -> None:
        out_dir = self.workdir / "not_a_build"
        out_dir.mkdir()
        keep = out_dir / "notes.txt"
        keep.write_text("keep me\n", encoding="utf-8")
        with self.assertRaises(site_build.BuildError) as ctx:
            site_build.build_site(self.sample_dir, out_dir, allow_scripted=True)
        self.assertIn(site_build.BUILD_MARKER, str(ctx.exception))
        self.assertEqual(keep.read_text(encoding="utf-8"), "keep me\n")

    def test_rebuilds_marked_output_dir_and_empty_dir(self) -> None:
        out_dir = self.workdir / "site_out"
        out_dir.mkdir()
        site_build.build_site(self.sample_dir, out_dir, allow_scripted=True)
        self.assertTrue((out_dir / site_build.BUILD_MARKER).is_file())
        (out_dir / "stale.txt").write_text("old\n", encoding="utf-8")
        site_build.build_site(self.sample_dir, out_dir, allow_scripted=True)
        self.assertFalse((out_dir / "stale.txt").exists())
        self.assertTrue((out_dir / "manifest.json").is_file())

    def test_missing_three_module_fails_build(self) -> None:
        (self.shared_dir / "vendor/three/GLTFLoader.js").unlink()
        out_dir = self.workdir / "out_missing_three"
        with self.assertRaises(site_build.BuildError) as ctx:
            site_build.build_site(self.sample_dir, out_dir, allow_scripted=True)
        self.assertIn("vendor/three/GLTFLoader.js", str(ctx.exception))
        self.assertFalse(out_dir.exists())

    def test_release_note_is_opt_in(self) -> None:
        out_dir = self.workdir / "out_note"
        site_build.build_site(self.sample_dir, out_dir, allow_scripted=True, release_note="  Preview  build ")
        readme = (out_dir / "README.md").read_text(encoding="utf-8")
        self.assertIn("- **Release status**: Preview build\n", readme)
        self.assertNotIn("release-note", readme)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["release_note"], "Preview build")


class TestScriptedGuardAndSuccessRate(WorkspaceTempTestCase):
    def test_scripted_refused_by_default_via_api_and_cli(self) -> None:
        out_dir = self.workdir / "out_refused"
        with self.assertRaises(site_build.ScriptedEpisodeError) as ctx:
            site_build.build_site(self.sample_dir, out_dir)
        self.assertGreaterEqual(len(ctx.exception.episode_ids), 1)
        self.assertFalse(out_dir.exists())

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = site_build.main(["--input", str(self.sample_dir), "--output", str(out_dir)])
        self.assertEqual(code, 1)
        self.assertIn("--allow-scripted", stderr.getvalue())
        self.assertFalse(out_dir.exists())

    def test_mixed_flux_and_scripted_refused_without_flag(self) -> None:
        in_dir = self.workdir / "mixed"
        out_dir = self.workdir / "out"
        write_episode(in_dir, "flux_1", make_result("flux_1", policy="flux", success=True))
        write_episode(
            in_dir,
            "scripted_1",
            make_result("scripted_1", policy="scripted", checkpoint=None, success=True),
        )
        with self.assertRaises(site_build.ScriptedEpisodeError) as ctx:
            site_build.build_site(in_dir, out_dir, allow_scripted=False)
        self.assertEqual(ctx.exception.episode_ids, ["scripted_1"])
        self.assertFalse(out_dir.exists())

    def test_success_rate_excludes_scripted_and_includes_failures(self) -> None:
        in_dir = self.workdir / "mixed"
        out_dir = self.workdir / "out"

        # 3 FLUX successes + 2 FLUX failures = 60.0% FLUX success rate
        write_episode(in_dir, "f1", make_result("f1", scene="scene_a", success=True, policy="flux"))
        write_episode(in_dir, "f2", make_result("f2", scene="scene_a", success=False, policy="flux"))
        write_episode(in_dir, "f3", make_result("f3", scene="scene_b", success=True, policy="flux"))
        write_episode(in_dir, "f4", make_result("f4", scene="scene_b", success=True, policy="flux"))
        write_episode(in_dir, "f5", make_result("f5", scene="scene_b", success=False, policy="flux"))
        # 2 scripted episodes (both success=True) must NOT inflate FLUX success rate!
        write_episode(
            in_dir,
            "s1",
            make_result("s1", scene="scene_a", success=True, policy="scripted", checkpoint=None),
        )
        write_episode(
            in_dir,
            "s2",
            make_result("s2", scene="scene_c", success=True, policy="scripted", checkpoint="standin"),
        )

        report = site_build.build_site(in_dir, out_dir, allow_scripted=True)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        stats = manifest["stats"]

        self.assertTrue(manifest["contains_scripted"])
        self.assertEqual(stats["total_recorded_episodes"], 7)
        self.assertEqual(stats["displayed_episodes"], 7)
        self.assertFalse(stats["is_selection"])
        self.assertEqual(stats["flux_total"], 5)
        self.assertEqual(stats["flux_successes"], 3)
        self.assertEqual(stats["flux_failures"], 2)
        self.assertAlmostEqual(stats["flux_success_rate"], 0.6, places=6)
        self.assertEqual(stats["scripted_total"], 2)

        # Verify per-scene stats also exclude scripted episodes
        scenes_by_id = {s["id"]: s for s in manifest["scenes"]}
        self.assertEqual(scenes_by_id["scene_a"]["flux_total"], 2)
        self.assertEqual(scenes_by_id["scene_a"]["flux_successes"], 1)
        self.assertEqual(scenes_by_id["scene_a"]["scripted_total"], 1)
        self.assertEqual(scenes_by_id["scene_b"]["flux_total"], 3)
        self.assertEqual(scenes_by_id["scene_b"]["flux_successes"], 2)
        self.assertEqual(scenes_by_id["scene_c"]["flux_total"], 0)
        self.assertIsNone(scenes_by_id["scene_c"]["flux_success_rate"])
        self.assertEqual(scenes_by_id["scene_c"]["scripted_total"], 1)

        # Verify failures are kept in displayed episodes
        displayed_outcomes = {ep["episode_id"]: ep["success"] for ep in manifest["episodes"]}
        self.assertFalse(displayed_outcomes["f2"])
        self.assertFalse(displayed_outcomes["f5"])
        self.assertGreater(report["total_site_bytes"], 0)

    def test_selection_preserves_full_recorded_flux_success_rate(self) -> None:
        in_dir = self.workdir / "flux_only"
        out_dir = self.workdir / "out_sel"

        write_episode(in_dir, "e1", make_result("e1", scene="s1", success=True))
        write_episode(in_dir, "e2", make_result("e2", scene="s1", success=False))
        write_episode(in_dir, "e3", make_result("e3", scene="s2", success=False))
        write_episode(in_dir, "e4", make_result("e4", scene="s2", success=False))

        site_build.build_site(in_dir, out_dir, allow_scripted=False, max_episodes=2)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        stats = manifest["stats"]

        self.assertFalse(manifest["contains_scripted"])
        self.assertTrue(stats["is_selection"])
        self.assertEqual(stats["displayed_episodes"], 2)
        self.assertEqual(stats["total_recorded_episodes"], 4)
        # Full recorded success rate is 1 / 4 = 0.25 even when displaying only 2 episodes.
        self.assertEqual(stats["flux_total"], 4)
        self.assertEqual(stats["flux_successes"], 1)
        self.assertEqual(stats["flux_failures"], 3)
        self.assertAlmostEqual(stats["flux_success_rate"], 0.25, places=6)

    def test_all_scripted_sample_episodes_leave_flux_rate_none(self) -> None:
        out_dir = self.workdir / "out_samples"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = site_build.main(
                [
                    "--input",
                    str(self.sample_dir),
                    "--output",
                    str(out_dir),
                    "--allow-scripted",
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("Total site size:", stdout.getvalue())
        self.assertIn("Scripted test motion, not FLUX", stdout.getvalue())

        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["stats"]["flux_total"], 0)
        self.assertIsNone(manifest["stats"]["flux_success_rate"])
        self.assertEqual(manifest["stats"]["scripted_total"], len(manifest["episodes"]))
        self.assertTrue(manifest["contains_scripted"])


class TestStaticAssetsAndServing(WorkspaceTempTestCase):
    def test_readme_front_matter_credits_and_no_public_approval(self) -> None:
        out_dir = self.workdir / "out_readme"
        site_build.build_site(self.sample_dir, out_dir, allow_scripted=True)
        readme = (out_dir / "README.md").read_text(encoding="utf-8")
        ora_lic = (out_dir / "LICENSE-ORA").read_text(encoding="utf-8")

        self.assertTrue(readme.startswith("---\n"))
        fm_match = re.match(r"^---\n(.*?)\n---\n", readme, flags=re.S)
        self.assertIsNotNone(fm_match, "README.md must start with YAML front matter")
        fm_lines = [line.strip() for line in fm_match.group(1).splitlines() if line.strip()]
        fm: dict[str, str] = {}
        for line in fm_lines:
            k, _, v = line.partition(":")
            fm[k.strip()] = v.strip()

        self.assertEqual(fm.get("title"), "FLUX 3 Action")
        self.assertEqual(fm.get("sdk"), "static")
        self.assertEqual(fm.get("app_file"), "index.html")
        self.assertTrue((out_dir / fm["app_file"]).is_file())
        self.assertIn(fm.get("colorFrom"), site_build.HF_STATIC_ALLOWED_COLORS)
        self.assertIn(fm.get("colorTo"), site_build.HF_STATIC_ALLOWED_COLORS)
        self.assertEqual(fm.get("pinned"), "false")

        self.assertIn("# FLUX 3 Action (Recorded Simulation Runs)", readme)
        self.assertIn("https://github.com/black-forest-labs/flux-action", readme)
        self.assertIn("https://huggingface.co/black-forest-labs/flux-3-action-droid", readme)
        self.assertIn("https://github.com/allenai/molmospaces", readme)
        self.assertIn("https://github.com/amazon-far/Ora", readme)
        self.assertIn("a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da", readme)
        self.assertIn("Apache-2.0", readme)
        self.assertIn("CC BY 4.0", readme)
        self.assertNotIn("public use is approved", readme.lower())
        # Release status is neutral unless --release-note is given
        for internal in ("private internal review", "personal account", "not been approved", "release-note"):
            self.assertNotIn(internal, readme.lower())
        self.assertNotIn("Release status", readme)
        self.assertNotIn("release_note", json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")))
        self.assertIn("https://creativecommons.org/licenses/by/4.0/", readme)
        self.assertNotIn("try flux", readme.lower())

        # Unshipped third-party credits and dead Viser code removed
        for unused in ("objaverse", "odc-by", "viser"):
            self.assertNotIn(unused, readme.lower())
            self.assertNotIn(unused, ora_lic.lower())
            self.assertNotIn(unused, (out_dir / "index.html").read_text(encoding="utf-8").lower())
            self.assertNotIn(unused, (out_dir / "styles.css").read_text(encoding="utf-8").lower())
            self.assertNotIn(unused, (out_dir / "app.js").read_text(encoding="utf-8").lower())

        # Apache-2.0 notice, license text, pinned SHA, and statement of changes
        self.assertIn("Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.", ora_lic)
        self.assertIn("a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da", ora_lic)
        self.assertIn("Apache License", ora_lic)
        self.assertIn("Statement of changes", ora_lic)

    def test_no_external_resources_in_html_css_js(self) -> None:
        out_dir = self.workdir / "out_static"
        site_build.build_site(self.sample_dir, out_dir, allow_scripted=True)

        html = (out_dir / "index.html").read_text(encoding="utf-8")
        css = (out_dir / "styles.css").read_text(encoding="utf-8")
        js = (out_dir / "app.js").read_text(encoding="utf-8")

        # No external scripts, stylesheets, or font URLs
        fonts_css = (out_dir / "fonts/fonts.css").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"<script[^>]+src=[\"']https?://", html, re.I))
        self.assertIsNone(re.search(r"<link[^>]+href=[\"']https?://", html, re.I))
        self.assertIsNone(re.search(r"@import|url\([\"']?https?://", css, re.I))
        self.assertIsNone(re.search(r"@import|url\([\"']?https?://", fonts_css, re.I))
        viewer_js = (out_dir / "viewer3d.js").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"from\s+[\"']https?://", js, re.I))
        self.assertIsNone(re.search(r"from\s+[\"']https?://", viewer_js, re.I))

        # Bundled Three.js files + MIT license present locally
        for vfile in (
            "vendor/three/three.module.min.js",
            "vendor/three/OrbitControls.js",
            "vendor/three/GLTFLoader.js",
            "vendor/three/BufferGeometryUtils.js",
            "vendor/three/LICENSE-THREE",
            "fonts/fonts.css",
            "fonts/instrument-sans-latin.woff2",
            "fonts/instrument-sans-latin-ext.woff2",
            "fonts/ibm-plex-mono-400-latin.woff2",
            "fonts/ibm-plex-mono-400-latin-ext.woff2",
            "fonts/ibm-plex-mono-500-latin.woff2",
            "fonts/ibm-plex-mono-500-latin-ext.woff2",
            "fonts/OFL-InstrumentSans.txt",
            "fonts/OFL-IBMPlexMono.txt",
        ):
            self.assertTrue((out_dir / vfile).is_file(), f"Missing vendored file: {vfile}")
        three_lic = (out_dir / "vendor/three/LICENSE-THREE").read_text(encoding="utf-8")
        self.assertIn("MIT License", three_lic)
        self.assertIn(
            "SIL OPEN FONT LICENSE", (out_dir / "fonts/OFL-InstrumentSans.txt").read_text(encoding="utf-8")
        )
        self.assertIn(
            "SIL OPEN FONT LICENSE", (out_dir / "fonts/OFL-IBMPlexMono.txt").read_text(encoding="utf-8")
        )

        # BFL Brand System palette & fonts applied; no leftover Ora colours/fonts/glass/shadows
        for token in (
            "#07130E",
            "#f3f1e6",
            "#556659",
            "#b9b5d0",
            "#DEDBC9",
            "#AFAA92",
            "#838987",
            "Instrument Sans",
            "IBM Plex Mono",
        ):
            self.assertIn(token, css)
        for forbidden in (
            "#f4f2ec",
            "#ddd2b2",
            "#e9dfc2",
            "#b3cbe2",
            "#e8c464",
            "backdrop-filter",
            "box-shadow",
            "SF Mono",
            "Segoe UI",
        ):
            self.assertNotIn(forbidden, css)
        self.assertNotIn("0xede9df", viewer_js)
        self.assertIn("0x07130e", viewer_js)

        # Title & wordmark are FLUX 3 Action (plain text, no logo), no visitor-facing "Try FLUX"
        self.assertIn("<title>FLUX 3 Action</title>", html)
        self.assertIn('<span class="wordmark">FLUX 3 Action</span>', html)
        for shipped_txt in (html, css, js, viewer_js):
            self.assertNotIn("try flux", shipped_txt.lower())
            self.assertNotIn("tryflux", shipped_txt.lower())
        self.assertIn('data-theme="dark"', html)
        self.assertIn("Recorded simulation", html)
        self.assertIn("Scripted test motion, not FLUX", html)
        self.assertIn("Scripted test motion, not FLUX", js)
        self.assertNotIn("Private internal review demo", js)
        self.assertNotIn("public use is not approved", js)
        self.assertIn("release_note", js)
        self.assertIn("has not been recorded", js)
        self.assertIn('id="match-tray"', html)
        self.assertIn('id="active-prompt"', html)
        self.assertIn('id="active-result"', html)
        for removed in ("dialogue", "transcript", "dlg-expand", "dock-active", "joined"):
            self.assertNotIn(removed, html)
            self.assertNotIn(removed, css)
            self.assertNotIn(removed, js)

    def test_shared_house_glb_deduplicated_across_episodes_and_validated(self) -> None:
        in_dir = self.workdir / "eps_3d"
        out_dir = self.workdir / "out_3d"
        scenes_dir = in_dir / "_scenes" / "house_shared"
        scenes_dir.mkdir(parents=True)
        (scenes_dir / "scene.glb.gz").write_bytes(make_fake_glb_gz())

        for ep_id in ("ep_a", "ep_b"):
            ep_dir = write_episode(in_dir, ep_id, make_result(ep_id, scene="procthor-10k/val/house_0"))
            (ep_dir / "scene_3d.json").write_text(
                json.dumps(make_fake_scene_3d_meta("house_shared", n_frames=3)), encoding="utf-8"
            )
            (ep_dir / "poses.bin.gz").write_bytes(make_fake_poses_gz(n_init=2, n_moving=1, n_frames=3))

        report = site_build.build_site(in_dir, out_dir)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(report["shared_3d_scenes_count"], 1)
        self.assertIn("house_shared", manifest["shared_scenes"])
        self.assertTrue((out_dir / "scenes/house_shared/scene.glb.gz").is_file())
        for ep in manifest["episodes"]:
            self.assertIsNotNone(ep["scene_3d"])
            self.assertEqual(ep["scene_3d"]["glb"], "scenes/house_shared/scene.glb.gz")
            self.assertTrue((out_dir / ep["scene_3d"]["meta"]).is_file())
            self.assertTrue((out_dir / ep["scene_3d"]["poses"]).is_file())

    def test_corrupt_scene_3d_poses_or_glb_fails_validation(self) -> None:
        # Case 1: bad poses magic
        in_bad_poses = self.workdir / "eps_bad_poses"
        (in_bad_poses / "_scenes" / "h1").mkdir(parents=True)
        (in_bad_poses / "_scenes" / "h1" / "scene.glb.gz").write_bytes(make_fake_glb_gz())
        ep1 = write_episode(in_bad_poses, "ep1", make_result("ep1"))
        (ep1 / "scene_3d.json").write_text(json.dumps(make_fake_scene_3d_meta("h1")), encoding="utf-8")
        (ep1 / "poses.bin.gz").write_bytes(gzip.compress(b"BAD!" + b"\x00" * 32))
        with self.assertRaises(site_build.ValidationError) as ctx1:
            site_build.build_site(in_bad_poses, self.workdir / "out_bad_poses")
        self.assertIn("FLXP", str(ctx1.exception))

        # Case 2: bad GLB magic
        in_bad_glb = self.workdir / "eps_bad_glb"
        (in_bad_glb / "_scenes" / "h1").mkdir(parents=True)
        (in_bad_glb / "_scenes" / "h1" / "scene.glb.gz").write_bytes(gzip.compress(b"NOT_A_GLB_HEADER"))
        ep2 = write_episode(in_bad_glb, "ep2", make_result("ep2"))
        (ep2 / "scene_3d.json").write_text(json.dumps(make_fake_scene_3d_meta("h1")), encoding="utf-8")
        (ep2 / "poses.bin.gz").write_bytes(make_fake_poses_gz())
        with self.assertRaises(site_build.ValidationError) as ctx2:
            site_build.build_site(in_bad_glb, self.workdir / "out_bad_glb")
        self.assertIn("GLB", str(ctx2.exception))

    def test_allowlisted_public_json_drops_private_fields_and_preserves_sources(self) -> None:
        in_dir = self.workdir / "eps_private"
        out_dir = self.workdir / "out_public"
        scenes_dir = in_dir / "_scenes" / "house_clean"
        scenes_dir.mkdir(parents=True)
        (scenes_dir / "scene.glb.gz").write_bytes(make_fake_glb_gz())

        raw_result = make_result(
            "ep_pub_01",
            scene="procthor-10k/val/house_100",
            checkpoint="black-forest-labs/flux-3-action-droid:variants/gd-fp8r",
            simulator="molmospaces",
            simulator_version="0.2.9",
        )
        raw_result.update(
            {
                "mujoco_version": "3.5.0",
                "episode_dir": "/Users/alice/workspace/flux-action/try_flux/outputs/ep_pub_01",
                "extracted_frames": ["try_flux/outputs/ep_pub_01/frame_0000.png"],
                "server_url": "ws://127.0.0.1:18090",
                "server_metadata": {"host": "gpu-node-1", "warmup_seconds": [45.0]},
                "scene_rebuild": {
                    "benchmark_rel_dir": "benchmarks/private/dir",
                    "img_resolution": [640, 360],
                },
                "exo_camera_2_selection": {
                    "candidate_name": "right_back_high",
                    "changed_from_default": True,
                    "default_metrics": {"near_035": 0.45},
                },
                "timings": {"total_s": 60.0},
                "model_geometry": {"nbody": 298},
                "internal_task_id": "abc123",
            }
        )
        ep_dir = write_episode(in_dir, "ep_pub_01", raw_result)

        raw_scene_3d = make_fake_scene_3d_meta("house_clean", n_frames=3)
        raw_scene_3d["initial_camera"]["mujoco_pos"] = [1.0, 2.0, 3.0]
        raw_scene_3d["initial_camera"]["mujoco_target"] = [0.0, 1.0, 0.5]
        raw_scene_3d["initial_camera"]["check"] = {"occlusions": 0}
        raw_scene_3d["export_stats"] = {"elapsed_s": 4.13}
        raw_scene_3d["verification"] = {"max_pos_err_m": 1e-6}
        raw_scene_3d["pickup_obj_name"] = "mug_1"
        raw_scene_3d["local_export_path"] = "/home/alice/export"
        (ep_dir / "scene_3d.json").write_text(json.dumps(raw_scene_3d, indent=2), encoding="utf-8")
        (ep_dir / "poses.bin.gz").write_bytes(make_fake_poses_gz(n_init=2, n_moving=1, n_frames=3))

        src_result_before = (ep_dir / "result.json").read_bytes()
        src_scene3d_before = (ep_dir / "scene_3d.json").read_bytes()

        upload_manifest = self.workdir / "upload_manifest.txt"
        site_build.build_site(
            in_dir,
            out_dir,
            episode_notes={"ep_pub_01": "Simulator note: verified."},
            upload_manifest_path=upload_manifest,
        )

        # Source recordings must never be modified
        self.assertEqual((ep_dir / "result.json").read_bytes(), src_result_before)
        self.assertEqual((ep_dir / "scene_3d.json").read_bytes(), src_scene3d_before)

        # Built result.json contains only allowlisted public fields
        out_res_bytes = (out_dir / "episodes/ep_pub_01/result.json").read_bytes()
        out_res = json.loads(out_res_bytes.decode("utf-8"))
        self.assertTrue(set(out_res.keys()).issubset(site_build.PUBLIC_RESULT_FIELDS))
        self.assertEqual(out_res["checkpoint"], "black-forest-labs/flux-3-action-droid:variants/gd-fp8r")
        self.assertEqual(out_res["simulator_version"], "0.2.9")
        self.assertEqual(out_res["mujoco_version"], "3.5.0")
        self.assertTrue(out_res["exo_camera_2_moved"])
        self.assertEqual(out_res["exo_camera_2_placement"], "right_back_high")
        self.assertEqual(out_res["camera_resolution"], [640, 360])
        self.assertEqual(out_res["note"], "Simulator note: verified.")
        for dropped in (
            "episode_dir",
            "extracted_frames",
            "server_url",
            "server_metadata",
            "scene_rebuild",
            "exo_camera_2_selection",
            "timings",
            "model_geometry",
            "internal_task_id",
        ):
            self.assertNotIn(dropped, out_res)

        # Built scene_3d.json contains only allowlisted public fields
        out_s3d = json.loads((out_dir / "episodes/ep_pub_01/scene_3d.json").read_text(encoding="utf-8"))
        self.assertTrue(set(out_s3d.keys()).issubset(site_build.PUBLIC_SCENE_3D_FIELDS))
        self.assertEqual(set(out_s3d["initial_camera"].keys()), set(site_build.PUBLIC_CAMERA_FIELDS))
        for dropped in ("export_stats", "verification", "pickup_obj_name", "local_export_path"):
            self.assertNotIn(dropped, out_s3d)

        # Built manifest.json contains only allowlisted fields and exact public result.json size
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(set(manifest.keys()).issubset(site_build.PUBLIC_MANIFEST_FIELDS))
        self.assertNotIn("viser_client", manifest)
        ep_entry = manifest["episodes"][0]
        self.assertNotIn("scene_viser", ep_entry)
        self.assertEqual(ep_entry["files_bytes"]["result"], len(out_res_bytes))

        # Upload manifest exists outside out_dir and matches every file's size and sha256
        import hashlib

        self.assertTrue(upload_manifest.is_file())
        lines = [
            ln
            for ln in upload_manifest.read_text(encoding="utf-8").splitlines()
            if ln and not ln.startswith("#")
        ]
        actual_files = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())
        self.assertEqual(len(lines), len(actual_files))
        for ln, expected_rel in zip(lines, actual_files):
            rel, sz_s, digest = ln.split("\t")
            self.assertEqual(rel, expected_rel)
            raw = (out_dir / rel).read_bytes()
            self.assertEqual(int(sz_s), len(raw))
            self.assertEqual(digest, hashlib.sha256(raw).hexdigest())

        # Refuses to write upload manifest inside output directory
        with self.assertRaises(site_build.BuildError):
            site_build.write_upload_manifest(out_dir, out_dir / "upload_manifest.txt")

    def test_scan_site_dir_passes_clean_build_and_catches_leaks(self) -> None:
        in_dir = self.workdir / "eps_scan"
        out_dir = self.workdir / "out_scan"
        scenes_dir = in_dir / "_scenes" / "house_scan"
        scenes_dir.mkdir(parents=True)
        (scenes_dir / "scene.glb.gz").write_bytes(make_fake_glb_gz())
        ep_dir = write_episode(in_dir, "ep_clean", make_result("ep_clean"))
        (ep_dir / "scene_3d.json").write_text(
            json.dumps(make_fake_scene_3d_meta("house_scan", n_frames=3)), encoding="utf-8"
        )
        (ep_dir / "poses.bin.gz").write_bytes(make_fake_poses_gz(n_init=2, n_moving=1, n_frames=3))

        site_build.build_site(in_dir, out_dir)
        self.assertEqual(site_build.scan_site_dir(out_dir), [])

        # Inject leaks across text, GLB JSON, gzip FNAME, MP4 metadata, and JPEG COM
        (out_dir / "episodes/ep_clean/result.json").write_text(
            '{"episode_dir": "/Users/alice/dev", "server_url": "ws://127.0.0.1:18090"}\n',
            encoding="utf-8",
        )
        # Leak in GLB JSON chunk + gzip FNAME header
        glb_gz_path = out_dir / "scenes/house_scan/scene.glb.gz"
        glb_raw = gzip.decompress(make_fake_glb_gz({"extras": {"contact": "dev@example.com"}}))
        buf = io.BytesIO()
        with gzip.GzipFile(filename="/Users/alice/scene.glb", mode="wb", fileobj=buf) as gz:
            gz.write(glb_raw)
        glb_gz_path.write_bytes(buf.getvalue())

        # Leak token inside MP4 udta box
        udta_payload = b"hf_1234567890abcdef"
        udta_box = struct.pack(">I4s", 8 + len(udta_payload), b"udta") + udta_payload
        (out_dir / "episodes/ep_clean/video.mp4").write_bytes(FAKE_MP4[:24] + udta_box)

        # Leak path inside JPEG COM segment (0xFFFE)
        com_payload = b"/home/bob/gpu-node-1/task_abc123"
        com_seg = b"\xff\xfe" + struct.pack(">H", len(com_payload) + 2) + com_payload
        (out_dir / "episodes/ep_clean/poster.jpg").write_bytes(FAKE_JPG[:2] + com_seg + FAKE_JPG[2:])

        findings = site_build.scan_site_dir(
            out_dir,
            extra_patterns={"personal_account": re.compile(r"alice_personal_acct", re.I)},
        )
        rules_hit = {f["rule"] for f in findings}
        for expected_rule in (
            "users_path",
            "home_path",
            "localhost_or_loopback",
            "email",
            "gzip_header_metadata",
            "token_or_key",
        ):
            self.assertIn(expected_rule, rules_hit, f"Expected scanner to catch {expected_rule}")

        # Verify extra_patterns also catches personal account names in text and binary files
        (out_dir / "README.md").write_text("Hosted by alice_personal_acct\n", encoding="utf-8")
        acct_findings = site_build.scan_site_dir(
            out_dir,
            extra_patterns={"personal_account": re.compile(r"alice_personal_acct", re.I)},
        )
        self.assertIn("personal_account", {f["rule"] for f in acct_findings})

    def test_space_compatibility_gz_with_and_without_content_encoding_and_relative_paths(self) -> None:
        import subprocess
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

        in_dir = self.workdir / "eps_space"
        out_dir = self.workdir / "out_space"
        scenes_dir = in_dir / "_scenes" / "house_space"
        scenes_dir.mkdir(parents=True)
        (scenes_dir / "scene.glb.gz").write_bytes(make_fake_glb_gz())
        ep_dir = write_episode(in_dir, "ep_space", make_result("ep_space"))
        (ep_dir / "scene_3d.json").write_text(
            json.dumps(make_fake_scene_3d_meta("house_space", n_frames=3)), encoding="utf-8"
        )
        poses_gz_bytes = make_fake_poses_gz(n_init=2, n_moving=1, n_frames=3)
        (ep_dir / "poses.bin.gz").write_bytes(poses_gz_bytes)

        site_build.build_site(in_dir, out_dir)

        # Verify no external network fetch/import/src/link in shipped HTML/CSS/JS
        html = (out_dir / "index.html").read_text(encoding="utf-8")
        css = (out_dir / "styles.css").read_text(encoding="utf-8")
        app_js = (out_dir / "app.js").read_text(encoding="utf-8")
        viewer_js = (out_dir / "viewer3d.js").read_text(encoding="utf-8")
        for m in re.finditer(r'(?:src|href)="([^"]+)"', html):
            ref = m.group(1)
            self.assertFalse(
                ref.startswith(("/", "http://", "https://", "//")), f"Non-relative HTML ref: {ref}"
            )
        for m in re.finditer(r'fetch\(\s*["\']([^"\']+)["\']', app_js + "\n" + viewer_js):
            ref = m.group(1)
            self.assertFalse(ref.startswith(("/", "http://", "https://", "//")), f"Non-relative fetch: {ref}")
        self.assertIn("Content-Encoding", viewer_js)
        self.assertIn("0x1f", viewer_js)
        self.assertIn("0x8b", viewer_js)
        self.assertNotIn("url(http", css.lower())

        # Mode A: serve.py sends .gz as raw bytes WITHOUT Content-Encoding
        srv_raw = site_serve.make_server(out_dir, host="127.0.0.1", port=0)
        port_raw = srv_raw.server_address[1]
        t_raw = threading.Thread(target=srv_raw.serve_forever, daemon=True)
        t_raw.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port_raw}/episodes/ep_space/poses.bin.gz") as r:
                self.assertEqual(r.status, 200)
                self.assertIsNone(r.headers.get("Content-Encoding"))
                raw_body = r.read()
                self.assertEqual(raw_body[:2], b"\x1f\x8b")
                self.assertEqual(gzip.decompress(raw_body)[:4], b"FLXP")
            with urllib.request.urlopen(f"http://127.0.0.1:{port_raw}/scenes/house_space/scene.glb.gz") as r:
                self.assertEqual(r.status, 200)
                self.assertIsNone(r.headers.get("Content-Encoding"))
                glb_body = r.read()
                self.assertEqual(glb_body[:2], b"\x1f\x8b")
                self.assertEqual(gzip.decompress(glb_body)[:4], b"glTF")
        finally:
            srv_raw.shutdown()
            srv_raw.server_close()
            t_raw.join(timeout=5)

        # Mode B: mock Space CDN handler that adds Content-Encoding: gzip on .gz files
        class GzipEncodingHandler(SimpleHTTPRequestHandler):
            def end_headers(self) -> None:
                if self.path.endswith(".gz"):
                    self.send_header("Content-Encoding", "gzip")
                super().end_headers()

            def log_message(self, format: str, *args: object) -> None:
                pass

        def handler_factory(*args, **kwargs):
            return GzipEncodingHandler(*args, directory=str(out_dir), **kwargs)

        srv_ce = ThreadingHTTPServer(("127.0.0.1", 0), handler_factory)
        port_ce = srv_ce.server_address[1]
        t_ce = threading.Thread(target=srv_ce.serve_forever, daemon=True)
        t_ce.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port_ce}/episodes/ep_space/poses.bin.gz") as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(r.headers.get("Content-Encoding"), "gzip")
                self.assertEqual(gzip.decompress(r.read())[:4], b"FLXP")
        finally:
            srv_ce.shutdown()
            srv_ce.server_close()
            t_ce.join(timeout=5)

        # Execute viewer3d.js fetchArrayBufferMaybeGunzip + decodePosesBin in JSC for BOTH cases
        jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")
        if jsc.is_file():
            poses_raw_bytes = gzip.decompress(poses_gz_bytes)
            # Strip ES module imports/exports so jsc can run fetchArrayBufferMaybeGunzip & decodePosesBin directly
            stripped = re.sub(r"^import\s+.*?;\s*$", "", viewer_js, flags=re.M)
            stripped = re.sub(r"^export\s+", "", stripped, flags=re.M)
            harness = (
                stripped
                + f"""
const RAW_GZ = new Uint8Array({list(poses_gz_bytes)});
const UNCOMPRESSED = new Uint8Array({list(poses_raw_bytes)});
let mockResp = null;
globalThis.fetch = async () => mockResp;
globalThis.DecompressionStream = class {{
  constructor(fmt) {{
    if (fmt !== "gzip") throw new Error("unexpected fmt " + fmt);
    this._used = true;
    this.readable = UNCOMPRESSED;
    this.writable = {{ getWriter: () => ({{ write: async () => {{}}, close: async () => {{}} }}) }};
  }}
}};
globalThis.Response = class {{
  constructor(src) {{ this._src = src; }}
  async arrayBuffer() {{ return this._src.buffer.slice(this._src.byteOffset, this._src.byteOffset + this._src.byteLength); }}
}};
globalThis.Blob = undefined;

(async () => {{
  // Case 1: Host sends raw .gz WITHOUT Content-Encoding
  const prog1 = [];
  mockResp = {{
    ok: true, status: 200,
    headers: {{ get: (k) => k === "Content-Length" ? String(RAW_GZ.byteLength) : null }},
    arrayBuffer: async () => RAW_GZ.buffer.slice(0),
  }};
  const buf1 = await fetchArrayBufferMaybeGunzip("episodes/ep_space/poses.bin.gz", (l, t) => prog1.push([l, t]));
  const dec1 = decodePosesBin(buf1);

  // Case 2: Host sends Content-Encoding: gzip (browser already gunzipped stream)
  const prog2 = [];
  mockResp = {{
    ok: true, status: 200,
    headers: {{ get: (k) => k === "Content-Encoding" ? "gzip" : (k === "Content-Length" ? String(RAW_GZ.byteLength) : null) }},
    body: {{
      getReader: () => {{
        let sent = false;
        return {{ read: async () => sent ? {{ done: true }} : ((sent = true), {{ done: false, value: UNCOMPRESSED }}) }};
      }}
    }},
  }};
  const buf2 = await fetchArrayBufferMaybeGunzip("episodes/ep_space/poses.bin.gz", (l, t) => prog2.push([l, t]));
  const dec2 = decodePosesBin(buf2);

  if (dec1.numFrames !== 3 || dec2.numFrames !== 3) throw new Error("Frame count mismatch");
  if (dec1.numInit !== 2 || dec2.numInit !== 2) throw new Error("Init count mismatch");
  if (dec1.numMoving !== 1 || dec2.numMoving !== 1) throw new Error("Moving count mismatch");
  if (prog2[0][1] !== 0) throw new Error("Expected total=0 when Content-Encoding: gzip is present, got " + prog2[0][1]);
  print("JSC_GZ_OK");
}})().catch((e) => {{ print("JSC_ERR:" + e.message); throw e; }});
"""
            )
            harness_path = self.workdir / "jsc_gz_test.js"
            harness_path.write_text(harness, encoding="utf-8")
            proc = subprocess.run([str(jsc), str(harness_path)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"JSC failed: {proc.stdout}\n{proc.stderr}")
            self.assertIn("JSC_GZ_OK", proc.stdout)

    def test_serve_returns_200_for_every_referenced_file_and_supports_range(self) -> None:
        out_dir = self.workdir / "out_serve"
        site_build.build_site(self.sample_dir, out_dir, allow_scripted=True)

        server = site_serve.make_server(out_dir, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"

        try:
            # Fetch index.html and check all referenced static assets
            with urllib.request.urlopen(f"{base}/") as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")

            referenced_paths = {
                "index.html",
                "README.md",
                "LICENSE-ORA",
                "manifest.json",
                "app.js",
                "viewer3d.js",
                "vendor/three/three.module.min.js",
                "vendor/three/OrbitControls.js",
                "vendor/three/GLTFLoader.js",
                "vendor/three/BufferGeometryUtils.js",
                "vendor/three/LICENSE-THREE",
                "fonts/OFL-InstrumentSans.txt",
                "fonts/OFL-IBMPlexMono.txt",
            }
            for match in re.finditer(r'(?:href|src)="([^"]+)"', html):
                ref = match.group(1)
                if ref.startswith(("http://", "https://", "#")):
                    continue
                self.assertFalse(ref.startswith("/"), f"Path must be relative, got {ref!r}")
                referenced_paths.add(ref)

            # Follow local url(...) references in bundled stylesheets (e.g. fonts/fonts.css)
            for css_rel in list(referenced_paths):
                if not css_rel.endswith(".css"):
                    continue
                css_text = (out_dir / css_rel).read_text(encoding="utf-8")
                css_parent = Path(css_rel).parent
                for m in re.finditer(r'url\(["\']?([^"\')]+)["\']?\)', css_text):
                    u = m.group(1)
                    if u.startswith(("data:", "http://", "https://")):
                        continue
                    self.assertFalse(u.startswith("/"), f"CSS URL must be relative, got {u!r}")
                    resolved_rel = (css_parent / u).as_posix()
                    while resolved_rel.startswith("./"):
                        resolved_rel = resolved_rel[2:]
                    referenced_paths.add(resolved_rel)

            with urllib.request.urlopen(f"{base}/manifest.json") as resp:
                self.assertEqual(resp.status, 200)
                manifest = json.loads(resp.read().decode("utf-8"))

            for ep in manifest["episodes"]:
                for key in ("video", "inputs", "poster", "result"):
                    ref = ep[key]
                    self.assertFalse(ref.startswith(("/", "http://", "https://")))
                    referenced_paths.add(ref)
                if ep.get("scene_3d"):
                    for k3 in ("glb", "meta", "poses"):
                        ref = ep["scene_3d"][k3]
                        self.assertFalse(ref.startswith(("/", "http://", "https://")))
                        referenced_paths.add(ref)

            for rel_path in sorted(referenced_paths):
                expected_size = (out_dir / rel_path).stat().st_size
                with urllib.request.urlopen(f"{base}/{rel_path}") as resp:
                    self.assertEqual(resp.status, 200, f"Non-200 for {rel_path}")
                    body = resp.read()
                    self.assertEqual(len(body), expected_size, f"Size mismatch for {rel_path}")

            # Verify HTTP Range request works for video playback seeking
            first_video = manifest["episodes"][0]["video"]
            req = urllib.request.Request(f"{base}/{first_video}", headers={"Range": "bytes=0-63"})
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 206)
                self.assertEqual(len(resp.read()), 64)
                self.assertTrue(resp.headers.get("Content-Range", "").startswith("bytes 0-63/"))

            # Verify 404 on missing file
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/does_not_exist.txt")
            self.assertEqual(ctx.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_hidden_attribute_cannot_be_overridden_by_display_rules(self) -> None:
        """Fail if any CSS display rule can override the HTML hidden attribute."""
        css = (site_build.TEMPLATE_DIR / "styles.css").read_text(encoding="utf-8")
        css_nc = re.sub(r"/\*.*?\*/", "", css, flags=re.S)

        # Collect all (selector, declarations) blocks including inside @media
        blocks: list[tuple[str, str]] = []

        def parse_blocks(src: str) -> None:
            idx = 0
            length = len(src)
            while idx < length:
                brace = src.find("{", idx)
                if brace == -1:
                    break
                header = src[idx:brace].strip()
                depth = 1
                pos = brace + 1
                while pos < length and depth > 0:
                    ch = src[pos]
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                    pos += 1
                body = src[brace + 1 : pos - 1]
                idx = pos
                if header.startswith("@"):
                    if header.startswith(("@media", "@supports")):
                        parse_blocks(body)
                else:
                    blocks.append((header, body))

        parse_blocks(css_nc)
        self.assertGreater(len(blocks), 10)

        has_global_hidden_important = False
        competing_important_display: list[str] = []
        for header, body in blocks:
            display_decls = re.findall(r"(?<![-\w])display\s*:\s*([^;]+)", body)
            if not display_decls:
                continue
            selectors = [" ".join(s.split()) for s in header.split(",") if s.strip()]
            for sel in selectors:
                for val in display_decls:
                    val_norm = " ".join(val.lower().split())
                    if sel == "[hidden]" and val_norm == "none !important":
                        has_global_hidden_important = True
                    elif "!important" in val_norm and "[hidden]" not in sel:
                        competing_important_display.append(f"{sel} {{ display: {val.strip()} }}")

        self.assertTrue(
            has_global_hidden_important,
            "styles.css must define global `[hidden] { display: none !important; }` so display rules cannot override hidden",
        )
        self.assertEqual(
            competing_important_display,
            [],
            f"Non-[hidden] display !important rules could override [hidden]: {competing_important_display}",
        )

        # Verify Settings & Scenes panels and video/notice/tray/note start closed (hidden) on load
        html = (site_build.TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
        for elem_id in (
            "settings-pop",
            "scene-pop",
            "stage-video",
            "stage-notice",
            "episode-note",
            "match-tray",
            "load-error",
        ):
            m = re.search(rf'<[^>]*\bid="{re.escape(elem_id)}"[^>]*>', html, flags=re.S)
            self.assertIsNotNone(m, f"Element #{elem_id} missing from index.html")
            self.assertRegex(
                m.group(0),
                r"\bhidden\b",
                f"Element #{elem_id} must carry the hidden attribute on initial load",
            )

        # Verify app.js wires buttons, Escape, and outside-click dismissal for Settings and Scenes
        app_js = (site_build.TEMPLATE_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn('els.settingsBtn.addEventListener("click"', app_js)
        self.assertIn('els.sceneBtn.addEventListener("click"', app_js)
        self.assertIn('ev.key === "Escape"', app_js)
        self.assertIn('document.addEventListener("pointerdown"', app_js)
        self.assertIn("toggleSettings(false)", app_js)
        self.assertIn("toggleScenePanel(false)", app_js)

    def test_3d_loading_and_fallback_visibility_contract(self) -> None:
        """3D loading hides the 2D video; 2D fallback fills the stage and shows the reason on-page."""
        css = (site_build.TEMPLATE_DIR / "styles.css").read_text(encoding="utf-8")
        app_js = (site_build.TEMPLATE_DIR / "app.js").read_text(encoding="utf-8")
        viewer_js = (site_build.TEMPLATE_DIR / "viewer3d.js").read_text(encoding="utf-8")

        # Video fallback fills the stage by default (object-fit: cover), not letterboxed contain
        vf_match = re.search(r"\.view-frame\s*\{([^}]*)\}", css, flags=re.S)
        self.assertIsNotNone(vf_match)
        self.assertIn("object-fit: cover", vf_match.group(1))
        # Must not keep video visible during loading-3d
        self.assertNotIn("mode-3d:not(.loading-3d)", css)

        # app.js hides stageVideo whenever not in video mode, logs errors to console, and updates #stage-notice
        self.assertIn("els.stageVideo.hidden = true", app_js)
        self.assertIn("els.stageVideo.hidden = false", app_js)
        self.assertIn("console.error(", app_js)
        self.assertIn("stageNotice", app_js)
        self.assertIn("renderStageNotice()", app_js)
        # viewer3d.js uses backpressure-safe Blob.stream().pipeThrough(DecompressionStream)
        self.assertIn("pipeThrough(", viewer_js)

    def test_plain_scene_labels_default_episode_and_small_count_copy(self) -> None:
        self.assertEqual(site_build.format_scene_label("procthor-10k/val/house_0"), "Kitchen (House 0)")
        self.assertEqual(site_build.format_scene_label("procthor-10k/val/house_100"), "Kitchen (House 100)")
        self.assertEqual(site_build.format_scene_label("ithor/val/house_13"), "Kitchen (House 13)")
        self.assertEqual(site_build.format_scene_label("procthor-10k/val/house_42"), "House 42")
        self.assertEqual(site_build.format_scene_label("ithor_kitchen_01"), "Kitchen 1")

        in_dir = self.workdir / "eps_default"
        out_dir = self.workdir / "out_default"
        write_episode(in_dir, "ep_a", make_result("ep_a", scene="ithor/val/house_13", success=True))
        write_episode(in_dir, "ep_b", make_result("ep_b", scene="procthor-10k/val/house_100", success=False))

        site_build.build_site(in_dir, out_dir, default_episode="ep_b")
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["default_episode"], "ep_b")
        self.assertFalse(manifest["contains_scripted"])
        scene_labels = {s["id"]: s["label"] for s in manifest["scenes"]}
        self.assertEqual(scene_labels["ithor/val/house_13"], "Kitchen (House 13)")
        self.assertEqual(scene_labels["procthor-10k/val/house_100"], "Kitchen (House 100)")

        with self.assertRaises(site_build.ValidationError) as ctx:
            site_build.build_site(in_dir, self.workdir / "out_bad_def", default_episode="no_such_ep")
        self.assertIn("--default-episode", str(ctx.exception))

        app_js = (site_build.TEMPLATE_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("formatFluxRateSummary", app_js)
        self.assertIn("recorded FLUX 3 Action run", app_js)
        self.assertIn("manifest.default_episode", app_js)
        self.assertIn("if (stats.scripted_total > 0)", app_js)

    def test_featured_ordering_episode_notes_inventory_and_short_run_copy(self) -> None:
        in_dir = self.workdir / "eps_feat"
        out_dir = self.workdir / "out_feat"
        write_episode(
            in_dir,
            "close_ep000",
            make_result(
                "close_ep000",
                scene="ithor/val/house_13",
                task_set="close",
                prompt="close the drawer.",
                success=True,
            ),
        )
        write_episode(
            in_dir,
            "close_ep001",
            make_result(
                "close_ep001",
                scene="ithor/val/house_13",
                task_set="close",
                prompt="close the drawer.",
                success=True,
            ),
        )
        write_episode(
            in_dir,
            "open_ep000",
            make_result(
                "open_ep000",
                scene="ithor/val/house_13",
                task_set="open",
                prompt="open the drawer.",
                success=False,
            ),
        )
        write_episode(
            in_dir,
            "open_ep001",
            make_result(
                "open_ep001",
                scene="ithor/val/house_13",
                task_set="open",
                prompt="open the cabinet.",
                success=True,
            ),
        )
        write_episode(
            in_dir,
            "open_ep008",
            make_result(
                "open_ep008",
                scene="ithor/val/house_13",
                task_set="open",
                prompt="open the cabinet.",
                success=True,
            ),
        )
        write_episode(
            in_dir,
            "pnp_ep003",
            make_result(
                "pnp_ep003",
                scene="procthor-10k/val/house_100",
                task_set="pick_and_place",
                prompt="pick up the potato and place it on the bowl.",
                success=True,
            ),
        )
        write_episode(
            in_dir,
            "pnp_ep030",
            make_result(
                "pnp_ep030",
                scene="procthor-10k/val/house_121",
                task_set="pick_and_place",
                prompt="pick up the towel and place it on the bowl.",
                success=True,
            ),
        )

        report = site_build.build_site(
            in_dir,
            out_dir,
            default_episode="pnp_ep003",
            featured_episodes=["pnp_ep003", "open_ep008", "close_ep001"],
            episode_notes={"open_ep001": "Simulator note: neighbouring cabinet opened."},
        )
        self.assertGreater(report["file_count"], 10)
        self.assertIsNotNone(report["largest_file"])
        self.assertGreater(report["largest_file"]["bytes"], 0)

        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        ids = [ep["episode_id"] for ep in manifest["episodes"]]
        self.assertEqual(ids[:3], ["pnp_ep003", "open_ep008", "close_ep001"])
        # Failure is still present and never hidden by ordering
        self.assertIn("open_ep000", ids)
        self.assertEqual(len(ids), 7)
        # First scene matches first featured episode
        self.assertEqual(manifest["scenes"][0]["id"], "procthor-10k/val/house_100")
        scene_labels = {s["id"]: s["label"] for s in manifest["scenes"]}
        self.assertEqual(scene_labels["procthor-10k/val/house_121"], "Bathroom (House 121)")

        by_id = {ep["episode_id"]: ep for ep in manifest["episodes"]}
        self.assertEqual(by_id["open_ep001"].get("note"), "Simulator note: neighbouring cabinet opened.")
        self.assertNotIn("note", by_id["open_ep008"])

        with self.assertRaises(site_build.ValidationError):
            site_build.build_site(in_dir, self.workdir / "out_bad_feat", featured_episodes=["missing_id"])
        with self.assertRaises(site_build.ValidationError):
            site_build.build_site(in_dir, self.workdir / "out_bad_note", episode_notes={"missing_id": "hi"})

        app_js = (site_build.TEMPLATE_DIR / "app.js").read_text(encoding="utf-8")
        viewer_js = (site_build.TEMPLATE_DIR / "viewer3d.js").read_text(encoding="utf-8")
        self.assertIn("not a benchmark score", app_js)
        self.assertIn("end when the simulator counts success", app_js)
        self.assertIn("hold the last recorded frame", app_js)
        self.assertIn("getRepeatRunLabel", app_js)
        self.assertIn('loading: "lazy"', app_js)
        self.assertIn("activeDynamicBodies", viewer_js)

    def test_wordmark_fits_narrow_phone_width_without_logo(self) -> None:
        """FLUX 3 Action plain-text wordmark fits comfortably on a 320px phone without colliding."""
        html = (site_build.TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
        css = (site_build.TEMPLATE_DIR / "styles.css").read_text(encoding="utf-8")

        # Plain text wordmark with no img/svg logo inside
        wm_match = re.search(r'<span class="wordmark">(.*?)</span>', html, flags=re.S)
        self.assertIsNotNone(wm_match)
        wm_text = wm_match.group(1)
        self.assertEqual(wm_text, "FLUX 3 Action")
        self.assertNotIn("<img", wm_text.lower())
        self.assertNotIn("<svg", wm_text.lower())

        # Defensive flex/ellipsis layout rules so HUD groups never collide
        hud_top = re.search(r"\.hud-top\s*\{([^}]*)\}", css, flags=re.S)
        hud_left = re.search(r"\.hud-left\s*\{([^}]*)\}", css, flags=re.S)
        hud_right = re.search(r"\.hud-right\s*\{([^}]*)\}", css, flags=re.S)
        wordmark = re.search(r"\.wordmark\s*\{([^}]*)\}", css, flags=re.S)
        self.assertIsNotNone(hud_top)
        self.assertIsNotNone(hud_left)
        self.assertIsNotNone(hud_right)
        self.assertIsNotNone(wordmark)
        self.assertIn("gap:", hud_top.group(1))
        self.assertIn("min-width: 0", hud_left.group(1))
        self.assertIn("flex: none", hud_right.group(1))
        for prop in ("white-space: nowrap", "overflow: hidden", "text-overflow: ellipsis", "min-width: 0"):
            self.assertIn(prop, wordmark.group(1))

        # Verify mobile/tablet breakpoints keep buttons icon-only <= 600px and cameras below HUD <= 960px
        m960 = re.search(r"@media\s*\(max-width:\s*960px\)\s*\{(.*?)\n\}", css, flags=re.S)
        self.assertIsNotNone(m960)
        self.assertIn(".cams { top: 52px; }", m960.group(1))

        m600 = re.search(r"@media\s*\(max-width:\s*600px\)\s*\{(.*?)\n\}", css, flags=re.S)
        self.assertIsNotNone(m600)
        self.assertIn(".hud-top .btn-lbl { display: none; }", m600.group(1))

        # Pixel budget check at 320px (narrowest phone):
        # outer pad (20) + hud gap (6) + hud-right 2 icon btns (72..76) + hud-left chrome (34..36) + wordmark pad (16..20)
        # leaves >= 160px for "FLUX 3 Action" (~91px rendered, conservative 0.68em bound ~115px at 13px).
        viewport_w = 320
        available_text_px = viewport_w - (20 + 6 + 76 + 36 + 20)
        conservative_wordmark_px = len(wm_text) * 13.0 * 0.68
        self.assertGreater(available_text_px - conservative_wordmark_px, 40.0)

    def test_private_space_signed_loader_importmap_and_noop_helper(self) -> None:
        """Inline loader signs ES module importmap + assets when ?__sign is present, no-ops otherwise, and surfaces load errors."""
        import subprocess

        html = (site_build.TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
        app_js = (site_build.TEMPLATE_DIR / "app.js").read_text(encoding="utf-8")
        viewer_js = (site_build.TEMPLATE_DIR / "viewer3d.js").read_text(encoding="utf-8")

        # Must not statically load app.js in <head> before the importmap is injected
        self.assertNotRegex(html, r'<script[^>]+type="module"[^>]+src="app\.js"')
        # Extract the inline classic loader script
        script_matches = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
        self.assertEqual(len(script_matches), 1, "Expected exactly one inline classic loader <script>")
        loader_js = script_matches[0]

        # Verify app.js and viewer3d.js route all relative asset fetches/srcs through signUrl
        for expected_call in (
            'fetch(signUrl("manifest.json")',
            "els.stageVideo.poster = signUrl(ep.poster)",
            "els.stageVideo.src = signUrl(ep.video)",
            "els.inputsVideo.src = signUrl(ep.inputs)",
            "src: signUrl(poster)",
            "window.__fluxAppBooted = true",
        ):
            self.assertIn(expected_call, app_js)
        for expected_call in (
            "fetch(signUrl(url)",
            "fetch(signUrl(scene3dSpec.meta)",
        ):
            self.assertIn(expected_call, viewer_js)

        jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")
        if jsc.is_file():
            stripped_viewer = re.sub(r"^import\s+.*?;\s*$", "", viewer_js, flags=re.M)
            stripped_viewer = re.sub(r"^export\s+", "", stripped_viewer, flags=re.M)
            harness = f"""
function makeEnv(searchStr) {{
  const headChildren = [];
  const bodyChildren = [];
  const elems = {{
    "view-loading": {{ hidden: false }},
    "load-error": {{ hidden: true }},
    "load-error-text": {{ textContent: "" }},
    "status-rate": {{ textContent: "Loading…" }},
  }};
  const fontsAdded = [];
  const errListeners = [];
  const win = {{
    location: {{ search: searchStr }},
    addEventListener: (ev, fn) => {{ if (ev === "error") errListeners.push(fn); }},
  }};
  const doc = {{
    head: {{ appendChild: (el) => {{ headChildren.push(el); return el; }} }},
    body: {{ appendChild: (el) => {{ bodyChildren.push(el); return el; }} }},
    fonts: {{ add: (ff) => fontsAdded.push(ff) }},
    getElementById: (id) => elems[id] || null,
    createElement: (tag) => ({{ tag, type: "", src: "", textContent: "", onerror: null }}),
  }};
  class FakeFontFace {{
    constructor(family, src, desc) {{ this.family = family; this.src = src; this.desc = desc; }}
  }}
  class FakeURLSearchParams {{
    constructor(s) {{
      this.map = {{}};
      String(s || "").replace(/^\\?/, "").split("&").forEach((pair) => {{
        if (!pair) return;
        const idx = pair.indexOf("=");
        const k = decodeURIComponent(idx >= 0 ? pair.slice(0, idx) : pair);
        const v = decodeURIComponent(idx >= 0 ? pair.slice(idx + 1) : "");
        if (!(k in this.map)) this.map[k] = v;
      }});
    }}
    get(k) {{ return k in this.map ? this.map[k] : null; }}
  }}
  const fn = new Function("window", "document", "FontFace", "URLSearchParams", {json.dumps(loader_js)});
  fn(win, doc, FakeFontFace, FakeURLSearchParams);
  return {{ win, headChildren, bodyChildren, elems, fontsAdded, errListeners }};
}}

function assert(cond, msg) {{ if (!cond) throw new Error("FAIL: " + msg); }}

// Case 1: No __sign (local preview / public Space) -> pure no-op
const localEnv = makeEnv("");
assert(typeof localEnv.win.__hfSignUrl === "function", "missing __hfSignUrl locally");
assert(localEnv.win.__hfSignUrl("manifest.json") === "manifest.json", "local manifest changed");
assert(localEnv.win.__hfSignUrl("episodes/ep1/video.mp4") === "episodes/ep1/video.mp4", "local video changed");
assert(localEnv.headChildren.length === 0, "unexpected importmap locally");
assert(localEnv.fontsAdded.length === 0, "unexpected FontFace locally");
assert(localEnv.bodyChildren.length === 1 && localEnv.bodyChildren[0].type === "module", "missing module script locally");
assert(localEnv.bodyChildren[0].src === "./app.js", "unexpected local app.js src: " + localEnv.bodyChildren[0].src);

// Case 2: With ?__sign=<jwt> (private HF Space iframe) -> signs importmap, fonts, app.js, and helper
const jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.sig_123";
const privEnv = makeEnv("?__sign=" + jwt + "&foo=bar");
const su = privEnv.win.__hfSignUrl;
assert(su("manifest.json") === "manifest.json?__sign=" + jwt, "manifest not signed");
assert(su("episodes/e1/video.mp4?v=2#t=1") === "episodes/e1/video.mp4?v=2&__sign=" + jwt + "#t=1", "query/hash mishandled");
assert(su("manifest.json?__sign=" + jwt) === "manifest.json?__sign=" + jwt, "not idempotent");
assert(su("https://example.com/a.js") === "https://example.com/a.js", "leaked sign to https URL");
assert(su("//cdn.example.com/a.js") === "//cdn.example.com/a.js", "leaked sign to protocol-relative URL");
assert(su("data:image/png;base64,AA") === "data:image/png;base64,AA", "corrupted data URL");
assert(su("blob:https://x/1") === "blob:https://x/1", "corrupted blob URL");
assert(su("#ep=pick_ep000") === "#ep=pick_ep000", "corrupted hash URL");

assert(privEnv.headChildren.length === 1 && privEnv.headChildren[0].type === "importmap", "missing importmap");
const im = JSON.parse(privEnv.headChildren[0].textContent);
const expectedMods = [
  "./viewer3d.js",
  "./vendor/three/three.module.min.js",
  "./vendor/three/OrbitControls.js",
  "./vendor/three/GLTFLoader.js",
  "./vendor/three/BufferGeometryUtils.js",
];
for (const m of expectedMods) {{
  assert(im.imports[m] === m + "?__sign=" + jwt, "bad importmap entry for " + m + ": " + im.imports[m]);
}}
assert(privEnv.fontsAdded.length === 6, "expected 6 signed FontFace entries, got " + privEnv.fontsAdded.length);
for (const ff of privEnv.fontsAdded) {{
  assert(ff.src.indexOf("?__sign=" + jwt) !== -1, "font not signed: " + ff.src);
}}
assert(privEnv.bodyChildren.length === 1 && privEnv.bodyChildren[0].src === "./app.js?__sign=" + jwt, "app.js not signed");

// Case 3: Module load failure surfaces #load-error instead of hanging on 'Reading manifest'
privEnv.bodyChildren[0].onerror();
assert(privEnv.elems["view-loading"].hidden === true, "loading overlay still visible after onerror");
assert(privEnv.elems["load-error"].hidden === false, "load-error still hidden after onerror");
assert(privEnv.elems["load-error-text"].textContent.length > 10, "empty load-error text");
assert(privEnv.elems["status-rate"].textContent !== "Loading…", "status-rate not updated");

// Case 4: viewer3d.js fetchArrayBufferMaybeGunzip signs URLs and never leaks __sign in error text
{stripped_viewer}
let lastFetched = null;
globalThis.__hfSignUrl = su;
globalThis.fetch = async (u) => {{
  lastFetched = u;
  return {{ ok: false, status: 401 }};
}};
(async () => {{
  let errMsg = "";
  try {{
    await fetchArrayBufferMaybeGunzip("scenes/h0/scene.glb.gz", null);
  }} catch (e) {{
    errMsg = e.message;
  }}
  assert(lastFetched === "scenes/h0/scene.glb.gz?__sign=" + jwt, "viewer3d did not sign fetch: " + lastFetched);
  assert(errMsg.indexOf("401") !== -1 && errMsg.indexOf("scenes/h0/scene.glb.gz") !== -1, "bad err: " + errMsg);
  assert(errMsg.indexOf(jwt) === -1, "error message leaked __sign JWT: " + errMsg);
  print("JSC_SIGN_OK");
}})().catch((e) => {{ print("JSC_SIGN_ERR:" + e.message); throw e; }});
"""
            harness_path = self.workdir / "jsc_sign_test.js"
            harness_path.write_text(harness, encoding="utf-8")
            proc = subprocess.run([str(jsc), str(harness_path)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"JSC sign test failed: {proc.stdout}\n{proc.stderr}")
            self.assertIn("JSC_SIGN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
