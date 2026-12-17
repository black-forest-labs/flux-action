"""Export one MolmoSpaces episode as a pure-MuJoCo scene for the live Space bundle.

Writes, under ``--out-root`` (an unpacked ``scenes_bundle.tar.gz`` layout)::

    scenes/<scene_id>/scene.xml        flattened MJCF; asset paths -> ../../assets/...
    scenes/<scene_id>/init_state.npz   qpos, qvel, ctrl, mocap_pos, mocap_quat after task.reset()
    scenes/<scene_id>/scene_meta.json  task type, robot/camera layout, success-check params
    assets/meshes/<sha256[:8]>_<name>  content-addressed, shared across scenes (dedup)
    assets/textures/<sha256[:8]>_<name>

Optionally (``--episode-stub DIR``) it also writes a one-frame ``result.json`` +
``trajectory.npz`` that ``python -m flux_space.sim.export_scene --episode DIR`` accepts, so
scenes without a FLUX recording can still get a browser GLB.

Needs the simulator package ``flux_space/sim`` with its Python 3.11 MolmoSpaces venv and local
assets (see flux_space/sim/README.md). The scenes it builds are published in the Space's
``scenes_bundle.tar.gz`` (``tools/fetch_assets.py``).

Run from the repo root with the simulator venv. ``--result`` points at a recorded FLUX run from the
Hugging Face dataset black-forest-labs/flux-3-action-runs, downloaded into
``flux_space/sim/data/outputs/flux_40`` (flux_space/sim/README.md)::

    flux_space/sim/.venv/bin/python flux_space/live/tools/export_bundle.py \\
        --task-set pick_and_place --episode-idx 3 --scene-id pick_and_place_ep003 \\
        --result flux_space/sim/data/outputs/flux_40/pick_and_place_ep003/result.json \\
        --title "Potato to bowl" --scene-label "Kitchen (House 100)" \\
        --example-prompt "pick up the potato" --out-root flux_space/sim/data/bundle_new

Without ``--result`` the episode is rebuilt with ``--seed`` and exo_camera_2 is chosen
by the flux_space/sim/cameras.py clear-view rule (``select_exo_camera_2``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

TASK_LABELS = {"pick": "Pick", "pick_and_place": "Pick & Place", "open": "Open", "close": "Close"}
ARM_JOINTS = [f"robot_0/fr3_joint{i}" for i in range(1, 8)]
GRIPPER_JOINT = "robot_0/gripper/right_driver_joint"
ROBOT_ROOT = "robot_0/base"
MESH_CONTENT_TYPES = {"obj": "model/obj", "stl": "model/stl", "msh": "model/vnd.mujoco.msh"}
DEFAULT_MAX_STEPS = 690  # what every flux_40 recording and the 4 kitchen scenes use

# --- capture the MjSpec MolmoSpaces compiles, and every spec file it loads -------------
_LOADS: list[tuple[str, str, str]] = []
_CAPTURED: dict[str, mujoco.MjSpec] = {}
_orig_from_file = mujoco.MjSpec.from_file


def _from_file(path, *a, **k):
    spec = _orig_from_file(path, *a, **k)
    _LOADS.append((str(path), spec.meshdir, spec.texturedir))
    return spec


mujoco.MjSpec.from_file = staticmethod(_from_file)

import molmo_spaces.utils.scene_maps as _scene_maps  # noqa: E402

_orig_delete = _scene_maps._delete_blacklisted_bodies


def _capture_spec(spec):
    # Called right before spec.compile() in TaskSampler (molmo_spaces/tasks/task_sampler.py).
    _CAPTURED["spec"] = spec
    return _orig_delete(spec)


_scene_maps._delete_blacklisted_bodies = _capture_spec


def _asset_roots() -> list[str]:
    """Directories that relative ``file=`` paths in the flattened XML may be relative to."""
    roots: list[str] = []
    for path, meshdir, texdir in _LOADS:
        base = os.path.dirname(os.path.abspath(path))
        roots += [os.path.join(base, meshdir), os.path.join(base, texdir), base]
        # Nested <model file=...> sub-models (e.g. the robotiq gripper) carry their own meshdir.
        try:
            for m in ET.parse(path).getroot().iter("model"):
                sub = os.path.join(base, m.get("file", ""))
                if os.path.isfile(sub):
                    sub_base = os.path.dirname(sub)
                    comp = ET.parse(sub).getroot().find("compiler")
                    for attr in ("meshdir", "texturedir", "assetdir"):
                        if comp is not None and comp.get(attr):
                            roots.append(os.path.join(sub_base, comp.get(attr)))
                    roots.append(sub_base)
        except ET.ParseError:
            pass
    return list(dict.fromkeys(os.path.normpath(r) for r in roots))


def _resolve(rel: str, roots: list[str]) -> Path:
    if os.path.isabs(rel) and os.path.isfile(rel):
        return Path(rel)
    hits = {os.path.realpath(os.path.join(r, rel)) for r in roots if os.path.isfile(os.path.join(r, rel))}
    if not hits:
        raise FileNotFoundError(f"cannot resolve asset {rel!r}")
    if len(hits) > 1:
        digests = {hashlib.sha256(Path(h).read_bytes()).hexdigest() for h in hits}
        if len(digests) > 1:
            raise RuntimeError(f"ambiguous asset {rel!r}: {sorted(hits)}")
    return Path(sorted(hits)[0])


def rewrite_assets(xml: str, out_root: Path) -> tuple[str, dict[str, int]]:
    """Copy each referenced file to content-addressed assets/ and point the XML at it."""
    roots = _asset_roots()
    stats = {"files": 0, "new": 0, "new_bytes": 0}
    cache: dict[str, str] = {}

    def _sub(m: re.Match) -> str:
        tag, pre, rel = m.group(1), m.group(2), m.group(3)
        key = (tag, rel)
        if key not in cache:
            src = _resolve(rel, roots)
            blob = src.read_bytes()
            kind = "textures" if tag in ("texture", "hfield") else "meshes"
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", src.name)
            name = f"{hashlib.sha256(blob).hexdigest()[:8]}_{safe}"
            dst = out_root / "assets" / kind / name
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                stats["new"] += 1
                stats["new_bytes"] += len(blob)
            stats["files"] += 1
            cache[key] = f"../../assets/{kind}/{name}"
        # Explicit mesh type (optional for .obj/.stl; the original bundle set it on most meshes).
        if tag == "mesh" and "content_type=" not in pre:
            ext = os.path.splitext(rel)[1].lower().lstrip(".")
            pre = f'{pre} content_type="{MESH_CONTENT_TYPES.get(ext, "model/" + ext)}" '
        return f'<{tag}{pre}file="{cache[key]}"'

    out = re.sub(r'<(\w+)(\s[^>]*?)file="([^"]*)"', _sub, xml)

    # MjSpec.to_xml() pads skybox gridlayout to 12 chars; the compiler wants rows*cols.
    def _grid(m: re.Match) -> str:
        r, c = int(m.group(1)), int(m.group(2))
        return f'gridsize="{r} {c}" gridlayout="{m.group(3)[: r * c]}"'

    out = re.sub(r'gridsize="(\d+) (\d+)" gridlayout="([^"]*)"', _grid, out)
    return out, stats


def _qpos_adr(model: mujoco.MjModel, joint_name: str) -> int:
    return int(model.jnt_qposadr[model.joint(joint_name).id])


def _cam_entry(cam) -> dict:
    c = cam if isinstance(cam, dict) else cam.model_dump()
    refs = c.get("reference_body_names") or [c.get("reference_body_name")]
    return {
        "name": c["name"],
        "reference_body_name": refs[0],
        "camera_offset": [float(v) for v in c["camera_offset"]],
        "camera_quaternion": [float(v) for v in c["camera_quaternion"]],
        "fov": float(c["fov"]),
    }


def build_meta(task, ep, model, data, args, max_steps: int) -> dict:
    exp = getattr(task, "exp_config", None) or task.config
    tc = task.config.task_config
    task_type = str(task.config.task_type if hasattr(task.config, "task_type") else ep.task["task_type"])
    if task_type in ("open", "close"):
        pass
    elif "place_receptacle_name" in ep.task:
        task_type = "pick_and_place"
    policy_dt = float(exp.policy_dt_ms)
    ctrl_dt = float(exp.ctrl_dt_ms)
    sim_dt = float(exp.sim_dt_ms)
    cams = []
    for c in ep.cameras:
        cams.append(_cam_entry(c))
    # Camera values as the env actually uses them (float32 round-trip in the camera manager).
    order = {"wrist_camera": 0, "exo_camera_1": 1, "exo_camera_2": 2}
    cams.sort(key=lambda c: order.get(c["name"], 9))
    meta = {
        "scene_id": args.scene_id,
        "episode_id": args.scene_id,
        "task_type": task_type,
        "task_label": TASK_LABELS[task_type],
        "title": args.title,
        "scene": f"{ep.scene_dataset}/{ep.data_split}/house_{ep.house_index}",
        "scene_label": args.scene_label,
        "default_prompt": args.default_prompt or str(ep.language.task_description),
        "example_prompts": [],
        "recorded_steps": int(args.recorded_steps),
        "policy_dt_ms": policy_dt,
        "sim_timestep": float(model.opt.timestep),
        "n_ctrl_steps_per_policy": int(round(policy_dt / ctrl_dt)),
        "n_sim_steps_per_ctrl": int(round(ctrl_dt / sim_dt)),
        "default_max_steps": int(max_steps),
        "arm_joint_names": ARM_JOINTS,
        "arm_qpos_adr": [_qpos_adr(model, j) for j in ARM_JOINTS],
        "gripper_joint_name": GRIPPER_JOINT,
        "gripper_qpos_adr": _qpos_adr(model, GRIPPER_JOINT),
        "actuator_names": [model.actuator(i).name for i in range(model.nu)],
        "robot_root_body_name": ROBOT_ROOT,
        "cameras": cams,
    }
    prompts = [meta["default_prompt"]] + [p for p in args.example_prompt if p != meta["default_prompt"]]
    meta["example_prompts"] = prompts

    if task_type == "pick_and_place":
        meta.update(
            {
                "pickup_obj_name": tc.pickup_obj_name,
                "place_receptacle_name": tc.place_receptacle_name,
                "place_receptacle_start_pose": [float(v) for v in tc.place_receptacle_start_pose],
                "receptacle_supported_weight_frac": float(tc.receptacle_supported_weight_frac),
                "carry_forward_rel_pos_threshold": float(tc.carry_forward_rel_pos_threshold),
                "carry_forward_rel_rot_threshold": float(tc.carry_forward_rel_rot_threshold),
                "max_place_receptacle_pos_displacement": float(tc.max_place_receptacle_pos_displacement),
                "max_place_receptacle_rot_displacement": float(tc.max_place_receptacle_rot_displacement),
            }
        )
    elif task_type == "pick":
        bid = model.body(tc.pickup_obj_name).id
        meta.update(
            {
                "pickup_obj_name": tc.pickup_obj_name,
                "pickup_obj_start_z": float(data.xpos[bid][2]),
                "succ_pos_threshold": float(tc.succ_pos_threshold),
            }
        )
    elif task_type == "open":
        joints = []
        for obj in task.articulation_objects[0]:
            for j in range(obj.njoints):
                if obj.get_joint_type(j) == mujoco.mjtJoint.mjJNT_FREE:
                    continue
                rng = [float(v) for v in obj.get_joint_range(j)]
                if abs(rng[1] - rng[0]) == 0:
                    continue
                jname = obj.joint_names[j]
                joints.append({"joint_name": jname, "qpos_adr": _qpos_adr(model, jname), "range": rng})
        meta["open_joints"] = joints
        meta["task_success_threshold"] = float(exp.task_config.task_success_threshold)
    elif task_type == "close":
        obj = task.articulation_objects[0][0]
        j = int(tc.joint_index)
        jname = obj.joint_names[j]
        meta["close_joint"] = {
            "joint_name": jname,
            "qpos_adr": _qpos_adr(model, jname),
            "range": [float(v) for v in obj.get_joint_range(j)],
        }
        meta["task_success_threshold"] = float(exp.task_config.task_success_threshold)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task-set", required=True, choices=sorted(TASK_LABELS))
    ap.add_argument("--episode-idx", required=True, type=int)
    ap.add_argument("--scene-id", required=True)
    ap.add_argument("--result", type=Path, help="Recorded result.json: reuse its seed and exo_camera_2 spec.")
    ap.add_argument("--seed", type=int, default=0, help="Used when --result is not given.")
    ap.add_argument("--title", required=True)
    ap.add_argument("--scene-label", required=True)
    ap.add_argument("--default-prompt", default=None, help="Defaults to the episode's task description.")
    ap.add_argument("--example-prompt", action="append", default=[])
    ap.add_argument("--recorded-steps", type=int, default=0)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"default_max_steps (default: result.json max_steps, else {DEFAULT_MAX_STEPS}).",
    )
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument(
        "--episode-stub",
        type=Path,
        default=None,
        help="Also write a 1-frame episode dir for export_scene.py.",
    )
    args = ap.parse_args()

    from flux_space.sim.replay import build_episode_task

    seed = args.seed
    exo2_spec = None
    if args.result:
        result = json.loads(args.result.read_text())
        rb = result["scene_rebuild"]
        seed = int(rb.get("seed", result.get("seed", 0)))
        exo2_spec = rb.get("exo_camera_2_spec")
        if not args.recorded_steps:
            args.recorded_steps = int(result.get("steps", 0))
        if args.max_steps is None and result.get("max_steps"):
            args.max_steps = int(result["max_steps"])
    max_steps = args.max_steps or DEFAULT_MAX_STEPS
    task, _obs0, ep, _ = build_episode_task(
        task_set=args.task_set,
        episode_idx=args.episode_idx,
        seed=seed,
        exo_camera_2_spec=exo2_spec,
        auto_select_exo2=exo2_spec is None,
    )
    selection = getattr(task, "_exo_camera_2_selection", None)
    exo2_spec = getattr(task, "_exo_camera_2_spec", exo2_spec)
    model, data = task.env.current_model, task.env.current_data
    spec = _CAPTURED["spec"]

    scene_dir = args.out_root / "scenes" / args.scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    xml, stats = rewrite_assets(spec.to_xml(), args.out_root)
    (scene_dir / "scene.xml").write_text(xml)

    state = {
        "qpos": np.array(data.qpos, dtype=np.float64),
        "qvel": np.array(data.qvel, dtype=np.float64),
        "ctrl": np.array(data.ctrl, dtype=np.float64),
        "mocap_pos": np.array(data.mocap_pos, dtype=np.float64),
        "mocap_quat": np.array(data.mocap_quat, dtype=np.float64),
    }
    np.savez(scene_dir / "init_state.npz", **state)
    meta = build_meta(task, ep, model, data, args, max_steps)
    (scene_dir / "scene_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Sanity: the exported XML must compile standalone to the same sizes.
    check = mujoco.MjModel.from_xml_path(str(scene_dir / "scene.xml"))
    same = (check.nq, check.nv, check.nu, check.nbody, check.nmesh) == (
        model.nq,
        model.nv,
        model.nu,
        model.nbody,
        model.nmesh,
    )

    if args.episode_stub:
        stub = args.episode_stub
        stub.mkdir(parents=True, exist_ok=True)
        rebuild = {
            "task_set": args.task_set,
            "episode_idx": args.episode_idx,
            "seed": seed,
            "policy_dt_ms": meta["policy_dt_ms"],
            "img_resolution": [640, 360],
            "duplicate_exo1": False,
            "exo_camera_2_spec": exo2_spec,
        }
        (stub / "result.json").write_text(
            json.dumps(
                {
                    "episode_id": args.scene_id,
                    "scene": meta["scene"],
                    "task_set": args.task_set,
                    "prompt": meta["default_prompt"],
                    "seed": seed,
                    "steps": 1,
                    "duration_s": 0.0,
                    "scene_rebuild": rebuild,
                },
                indent=2,
            )
        )
        np.savez(
            stub / "trajectory.npz",
            time=np.zeros(1),
            qpos=state["qpos"][None],
            qvel=state["qvel"][None],
            mocap_pos=state["mocap_pos"][None],
            mocap_quat=state["mocap_quat"][None],
        )

    report = {
        "scene_id": args.scene_id,
        "scene": meta["scene"],
        "task_type": meta["task_type"],
        "nq": model.nq,
        "standalone_compile_matches": bool(same),
        "asset_refs": stats["files"],
        "new_assets": stats["new"],
        "new_asset_mb": round(stats["new_bytes"] / 1e6, 2),
        "exo_camera_2_spec": exo2_spec,
        "exo_camera_2_selection": selection,
    }
    print("EXPORT_REPORT " + json.dumps(report, default=str))
    task.close()
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
