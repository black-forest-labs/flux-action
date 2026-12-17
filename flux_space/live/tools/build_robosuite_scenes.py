"""Build the two robosuite-based workbench scenes for the live Space bundle.

Scenes (pure MuJoCo, our franka_droid robot from the MolmoSpaces bundle):

* ``robosuite_bins``  - two totes (robosuite ``bins_arena.xml`` bins, 0.8x) on a workbench; a soda can,
  a milk carton and a cereal box (robosuite objects) in the blue bin. Task: pick_and_place,
  "put the can in the red bin." (success = the existing pick_and_place check, receptacle = red bin).
* ``robosuite_pegs``  - a table with a square brass peg and a round steel peg and the two
  robosuite nuts (``pegs_arena.xml``, ``square-nut.xml``, ``round-nut.xml``). Task: place_on_peg,
  "put the square nut on the square peg." The nuts and pegs are scaled 1.5x in x/y (nut
  thickness 2 -> 3 cm) so the DROID Robotiq gripper can hold the nut handle; peg height is 12 cm.

Robosuite (MIT, ARISE-Initiative/robosuite v1.5.1) textures and object meshes are copied to
``tools/robosuite_assets/`` (textures downsized to <=512 px) with the licence text.
The arena geometry is re-written here from the robosuite XML (it is normally assembled in Python).

Writes into ``--out-root`` (an unpacked ``scenes_bundle.tar.gz``)::

    scenes/<scene_id>/{scene.xml, init_state.npz, scene_meta.json}
    assets/{meshes,textures}/<sha256[:8]>_<name>   (robot meshes are reused from the bundle)

and, with ``--web-out DIR``, the browser files: ``DIR/<scene_id>/{scene_3d.json, thumb.jpg}``
and ``DIR/<house_key>.glb.gz`` (via flux_space/sim/export_scene.py on a 1-frame stub).

Needs the simulator package ``flux_space/sim`` with its Python 3.11 MolmoSpaces venv and local
assets (see flux_space/sim/README.md). The scenes it builds are published in the Space's
``scenes_bundle.tar.gz`` (``tools/fetch_assets.py``).

Run from the repo root with the simulator venv::

    flux_space/sim/.venv/bin/python flux_space/live/tools/build_robosuite_scenes.py \\
        --out-root flux_space/sim/data/robosuite/bundle --web-out flux_space/sim/data/robosuite/web
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
LIVE_DIR = TOOLS_DIR.parent
REPO_ROOT = LIVE_DIR.parents[1]
RS = TOOLS_DIR / "robosuite_assets"
ROBOT_SOURCE_SCENE = "pick_and_place_ep003"  # any bundle scene: same franka_droid robot + DROID home pose

LINK0_Z = 0.58  # robot base (mocap pedestal) at the world origin; fr3_link0 sits 0.58 m above it
TABLE_Z = LINK0_Z + 0.10  # work surface 10 cm above fr3_link0 (kitchen counters in the bundle: +0.14)
MESH_CONTENT_TYPES = {"obj": "model/obj", "stl": "model/stl", "msh": "model/vnd.mujoco.msh"}

ROBOSUITE_CREDIT = (
    "Arena, peg, nut and object models adapted from robosuite (MIT licence, "
    "github.com/ARISE-Initiative/robosuite v1.5.1)"
)


# ----------------------------------------------------------------------------- arena XML
def _header(model_name: str) -> str:
    t = RS / "textures"
    return f"""
<mujoco model="{model_name}">
  <compiler angle="radian"/>
  <option impratio="10" gravity="0 0 -9.8" integrator="implicitfast" cone="elliptic" jacobian="sparse" noslip_iterations="4">
    <flag energy="enable" multiccd="enable"/>
  </option>
  <size njmax="5000" nconmax="5000"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="16384"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.4 0.4 0.4" specular="0.5 0.5 0.5"/>
    <map znear="0.001"/>
  </visual>
  <asset>
    <texture name="rs_floor_tex" type="2d" file="{t}/light-gray-floor-tile.png"/>
    <material name="rs_floor" reflectance="0.01" shininess="0" specular="0" texrepeat="2 2" texture="rs_floor_tex" texuniform="true"/>
    <texture name="rs_plaster_tex" type="2d" file="{t}/light-gray-plaster.png"/>
    <material name="rs_walls" reflectance="0" shininess="0.1" specular="0.1" texrepeat="3 3" texture="rs_plaster_tex" texuniform="true"/>
    <texture name="rs_steel_brushed_tex" type="cube" file="{t}/steel-brushed.png"/>
    <material name="rs_legs_metal" reflectance="0.8" shininess="0.8" texrepeat="1 1" texture="rs_steel_brushed_tex"/>
    <texture name="rs_light_wood_tex" type="2d" file="{t}/light-wood.png"/>
    <material name="rs_table_wood" reflectance="0" texrepeat="2 2" texture="rs_light_wood_tex" texuniform="true"/>
"""


def _walls() -> str:
    # robosuite plaster walls (visual only), re-laid as a 4 x 4 m room around the robot.
    w = 'type="box" contype="0" conaffinity="0" group="1" material="rs_walls"'
    return f"""
    <geom name="floor" type="plane" size="3 3 0.125" material="rs_floor" condim="3" group="1"/>
    <geom name="wall_back_visual" pos="2.2 0 1.5" size="0.01 2.2 1.5" {w}/>
    <geom name="wall_left_visual" pos="0.35 2.2 1.5" size="1.85 0.01 1.5" {w}/>
    <geom name="wall_right_visual" pos="0.35 -2.2 1.5" size="1.85 0.01 1.5" {w}/>
    <geom name="wall_rear_visual" pos="-1.5 0 1.5" size="0.01 2.2 1.5" {w}/>
    <light name="rs_light" pos="1 1 2.5" dir="-0.2 -0.2 -1" directional="true" castshadow="true" diffuse="0.5 0.5 0.5" specular="0.3 0.3 0.3"/>
"""


def _legs(
    name: str, half_x: float, half_y: float, top_z_local: float, floor_z_local: float, r: float = 0.012
) -> str:
    half_len = (top_z_local - floor_z_local) / 2.0
    zc = (top_z_local + floor_z_local) / 2.0
    out = []
    for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        out.append(
            f'<geom name="{name}_leg{i + 1}_visual" type="cylinder" pos="{sx * half_x:.4f} {sy * half_y:.4f} {zc:.4f}" '
            f'size="{r} {half_len:.4f}" contype="0" conaffinity="0" group="1" material="rs_legs_metal"/>'
        )
    return "\n      ".join(out)


TABLE_HALF = (0.40, 0.60, 0.025)  # workbench half sizes x, y, top thickness; front edge 0.28 m from the robot
TABLE_X0 = 0.28


def _table() -> str:
    tx, ty, tt = TABLE_HALF
    return f"""
    <body name="table" pos="{TABLE_X0 + tx:.4f} 0 {TABLE_Z - tt:.4f}">
      <geom name="table_top" type="box" size="{tx} {ty} {tt}" material="rs_table_wood" friction="1 0.005 0.0001" group="1"/>
      {_legs("table", tx - 0.05, ty - 0.05, -tt, -(TABLE_Z - tt), r=0.025)}
    </body>"""


def _bin_body(name: str, x: float, y: float, material: str) -> str:
    # robosuite bins_arena bin (0.4 x 0.5 m, 10 cm walls) scaled 0.8 in x/y; one geom per part
    # (robosuite pairs an invisible collision box with a visual box; the same geom does both here).
    hx, hy, ft, wt, wh = (
        0.16,
        0.20,
        0.015,
        0.008,
        0.0425,
    )  # half sizes: floor x/y, floor thickness, wall thickness, wall height
    zc = wh  # walls span from the floor bottom to 8.5 cm above the floor top
    g = f'type="box" material="{material}" friction="1 0.005 0.0001" condim="3"'
    return f"""
    <body name="{name}" pos="{x} {y} {TABLE_Z + ft:.4f}">
      <geom name="{name}_floor" size="{hx} {hy} {ft}" {g}/>
      <geom name="{name}_wall_front" pos="{hx + wt:.4f} 0 {zc:.4f}" size="{wt} {hy + 2 * wt:.4f} {wh + ft:.4f}" {g}/>
      <geom name="{name}_wall_back" pos="{-hx - wt:.4f} 0 {zc:.4f}" size="{wt} {hy + 2 * wt:.4f} {wh + ft:.4f}" {g}/>
      <geom name="{name}_wall_left" pos="0 {hy + wt:.4f} {zc:.4f}" size="{hx} {wt} {wh + ft:.4f}" {g}/>
      <geom name="{name}_wall_right" pos="0 {-hy - wt:.4f} {zc:.4f}" size="{hx} {wt} {wh + ft:.4f}" {g}/>
    </body>"""


BIN_FLOOR_Z = TABLE_Z + 0.03  # bins stand on the table; their 3 cm floor top


def bins_xml() -> str:
    t, m = RS / "textures", RS / "meshes"
    can_scale = 1.3  # robosuite can is 5 x 8 cm; 1.3x gives a real soda can (6.5 x 10.4 cm)
    obj = 'condim="4" friction="1 0.01 0.001" group="1"'
    return (
        _header("robosuite_bins")
        + f"""
    <material name="bin_blue" rgba="0.16 0.33 0.68 1" reflectance="0.05" shininess="0.3" specular="0.3"/>
    <material name="bin_red" rgba="0.78 0.14 0.11 1" reflectance="0.05" shininess="0.3" specular="0.3"/>
    <mesh name="can_mesh" file="{m}/can.msh" scale="{can_scale} {can_scale} {can_scale}"/>
    <texture name="tex-can" type="2d" file="{t}/soda.png"/>
    <material name="coke" reflectance="0.7" texrepeat="5 5" texture="tex-can" texuniform="true"/>
    <mesh name="milk_mesh" file="{m}/milk.msh" scale="0.9 0.9 0.9"/>
    <texture name="tex-ceramic" type="2d" file="{t}/ceramic.png"/>
    <material name="ceramic" reflectance="0.5" texrepeat="1 1" texture="tex-ceramic" texuniform="true"/>
    <mesh name="cereal_mesh" file="{m}/cereal.msh"/>
    <texture name="tex-cereal" type="2d" file="{t}/cereal.png"/>
    <material name="cereal" reflectance="0.5" texrepeat="1 1" texture="tex-cereal" texuniform="false"/>
  </asset>
  <worldbody>
{_walls()}
{_table()}
    {_bin_body("blue_bin", 0.58, 0.21, "bin_blue")}
    {_bin_body("red_bin", 0.58, -0.21, "bin_red")}
    <body name="can" pos="0.51 0.15 {BIN_FLOOR_Z + 0.06:.4f}">
      <freejoint name="can_joint"/>
      <geom name="can_geom" type="mesh" mesh="can_mesh" material="coke" density="350" {obj}/>
    </body>
    <body name="milk_carton" pos="0.52 0.31 {BIN_FLOOR_Z + 0.08:.4f}">
      <freejoint name="milk_carton_joint"/>
      <geom name="milk_carton_geom" type="mesh" mesh="milk_mesh" material="ceramic" density="650" {obj}/>
    </body>
    <body name="cereal_box" pos="0.665 0.17 {BIN_FLOOR_Z + 0.025:.4f}" quat="0.5 0.5 0.5 0.5">
      <freejoint name="cereal_box_joint"/>
      <geom name="cereal_box_geom" type="mesh" mesh="cereal_mesh" material="cereal" density="270" {obj}/>
    </body>
  </worldbody>
</mujoco>
"""
    )


def _nut_geoms(prefix: str, kind: str, material: str, s: float = 1.5, zs: float = 1.5) -> str:
    """robosuite square-nut.xml / round-nut.xml box geoms scaled ``s`` in x/y and ``zs`` in z."""
    if kind == "square":
        parts = [
            ((-0.03325, 0, 0), (0.0105, 0.04375, 0.01), 0.0),
            ((0.0, 0.03325, 0), (0.03125, 0.0105, 0.01), 0.0),
            ((0.0, -0.03325, 0), (0.03125, 0.0105, 0.01), 0.0),
            ((0.03325, 0, 0), (0.0105, 0.04375, 0.01), 0.0),
            ((0.054, 0, 0), (0.02525, 0.015875, 0.01), 0.0),  # handle
        ]
    else:
        a = 0.785398
        parts = [
            ((-0.04245, 0, 0), (0.01125, 0.0225, 0.01), 0.0),
            ((0.04245, 0, 0), (0.01125, 0.0225, 0.01), 0.0),
            ((0, -0.04245, 0), (0.0225, 0.01125, 0.01), 0.0),
            ((0, 0.04245, 0), (0.0225, 0.01125, 0.01), 0.0),
            ((-0.03, -0.03, 0), (0.01125, 0.0225, 0.01), a),
            ((0.03, 0.03, 0), (0.01125, 0.0225, 0.01), a),
            ((0.03, -0.03, 0), (0.0225, 0.01125, 0.01), a),
            ((-0.03, 0.03, 0), (0.0225, 0.01125, 0.01), a),
            ((0.06, 0, 0), (0.02525, 0.015875, 0.01), 0.0),  # handle
        ]
    out = []
    for i, (p, sz, ang) in enumerate(parts):
        q = f'quat="{math.cos(ang / 2):.6f} 0 0 {math.sin(ang / 2):.6f}" ' if ang else ""
        out.append(
            f'<geom name="{prefix}_g{i}" type="box" pos="{p[0] * s:.5f} {p[1] * s:.5f} {p[2] * zs:.5f}" {q}'
            f'size="{sz[0] * s:.5f} {sz[1] * s:.5f} {sz[2] * zs:.5f}" material="{material}" density="300" '
            f'condim="4" friction="0.95 0.01 0.001" group="1"/>'
        )
    return "\n      ".join(out)


PEG_SCALE = 1.5
PEG_HEIGHT = 0.12
PEGS = {  # name: (x, y, kind)
    "square_peg": (0.66, 0.13, "square"),
    "round_peg": (0.66, -0.13, "round"),
}
NUTS = {  # name: (x, y, yaw) of the ring centre; yaw pi -> handle points at the robot
    "square_nut": (0.50, -0.03, math.pi),
    "round_nut": (0.47, -0.27, math.pi),
}


def pegs_xml() -> str:
    t = RS / "textures"
    pegs = []
    for name, (x, y, kind) in PEGS.items():
        mat = "bmetal" if kind == "square" else "smetal"
        if kind == "square":
            g = f'type="box" size="{0.016 * PEG_SCALE:.4f} {0.016 * PEG_SCALE:.4f} {PEG_HEIGHT / 2}"'
        else:
            g = f'type="cylinder" size="{0.02 * PEG_SCALE:.4f} {PEG_HEIGHT / 2}"'
        pegs.append(
            f'<body name="{name}" pos="{x} {y} {TABLE_Z + PEG_HEIGHT / 2:.4f}">\n'
            f'      <geom name="{name}_geom" {g} material="{mat}" friction="1 0.005 0.0001" group="1"/>\n    </body>'
        )
    nuts = []
    for name, (x, y, yaw) in NUTS.items():
        kind = "square" if name.startswith("square") else "round"
        mat = "bmetal" if kind == "square" else "smetal"
        nuts.append(
            f'<body name="{name}" pos="{x} {y} {TABLE_Z + 0.0155:.4f}" quat="{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}">\n'
            f'      <freejoint name="{name}_joint"/>\n      {_nut_geoms(name, kind, mat)}\n    </body>'
        )
    return (
        _header("robosuite_pegs")
        + f"""
    <texture name="steel-metal" type="cube" file="{t}/steel-scratched.png"/>
    <texture name="brass-metal" type="cube" file="{t}/brass-ambra.png"/>
    <material name="smetal" reflectance="0.6" shininess="1" specular="1" texrepeat="1 1" texture="steel-metal" texuniform="true"/>
    <material name="bmetal" reflectance="0.6" shininess="1" specular="1" texrepeat="1 1" texture="brass-metal" texuniform="true"/>
  </asset>
  <worldbody>
{_walls()}
{_table()}
    {chr(10).join("    " + p for p in pegs)}
    {chr(10).join("    " + n for n in nuts)}
  </worldbody>
</mujoco>
"""
    )


# ----------------------------------------------------------------------------- scene specs
SCENES = {
    "robosuite_bins": {
        "xml": bins_xml,
        "task_type": "pick_and_place",
        "task_label": "Pick & Place",
        "title": "Can to red bin",
        "scene_label": "Workbench with sorting bins",
        "house_key": "robosuite_bins",
        "default_prompt": "put the can in the red bin.",
        "example_prompts": [
            "put the can in the red bin.",
            "pick up the can",
            "move the milk carton to the red bin",
            "put the cereal box in the red bin",
        ],
        "pickup_obj_name": "can",
        "place_receptacle_name": "red_bin",
        "free_bodies": ["can", "milk_carton", "cereal_box"],
    },
    "robosuite_pegs": {
        "xml": pegs_xml,
        "task_type": "place_on_peg",
        "task_label": "Nut on peg",
        "title": "Square nut on peg",
        "scene_label": "Workbench with pegs",
        "house_key": "robosuite_pegs",
        "default_prompt": "put the square nut on the square peg.",
        "example_prompts": [
            "put the square nut on the square peg.",
            "put the round nut on the round peg",
            "pick up the square nut",
        ],
        "nut_obj_name": "square_nut",
        "peg_body_name": "square_peg",
        "free_bodies": ["square_nut", "round_nut"],
    },
}


# ----------------------------------------------------------------------------- build
def _absolutize_files(spec: mujoco.MjSpec, scene_dir: Path) -> None:
    base = scene_dir / (spec.meshdir or "")
    for m in spec.meshes:
        if m.file and not os.path.isabs(m.file):
            m.file = str((base / m.file).resolve())
    tbase = scene_dir / (spec.texturedir or "")
    for t in spec.textures:
        if t.file and not os.path.isabs(t.file):
            t.file = str((tbase / t.file).resolve())
    spec.meshdir = ""
    spec.texturedir = ""


def _prune_assets(spec: mujoco.MjSpec) -> None:
    """Drop meshes/materials/textures copied in by attach() that no geom uses."""
    used_mesh = {g.meshname for g in spec.geoms if g.meshname}
    used_mat = {g.material for g in spec.geoms if g.material} | {s.material for s in spec.sites if s.material}
    for m in list(spec.meshes):
        if m.name not in used_mesh:
            spec.delete(m)
    for m in list(spec.materials):
        if m.name not in used_mat:
            spec.delete(m)
    used_tex = {t for m in spec.materials for t in m.textures if t}
    for t in list(spec.textures):
        if t.name not in used_tex and t.type != mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            spec.delete(t)


def build_model(scene_id: str, bundle_root: Path) -> tuple[mujoco.MjSpec, mujoco.MjModel]:
    cfg = SCENES[scene_id]
    spec = mujoco.MjSpec.from_string(cfg["xml"]())
    src_dir = bundle_root / "scenes" / ROBOT_SOURCE_SCENE
    src = mujoco.MjSpec.from_file(str(src_dir / "scene.xml"))
    _absolutize_files(src, src_dir)
    frame = spec.worldbody.add_frame()
    frame.attach_body(src.body("robot_0/base"), "", "")
    _prune_assets(spec)
    return spec, spec.compile()


def _copy_robot_state(model: mujoco.MjModel, data: mujoco.MjData, bundle_root: Path) -> None:
    src_dir = bundle_root / "scenes" / ROBOT_SOURCE_SCENE
    sm = mujoco.MjModel.from_xml_path(str(src_dir / "scene.xml"))
    st = np.load(src_dir / "init_state.npz")
    for j in range(sm.njnt):
        name = sm.joint(j).name
        if not name.startswith("robot_0/"):
            continue
        a_src, a_dst = int(sm.jnt_qposadr[j]), int(model.jnt_qposadr[model.joint(name).id])
        data.qpos[a_dst] = st["qpos"][a_src]
    for i in range(sm.nu):
        data.ctrl[model.actuator(sm.actuator(i).name).id] = st["ctrl"][i]
    data.mocap_pos[0] = [0.0, 0.0, 0.0]
    data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]


def settle(model: mujoco.MjModel, data: mujoco.MjData, free_bodies: list[str], seconds: float = 2.0) -> dict:
    """Let the objects drop/settle with the arm holding its home pose; report the motion."""
    start = {b: data.xpos[model.body(b).id].copy() for b in free_bodies}
    mujoco.mj_step(model, data, nstep=int(seconds / model.opt.timestep))
    moved = {b: round(float(np.linalg.norm(data.xpos[model.body(b).id] - start[b])), 4) for b in free_bodies}
    # A further 1 s must leave everything still.
    before = {b: data.xpos[model.body(b).id].copy() for b in free_bodies}
    mujoco.mj_step(model, data, nstep=int(1.0 / model.opt.timestep))
    drift = {b: round(float(np.linalg.norm(data.xpos[model.body(b).id] - before[b])), 6) for b in free_bodies}
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    return {"settle_move_m": moved, "drift_after_1s_m": drift}


MODEL_FIELDS_TO_MATCH = (
    "geom_size",
    "geom_friction",
    "geom_contype",
    "geom_conaffinity",
    "geom_group",
    "geom_solref",
    "geom_solimp",
    "geom_condim",
    "body_mass",
    "body_inertia",
    "jnt_range",
    "dof_damping",
    "dof_armature",
    "dof_frictionloss",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_ctrlrange",
    "actuator_forcerange",
    "eq_data",
    "tendon_range",
)


def _name_attached_default(xml: str) -> str:
    """attach() leaves the robot's copied root default class unnamed, which MJCF rejects; name it."""
    top = xml.find("<default>")
    nxt = xml.find("<default>", top + len("<default>"))
    if top < 0 or nxt < 0:
        return xml
    return xml[:nxt] + '<default class="robot_src">' + xml[nxt + len("<default>") :]


def rewrite_assets(xml: str, out_root: Path) -> tuple[str, dict]:
    """Absolute file= paths -> content-addressed ../../assets/<kind>/<sha8>_<name> (shared, dedup)."""
    stats = {"files": 0, "new": 0, "new_bytes": 0}

    def _sub(m: re.Match) -> str:
        tag, pre, path = m.group(1), m.group(2), m.group(3)
        src = Path(path)
        blob = src.read_bytes()
        kind = "textures" if tag in ("texture", "hfield") else "meshes"
        sha8 = hashlib.sha256(blob).hexdigest()[:8]
        clean = re.sub(r"[^A-Za-z0-9._-]", "_", src.name)
        name = (
            clean if clean.startswith(sha8 + "_") else f"{sha8}_{clean}"
        )  # bundle assets are already addressed
        dst = out_root / "assets" / kind / name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            stats["new"] += 1
            stats["new_bytes"] += len(blob)
        stats["files"] += 1
        if tag == "mesh" and "content_type=" not in pre:
            ext = src.suffix.lower().lstrip(".")
            pre = f'{pre} content_type="{MESH_CONTENT_TYPES.get(ext, "model/" + ext)}" '
        return f'<{tag}{pre}file="../../assets/{kind}/{name}"'

    out = re.sub(r'<(\w+)(\s[^>]*?)file="([^"]*)"', _sub, xml)

    # MjSpec.to_xml() pads skybox gridlayout to 12 chars; the compiler wants rows*cols (as export_bundle.py).
    def _grid(m: re.Match) -> str:
        r, c = int(m.group(1)), int(m.group(2))
        return f'gridsize="{r} {c}" gridlayout="{m.group(3)[: r * c]}"'

    out = re.sub(r'gridsize="(\d+) (\d+)" gridlayout="([^"]*)"', _grid, out)
    return out, stats


def build_meta(scene_id: str, model: mujoco.MjModel, data: mujoco.MjData, bundle_root: Path) -> dict:
    cfg = SCENES[scene_id]
    src_meta = json.loads((bundle_root / "scenes" / ROBOT_SOURCE_SCENE / "scene_meta.json").read_text())
    arm = src_meta["arm_joint_names"]
    meta = {
        "scene_id": scene_id,
        "episode_id": scene_id,
        "task_type": cfg["task_type"],
        "task_label": cfg["task_label"],
        "title": cfg["title"],
        "scene": f"robosuite/{scene_id}",
        "scene_label": cfg["scene_label"],
        "default_prompt": cfg["default_prompt"],
        "example_prompts": cfg["example_prompts"],
        "recorded_steps": 0,
        "outside_training_data": True,
        "credits": ROBOSUITE_CREDIT,
    }
    for k in (
        "policy_dt_ms",
        "sim_timestep",
        "n_ctrl_steps_per_policy",
        "n_sim_steps_per_ctrl",
        "default_max_steps",
    ):
        meta[k] = src_meta[k]
    meta.update(
        {
            "arm_joint_names": arm,
            "arm_qpos_adr": [int(model.jnt_qposadr[model.joint(j).id]) for j in arm],
            "gripper_joint_name": src_meta["gripper_joint_name"],
            "gripper_qpos_adr": int(model.jnt_qposadr[model.joint(src_meta["gripper_joint_name"]).id]),
            "actuator_names": [model.actuator(i).name for i in range(model.nu)],
            "robot_root_body_name": "robot_0/base",
            "cameras": src_meta["cameras"],  # DROID rig: wrist + exo_camera_1/2 (default symmetric pair)
        }
    )
    if cfg["task_type"] == "pick_and_place":
        rid = model.body(cfg["place_receptacle_name"]).id
        meta.update(
            {
                "pickup_obj_name": cfg["pickup_obj_name"],
                "place_receptacle_name": cfg["place_receptacle_name"],
                "place_receptacle_start_pose": [
                    float(v) for v in np.concatenate([data.xpos[rid], data.xquat[rid]])
                ],
            }
        )
        for k in (
            "receptacle_supported_weight_frac",
            "carry_forward_rel_pos_threshold",
            "carry_forward_rel_rot_threshold",
            "max_place_receptacle_pos_displacement",
            "max_place_receptacle_rot_displacement",
        ):
            meta[k] = src_meta[k]
    elif cfg["task_type"] == "place_on_peg":
        px, py, _ = PEGS[cfg["peg_body_name"]]
        meta.update(
            {
                "nut_obj_name": cfg["nut_obj_name"],
                "peg_body_name": cfg["peg_body_name"],
                "peg_xy": [px, py],
                "table_top_z": TABLE_Z,
                # Nut ring centre within 2 cm of the peg axis (the peg is then through the hole),
                # ring centre at most 5 cm above the table (resting low: peg is 12 cm tall,
                # a nut lying on the table sits at 1.5 cm), not touched by the robot.
                "peg_xy_tolerance_m": 0.02,
                "peg_max_rest_height_m": 0.05,
                "peg_max_tilt_rad": 0.35,
            }
        )
    return meta


def write_scene(scene_id: str, out_root: Path) -> dict:
    cfg = SCENES[scene_id]
    spec, model = build_model(scene_id, out_root)
    data = mujoco.MjData(model)
    _copy_robot_state(model, data, out_root)
    mujoco.mj_forward(model, data)
    settle_report = settle(model, data, cfg["free_bodies"])
    # Re-pin the robot to its exact home pose after settling (objects keep their rest poses).
    _copy_robot_state(model, data, out_root)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    scene_dir = out_root / "scenes" / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    xml, stats = rewrite_assets(_name_attached_default(spec.to_xml()), out_root)
    (scene_dir / "scene.xml").write_text(xml)
    np.savez(
        scene_dir / "init_state.npz",
        qpos=np.array(data.qpos, dtype=np.float64),
        qvel=np.array(data.qvel, dtype=np.float64),
        ctrl=np.array(data.ctrl, dtype=np.float64),
        mocap_pos=np.array(data.mocap_pos, dtype=np.float64),
        mocap_quat=np.array(data.mocap_quat, dtype=np.float64),
    )
    meta = build_meta(scene_id, model, data, out_root)
    (scene_dir / "scene_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    check = mujoco.MjModel.from_xml_path(str(scene_dir / "scene.xml"))
    same = (check.nq, check.nv, check.nu, check.nbody, check.nmesh) == (
        model.nq,
        model.nv,
        model.nu,
        model.nbody,
        model.nmesh,
    )
    for field in MODEL_FIELDS_TO_MATCH:  # the written XML must compile to the same physics
        same = same and np.allclose(getattr(check, field), getattr(model, field))
    masses = {b: round(float(model.body_subtreemass[model.body(b).id]), 3) for b in cfg["free_bodies"]}
    rest = {b: [round(float(v), 4) for v in data.xpos[model.body(b).id]] for b in cfg["free_bodies"]}
    return {
        "scene_id": scene_id,
        "nq": model.nq,
        "nbody": model.nbody,
        "nmesh": model.nmesh,
        "ntex": model.ntex,
        "standalone_compile_matches": bool(same),
        "asset_refs": stats["files"],
        "new_assets": stats["new"],
        "new_asset_mb": round(stats["new_bytes"] / 1e6, 2),
        "masses_kg": masses,
        "rest_pos": rest,
        **settle_report,
    }


# ----------------------------------------------------------------------------- web view
def export_web(scene_id: str, out_root: Path, web_out: Path, work: Path) -> dict:
    """GLB + scene_3d.json + thumb.jpg via flux_space/sim/export_scene.py on a 1-frame stub."""
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, os.environ.get("ROBOSUITE_SCENES_SIM_DIR", str(LIVE_DIR)))  # staged sim.py, if any
    import cv2
    from sim import StandaloneKitchenSim

    import flux_space.sim.replay as replay
    from flux_space.sim import export_scene as ex

    cfg = SCENES[scene_id]
    scene_dir = out_root / "scenes" / scene_id
    meta = json.loads((scene_dir / "scene_meta.json").read_text())
    st = np.load(scene_dir / "init_state.npz")
    ep_dir = work / "episodes" / scene_id
    ep_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "episode_id": scene_id,
        "scene": cfg["house_key"],
        "prompt": meta["default_prompt"],
        "steps": 1,
        "duration_s": 0.0,
    }
    traj = {
        "time": np.zeros(1),
        "qpos": st["qpos"][None],
        "qvel": st["qvel"][None],
        "mocap_pos": st["mocap_pos"][None],
        "mocap_quat": st["mocap_quat"][None],
    }
    task_dict = {"task_type": meta["task_type"]}
    if meta["task_type"] == "pick_and_place":
        task_dict.update(
            pickup_obj_name=meta["pickup_obj_name"], place_receptacle_name=meta["place_receptacle_name"]
        )
    else:  # frame the nut (as "pickup") and the peg (as "receptacle")
        task_dict.update(pickup_obj_name=meta["nut_obj_name"], place_receptacle_name=meta["peg_body_name"])

    def _load(_ep):
        model = mujoco.MjModel.from_xml_path(str(scene_dir / "scene.xml"))
        data = mujoco.MjData(model)
        ctx = {
            "trajectory": traj,
            "result": result,
            "episode_spec": SimpleNamespace(task=task_dict),
            "task": SimpleNamespace(close=lambda: None),
        }
        return model, data, ctx

    replay.load_episode_model = _load
    rep = ex.export_episode_scene(
        ep_dir, work / "export", scenes_dir=work / "export_scenes", verify=True, copy_media=False
    )

    # house GLB name in the export is <slug(scene)>_<cull tag>; the live Space flattens it to <house_key>.glb.gz.
    glb_src = Path(rep["house_glb_path"])
    web_out.mkdir(parents=True, exist_ok=True)
    glb_dst = web_out / f"{cfg['house_key']}.glb.gz"
    shutil.copyfile(glb_src, glb_dst)
    exported = json.loads(Path(rep["scene_3d_path"]).read_text())
    s3d = {
        "scene_id": scene_id,
        "house_key": cfg["house_key"],
        "scene_label": cfg["scene_label"],
        "glb_url": f"scenes/{cfg['house_key']}.glb.gz",
        "fps": round(1000.0 / float(meta["policy_dt_ms"]), 3),
        "policy_dt_ms": float(meta["policy_dt_ms"]),
        "init_body_names": exported["init_body_names"],
        "initial_camera": exported["initial_camera"],
    }
    (web_out / scene_id).mkdir(parents=True, exist_ok=True)
    (web_out / scene_id / "scene_3d.json").write_text(json.dumps(s3d, indent=2) + "\n")

    sim = StandaloneKitchenSim(scene_id=scene_id, scene_dir=scene_dir)
    img = sim.render_camera("exo_camera_1")
    sim.close_renderer()
    thumb = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
    cv2.imwrite(
        str(web_out / scene_id / "thumb.jpg"),
        cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )
    return {
        "scene_id": scene_id,
        "glb_mb": round(glb_dst.stat().st_size / 1e6, 2),
        "n_init_bodies": len(s3d["init_body_names"]),
        "initial_camera_check": s3d["initial_camera"].get("check"),
        "verify": (exported.get("verification") or {}).get("ok", exported.get("verification")),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-root", required=True, type=Path, help="Unpacked scenes_bundle.tar.gz directory.")
    ap.add_argument("--scenes", nargs="+", default=list(SCENES), choices=list(SCENES))
    ap.add_argument("--web-out", type=Path, default=None, help="Also write scene_3d.json/thumb.jpg/GLB here.")
    ap.add_argument(
        "--work", type=Path, default=None, help="Scratch dir for the GLB export (default: <web-out>/_work)."
    )
    args = ap.parse_args()
    for sid in args.scenes:
        print("BUILD_REPORT " + json.dumps(write_scene(sid, args.out_root)))
        if args.web_out:
            work = args.work or (args.web_out / "_work")
            print("WEB_REPORT " + json.dumps(export_web(sid, args.out_root, args.web_out, work), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
