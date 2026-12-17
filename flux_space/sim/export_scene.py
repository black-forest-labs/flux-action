"""Export a recorded MolmoSpaces MuJoCo episode to a compact web 3D scene.

Produces:
  1. Shared compressed house geometry (``<scenes_dir>/<house_key>/scene.glb.gz``):
     - Drops collision-only geoms (MuJoCo groups >= 3) and ceiling slabs.
     - Drops distant visual geoms outside ``--cull-radius`` meters of the workspace.
     - Merges all static world-fixed geoms by material into single draw calls.
     - Keeps robot links, gripper linkage, and movable objects as named glTF nodes
       with instanced shared meshes so multiple episodes in the same house reuse
       the same ``scene.glb.gz``.
     - Resizes and JPEG-compresses textures, and gzip-compresses the GLB.
  2. Small per-episode pose track (``<out>/<episode_id>/poses.bin.gz`` +
     ``scene_3d.json``):
     - Frame-0 initial poses for all dynamic/movable bodies in the kept region.
     - Full per-frame ``(pos, quat)`` tracks ONLY for bodies that move (plus all
       robot arm and gripper linkage bodies).
  3. Numerical verification against MuJoCo across sampled frames covering the
     robot arm, gripper linkage, and movable objects.

Usage (from the repo root, with the simulator venv, see flux_space/sim/README.md):

    python -m flux_space.sim.export_scene \\
        --episode flux_space/sim/data/outputs/flux_40/pick_and_place_ep003 \\
        --output flux_space/sim/data/web_export
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import shutil
import struct
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

POSES_MAGIC = b"FLXP"
POSES_VERSION = 1
GLB_MAGIC = 0x46546C67  # "glTF"
GLB_VERSION = 2
GLB_CHUNK_JSON = 0x4E4F534A  # "JSON"
GLB_CHUNK_BIN = 0x004E4942  # "BIN\0"

# -90 deg rotation around X axis: maps MuJoCo Z-up (x, y, z) -> glTF/Three.js Y-up (x, z, -y).
MUJOCO_TO_GLTF_QUAT_XYZW = (-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))


def mujoco_to_three_vec(v: np.ndarray | list[float] | tuple[float, float, float]) -> list[float]:
    return [float(v[0]), float(v[2]), float(-v[1])]


def _srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _quat_wxyz_to_xyzw(q: np.ndarray) -> list[float]:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 0.0:
        q = q / n
    else:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, np.asarray(q, dtype=np.float64))
    return mat.reshape(3, 3)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug if slug.strip(".") else "scene"  # never "", "." or ".."


_EPISODE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def validate_episode_id(episode_id: Any) -> str:
    """Return ``episode_id`` if it is safe as one output folder name, else raise ``ValueError``.

    Episode ids come from downloaded ``result.json`` files, so they are checked before they are
    used in any output path: letters, digits, ``.``, ``_`` and ``-`` only, starting with a letter
    or digit (so never ``..`` or an absolute path), at most 128 characters.
    """
    if not isinstance(episode_id, str) or not _EPISODE_ID_RE.fullmatch(episode_id):
        raise ValueError(f"unsafe episode_id {episode_id!r}: expected [A-Za-z0-9][A-Za-z0-9._-]{{0,127}}")
    return episode_id


def safe_child_dir(root: Path, episode_id: Any) -> Path:
    """``root / episode_id`` for a validated id, checked to stay directly inside ``root``."""
    root = root.resolve()
    child = root / validate_episode_id(episode_id)
    if child.resolve().parent != root:
        raise ValueError(f"episode folder {child} escapes {root}")
    return child


def house_key_for(scene_name: str, cull_radius: float) -> str:
    """Shared house key (scene + culling radius) so episodes in the same house share one GLB."""
    cull_tag = f"r{cull_radius:.1f}m" if cull_radius > 0 else "full"
    return f"{_slugify(scene_name)}_{_slugify(cull_tag)}"


def _body_name(model: mujoco.MjModel, body_id: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    return name if name else f"body_{body_id}"


def _body_is_dynamic(model: mujoco.MjModel, body_id: int) -> bool:
    """Return True if ``body_id`` or any ancestor has a joint or is a mocap body."""
    cur = int(body_id)
    while cur > 0:
        if int(model.body_jntnum[cur]) > 0 or int(model.body_mocapid[cur]) >= 0:
            return True
        cur = int(model.body_parentid[cur])
    return False


def _make_box_mesh(size: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate an exact 24-vertex, 12-triangle box with outward normals and UVs."""
    hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
    faces_spec = [
        # (normal, v0, v1, v2, v3) in CCW order when viewed from outside
        ((1, 0, 0), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)),
        ((-1, 0, 0), (-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)),
        ((0, 1, 0), (hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)),
        ((0, -1, 0), (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)),
        ((0, 0, 1), (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)),
        ((0, 0, -1), (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)),
    ]
    positions = []
    normals = []
    uvs = []
    indices = []
    for fi, (n, p0, p1, p2, p3) in enumerate(faces_spec):
        base = fi * 4
        positions.extend([p0, p1, p2, p3])
        normals.extend([n, n, n, n])
        uvs.extend([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(indices, dtype=np.uint32),
    )


def _make_sphere_mesh(
    radius: float, segs_u: int = 16, segs_v: int = 12
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos, norm, uv, idx = [], [], [], []
    for iv in range(segs_v + 1):
        v = iv / segs_v
        theta = v * math.pi
        st, ct = math.sin(theta), math.cos(theta)
        for iu in range(segs_u + 1):
            u = iu / segs_u
            phi = u * 2.0 * math.pi
            nx, ny, nz = st * math.cos(phi), st * math.sin(phi), ct
            pos.append((radius * nx, radius * ny, radius * nz))
            norm.append((nx, ny, nz))
            uv.append((u, v))
    stride = segs_u + 1
    for iv in range(segs_v):
        for iu in range(segs_u):
            a = iv * stride + iu
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(norm, dtype=np.float32),
        np.asarray(uv, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _make_cylinder_mesh(
    radius: float, half_len: float, segs: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos, norm, uv, idx = [], [], [], []
    # Side wall
    for i in range(segs + 1):
        u = i / segs
        ang = u * 2.0 * math.pi
        ca, sa = math.cos(ang), math.sin(ang)
        pos.append((radius * ca, radius * sa, -half_len))
        norm.append((ca, sa, 0.0))
        uv.append((u, 1.0))
        pos.append((radius * ca, radius * sa, half_len))
        norm.append((ca, sa, 0.0))
        uv.append((u, 0.0))
    for i in range(segs):
        a = 2 * i
        idx.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3])
    # Caps
    for sign in (1.0, -1.0):
        center_idx = len(pos)
        pos.append((0.0, 0.0, sign * half_len))
        norm.append((0.0, 0.0, sign))
        uv.append((0.5, 0.5))
        ring_start = len(pos)
        for i in range(segs + 1):
            ang = (i / segs) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            pos.append((radius * ca, radius * sa, sign * half_len))
            norm.append((0.0, 0.0, sign))
            uv.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
        for i in range(segs):
            if sign > 0:
                idx.extend([center_idx, ring_start + i, ring_start + i + 1])
            else:
                idx.extend([center_idx, ring_start + i + 1, ring_start + i])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(norm, dtype=np.float32),
        np.asarray(uv, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _extract_mujoco_mesh(
    model: mujoco.MjModel,
    mesh_id: int,
    want_uv: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Extract indexed ``(positions, normals, uvs_or_None, indices)`` for MuJoCo mesh ``mesh_id``."""
    v_adr = int(model.mesh_vertadr[mesh_id])
    n_adr = int(model.mesh_normaladr[mesh_id])
    n_num = int(model.mesh_normalnum[mesh_id])
    t_adr = int(model.mesh_texcoordadr[mesh_id])
    t_num = int(model.mesh_texcoordnum[mesh_id])
    f_adr = int(model.mesh_faceadr[mesh_id])
    f_num = int(model.mesh_facenum[mesh_id])

    fv = model.mesh_face[f_adr : f_adr + f_num].reshape(-1).astype(np.int32)
    has_norm = n_num > 0
    fn = model.mesh_facenormal[f_adr : f_adr + f_num].reshape(-1).astype(np.int32) if has_norm else fv
    has_uv = want_uv and t_num > 0
    if has_uv:
        ft = model.mesh_facetexcoord[f_adr : f_adr + f_num].reshape(-1).astype(np.int32)
        if np.any(ft < 0):
            has_uv = False

    if has_uv:
        keys = np.empty(fv.shape[0], dtype=[("v", "<i4"), ("n", "<i4"), ("t", "<i4")])
        keys["v"] = fv
        keys["n"] = fn
        keys["t"] = ft
    elif has_norm:
        keys = np.empty(fv.shape[0], dtype=[("v", "<i4"), ("n", "<i4")])
        keys["v"] = fv
        keys["n"] = fn
    else:
        keys = fv

    uniq, inv = np.unique(keys, return_inverse=True)
    if has_uv or has_norm:
        v_idx = uniq["v"]
        n_idx = uniq["n"]
    else:
        v_idx = uniq
        n_idx = uniq

    positions = np.asarray(model.mesh_vert[v_adr + v_idx], dtype=np.float32)
    if has_norm:
        normals = np.asarray(model.mesh_normal[n_adr + n_idx], dtype=np.float32)
        nlen = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(
            nlen > 1e-8, normals / np.maximum(nlen, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32)
        )
    else:
        normals = np.zeros_like(positions)
        tris = inv.reshape(-1, 3)
        e1 = positions[tris[:, 1]] - positions[tris[:, 0]]
        e2 = positions[tris[:, 2]] - positions[tris[:, 0]]
        fnorm = np.cross(e1, e2)
        np.add.at(normals, tris[:, 0], fnorm)
        np.add.at(normals, tris[:, 1], fnorm)
        np.add.at(normals, tris[:, 2], fnorm)
        nlen = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(
            nlen > 1e-8, normals / np.maximum(nlen, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32)
        )

    uvs: np.ndarray | None = None
    if has_uv:
        t_idx = uniq["t"]
        uvs = np.asarray(model.mesh_texcoord[t_adr + t_idx], dtype=np.float32)

    indices = inv.astype(np.uint32)
    return positions, normals, uvs, indices


def _geom_rgb_texid(model: mujoco.MjModel, matid: int) -> int:
    if matid < 0:
        return -1
    row = model.mat_texid[matid]
    if np.ndim(row) == 0:
        tid = int(row)
    else:
        role_rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        tid = int(row[role_rgb]) if role_rgb < len(row) else -1
    if tid >= 0 and int(model.tex_type[tid]) == int(mujoco.mjtTexture.mjTEXTURE_2D):
        return tid
    return -1


def _encode_texture_jpeg(
    model: mujoco.MjModel,
    tex_id: int,
    *,
    max_dim: int,
    jpeg_quality: int,
) -> tuple[bytes, int, int, int]:
    """Encode MuJoCo 2D texture ``tex_id`` to resized JPEG bytes."""
    adr = int(model.tex_adr[tex_id])
    w = int(model.tex_width[tex_id])
    h = int(model.tex_height[tex_id])
    nc = int(model.tex_nchannel[tex_id])
    raw_bytes = w * h * nc
    arr = model.tex_data[adr : adr + raw_bytes].reshape(h, w, nc)
    if nc == 4:
        img = Image.fromarray(arr).convert("RGB")
    elif nc == 3:
        img = Image.fromarray(arr)
    else:
        img = Image.fromarray(arr[..., 0]).convert("RGB")
    if max_dim > 0 and max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        img = img.resize((nw, nh), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
    return buf.getvalue(), img.width, img.height, raw_bytes


class _GLBBuilder:
    """Minimal, self-contained glTF 2.0 binary (.glb) writer."""

    def __init__(self) -> None:
        self.bin_buf = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []
        self.textures: list[dict[str, Any]] = []
        self.samplers: list[dict[str, Any]] = [
            {
                "magFilter": 9729,  # LINEAR
                "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
                "wrapS": 10497,  # REPEAT
                "wrapT": 10497,  # REPEAT
            }
        ]
        self.materials: list[dict[str, Any]] = []
        self.meshes: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []

    def _pad4(self) -> None:
        rem = len(self.bin_buf) % 4
        if rem:
            self.bin_buf.extend(b"\x00" * (4 - rem))

    def add_buffer_view(self, data: bytes, *, target: int | None = None) -> int:
        self._pad4()
        offset = len(self.bin_buf)
        self.bin_buf.extend(data)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
        }
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def add_accessor_array(
        self,
        arr: np.ndarray,
        *,
        component_type: int,
        acc_type: str,
        target: int | None = None,
        include_minmax: bool = False,
    ) -> int:
        contiguous = np.ascontiguousarray(arr)
        bv_idx = self.add_buffer_view(contiguous.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": component_type,
            "count": int(contiguous.shape[0]),
            "type": acc_type,
        }
        if include_minmax and contiguous.shape[0] > 0:
            acc["min"] = [float(x) for x in contiguous.min(axis=0)]
            acc["max"] = [float(x) for x in contiguous.max(axis=0)]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def add_jpeg_texture(self, jpeg_bytes: bytes, name: str) -> int:
        bv_idx = self.add_buffer_view(jpeg_bytes)
        img_idx = len(self.images)
        self.images.append({"bufferView": bv_idx, "mimeType": "image/jpeg", "name": name})
        tex_idx = len(self.textures)
        self.textures.append({"sampler": 0, "source": img_idx, "name": name})
        return tex_idx

    def add_material(self, mat_dict: dict[str, Any]) -> int:
        idx = len(self.materials)
        self.materials.append(mat_dict)
        return idx

    def add_primitive(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray | None,
        indices: np.ndarray,
        material_idx: int,
    ) -> dict[str, Any]:
        pos_f32 = np.ascontiguousarray(positions, dtype="<f4")
        nrm_f32 = np.ascontiguousarray(normals, dtype="<f4")
        pos_acc = self.add_accessor_array(
            pos_f32, component_type=5126, acc_type="VEC3", target=34962, include_minmax=True
        )
        nrm_acc = self.add_accessor_array(nrm_f32, component_type=5126, acc_type="VEC3", target=34962)
        attrs: dict[str, int] = {"POSITION": pos_acc, "NORMAL": nrm_acc}
        if uvs is not None:
            uv_f32 = np.ascontiguousarray(uvs, dtype="<f4")
            attrs["TEXCOORD_0"] = self.add_accessor_array(
                uv_f32, component_type=5126, acc_type="VEC2", target=34962
            )

        if int(pos_f32.shape[0]) <= 65535:
            idx_arr = np.ascontiguousarray(indices, dtype="<u2")
            idx_ctype = 5123  # UNSIGNED_SHORT
        else:
            idx_arr = np.ascontiguousarray(indices, dtype="<u4")
            idx_ctype = 5125  # UNSIGNED_INT
        idx_acc = self.add_accessor_array(idx_arr, component_type=idx_ctype, acc_type="SCALAR", target=34963)
        return {
            "attributes": attrs,
            "indices": idx_acc,
            "material": material_idx,
            "mode": 4,  # TRIANGLES
        }

    def add_mesh(self, primitives: list[dict[str, Any]], name: str) -> int:
        idx = len(self.meshes)
        self.meshes.append({"name": name, "primitives": primitives})
        return idx

    def add_node(self, node_dict: dict[str, Any]) -> int:
        idx = len(self.nodes)
        self.nodes.append(node_dict)
        return idx

    def build_glb(self, root_node_indices: list[int], extras: dict[str, Any] | None = None) -> bytes:
        self._pad4()
        gltf: dict[str, Any] = {
            "asset": {
                "version": "2.0",
                "generator": "flux_space/sim/export_scene.py",
            },
            "scene": 0,
            "scenes": [{"name": "mujoco_scene", "nodes": root_node_indices}],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "accessors": self.accessors,
            "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": len(self.bin_buf)}],
        }
        if self.textures:
            gltf["samplers"] = self.samplers
            gltf["images"] = self.images
            gltf["textures"] = self.textures
        if extras:
            gltf["asset"]["extras"] = extras

        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        json_pad = (4 - (len(json_bytes) % 4)) % 4
        json_chunk = json_bytes + (b" " * json_pad)

        bin_chunk = bytes(self.bin_buf)
        total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)

        out = bytearray()
        out.extend(struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_len))
        out.extend(struct.pack("<II", len(json_chunk), GLB_CHUNK_JSON))
        out.extend(json_chunk)
        out.extend(struct.pack("<II", len(bin_chunk), GLB_CHUNK_BIN))
        out.extend(bin_chunk)
        return bytes(out)


def _body_visual_aabb_center(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_id: int,
) -> np.ndarray:
    """Return the center of a body's visual (groups 0, 1, 2) world-space AABB."""
    pts = []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) != body_id or int(model.geom_group[g]) not in (0, 1, 2):
            continue
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[g])
            va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            vw = model.mesh_vert[va : va + vn] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            pts.append(vw)
        else:
            pts.append(data.geom_xpos[g][None, :])
    if not pts:
        return data.xpos[body_id].copy()
    allv = np.concatenate(pts, axis=0)
    return 0.5 * (allv.min(axis=0) + allv.max(axis=0))


def _find_visual_bodies_with_prefix(model: mujoco.MjModel, prefix: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for b in range(1, model.nbody):
        bname = _body_name(model, b)
        if not bname.startswith(prefix):
            continue
        if any(
            int(model.geom_bodyid[g]) == b and int(model.geom_group[g]) in (0, 1, 2)
            for g in range(model.ngeom)
        ):
            out.append((b, bname))
    return out


def _compute_initial_camera(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctx: dict[str, Any],
    traj: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Solve a raycast-verified initial 3D orbit camera framing robot and target object(s).

    Checks exact MuJoCo raycasts against all non-ceiling visual geometry (walls,
    counters, cabinets, appliances) so neither the robot nor the target object /
    receptacle / drawer handle is occluded, and ensures comfortable camera clearance
    plus clean viewport framing across start, mid, and end frames.
    """
    ep_spec = ctx.get("episode_spec")
    task = ep_spec.task if ep_spec is not None and isinstance(ep_spec.task, dict) else {}
    pickup_name = task.get("pickup_obj_name")
    receptacle_name = task.get("place_receptacle_name")
    is_drawer_task = task.get("task_type") in ("open", "close")

    n_frames = int(traj["qpos"].shape[0]) if traj is not None else 1
    sample_frames = sorted({0, n_frames // 2, n_frames - 1}) if traj is not None else [0]

    def _set_frame(k: int) -> None:
        if traj is None:
            return
        data.qpos[:] = traj["qpos"][k]
        if model.nmocap > 0 and traj["mocap_pos"].shape[1] == model.nmocap:
            data.mocap_pos[:] = traj["mocap_pos"][k]
            data.mocap_quat[:] = traj["mocap_quat"][k]
        mujoco.mj_forward(model, data)

    _set_frame(0)
    robot_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_0/fr3_link0")
    robot_pos0 = data.xpos[robot_base_id].copy() if robot_base_id >= 0 else np.zeros(3)

    robot_bodies: list[tuple[int, str]] = []
    for rname in ("robot_0/fr3_link0", "robot_0/fr3_link3", "robot_0/gripper/base"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rname)
        if bid >= 0:
            robot_bodies.append((bid, rname))

    obj_groups: list[tuple[str, str, list[tuple[int, str]]]] = []
    if pickup_name:
        pref = pickup_name.rsplit("_", 2)[0]
        vbs = _find_visual_bodies_with_prefix(model, pref)
        if vbs:
            obj_groups.append(("target", pref, vbs))
    if receptacle_name:
        vbs = _find_visual_bodies_with_prefix(model, receptacle_name)
        if vbs:
            obj_groups.append(("receptacle", receptacle_name, vbs))

    ray_targets: list[tuple[str, str, str, np.ndarray]] = []
    ndc_points: list[tuple[str, str, list[np.ndarray]]] = []

    for bid, bname in robot_bodies:
        pts_k: list[np.ndarray] = []
        for k in sample_frames:
            _set_frame(k)
            pts_k.append(_body_visual_aabb_center(model, data, bid))
        ndc_points.append((bname, "robot", pts_k))
        ray_targets.append((bname, "robot", "robot_0", pts_k[0]))

    obj_centers_f0: list[np.ndarray] = []
    for role, pref, vbs in obj_groups:
        chosen_vbs = vbs
        if is_drawer_task and len(vbs) > 1:
            # For an articulated drawer under a countertop, focus raycast/framing on
            # the front-most visual body (the handle / front face closest to the robot).
            _set_frame(0)
            dists = [
                (float(np.linalg.norm(_body_visual_aabb_center(model, data, bid) - robot_pos0)), bid, bn)
                for bid, bn in vbs
            ]
            dists.sort()
            chosen_vbs = [(dists[0][1], dists[0][2])]

        for bid, bname in chosen_vbs:
            pts_k = []
            for k in sample_frames:
                _set_frame(k)
                pts_k.append(_body_visual_aabb_center(model, data, bid))
            ndc_points.append((bname, role, pts_k))
            ray_targets.append((bname, role, pref, pts_k[0]))
            obj_centers_f0.append(pts_k[0])

    _set_frame(0)

    obj_mean = (
        np.mean(obj_centers_f0, axis=0) if obj_centers_f0 else (robot_pos0 + np.array([0.0, -0.35, 0.25]))
    )
    target_mj = 0.55 * obj_mean + 0.45 * (robot_pos0 + np.array([0.0, 0.0, 0.30]))

    obj_to_robot = robot_pos0[:2] - obj_mean[:2]
    if float(np.linalg.norm(obj_to_robot)) < 1e-4:
        obj_to_robot = np.array([1.0, 0.0], dtype=np.float64)
    else:
        obj_to_robot = obj_to_robot / float(np.linalg.norm(obj_to_robot))
    base_az = math.atan2(float(obj_to_robot[1]), float(obj_to_robot[0]))

    exo1_dir2: np.ndarray | None = None
    try:
        cm = ctx["task"].env.camera_manager
        exo1 = cm.registry.cameras.get("exo_camera_1")
        if exo1 is not None and hasattr(exo1, "pos"):
            v = np.asarray(exo1.pos[:2], dtype=np.float64) - target_mj[:2]
            if float(np.linalg.norm(v)) > 1e-4:
                exo1_dir2 = v / float(np.linalg.norm(v))
    except Exception:
        pass

    # Exclude ceiling geoms from occlusion raycasts because ceilings are dropped in the GLB
    saved_groups = model.geom_group.copy()
    for g in range(model.ngeom):
        bname = _body_name(model, int(model.geom_bodyid[g]))
        if bname.lower().startswith(("ceiling_", "ceil_")):
            model.geom_group[g] = 5

    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    fov = 52.0
    tan_y = math.tan(math.radians(fov) * 0.5)
    tan_x = tan_y * (16.0 / 9.0)

    clear_dirs = [
        np.asarray(d, dtype=np.float64) / float(np.linalg.norm(d))
        for d in (
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
            (1, 1, 0),
            (1, -1, 0),
            (-1, 1, 0),
            (-1, -1, 0),
            (1, 0, 0.5),
            (-1, 0, 0.5),
            (0, 1, 0.5),
            (0, -1, 0.5),
        )
    ]

    best: tuple[float, np.ndarray, dict[str, Any]] | None = None
    search_passes = [
        (
            "raycast_solver",
            (16, 22, 28, 34, 40) if is_drawer_task else (24, 30, 36, 42),
            (1.25, 1.45, 1.65, 1.85),
            [a for a in range(-115, 120, 10) if abs(a) >= 28],
            0.40,
            0.68,
            -0.52,
            0.48,
            52.0,
        ),
        (
            "raycast_solver_tight",
            (12, 18, 24, 30, 36, 44, 52),
            (0.90, 1.05, 1.25, 1.45, 1.65, 1.90, 2.15),
            [a for a in range(-160, 165, 10) if abs(a) >= 12],
            0.18,
            0.84,
            -0.72,
            0.68,
            56.0,
        ),
    ]

    try:
        for (
            pass_name,
            elevs,
            dists,
            rel_az_list,
            min_clr_req,
            max_abs_x_lim,
            min_y_lim,
            max_y_lim,
            pass_fov,
        ) in search_passes:
            tan_y = math.tan(math.radians(pass_fov) * 0.5)
            tan_x = tan_y * (16.0 / 9.0)
            for rel_deg in rel_az_list:
                az = base_az + math.radians(rel_deg)
                for el_deg in elevs:
                    el = math.radians(el_deg)
                    for dist in dists:
                        cand = target_mj + dist * np.array(
                            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
                            dtype=np.float64,
                        )
                        if cand[2] < 0.78 or cand[2] > 2.35:
                            continue

                        occluded = False
                        for _label, _role, pref, pt in ray_targets:
                            v = pt - cand
                            d = float(np.linalg.norm(v))
                            rdir = v / max(d, 1e-9)
                            gid = np.zeros(1, dtype=np.int32)
                            hd = mujoco.mj_ray(model, data, cand, rdir, geomgroup, 1, -1, gid)
                            if hd >= 0 and hd < d - 0.08:
                                hbn = _body_name(model, int(model.geom_bodyid[gid[0]]))
                                if not hbn.startswith(pref):
                                    occluded = True
                                    break
                        if occluded:
                            continue

                        min_clr = 99.0
                        for dv in clear_dirs:
                            gid = np.zeros(1, dtype=np.int32)
                            hd = mujoco.mj_ray(model, data, cand, dv, geomgroup, 1, -1, gid)
                            if hd >= 0 and hd < min_clr:
                                min_clr = float(hd)
                        if min_clr < min_clr_req:
                            continue

                        fwd = target_mj - cand
                        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
                        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
                        right_n = float(np.linalg.norm(right))
                        if right_n < 1e-6:
                            continue
                        right /= right_n
                        up = np.cross(right, fwd)

                        max_abs_x = 0.0
                        min_y = 99.0
                        max_y = -99.0
                        min_z = 99.0
                        rob_x0: float | None = None
                        obj_x0: list[float] = []
                        for label, role, pts_k in ndc_points:
                            for ki, pt in enumerate(pts_k):
                                v = pt - cand
                                z = float(np.dot(v, fwd))
                                if z < 0.25:
                                    min_z = z
                                    break
                                min_z = min(min_z, z)
                                nx = float(np.dot(v, right)) / (z * tan_x)
                                ny = float(np.dot(v, up)) / (z * tan_y)
                                max_abs_x = max(max_abs_x, abs(nx))
                                min_y = min(min_y, ny)
                                max_y = max(max_y, ny)
                                if ki == 0:
                                    if label == "robot_0/fr3_link0":
                                        rob_x0 = nx
                                    elif role in ("target", "receptacle"):
                                        obj_x0.append(nx)
                        if (
                            min_z < 0.35
                            or max_abs_x > max_abs_x_lim
                            or min_y < min_y_lim
                            or max_y > max_y_lim
                        ):
                            continue

                        sep_x = (
                            min(abs(rob_x0 - ox) for ox in obj_x0) if (rob_x0 is not None and obj_x0) else 0.0
                        )
                        el_pref = 24.0 if is_drawer_task else 32.0
                        exo_bonus = 0.0
                        if exo1_dir2 is not None:
                            cdir2 = cand[:2] - target_mj[:2]
                            cdir2 /= max(float(np.linalg.norm(cdir2)), 1e-9)
                            exo_bonus = 0.4 * float(np.dot(cdir2, exo1_dir2))
                        hud_pen = -max(0.0, max_y - 0.38) * 3.0 - max(0.0, -0.40 - min_y) * 3.0
                        score = (
                            -abs(abs(rel_deg) - 62.0) * 0.02
                            + min(min_clr, 1.2) * 1.5
                            - abs(dist - 1.45) * 0.8
                            - abs(el_deg - el_pref) * 0.03
                            + min(sep_x, 0.45) * 2.0
                            + exo_bonus
                            + hud_pen
                        )
                        if best is None or score > best[0]:
                            fov = pass_fov
                            best = (
                                score,
                                cand,
                                {
                                    "method": pass_name,
                                    "occlusions": 0,
                                    "clearance_m": round(min_clr, 3),
                                    "max_abs_ndc_x": round(max_abs_x, 3),
                                    "ndc_y_range": [round(min_y, 3), round(max_y, 3)],
                                    "robot_target_ndc_sep_x": round(sep_x, 3),
                                    "rel_azimuth_deg": int(rel_deg),
                                    "elevation_deg": int(el_deg),
                                    "distance_m": round(float(dist), 3),
                                },
                            )
            if best is not None:
                break
    finally:
        model.geom_group[:] = saved_groups
        _set_frame(0)

    if best is not None:
        cam_pos_mj = best[1]
        camera_check = best[2]
    else:
        cam_pos_mj = target_mj + np.array([1.15, 0.85, 0.85], dtype=np.float64)
        fov = 56.0
        try:
            cm = ctx["task"].env.camera_manager
            exo1 = cm.registry.cameras.get("exo_camera_1")
            if exo1 is not None and hasattr(exo1, "pos") and hasattr(exo1, "forward"):
                pos0 = np.asarray(exo1.pos, dtype=np.float64)
                fwd0 = np.asarray(exo1.forward, dtype=np.float64)
                fwd_norm = float(np.linalg.norm(fwd0))
                if fwd_norm > 1e-6:
                    cam_pos_mj = pos0 - 0.48 * (fwd0 / fwd_norm) + np.array([0.0, 0.0, 0.14])
        except Exception:
            pass
        camera_check = {"method": "exo1_fallback"}

    return {
        "pos": mujoco_to_three_vec(cam_pos_mj),
        "target": mujoco_to_three_vec(target_mj),
        "fov": float(fov),
        "mujoco_pos": [round(float(x), 4) for x in cam_pos_mj],
        "mujoco_target": [round(float(x), 4) for x in target_mj],
        "check": camera_check,
    }


def _pack_poses_bin(
    times: np.ndarray,
    init_poses: np.ndarray,
    moving_poses: np.ndarray,
) -> bytes:
    """Pack header + times + init_poses + moving_poses into little-endian binary."""
    n_frames = int(times.shape[0])
    n_init = int(init_poses.shape[0])
    n_moving = int(moving_poses.shape[1]) if moving_poses.ndim == 3 else 0
    header = struct.pack("<4sIIII", POSES_MAGIC, POSES_VERSION, n_init, n_moving, n_frames)
    times_f32 = np.ascontiguousarray(times, dtype="<f4")
    init_f32 = np.ascontiguousarray(init_poses, dtype="<f4")
    moving_f32 = np.ascontiguousarray(moving_poses, dtype="<f4")
    return header + times_f32.tobytes() + init_f32.tobytes() + moving_f32.tobytes()


def unpack_poses_bin(blob: bytes) -> dict[str, Any]:
    """Decode an uncompressed ``poses.bin`` payload (used for verification and tests)."""
    if len(blob) < 20:
        raise ValueError("poses.bin shorter than 20-byte header")
    magic, version, n_init, n_moving, n_frames = struct.unpack("<4sIIII", blob[:20])
    if magic != POSES_MAGIC:
        raise ValueError(f"Invalid poses.bin magic: {magic!r}")
    if version != POSES_VERSION:
        raise ValueError(f"Unsupported poses.bin version: {version}")
    expected_len = 20 + (n_frames + n_init * 7 + n_frames * n_moving * 7) * 4
    if len(blob) != expected_len:
        raise ValueError(f"poses.bin byte length mismatch: got {len(blob)}, expected {expected_len}")
    off = 20
    times = np.frombuffer(blob, dtype="<f4", count=n_frames, offset=off).copy()
    off += n_frames * 4
    init_poses = np.frombuffer(blob, dtype="<f4", count=n_init * 7, offset=off).reshape(n_init, 7).copy()
    off += n_init * 7 * 4
    moving_poses = (
        np.frombuffer(blob, dtype="<f4", count=n_frames * n_moving * 7, offset=off)
        .reshape(n_frames, n_moving, 7)
        .copy()
    )
    return {
        "version": version,
        "times": times,
        "init_poses": init_poses,
        "moving_poses": moving_poses,
    }


def parse_glb_summary(glb_bytes: bytes) -> dict[str, Any]:
    """Parse a GLB header and JSON chunk for validation and numerical geometry verification."""
    if len(glb_bytes) < 28:
        raise ValueError("GLB too short")
    magic, version, total_len = struct.unpack("<III", glb_bytes[:12])
    if magic != GLB_MAGIC or version != GLB_VERSION:
        raise ValueError(f"Invalid GLB header: magic={magic:#x}, version={version}")
    if total_len != len(glb_bytes):
        raise ValueError(f"GLB length mismatch: header={total_len}, actual={len(glb_bytes)}")
    j_len, j_type = struct.unpack("<II", glb_bytes[12:20])
    if j_type != GLB_CHUNK_JSON:
        raise ValueError("First GLB chunk is not JSON")
    gltf = json.loads(glb_bytes[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, b_type = struct.unpack("<II", glb_bytes[b_off : b_off + 8])
    if b_type != GLB_CHUNK_BIN:
        raise ValueError("Second GLB chunk is not BIN")
    bin_data = glb_bytes[b_off + 8 : b_off + 8 + b_len]
    return {"gltf": gltf, "bin": bin_data}


def _read_gltf_accessor(gltf: dict[str, Any], bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    ctype_map = {5126: "<f4", 5123: "<u2", 5125: "<u4"}
    ncomp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dtype = ctype_map[int(acc["componentType"])]
    ncomp = ncomp_map[acc["type"]]
    arr = np.frombuffer(bin_data, dtype=dtype, count=count * ncomp, offset=offset)
    return arr.reshape(count, ncomp) if ncomp > 1 else arr


def verify_export_against_mujoco(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    traj: dict[str, np.ndarray],
    glb_gz_path: Path,
    poses_gz_path: Path,
    scene_meta: dict[str, Any],
    *,
    sample_frames: list[int] | None = None,
) -> dict[str, Any]:
    """Numerically check exported poses and geometry against MuJoCo on several frames."""
    glb_raw = gzip.decompress(glb_gz_path.read_bytes())
    parsed = parse_glb_summary(glb_raw)
    gltf = parsed["gltf"]
    bin_data = parsed["bin"]

    poses_raw = gzip.decompress(poses_gz_path.read_bytes())
    poses = unpack_poses_bin(poses_raw)

    n_frames = int(traj["qpos"].shape[0])
    if sample_frames is None:
        sample_frames = sorted({0, n_frames // 4, n_frames // 2, (3 * n_frames) // 4, n_frames - 1})

    init_names: list[str] = scene_meta["init_body_names"]
    moving_names: list[str] = scene_meta["moving_body_names"]
    moving_idx_by_name = {name: i for i, name in enumerate(moving_names)}
    init_idx_by_name = {name: i for i, name in enumerate(init_names)}

    nodes_by_name = {n.get("name"): n for n in gltf["nodes"] if "name" in n}

    max_pos_err_all = 0.0
    max_ang_err_all_deg = 0.0
    max_vert_err_all = 0.0

    # Specifically track robot arm, gripper linkage, target object, and largest-motion movable object
    gripper_bodies = [n for n in moving_names if "gripper" in n]
    arm_bodies = [n for n in moving_names if "fr3_link" in n]
    nonrobot_moving = [n for n in moving_names if "robot_0" not in n]

    # Sort non-robot moving bodies by largest actual displacement across trajectory so we always verify the biggest mover
    def _motion_score(bname: str) -> float:
        idx = moving_idx_by_name[bname]
        p = poses["moving_poses"][:, idx, :3].astype(np.float64)
        return float(np.linalg.norm(p - p[0:1], axis=-1).max())

    nonrobot_moving.sort(key=_motion_score, reverse=True)
    movable_nonrobot: list[str] = list(nonrobot_moving)

    target_obj = scene_meta.get("pickup_obj_name")
    receptacle_obj = scene_meta.get("place_receptacle_name")
    task_visual_bodies: list[str] = []
    if target_obj:
        prefix = target_obj.rsplit("_", 2)[0]
        task_visual_bodies.extend(n for n in init_names if n.startswith(prefix))
    if receptacle_obj:
        task_visual_bodies.extend(n for n in init_names if n.startswith(receptacle_obj))
    for tb in reversed(list(dict.fromkeys(task_visual_bodies))):
        if tb in movable_nonrobot:
            movable_nonrobot.remove(tb)
        movable_nonrobot.insert(0, tb)

    missing_moving = [n for n in moving_names if n not in nodes_by_name]
    if missing_moving:
        raise ValueError(
            f"Shared GLB '{glb_gz_path.name}' is missing {len(missing_moving)} moving body node(s): "
            f"{missing_moving[:5]}"
        )

    per_group_stats: dict[str, dict[str, float]] = {
        "arm": {"max_pos_m": 0.0, "max_ang_deg": 0.0, "max_vert_m": 0.0},
        "gripper_linkage": {"max_pos_m": 0.0, "max_ang_deg": 0.0, "max_vert_m": 0.0},
        "movable_objects": {"max_pos_m": 0.0, "max_ang_deg": 0.0, "max_vert_m": 0.0},
    }

    def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
        q1n = q1 / max(float(np.linalg.norm(q1)), 1e-12)
        q2n = q2 / max(float(np.linalg.norm(q2)), 1e-12)
        if float(np.dot(q1n, q2n)) < 0.0:
            q2n = -q2n
        half_chord = 0.5 * float(np.linalg.norm(q1n - q2n))
        return math.degrees(2.0 * math.asin(min(1.0, max(0.0, half_chord))))

    def _quat_xyzw_to_mat(qxyzw: np.ndarray) -> np.ndarray:
        qwxyz = np.array([qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2]], dtype=np.float64)
        return _quat_wxyz_to_mat(qwxyz)

    def _body_world_mesh_verts_from_gltf(bname: str, bpos: np.ndarray, bmat: np.ndarray) -> np.ndarray:
        node = nodes_by_name.get(bname)
        if node is None:
            return np.zeros((0, 3), dtype=np.float64)
        pts = []
        for child_idx in node.get("children", []):
            cnode = gltf["nodes"][child_idx]
            ct = np.asarray(cnode.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
            cq = np.asarray(cnode.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
            cm = _quat_xyzw_to_mat(cq)
            mesh_idx = cnode.get("mesh")
            if mesh_idx is None:
                continue
            for prim in gltf["meshes"][mesh_idx]["primitives"]:
                v = _read_gltf_accessor(gltf, bin_data, prim["attributes"]["POSITION"]).astype(np.float64)
                v_body = v @ cm.T + ct
                v_world = v_body @ bmat.T + bpos
                pts.append(v_world)
        return np.concatenate(pts, axis=0) if pts else np.zeros((0, 3), dtype=np.float64)

    def _body_world_mesh_verts_from_mujoco(bid: int) -> np.ndarray:
        pts = []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != bid or int(model.geom_group[g]) not in (0, 1, 2):
                continue
            if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(model.geom_dataid[g])
                v_adr, v_num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                v_local = model.mesh_vert[v_adr : v_adr + v_num].astype(np.float64)
                v_world = v_local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                pts.append(v_world)
        return np.concatenate(pts, axis=0) if pts else np.zeros((0, 3), dtype=np.float64)

    frame_reports: list[dict[str, Any]] = []
    # Bodies to check geometry vertices on (all arm + all gripper linkage + all task target/receptacle + top moving objects)
    geom_check_names = set(arm_bodies + gripper_bodies + task_visual_bodies + movable_nonrobot[:6])

    for k in sample_frames:
        data.qpos[:] = traj["qpos"][k]
        if model.nmocap > 0 and traj["mocap_pos"].shape[1] == model.nmocap:
            data.mocap_pos[:] = traj["mocap_pos"][k]
            data.mocap_quat[:] = traj["mocap_quat"][k]
        mujoco.mj_forward(model, data)

        f_max_pos = 0.0
        f_max_ang = 0.0
        f_max_vert = 0.0

        check_list = list(dict.fromkeys(moving_names + task_visual_bodies + movable_nonrobot[:6]))
        for bname in check_list:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                continue
            if bname in moving_idx_by_name:
                p7 = poses["moving_poses"][k, moving_idx_by_name[bname]].astype(np.float64)
            else:
                p7 = poses["init_poses"][init_idx_by_name[bname]].astype(np.float64)
            exp_pos = p7[:3]
            exp_q_wxyz = np.array([p7[6], p7[3], p7[4], p7[5]], dtype=np.float64)

            mj_pos = data.xpos[bid]
            mj_q = data.xquat[bid]

            pos_err = float(np.linalg.norm(exp_pos - mj_pos))
            ang_deg = _quat_angle_deg(exp_q_wxyz, mj_q)

            vert_err = 0.0
            if bname in geom_check_names and bname in nodes_by_name:
                bmat = _quat_wxyz_to_mat(exp_q_wxyz)
                v_exp = _body_world_mesh_verts_from_gltf(bname, exp_pos, bmat)
                v_mj = _body_world_mesh_verts_from_mujoco(bid)
                if len(v_exp) > 0 and len(v_mj) > 0:
                    # Compare AABB min/max and centroid (exact invariant under vertex deduplication ordering)
                    min_err = float(np.max(np.abs(v_exp.min(axis=0) - v_mj.min(axis=0))))
                    max_err = float(np.max(np.abs(v_exp.max(axis=0) - v_mj.max(axis=0))))
                    # Also check max nearest-neighbor error on a deterministic sample of vertices
                    step = max(1, len(v_mj) // 64)
                    sample_mj = v_mj[::step]
                    # Squared distances from sample_mj to v_exp
                    d2 = np.sum((sample_mj[:, None, :] - v_exp[None, :, :]) ** 2, axis=-1)
                    nn_err = float(np.sqrt(np.min(d2, axis=1)).max())
                    vert_err = max(min_err, max_err, nn_err)

            f_max_pos = max(f_max_pos, pos_err)
            f_max_ang = max(f_max_ang, ang_deg)
            f_max_vert = max(f_max_vert, vert_err)

            grp = (
                "gripper_linkage"
                if "gripper" in bname
                else ("arm" if "robot_0" in bname else "movable_objects")
            )
            per_group_stats[grp]["max_pos_m"] = max(per_group_stats[grp]["max_pos_m"], pos_err)
            per_group_stats[grp]["max_ang_deg"] = max(per_group_stats[grp]["max_ang_deg"], ang_deg)
            per_group_stats[grp]["max_vert_m"] = max(per_group_stats[grp]["max_vert_m"], vert_err)

        max_pos_err_all = max(max_pos_err_all, f_max_pos)
        max_ang_err_all_deg = max(max_ang_err_all_deg, f_max_ang)
        max_vert_err_all = max(max_vert_err_all, f_max_vert)
        frame_reports.append(
            {
                "frame": int(k),
                "max_pos_err_m": round(f_max_pos, 8),
                "max_ang_err_deg": round(f_max_ang, 6),
                "max_vert_err_m": round(f_max_vert, 8),
            }
        )

    # Also verify mujoco_world root rotation maps MuJoCo Z-up -> Three.js Y-up cleanly
    root_node = nodes_by_name.get("mujoco_world")
    root_rot_err = 0.0
    if root_node is not None and "rotation" in root_node:
        rq = np.asarray(root_node["rotation"], dtype=np.float64)
        rm = _quat_xyzw_to_mat(rq)
        probe = np.array([1.23, -4.56, 7.89], dtype=np.float64)
        expected = np.array([probe[0], probe[2], -probe[1]], dtype=np.float64)
        root_rot_err = float(np.linalg.norm(rm @ probe - expected))

    return {
        "checked_frames": sample_frames,
        "arm_bodies_checked": len(arm_bodies),
        "gripper_linkage_bodies_checked": gripper_bodies,
        "movable_objects_checked": movable_nonrobot[:6],
        "max_pos_err_m": max_pos_err_all,
        "max_ang_err_deg": max_ang_err_all_deg,
        "max_vert_err_m": max_vert_err_all,
        "root_zup_to_yup_err_m": root_rot_err,
        "by_group": per_group_stats,
        "frames": frame_reports,
    }


def export_episode_scene(
    episode_dir: Path,
    output_episodes_dir: Path,
    *,
    scenes_dir: Path | None = None,
    cull_radius: float = 5.5,
    max_tex_dim: int = 512,
    jpeg_quality: int = 80,
    move_pos_tol: float = 1e-4,
    move_ang_tol: float = 1e-4,
    force_house: bool = False,
    verify: bool = True,
    copy_media: bool = True,
    extra_anchors: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Export one recorded episode to shared house GLB + per-episode poses."""
    from .replay import inspect_model_geometry, load_episode_model

    t0 = time.perf_counter()
    ep_src = episode_dir.resolve()
    model, data, ctx = load_episode_model(ep_src)
    try:
        traj = ctx["trajectory"]
        if traj is None:
            raise FileNotFoundError(f"Missing trajectory.npz in {ep_src}")
        result = ctx["result"]
        ep_id = validate_episode_id(result.get("episode_id"))
        scene_name = str(result["scene"])
        n_frames = int(traj["qpos"].shape[0])
        times = np.asarray(traj["time"], dtype=np.float64)
        times_rel = (times - times[0]).astype(np.float32)

        raw_stats = inspect_model_geometry(model)

        # Replay all frames once to collect exact MuJoCo body poses and detect moving bodies
        xpos_all = np.zeros((n_frames, model.nbody, 3), dtype=np.float64)
        xquat_all = np.zeros((n_frames, model.nbody, 4), dtype=np.float64)
        for k in range(n_frames):
            data.qpos[:] = traj["qpos"][k]
            if model.nmocap > 0 and traj["mocap_pos"].shape[1] == model.nmocap:
                data.mocap_pos[:] = traj["mocap_pos"][k]
                data.mocap_quat[:] = traj["mocap_quat"][k]
            mujoco.mj_forward(model, data)
            xpos_all[k] = data.xpos
            xquat_all[k] = data.xquat

        # Reset to frame 0 for geometry inspection and camera computation
        data.qpos[:] = traj["qpos"][0]
        if model.nmocap > 0 and traj["mocap_pos"].shape[1] == model.nmocap:
            data.mocap_pos[:] = traj["mocap_pos"][0]
            data.mocap_quat[:] = traj["mocap_quat"][0]
        mujoco.mj_forward(model, data)

        pos_delta = np.linalg.norm(xpos_all - xpos_all[0:1], axis=-1).max(axis=0)
        dots = np.abs(np.sum(xquat_all * xquat_all[0:1], axis=-1)).clip(0.0, 1.0)
        ang_delta = (2.0 * np.arccos(dots)).max(axis=0)

        robot_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_0/fr3_link0")
        anchors = [data.xpos[robot_base_id].copy()] if robot_base_id >= 0 else [np.zeros(3)]
        ep_spec = ctx.get("episode_spec")
        task_dict = ep_spec.task if ep_spec is not None and isinstance(ep_spec.task, dict) else {}
        pickup_obj_name = task_dict.get("pickup_obj_name")
        place_receptacle_name = task_dict.get("place_receptacle_name")
        joint_name = task_dict.get("joint_name")
        if pickup_obj_name:
            pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pickup_obj_name)
            if pid >= 0:
                anchors.append(data.xpos[pid].copy())
        if place_receptacle_name:
            rid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, place_receptacle_name)
            if rid >= 0:
                anchors.append(data.xpos[rid].copy())
        if extra_anchors:
            for ea in extra_anchors:
                anchors.append(np.asarray(ea, dtype=np.float64).reshape(3))

        # Classify and filter geoms
        dropped_collision_geoms = 0
        dropped_alpha_geoms = 0
        dropped_ceiling_geoms = 0
        dropped_distant_geoms = 0
        dropped_distant_faces = 0
        kept_static_geoms: list[int] = []
        kept_dynamic_geoms_by_body: dict[int, list[int]] = {}

        for g in range(model.ngeom):
            grp = int(model.geom_group[g])
            if grp not in (0, 1, 2):
                dropped_collision_geoms += 1
                continue
            matid = int(model.geom_matid[g])
            alpha = float(model.mat_rgba[matid, 3]) if matid >= 0 else float(model.geom_rgba[g, 3])
            if alpha <= 0.001:
                dropped_alpha_geoms += 1
                continue

            b = int(model.geom_bodyid[g])
            bname = _body_name(model, b)
            is_robot = "robot_0" in bname
            is_moving = bool(pos_delta[b] > move_pos_tol or ang_delta[b] > move_ang_tol)
            is_pickup = bool(pickup_obj_name and bname.startswith(pickup_obj_name.rsplit("_", 2)[0]))
            is_receptacle = bool(place_receptacle_name and bname.startswith(place_receptacle_name))

            if not is_robot and bname.lower().startswith(("ceiling_", "ceil_")):
                dropped_ceiling_geoms += 1
                continue

            gtype = int(model.geom_type[g])
            gfaces = 0
            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(model.geom_dataid[g])
                v_adr, v_num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                gfaces = int(model.mesh_facenum[mid])
                vw = (
                    model.mesh_vert[v_adr : v_adr + v_num] @ data.geom_xmat[g].reshape(3, 3).T
                    + data.geom_xpos[g]
                )
                bmin, bmax = vw.min(axis=0), vw.max(axis=0)
                dist = min(float(np.linalg.norm(np.clip(a, bmin, bmax) - a)) for a in anchors)
            else:
                gfaces = 12
                dist = min(float(np.linalg.norm(data.geom_xpos[g] - a)) for a in anchors)

            if cull_radius > 0.0 and not (is_robot or is_pickup or is_receptacle) and dist > cull_radius:
                dropped_distant_geoms += 1
                dropped_distant_faces += gfaces
                continue

            if is_robot or _body_is_dynamic(model, b) or is_moving:
                kept_dynamic_geoms_by_body.setdefault(b, []).append(g)
            else:
                kept_static_geoms.append(g)

        # Build shared house key (scene + culling radius so episodes in the same house share geometry)
        house_key = house_key_for(scene_name, cull_radius)
        out_root = output_episodes_dir.resolve()
        scenes_root = scenes_dir.resolve() if scenes_dir is not None else (out_root / "_scenes")
        house_dir = scenes_root / house_key
        glb_gz_path = house_dir / "scene.glb.gz"
        house_meta_path = house_dir / "scene_meta.json"

        ep_out_dir = safe_child_dir(out_root, ep_id)
        ep_out_dir.mkdir(parents=True, exist_ok=True)
        house_dir.mkdir(parents=True, exist_ok=True)

        # Build GLB if missing or forced
        glb_builder = _GLBBuilder()
        tex_cache: dict[int, int] = {}
        tex_jpg_bytes = 0
        tex_raw_bytes_kept = 0
        mat_cache: dict[tuple[Any, ...], int] = {}

        def _get_material(g: int, is_robot_geom: bool) -> tuple[int, bool]:
            matid = int(model.geom_matid[g])
            if matid >= 0:
                tid = _geom_rgb_texid(model, matid)
                key = ("mat", matid, is_robot_geom)
                if key in mat_cache:
                    return mat_cache[key], (tid >= 0)
                rgba = model.mat_rgba[matid].astype(np.float64)
                spec = float(model.mat_specular[matid])
                shin = float(model.mat_shininess[matid])
                metal = float(model.mat_metallic[matid])
                rough = float(model.mat_roughness[matid])
                mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, matid) or f"mat_{matid}"
            else:
                tid = -1
                rgba = model.geom_rgba[g].astype(np.float64)
                key = ("rgba", tuple(round(float(x), 3) for x in rgba), is_robot_geom)
                if key in mat_cache:
                    return mat_cache[key], False
                spec, shin, metal, rough = 0.3, 0.3, -1.0, -1.0
                mname = f"geom_rgba_{g}"

            nonlocal tex_jpg_bytes, tex_raw_bytes_kept
            gltf_tex_idx: int | None = None
            if tid >= 0:
                if tid not in tex_cache:
                    jpg_data, _tw, _th, raw_b = _encode_texture_jpeg(
                        model, tid, max_dim=max_tex_dim, jpeg_quality=jpeg_quality
                    )
                    tex_jpg_bytes += len(jpg_data)
                    tex_raw_bytes_kept += raw_b
                    tname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TEXTURE, tid) or f"tex_{tid}"
                    tex_cache[tid] = glb_builder.add_jpeg_texture(jpg_data, tname)
                gltf_tex_idx = tex_cache[tid]

            pbr: dict[str, Any] = {
                "baseColorFactor": [
                    round(_srgb_to_linear(rgba[0]), 5),
                    round(_srgb_to_linear(rgba[1]), 5),
                    round(_srgb_to_linear(rgba[2]), 5),
                    round(float(rgba[3]), 5),
                ],
                "metallicFactor": (
                    round(max(0.0, min(1.0, metal)), 4)
                    if metal >= 0.0
                    else (0.22 if is_robot_geom and "metal" in mname.lower() else 0.06)
                ),
                "roughnessFactor": (
                    round(max(0.08, min(1.0, rough)), 4)
                    if rough >= 0.0
                    else round(max(0.35, min(0.92, 1.0 - 0.55 * spec * shin)), 4)
                ),
            }
            if gltf_tex_idx is not None:
                pbr["baseColorTexture"] = {"index": gltf_tex_idx}

            mat_dict: dict[str, Any] = {
                "name": mname,
                "pbrMetallicRoughness": pbr,
                "doubleSided": not is_robot_geom,
            }
            if rgba[3] < 0.99:
                mat_dict["alphaMode"] = "BLEND"

            m_idx = glb_builder.add_material(mat_dict)
            mat_cache[key] = m_idx
            return m_idx, (gltf_tex_idx is not None)

        def _geom_local_mesh(
            g: int, want_uv: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray] | None:
            gtype = int(model.geom_type[g])
            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                return _extract_mujoco_mesh(model, int(model.geom_dataid[g]), want_uv)
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                p, n, u, idx = _make_box_mesh(model.geom_size[g])
                return p, n, (u if want_uv else None), idx
            if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                p, n, u, idx = _make_sphere_mesh(float(model.geom_size[g, 0]))
                return p, n, (u if want_uv else None), idx
            if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                p, n, u, idx = _make_cylinder_mesh(float(model.geom_size[g, 0]), float(model.geom_size[g, 1]))
                return p, n, (u if want_uv else None), idx
            return None

        # 1. Merge ALL static geoms by (gltf_mat_idx, has_uv) into single world-space primitives
        static_buckets: dict[
            tuple[int, bool], list[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]]
        ] = {}
        exported_faces_static = 0
        exported_verts_static = 0
        for g in kept_static_geoms:
            mat_idx, has_tex = _get_material(g, is_robot_geom=False)
            extracted = _geom_local_mesh(g, want_uv=has_tex)
            if extracted is None:
                continue
            pos, nrm, uvs, idx = extracted
            rmat = data.geom_xmat[g].reshape(3, 3).astype(np.float32)
            tvec = data.geom_xpos[g].astype(np.float32)
            pos_w = pos @ rmat.T + tvec
            nrm_w = nrm @ rmat.T
            use_uv = uvs is not None
            static_buckets.setdefault((mat_idx, use_uv), []).append((pos_w, nrm_w, uvs, idx))

        world_children: list[int] = []
        static_primitives: list[dict[str, Any]] = []
        for (mat_idx, use_uv), parts in sorted(static_buckets.items()):
            pos_list, nrm_list, uv_list, idx_list = [], [], [], []
            v_offset = 0
            for pos_w, nrm_w, uvs, idx in parts:
                pos_list.append(pos_w)
                nrm_list.append(nrm_w)
                if use_uv and uvs is not None:
                    uv_list.append(uvs)
                idx_list.append(idx + v_offset)
                v_offset += int(pos_w.shape[0])
            m_pos = np.concatenate(pos_list, axis=0)
            m_nrm = np.concatenate(nrm_list, axis=0)
            m_uv = np.concatenate(uv_list, axis=0) if use_uv else None
            m_idx = np.concatenate(idx_list, axis=0)
            exported_faces_static += int(m_idx.shape[0] // 3)
            exported_verts_static += int(m_pos.shape[0])
            static_primitives.append(glb_builder.add_primitive(m_pos, m_nrm, m_uv, m_idx, mat_idx))

        if static_primitives:
            static_mesh_idx = glb_builder.add_mesh(static_primitives, "static_environment_merged")
            static_node_idx = glb_builder.add_node({"name": "static_environment", "mesh": static_mesh_idx})
            world_children.append(static_node_idx)

        # 2. Dynamic bodies: named body nodes with instanced child geom meshes
        # Cache glTF mesh index by (geom_type, data_or_size_key, gltf_mat_idx)
        dyn_mesh_cache: dict[tuple[Any, ...], int] = {}
        exported_unique_dyn_faces = 0
        exported_instanced_dyn_faces = 0
        exported_unique_dyn_verts = 0

        dynamic_body_ids = sorted(kept_dynamic_geoms_by_body.keys())
        init_body_names: list[str] = []
        init_body_ids: list[int] = []

        for b in dynamic_body_ids:
            bname = _body_name(model, b)
            is_robot = "robot_0" in bname
            child_nodes: list[int] = []
            for g in kept_dynamic_geoms_by_body[b]:
                mat_idx, has_tex = _get_material(g, is_robot_geom=is_robot)
                gtype = int(model.geom_type[g])
                if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                    cache_key: tuple[Any, ...] = ("mesh", int(model.geom_dataid[g]), mat_idx)
                else:
                    cache_key = (
                        "prim",
                        gtype,
                        tuple(round(float(x), 5) for x in model.geom_size[g]),
                        mat_idx,
                    )

                if cache_key not in dyn_mesh_cache:
                    extracted = _geom_local_mesh(g, want_uv=has_tex)
                    if extracted is None:
                        continue
                    pos, nrm, uvs, idx = extracted
                    exported_unique_dyn_faces += int(idx.shape[0] // 3)
                    exported_unique_dyn_verts += int(pos.shape[0])
                    prim = glb_builder.add_primitive(pos, nrm, uvs, idx, mat_idx)
                    m_label = f"dyn_mesh_{len(dyn_mesh_cache)}"
                    dyn_mesh_cache[cache_key] = glb_builder.add_mesh([prim], m_label)

                if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                    exported_instanced_dyn_faces += int(model.mesh_facenum[int(model.geom_dataid[g])])
                else:
                    exported_instanced_dyn_faces += 12

                g_node: dict[str, Any] = {
                    "name": f"{bname}__g{g}",
                    "mesh": dyn_mesh_cache[cache_key],
                }
                gpos = model.geom_pos[g]
                gquat = model.geom_quat[g]
                if float(np.linalg.norm(gpos)) > 1e-8:
                    g_node["translation"] = [float(x) for x in gpos]
                if abs(abs(float(gquat[0])) - 1.0) > 1e-8:
                    g_node["rotation"] = _quat_wxyz_to_xyzw(gquat)
                child_nodes.append(glb_builder.add_node(g_node))

            if not child_nodes:
                continue

            b_node: dict[str, Any] = {
                "name": bname,
                "extras": {"mujoco_body": bname},
                "children": child_nodes,
                "translation": [float(x) for x in xpos_all[0, b]],
                "rotation": _quat_wxyz_to_xyzw(xquat_all[0, b]),
            }
            world_children.append(glb_builder.add_node(b_node))
            init_body_names.append(bname)
            init_body_ids.append(b)

        world_root_idx = glb_builder.add_node(
            {
                "name": "mujoco_world",
                "rotation": list(MUJOCO_TO_GLTF_QUAT_XYZW),
                "children": world_children,
            }
        )

        glb_bytes = glb_builder.build_glb(
            [world_root_idx],
            extras={"house_key": house_key, "scene": scene_name},
        )
        glb_gz_bytes = gzip.compress(glb_bytes, compresslevel=6)

        reused_house = False
        if glb_gz_path.is_file() and house_meta_path.is_file() and not force_house:
            reused_house = True
            glb_gz_bytes = glb_gz_path.read_bytes()
            reused_parsed = parse_glb_summary(gzip.decompress(glb_gz_bytes))
            reused_nodes = {n.get("name") for n in reused_parsed["gltf"].get("nodes", []) if "name" in n}
            pickup_pref = pickup_obj_name.rsplit("_", 2)[0] if pickup_obj_name else None
            missing_req = [
                bname
                for b, bname in zip(init_body_ids, init_body_names)
                if bname not in reused_nodes
                and (
                    "robot_0" in bname
                    or pos_delta[b] > move_pos_tol
                    or ang_delta[b] > move_ang_tol
                    or (pickup_pref is not None and bname.startswith(pickup_pref))
                    or (place_receptacle_name is not None and bname.startswith(place_receptacle_name))
                )
            ]
            if missing_req:
                raise ValueError(
                    f"Reused house GLB '{glb_gz_path}' is missing required body node(s): {missing_req[:5]}"
                )
            filtered_pairs = [
                (b, bname) for b, bname in zip(init_body_ids, init_body_names) if bname in reused_nodes
            ]
            init_body_ids = [p[0] for p in filtered_pairs]
            init_body_names = [p[1] for p in filtered_pairs]
        else:
            glb_gz_path.write_bytes(glb_gz_bytes)

        # 3. Build per-episode pose tracks (init poses for all dynamic bodies + per-frame poses for moving bodies ONLY)
        moving_body_ids: list[int] = []
        moving_body_names: list[str] = []
        for b, bname in zip(init_body_ids, init_body_names):
            is_robot = "robot_0" in bname
            moved = bool(pos_delta[b] > move_pos_tol or ang_delta[b] > move_ang_tol)
            if is_robot or moved:
                moving_body_ids.append(b)
                moving_body_names.append(bname)

        init_poses = np.zeros((len(init_body_ids), 7), dtype=np.float32)
        for i, b in enumerate(init_body_ids):
            init_poses[i, :3] = xpos_all[0, b]
            init_poses[i, 3:] = _quat_wxyz_to_xyzw(xquat_all[0, b])

        moving_poses = np.zeros((n_frames, len(moving_body_ids), 7), dtype=np.float32)
        for i, b in enumerate(moving_body_ids):
            for k in range(n_frames):
                moving_poses[k, i, :3] = xpos_all[k, b]
                moving_poses[k, i, 3:] = _quat_wxyz_to_xyzw(xquat_all[k, b])

        poses_raw = _pack_poses_bin(times_rel, init_poses, moving_poses)
        poses_gz = gzip.compress(poses_raw, compresslevel=6)
        poses_gz_path = ep_out_dir / "poses.bin.gz"
        poses_gz_path.write_bytes(poses_gz)

        camera_spec = _compute_initial_camera(model, data, ctx, traj)
        duration_s = float(times_rel[-1]) if n_frames > 1 else float(result.get("duration_s", 0.0))
        fps = round((n_frames - 1) / duration_s, 3) if duration_s > 0 and n_frames > 1 else 15.0

        export_stats = {
            "before": {
                "geoms": raw_stats["ngeom"],
                "meshes": raw_stats["nmesh"],
                "faces": raw_stats["nmeshface"],
                "verts": raw_stats["nmeshvert"],
                "mesh_bytes": raw_stats["mesh_bytes_total"],
                "textures": raw_stats["ntex"],
                "tex_raw_bytes": raw_stats["tex_data_bytes"],
                "total_raw_bytes": raw_stats["mesh_bytes_total"] + raw_stats["tex_data_bytes"],
            },
            "after": {
                "kept_geoms": len(kept_static_geoms)
                + sum(len(v) for v in kept_dynamic_geoms_by_body.values()),
                "static_geoms_merged": len(kept_static_geoms),
                "static_draw_calls": len(static_primitives),
                "dynamic_bodies": len(init_body_ids),
                "moving_bodies": len(moving_body_ids),
                "unique_meshes": len(static_primitives) + len(dyn_mesh_cache),
                "unique_faces": exported_faces_static + exported_unique_dyn_faces,
                "instanced_faces": exported_faces_static + exported_instanced_dyn_faces,
                "unique_verts": exported_verts_static + exported_unique_dyn_verts,
                "textures": len(tex_cache),
                "textures_jpeg_bytes": tex_jpg_bytes,
                "glb_uncompressed_bytes": len(glb_bytes),
                "glb_gz_bytes": len(glb_gz_bytes),
                "poses_uncompressed_bytes": len(poses_raw),
                "poses_gz_bytes": len(poses_gz),
                "first_load_bytes": len(glb_gz_bytes) + len(poses_gz),
            },
            "removed": {
                "collision_only_geoms": dropped_collision_geoms,
                "invisible_alpha_geoms": dropped_alpha_geoms,
                "ceiling_geoms": dropped_ceiling_geoms,
                "distant_geoms": dropped_distant_geoms,
                "distant_faces": dropped_distant_faces,
                "cull_radius_m": cull_radius,
                "max_tex_dim": max_tex_dim,
                "jpeg_quality": jpeg_quality,
            },
            "reused_house_glb": reused_house,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

        if not reused_house:
            house_meta = {
                "house_key": house_key,
                "scene": scene_name,
                "glb_file": "scene.glb.gz",
                "glb_sha256": hashlib.sha256(glb_gz_bytes).hexdigest(),
                "glb_gz_bytes": len(glb_gz_bytes),
                "glb_uncompressed_bytes": len(glb_bytes),
                "stats": export_stats,
            }
            house_meta_path.write_text(json.dumps(house_meta, indent=2) + "\n", encoding="utf-8")

        scene_3d_meta = {
            "schema_version": 1,
            "episode_id": ep_id,
            "scene": scene_name,
            "house_key": house_key,
            "scene_glb": f"scenes/{house_key}/scene.glb.gz",
            "poses_file": "poses.bin.gz",
            "num_frames": n_frames,
            "duration_s": round(duration_s, 4),
            "fps": fps,
            "pickup_obj_name": pickup_obj_name,
            "place_receptacle_name": place_receptacle_name,
            "joint_name": joint_name,
            "init_body_names": init_body_names,
            "moving_body_names": moving_body_names,
            "initial_camera": camera_spec,
            "export_stats": export_stats,
        }

        verification: dict[str, Any] | None = None
        if verify:
            verification = verify_export_against_mujoco(
                model, data, traj, glb_gz_path, poses_gz_path, scene_3d_meta
            )
            scene_3d_meta["verification"] = verification

        scene_3d_path = ep_out_dir / "scene_3d.json"
        scene_3d_path.write_text(json.dumps(scene_3d_meta, indent=2) + "\n", encoding="utf-8")

        # Copy episode media & result.json into output episode folder (without touching source!)
        if copy_media and ep_src != ep_out_dir:
            for fname in ("video.mp4", "inputs.mp4", "poster.jpg", "result.json"):
                src_f = ep_src / fname
                if src_f.is_file():
                    shutil.copy2(src_f, ep_out_dir / fname)

        return {
            "episode_id": ep_id,
            "house_key": house_key,
            "house_glb_path": str(glb_gz_path),
            "episode_out_dir": str(ep_out_dir),
            "scene_3d_path": str(scene_3d_path),
            "poses_path": str(poses_gz_path),
            "stats": export_stats,
            "verification": verification,
        }
    finally:
        ctx["task"].close()


def _fmt_mb(n: int) -> str:
    if n < 1024 * 1024:
        return f"{n / 1024.0:.1f} KB"
    return f"{n / (1024.0 * 1024.0):.2f} MB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a recorded MolmoSpaces MuJoCo episode to a compressed Three.js web 3D scene."
    )
    parser.add_argument(
        "--episode",
        required=True,
        type=Path,
        help="Recorded episode directory (contains result.json and trajectory.npz).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output episodes directory (writes <output>/<episode_id>/ and <output>/_scenes/<house_key>/).",
    )
    parser.add_argument(
        "--scenes-dir",
        type=Path,
        default=None,
        help="Optional override directory for shared house GLB assets.",
    )
    parser.add_argument(
        "--cull-radius",
        type=float,
        default=5.5,
        help="Drop distant visual geoms beyond this radius (m) from robot/target (0 = keep all).",
    )
    parser.add_argument(
        "--max-tex-dim", type=int, default=512, help="Max width/height for exported JPEG textures."
    )
    parser.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality (1-95) for textures.")
    parser.add_argument(
        "--force-house",
        action="store_true",
        help="Rebuild shared house scene.glb.gz even if it already exists.",
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="Skip numerical verification against MuJoCo."
    )
    parser.add_argument(
        "--extra-anchor",
        action="append",
        default=[],
        help="Optional extra x,y,z world anchor(s) to preserve when culling a shared multi-episode house.",
    )
    parser.add_argument("--json", action="store_true", help="Print report as JSON.")
    args = parser.parse_args(argv)

    parsed_extra_anchors = [
        np.asarray([float(v) for v in spec.split(",")], dtype=np.float64) for spec in args.extra_anchor
    ]

    report = export_episode_scene(
        args.episode,
        args.output,
        scenes_dir=args.scenes_dir,
        cull_radius=args.cull_radius,
        max_tex_dim=args.max_tex_dim,
        jpeg_quality=args.jpeg_quality,
        force_house=args.force_house,
        verify=not args.no_verify,
        extra_anchors=parsed_extra_anchors or None,
    )

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    st = report["stats"]
    bef, aft, rem = st["before"], st["after"], st["removed"]
    print(f"Exported 3D scene for episode '{report['episode_id']}' (house '{report['house_key']}')")
    print(
        f"  Shared house GLB : {report['house_glb_path']} ({_fmt_mb(aft['glb_gz_bytes'])} gz / {_fmt_mb(aft['glb_uncompressed_bytes'])} raw GLB)"
    )
    print(
        f"  Episode poses    : {report['poses_path']} ({_fmt_mb(aft['poses_gz_bytes'])} gz / {_fmt_mb(aft['poses_uncompressed_bytes'])} raw)"
    )
    print(f"  First-load total : {_fmt_mb(aft['first_load_bytes'])} (target < 25 MB)")
    print(
        f"  Before           : {bef['geoms']} geoms, {bef['meshes']} meshes, {bef['faces']:,} faces, "
        f"{_fmt_mb(bef['mesh_bytes'])} mesh + {bef['textures']} tex ({_fmt_mb(bef['tex_raw_bytes'])}) = {_fmt_mb(bef['total_raw_bytes'])}"
    )
    print(
        f"  After            : {aft['kept_geoms']} geoms ({aft['static_geoms_merged']} static merged -> {aft['static_draw_calls']} draw calls; "
        f"{aft['dynamic_bodies']} dynamic bodies, {aft['moving_bodies']} moving), "
        f"{aft['unique_faces']:,} unique faces ({aft['instanced_faces']:,} instanced), "
        f"{aft['textures']} JPEG tex ({_fmt_mb(aft['textures_jpeg_bytes'])})"
    )
    print(
        f"  Removed          : {rem['collision_only_geoms']} collision-only geoms, {rem['ceiling_geoms']} ceiling geoms, "
        f"{rem['distant_geoms']} distant geoms ({rem['distant_faces']:,} faces > {rem['cull_radius_m']}m), "
        f"{rem['invisible_alpha_geoms']} alpha=0 geoms"
    )
    ver = report["verification"]
    if ver:
        print(
            f"  Verify ({len(ver['checked_frames'])} frames) : "
            f"max_pos_err={ver['max_pos_err_m']:.2e} m, "
            f"max_ang_err={ver['max_ang_err_deg']:.4f} deg, "
            f"max_vert_err={ver['max_vert_err_m']:.2e} m"
        )
        for grp, gstats in ver["by_group"].items():
            print(
                f"    {grp:16s}: pos={gstats['max_pos_m']:.2e} m, "
                f"ang={gstats['max_ang_deg']:.4f} deg, vert={gstats['max_vert_m']:.2e} m"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
