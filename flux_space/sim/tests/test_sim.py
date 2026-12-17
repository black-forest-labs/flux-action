"""Unit and MuJoCo physics tests for the simulator-to-RoboLab adapter."""

from __future__ import annotations

import asyncio
import threading

import numpy as np
import pytest

# The simulator stack is optional: skip the whole module (rather than fail collection)
# when the MolmoSpaces venv dependencies are not installed.
pytest.importorskip("cv2")
pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("imageio")

from flux_space.sim.adapter import (  # noqa: E402
    ACTION_DIM,
    ARM_DOF,
    COMPOSITE_HW,
    FR3_JOINT_LIMITS,
    FR3_JOINT_NAMES,
    IMAGE_KEY,
    ROBOTIQ_MAX_CTRL,
    ROBOTIQ_MAX_QPOS,
    VIEW_HW,
    VIEW_KEYS,
    FluxRoboLabAdapter,
    OpenPIWebSocketClient,
    action_vec_to_sim_action,
    build_policy_observation,
    clamp_arm_joints,
    closed_fraction_to_sim_gripper_ctrl,
    compose_droid_views,
    extract_action_chunk,
    sim_gripper_qpos_to_closed_fraction,
)
from flux_space.sim.assets import (  # noqa: E402
    ASSETS_DIR,
    TASK_SET_REL_DIRS,
    setup_thor_resource_manager,
)
from flux_space.sim.protocol_loader import load_repo_protocol  # noqa: E402
from flux_space.sim.scripted_server import serve_async, validate_robolab_observation  # noqa: E402


def _molmospaces_ready(*task_sets: str) -> bool:
    """True when MolmoSpaces is importable and its robot (and benchmark) assets are local."""
    import importlib.util

    if importlib.util.find_spec("molmo_spaces") is None:
        return False
    if not (ASSETS_DIR / "robots" / "franka_droid").is_dir():
        return False
    return all((ASSETS_DIR / TASK_SET_REL_DIRS[t]).is_dir() for t in task_sets)


requires_robot_assets = pytest.mark.skipif(
    not _molmospaces_ready(),
    reason="MolmoSpaces or its franka_droid assets not installed (python -m flux_space.sim.assets --fetch)",
)


def requires_benchmarks(*task_sets: str) -> pytest.MarkDecorator:
    return pytest.mark.skipif(
        not _molmospaces_ready(*task_sets),
        reason=f"MolmoSpaces benchmark assets for {task_sets} not installed",
    )


def _fake_sim_obs(
    *,
    hw: tuple[int, int] = (368, 640),
    arm: list[float] | None = None,
    gripper_qpos: float = 0.003,
) -> dict:
    h, w = hw
    wrist = np.zeros((h, w, 3), dtype=np.uint8)
    wrist[:, :, 0] = 200  # red
    left = np.zeros((h, w, 3), dtype=np.uint8)
    left[:, :, 1] = 180  # green
    right = np.zeros((h, w, 3), dtype=np.uint8)
    right[:, :, 2] = 220  # blue
    return {
        "wrist_camera": wrist,
        "exo_camera_1": left,
        "exo_camera_2": right,
        "qpos": {
            "arm": list(arm if arm is not None else [0.1, -0.7, 0.2, -2.2, -0.3, 1.5, 0.4]),
            "gripper": [gripper_qpos, gripper_qpos],
        },
    }


class _RunningStandIn:
    def __init__(self, *, chunk_size: int = 32, response_key: str = "action") -> None:
        self.chunk_size = chunk_size
        self.response_key = response_key
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self.url = ""

    def __enter__(self) -> _RunningStandIn:
        ports: list[int] = []

        def _run() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)

            async def _main() -> None:
                ready = asyncio.Event()
                self._task = asyncio.create_task(
                    serve_async(
                        host="127.0.0.1",
                        port=0,
                        chunk_size=self.chunk_size,
                        response_key=self.response_key,
                        ready=ready,
                        bound_port_out=ports,
                    )
                )
                await ready.wait()
                self.url = f"ws://127.0.0.1:{ports[0]}"
                self._ready.set()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass

            loop.run_until_complete(_main())
            loop.close()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        assert self._ready.wait(timeout=10.0), "stand-in server failed to bind"
        return self

    def __exit__(self, *_exc) -> None:
        if self._loop is not None and self._task is not None:
            self._loop.call_soon_threadsafe(self._task.cancel)
        if self._thread is not None:
            self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. Image layout tests
# ---------------------------------------------------------------------------


def test_image_layout_three_views_resized_to_droid_contract() -> None:
    sim_obs = _fake_sim_obs(hw=(352, 624))
    req, views = build_policy_observation(sim_obs, "pick up the kettle.")
    for key in VIEW_KEYS:
        assert key in req
        assert req[key].shape == (*VIEW_HW, 3)
        assert req[key].dtype == np.uint8
        assert req[key].flags["C_CONTIGUOUS"]
    assert IMAGE_KEY not in req
    # Distinct RGB colors verify cameras were not swapped.
    assert req[VIEW_KEYS[0]][:, :, 0].mean() == pytest.approx(200.0, abs=1.0)
    assert req[VIEW_KEYS[1]][:, :, 1].mean() == pytest.approx(180.0, abs=1.0)
    assert req[VIEW_KEYS[2]][:, :, 2].mean() == pytest.approx(220.0, abs=1.0)
    assert set(views.keys()) == {"wrist", "left", "right"}
    validate_robolab_observation(req)


def test_image_layout_composite_quadrants_match_robolab() -> None:
    sim_obs = _fake_sim_obs(hw=(368, 640))
    req, views = build_policy_observation(sim_obs, "open the drawer.", send_composite=True)
    assert IMAGE_KEY in req
    comp = req[IMAGE_KEY]
    assert comp.shape == (*COMPOSITE_HW, 3)
    assert comp.dtype == np.uint8
    # Top 360x640 = wrist (red); bottom-left 180x320 = left (green); bottom-right 180x320 = right (blue).
    assert comp[:360, :, 0].mean() == pytest.approx(200.0, abs=1.0)
    assert comp[:360, :, 1].mean() == pytest.approx(0.0, abs=1.0)
    assert comp[360:, :320, 1].mean() == pytest.approx(180.0, abs=1.0)
    assert comp[360:, 320:, 2].mean() == pytest.approx(220.0, abs=1.0)
    assert np.array_equal(comp, compose_droid_views(views["wrist"], views["left"], views["right"]))
    validate_robolab_observation(req)


def test_image_layout_duplicate_exo1_ablation() -> None:
    sim_obs = _fake_sim_obs(hw=(360, 640))
    req, _ = build_policy_observation(sim_obs, "close the drawer.", duplicate_exo1=True)
    assert np.array_equal(req[VIEW_KEYS[1]], req[VIEW_KEYS[2]])


def test_wire_request_accepted_by_repo_robolab_module() -> None:
    """Verify msgpack-serialized adapter requests pass src/flux_action/serving/robolab.py directly."""
    import sys
    from pathlib import Path

    src_dir = str(Path(__file__).resolve().parents[3] / "src")
    added = src_dir not in sys.path
    if added:
        sys.path.insert(0, src_dir)
    try:
        from flux_action.serving.robolab import observation_image, observation_state

        proto = load_repo_protocol()
        sim_obs = _fake_sim_obs(hw=(368, 640), gripper_qpos=ROBOTIQ_MAX_QPOS * 0.75)
        for send_comp in (False, True):
            req, views = build_policy_observation(sim_obs, "pick up the kettle.", send_composite=send_comp)
            wire_obs = proto.unpackb(proto.packb(req))
            comp = observation_image(wire_obs)
            state = observation_state(wire_obs, ACTION_DIM)
            assert comp.shape == (*COMPOSITE_HW, 3)
            assert comp.dtype == np.uint8
            assert comp[:360, :, 0].mean() == pytest.approx(200.0, abs=1.0)
            assert comp[360:, :320, 1].mean() == pytest.approx(180.0, abs=1.0)
            assert comp[360:, 320:, 2].mean() == pytest.approx(220.0, abs=1.0)
            assert state.shape == (ACTION_DIM,)
            assert state[7] == pytest.approx(0.75, abs=1e-4)
            _ = views
    finally:
        if added and src_dir in sys.path:
            sys.path.remove(src_dir)


# ---------------------------------------------------------------------------
# 2. Gripper direction tests (open/closed both ways, unit + MuJoCo physics)
# ---------------------------------------------------------------------------


def test_gripper_direction_unit_open_and_closed_both_ways() -> None:
    # Sim -> Server (DROID closed_fraction: 0=open, 1=closed)
    assert sim_gripper_qpos_to_closed_fraction([0.0, 0.0]) == pytest.approx(0.0)
    assert sim_gripper_qpos_to_closed_fraction([0.00296, 0.00296]) < 0.01
    assert sim_gripper_qpos_to_closed_fraction([ROBOTIQ_MAX_QPOS / 2.0]) == pytest.approx(0.5, abs=1e-4)
    assert sim_gripper_qpos_to_closed_fraction([ROBOTIQ_MAX_QPOS]) == pytest.approx(1.0)
    assert sim_gripper_qpos_to_closed_fraction([-0.1]) == pytest.approx(0.0)
    assert sim_gripper_qpos_to_closed_fraction([1.5]) == pytest.approx(1.0)

    # Server -> Sim (Robotiq 2F-85 ctrl: 0=open, 255=closed)
    assert closed_fraction_to_sim_gripper_ctrl(0.0).tolist() == pytest.approx([0.0])
    assert closed_fraction_to_sim_gripper_ctrl(1.0).tolist() == pytest.approx([ROBOTIQ_MAX_CTRL])
    assert closed_fraction_to_sim_gripper_ctrl(0.5).tolist() == pytest.approx([127.5])
    assert closed_fraction_to_sim_gripper_ctrl(-0.5).tolist() == pytest.approx([0.0])
    assert closed_fraction_to_sim_gripper_ctrl(1.5).tolist() == pytest.approx([ROBOTIQ_MAX_CTRL])

    # Binary mode preserves direction: below threshold -> open (0), above -> closed (255)
    assert closed_fraction_to_sim_gripper_ctrl(0.2, binary_threshold=0.5).tolist() == pytest.approx([0.0])
    assert closed_fraction_to_sim_gripper_ctrl(0.8, binary_threshold=0.5).tolist() == pytest.approx([255.0])


@requires_robot_assets
def test_gripper_direction_mujoco_franka_droid_physics() -> None:
    """Verify open/closed direction on the real MolmoSpaces franka_droid MuJoCo model."""
    import mujoco

    setup_thor_resource_manager(install_benchmarks=False)
    from molmo_spaces.molmo_spaces_constants import get_robot_path

    model = mujoco.MjModel.from_xml_path(str(get_robot_path("franka_droid") / "model.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    act_id = model.actuator("gripper/fingers_actuator").id
    qpos_adr = model.jnt_qposadr[model.joint("gripper/left_driver_joint").id]
    pad1 = model.geom("gripper/left_pad2").id
    pad2 = model.geom("gripper/right_pad2").id

    def _finger_dist() -> float:
        return max(0.0, float(mujoco.mj_geomDistance(model, data, pad1, pad2, 0.2, None)))

    # Command CLOSED (server closed_fraction = 1.0 -> ctrl = 255.0)
    data.ctrl[act_id] = float(closed_fraction_to_sim_gripper_ctrl(1.0)[0])
    for _ in range(400):
        mujoco.mj_step(model, data)
    closed_dist = _finger_dist()
    closed_frac = sim_gripper_qpos_to_closed_fraction([data.qpos[qpos_adr]])
    assert closed_frac > 0.90, f"Expected closed_fraction > 0.90 after ctrl=255, got {closed_frac}"
    assert closed_dist < 0.015, f"Expected fingers closed (<1.5cm), got {closed_dist}m"

    # Command OPEN (server closed_fraction = 0.0 -> ctrl = 0.0)
    data.ctrl[act_id] = float(closed_fraction_to_sim_gripper_ctrl(0.0)[0])
    for _ in range(400):
        mujoco.mj_step(model, data)
    open_dist = _finger_dist()
    open_frac = sim_gripper_qpos_to_closed_fraction([data.qpos[qpos_adr]])
    assert open_frac < 0.05, f"Expected closed_fraction < 0.05 after ctrl=0, got {open_frac}"
    assert open_dist > closed_dist + 0.05, (
        f"Expected fingers to open visibly: open={open_dist}m vs closed={closed_dist}m"
    )


# ---------------------------------------------------------------------------
# 3. Joint order and limits tests
# ---------------------------------------------------------------------------


@requires_robot_assets
def test_joint_order_and_limits_match_franka_droid_mjcf() -> None:
    import mujoco

    setup_thor_resource_manager(install_benchmarks=False)
    from molmo_spaces.molmo_spaces_constants import get_robot_path

    model = mujoco.MjModel.from_xml_path(str(get_robot_path("franka_droid") / "model.xml"))
    for idx, jname in enumerate(FR3_JOINT_NAMES):
        jid = model.joint(jname).id
        aid = model.actuator(jname).id
        np.testing.assert_allclose(model.jnt_range[jid], FR3_JOINT_LIMITS[idx], atol=1e-4)
        np.testing.assert_allclose(model.actuator_ctrlrange[aid], FR3_JOINT_LIMITS[idx], atol=1e-4)


def test_joint_order_preserved_and_limits_clamped() -> None:
    sentinel = [0.11, -0.22, 0.33, -1.44, 0.55, 2.66, -0.77]
    sim_obs = _fake_sim_obs(hw=(360, 640), arm=sentinel, gripper_qpos=0.4)
    req, _ = build_policy_observation(sim_obs, "pick up the kettle.")
    np.testing.assert_allclose(req["observation/joint_position"], sentinel, atol=1e-6)

    # Below-min and above-max targets are clamped strictly to FR3_JOINT_LIMITS in exact order.
    too_low = FR3_JOINT_LIMITS[:, 0] - 5.0
    too_high = FR3_JOINT_LIMITS[:, 1] + 5.0
    np.testing.assert_allclose(clamp_arm_joints(too_low), FR3_JOINT_LIMITS[:, 0], atol=1e-6)
    np.testing.assert_allclose(clamp_arm_joints(too_high), FR3_JOINT_LIMITS[:, 1], atol=1e-6)

    action_out = action_vec_to_sim_action(np.append(too_high, 1.0))
    np.testing.assert_allclose(action_out["arm"], FR3_JOINT_LIMITS[:, 1], atol=1e-6)
    np.testing.assert_allclose(action_out["gripper"], [255.0], atol=1e-6)

    with pytest.raises(ValueError):
        clamp_arm_joints(np.array([np.nan] * ARM_DOF, dtype=np.float32))
    with pytest.raises(ValueError):
        clamp_arm_joints(np.zeros(6, dtype=np.float32))


# ---------------------------------------------------------------------------
# 4. Response key ('action' vs 'actions') + live OpenPI WS protocol tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["action", "actions"])
def test_extract_action_chunk_handles_both_response_keys(key: str) -> None:
    expected = np.linspace(-0.5, 0.5, 32 * ACTION_DIM, dtype=np.float32).reshape(32, ACTION_DIM)
    out = extract_action_chunk({key: expected, "server_timing": {"infer_ms": 1.2}})
    assert out.shape == (32, ACTION_DIM)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, expected)


def test_extract_action_chunk_rejects_missing_or_invalid() -> None:
    with pytest.raises(KeyError):
        extract_action_chunk({"server_timing": {"infer_ms": 1.0}})
    with pytest.raises(ValueError):
        extract_action_chunk({"action": np.zeros((32, 7), dtype=np.float32)})
    bad = np.zeros((32, ACTION_DIM), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        extract_action_chunk({"action": bad})


@pytest.mark.parametrize("response_key", ["action", "actions"])
def test_end_to_end_ws_protocol_and_chunking(response_key: str) -> None:
    protocol = load_repo_protocol()
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.testing.assert_array_equal(protocol.unpackb(protocol.packb({"x": arr}))["x"], arr)

    sim_obs = _fake_sim_obs(hw=(360, 640))
    with _RunningStandIn(chunk_size=32, response_key=response_key) as srv:
        with OpenPIWebSocketClient(srv.url) as client:
            assert client.server_metadata["is_flux"] is False
            assert client.server_metadata["scripted"] is True
            assert client.server_metadata["response_key"] == response_key

            adapter = FluxRoboLabAdapter(client, steps_per_chunk=4)
            queried_steps = []
            for step in range(9):
                sim_act, views, did_query = adapter.step(sim_obs, "pick up the kettle.")
                if did_query:
                    queried_steps.append(step)
                assert sim_act["arm"].shape == (ARM_DOF,)
                assert sim_act["gripper"].shape == (1,)
                assert np.all(sim_act["arm"] >= FR3_JOINT_LIMITS[:, 0] - 1e-5)
                assert np.all(sim_act["arm"] <= FR3_JOINT_LIMITS[:, 1] + 1e-5)
                assert 0.0 <= float(sim_act["gripper"][0]) <= 255.0
                assert views["wrist"].shape == (*VIEW_HW, 3)
            # Steps 0..3 -> query at 0; 4..7 -> query at 4; 8 -> query at 8.
            assert queried_steps == [0, 4, 8]
            assert len(adapter.queries) == 3


# ---------------------------------------------------------------------------
# 5. Policy identity guard & recorded episode / qpos replay tests
# ---------------------------------------------------------------------------


def test_policy_identity_never_labels_standin_as_flux() -> None:
    from flux_space.sim.run_episode import _resolve_policy_identity

    # Stand-in server metadata or flag must ALWAYS produce ("scripted", None)
    assert _resolve_policy_identity(
        {"policy_name": "scripted_standin_not_flux", "is_flux": False, "scripted": True},
        is_standin_flag=False,
        checkpoint_override="fake-ckpt",
    ) == ("scripted", None)
    assert _resolve_policy_identity(
        {"policy_name": "anything"},
        is_standin_flag=True,
        checkpoint_override="fake-ckpt",
    ) == ("scripted", None)
    # Real FLUX RoboLab server metadata -> ("flux", checkpoint)
    assert _resolve_policy_identity(
        {"serving_setup": {"device": "cuda"}},
        is_standin_flag=False,
        checkpoint_override="black-forest-labs/flux-3-action-droid:variants/gd-fp8r",
    ) == ("flux", "black-forest-labs/flux-3-action-droid:variants/gd-fp8r")
    # Checkpoint reported by the server is enough
    assert _resolve_policy_identity(
        {"serving_setup": {"checkpoint": "ckpt-from-server"}},
        is_standin_flag=False,
        checkpoint_override=None,
    ) == ("flux", "ckpt-from-server")
    # Unknown identity (no checkpoint anywhere) is rejected, never counted as FLUX
    with pytest.raises(ValueError, match="Cannot identify the policy"):
        _resolve_policy_identity({"serving_setup": {}}, is_standin_flag=False, checkpoint_override=None)


def test_recorded_episode_outputs_and_qpos_replay() -> None:
    """Verify web-page output format and that replaying trajectory.npz reproduces video.mp4."""
    import json

    from flux_space.sim.assets import OUTPUTS_DIR
    from flux_space.sim.replay import verify_trajectory_replay

    ep_dir = OUTPUTS_DIR / "pick_ep000_standin"
    if not ep_dir.is_dir():
        pytest.skip(f"Example recording {ep_dir} not present")

    for fname in ("video.mp4", "inputs.mp4", "poster.jpg", "trajectory.npz", "result.json"):
        assert (ep_dir / fname).is_file(), f"Missing {fname}"

    # Verify faststart (moov atom before mdat) on both browser MP4s
    for mp4 in ("video.mp4", "inputs.mp4"):
        raw = (ep_dir / mp4).read_bytes()
        moov, mdat = raw.find(b"moov"), raw.find(b"mdat")
        assert 0 <= moov < mdat, f"{mp4} is not faststart (moov={moov}, mdat={mdat})"

    res = json.loads((ep_dir / "result.json").read_text())
    for key in (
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
        "scene_rebuild",
    ):
        assert key in res, f"result.json missing {key!r}"
    assert res["policy"] == "scripted"
    assert res["checkpoint"] is None

    rep = verify_trajectory_replay(ep_dir, frame_idx=24)
    assert rep["mean_abs_pixel_diff"] < 4.0
    assert rep["psnr_db"] > 32.0


# ---------------------------------------------------------------------------
# 6. Geometry-only exo_camera_2 selection & replay preservation tests
# ---------------------------------------------------------------------------


def test_exo_camera_2_candidates_are_right_side_right_handed_and_aimed_at_workspace() -> None:
    from scipy.spatial.transform import Rotation as R

    from flux_space.sim.cameras import (
        EXO_CAMERA_2_CANDIDATES,
        WORKSPACE_LOOKAT_LOCAL,
        make_exo_camera_2_spec,
    )

    assert EXO_CAMERA_2_CANDIDATES[0][0] == "default"
    lookat = np.asarray(WORKSPACE_LOOKAT_LOCAL, dtype=np.float64)
    for cname, spec in EXO_CAMERA_2_CANDIDATES:
        off = np.asarray(spec["camera_offset"], dtype=np.float64)
        assert off[1] < 0.0, f"{cname} must stay on robot right side (y < 0), got {off}"
        rot = R.from_quat(spec["camera_quaternion"], scalar_first=True).as_matrix()
        assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-5)
        fwd = -rot[:, 2]
        up = rot[:, 1]
        assert up[2] > 0.5, f"{cname} must be upright (up.z > 0.5), got {up}"
        if cname != "default":
            expected_fwd = (lookat - off) / np.linalg.norm(lookat - off)
            np.testing.assert_allclose(fwd, expected_fwd, atol=1e-4)

    custom = make_exo_camera_2_spec([0.0, -0.4, 0.7])
    assert custom["camera_offset"] == [0.0, -0.4, 0.7]
    assert custom["fov"] == 71.0


@requires_benchmarks("pick", "open")
def test_exo_camera_2_auto_selection_clear_blocked_and_unresolved() -> None:
    from flux_space.sim.cameras import EXO_CAMERA_2_DEFAULT_SPEC
    from flux_space.sim.replay import build_episode_task

    # 1. Clear scene keeps default unchanged.
    task, _obs0, _ep, _ = build_episode_task(
        task_set="pick", episode_idx=0, seed=0, auto_select_exo2=True, max_steps=1
    )
    try:
        sel = task._exo_camera_2_selection
        assert sel["candidate_name"] == "default"
        assert sel["changed_from_default"] is False
        assert sel["resolved"] is True
        assert task._exo_camera_2_spec["camera_offset"] == EXO_CAMERA_2_DEFAULT_SPEC["camera_offset"]
    finally:
        task.close()

    # 2. Blocked corner scene (open_ep000) moves to first clear right-side fallback and refreshes obs0.
    task, obs0, _ep, _ = build_episode_task(
        task_set="open", episode_idx=0, seed=0, auto_select_exo2=True, max_steps=1
    )
    try:
        sel = task._exo_camera_2_selection
        assert sel["changed_from_default"] is True
        assert sel["resolved"] is True
        assert sel["candidate_name"] == "right_back_high"
        assert sel["chosen_metrics"]["clear"] is True
        assert sel["chosen_metrics"]["target_vis"] >= 0.0005
        assert sel["chosen_metrics"]["gripper_vis"] >= 0.005
        # Verify obs0["exo_camera_2"] matches the updated camera directly.
        rendered = task.env.render_rgb_frame("exo_camera_2")
        assert np.abs(obs0["exo_camera_2"].astype(np.float32) - rendered.astype(np.float32)).mean() < 1.0
    finally:
        task.close()

    # 3. Unresolvable wall scene (pick_ep006) keeps default and marks resolved=False.
    task, _obs0, _ep, _ = build_episode_task(
        task_set="pick", episode_idx=6, seed=6, auto_select_exo2=True, max_steps=1
    )
    try:
        sel = task._exo_camera_2_selection
        assert sel["candidate_name"] == "default"
        assert sel["changed_from_default"] is False
        assert sel["resolved"] is False
    finally:
        task.close()


@requires_benchmarks("open")
def test_non_default_exo_camera_2_recorded_and_replayed() -> None:
    import json
    import shutil

    from flux_space.sim.assets import TMP_DIR
    from flux_space.sim.replay import load_episode_model
    from flux_space.sim.run_episode import run_episode

    tmp_ep_dir = TMP_DIR / "test_exo2_replay_ep"
    if tmp_ep_dir.exists():
        shutil.rmtree(tmp_ep_dir)
    try:
        with _RunningStandIn(chunk_size=32) as srv:
            res = run_episode(
                task_set="open",
                episode_idx=0,
                server_url=srv.url,
                output_dir=tmp_ep_dir,
                seed=0,
                steps_per_chunk=2,
                max_steps=2,
                is_standin=True,
                auto_exo2_camera=True,
            )
        saved = json.loads((tmp_ep_dir / "result.json").read_text())
        assert saved["exo_camera_2_selection"]["candidate_name"] == "right_back_high"
        assert saved["exo_camera_2_selection"]["changed_from_default"] is True
        assert saved["scene_rebuild"]["exo_camera_2_spec"]["camera_offset"] == [-0.18, -0.32, 0.82]

        model, data, ctx = load_episode_model(tmp_ep_dir)
        try:
            cam = ctx["task"].env.camera_manager.registry["exo_camera_2"]
            np.testing.assert_allclose(cam.camera_offset, [-0.18, -0.32, 0.82], atol=1e-4)
            _ = (model, data, res)
        finally:
            ctx["task"].close()
    finally:
        if tmp_ep_dir.exists():
            shutil.rmtree(tmp_ep_dir)
