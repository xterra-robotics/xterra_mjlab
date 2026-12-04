"""CPU-only checks for the SvanM2 (M2.4) MJCF asset.

Needs only ``mujoco`` + ``numpy`` (no mjlab / CUDA), so it runs anywhere:

    pytest tests/test_svanm2_asset.py
"""

from __future__ import annotations

import ast
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

ASSET = Path(__file__).resolve().parents[1] / "xterra_mjlab" / "assets" / "svanm2"
XML = ASSET / "xml" / "svanm2_mjlab.xml"
URDF = ASSET / "urdf" / "svanm2.urdf"
CONSTANTS = ASSET / "constants.py"

LEGS = ("FL", "FR", "RL", "RR")
STAGES = ("hip", "thigh", "calf")
JOINTS = tuple(f"{leg}_{s}_joint" for leg in LEGS for s in STAGES)


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(XML))


@pytest.fixture(scope="module")
def urdf():
    return ET.parse(URDF).getroot()


def _vec(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.split()])


def _urdf_inertial(root, link: str):
    i = root.find(f"link[@name='{link}']/inertial")
    a = {k: float(v) for k, v in i.find("inertia").attrib.items()}
    I = np.array(
        [[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]]
    )
    return float(i.find("mass").get("value")), _vec(i.find("origin").get("xyz")), I


def _init_state() -> tuple[tuple[float, float, float], dict[str, float]]:
    """Read INIT_STATE pos/joint_pos literals from constants.py without importing mjlab."""
    tree = ast.parse(CONSTANTS.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "INIT_STATE" for t in node.targets
        ):
            kw = {k.arg: k.value for k in node.value.keywords}
            return ast.literal_eval(kw["pos"]), ast.literal_eval(kw["joint_pos"])
    raise AssertionError("INIT_STATE not found in constants.py")


def _body_inertia_in_body_frame(model, body: str):
    b = model.body(body).id
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.body_iquat[b])
    R = R.reshape(3, 3)
    return model.body_mass[b], model.body_ipos[b].copy(), R @ np.diag(model.body_inertia[b]) @ R.T


def _set_stance(model, data, joint_pos: dict[str, float], base_z: float):
    data.qpos[:] = 0.0
    data.qpos[2] = base_z
    data.qpos[3] = 1.0
    for name in JOINTS:
        val = next(v for pat, v in joint_pos.items() if re.fullmatch(pat, name))
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = val


def test_compiles_with_expected_structure(model):
    assert model.nu == 12
    assert [model.actuator(i).name for i in range(model.nu)] == [j.removesuffix("_joint") for j in JOINTS]
    hinge = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    assert hinge == list(JOINTS)
    for leg in LEGS:
        for kind in ("geom", "site"):
            getattr(model, kind)(f"{leg}_foot")
        for body in ("hip_link", "thigh_link", "shank_link"):
            model.body(f"{leg}_{body}")


def test_total_mass_matches_urdf(model, urdf):
    urdf_total = sum(float(m.get("value")) for m in urdf.iter("mass"))
    assert sum(model.body_mass) == pytest.approx(urdf_total, rel=1e-6)


@pytest.mark.parametrize("leg", LEGS)
def test_link_inertials_match_urdf(model, urdf, leg):
    for urdf_link, body in ((f"{leg}_hip_link", f"{leg}_hip_link"), (f"{leg}_thigh_link", f"{leg}_thigh_link")):
        m, c, I = _urdf_inertial(urdf, urdf_link)
        bm, bc, bI = _body_inertia_in_body_frame(model, body)
        assert bm == pytest.approx(m, rel=1e-6)
        np.testing.assert_allclose(bc, c, atol=1e-7)
        np.testing.assert_allclose(bI, I, atol=1e-8)

    # Shank = URDF calf + foot (foot frame offset by the fixed foot joint).
    mc, cc, Ic = _urdf_inertial(urdf, f"{leg}_calf_link")
    mf, cf, If = _urdf_inertial(urdf, f"{leg}_foot")
    off = _vec(urdf.find(f"joint[@name='{leg}_foot_joint']/origin").get("xyz"))
    cf = cf + off
    M = mc + mf
    C = (mc * cc + mf * cf) / M
    I = np.zeros((3, 3))
    for m, c, Ii in ((mc, cc, Ic), (mf, cf, If)):
        d = c - C
        I += Ii + m * (d @ d * np.eye(3) - np.outer(d, d))
    bm, bc, bI = _body_inertia_in_body_frame(model, f"{leg}_shank_link")
    assert bm == pytest.approx(M, rel=1e-6)
    np.testing.assert_allclose(bc, C, atol=1e-7)
    np.testing.assert_allclose(bI, I, atol=1e-8)


def test_joint_ranges_match_urdf(model, urdf):
    for name in JOINTS:
        lim = urdf.find(f"joint[@name='{name}']/limit")
        lo, hi = float(lim.get("lower")), float(lim.get("upper"))
        np.testing.assert_allclose(model.jnt_range[model.joint(name).id], (lo, hi), atol=1e-6)
    # Hardware bridge hip guard is +/-0.785 rad.
    assert model.jnt_range[model.joint("FL_hip_joint").id][1] == pytest.approx(0.785398, abs=1e-6)


def test_required_sensors_present(model):
    for name in ("imu_ang_vel", "imu_lin_vel", "imu_orientation"):
        model.sensor(name)


def test_collision_geoms_not_in_terrain_group(model):
    """Robot collision geoms must stay out of group 0 (ray/height sensors treat it as terrain)."""
    for g in range(model.ngeom):
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            assert model.geom_group[g] == 3, f"collision geom {g} ({model.geom(g).name!r}) in group {model.geom_group[g]}"


def test_foot_site_at_sphere_centre(model):
    for leg in LEGS:
        np.testing.assert_allclose(model.site(f"{leg}_foot").pos, model.geom(f"{leg}_foot").pos)


def test_stance_height_and_spawn_clearance(model):
    pos, joint_pos = _init_state()
    data = mujoco.MjData(model)
    _set_stance(model, data, joint_pos, base_z=1.0)
    mujoco.mj_forward(model, data)
    bottoms = [data.geom(f"{l}_foot").xpos[2] - model.geom(f"{l}_foot").size[0] for l in LEGS]
    stance = 1.0 - max(bottoms)
    assert 0.32 < stance < 0.345, stance
    assert pos[2] >= stance, "robot spawns with feet below the ground"
    assert pos[2] - stance < 0.03, "spawn height drops the robot from too high"


def test_no_self_contacts_near_stance(model):
    _, joint_pos = _init_state()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for _ in range(500):
        _set_stance(model, data, joint_pos, base_z=1.0)
        for name in JOINTS:
            j = model.joint(name).id
            adr = model.jnt_qposadr[j]
            lo, hi = model.jnt_range[j]
            data.qpos[adr] = np.clip(data.qpos[adr] + rng.uniform(-0.3, 0.3), lo, hi)
        mujoco.mj_forward(model, data)
        assert data.ncon == 0, [
            (model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name)
            for c in data.contact[: data.ncon]
        ]
