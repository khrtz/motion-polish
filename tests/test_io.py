import os

import numpy as np
import pytest

from motion_polish import synthetic
from motion_polish.io import (from_positions, from_smpl, load, load_bvh, load_skeleton, write_bvh, write_glb)
from motion_polish.io.asf_amc import load_asf_amc
from motion_polish.skeleton import SMPL_JOINTS, SMPL_PARENTS

from conftest import UAL


def _same_positions(a, b):
    idx = [b.skeleton.index(n) for n in a.skeleton.names]
    return np.abs(a.positions() - b.positions()[:, idx]).max()


def test_bvh_roundtrip(tmp_path, walk):
    m, _ = walk
    p = tmp_path / "w.bvh"
    write_bvh(m, p)
    back = load_bvh(p, bone_map="ual")
    assert back.fps == pytest.approx(m.fps, rel=1e-6)
    assert _same_positions(m, back) < 1e-4


def test_glb_skeleton_roundtrip(tmp_path, walk):
    m, _ = walk
    p = tmp_path / "w.glb"
    write_glb(m, p, extras={"k": 1})
    back = load(p)
    assert back.loop is False or back.loop is True
    assert _same_positions(m, back) < 1e-5


def test_glb_template_keeps_mesh_and_replaces_animations(tmp_path):
    from motion_polish.io.gltf import animation_names, read_document
    m = load(UAL, animation="Walk_Loop")
    m.name = "my_walk_loop"
    p = tmp_path / "out.glb"
    write_glb(m, p, template=UAL)
    assert animation_names(p) == ["my_walk_loop"]
    doc, _ = read_document(p)
    assert doc["meshes"] and doc["skins"]
    back = load(p)
    assert _same_positions(m, back) < 1e-5
    assert back.loop                    # Godot naming rule: ends with "loop"
    assert os.path.getsize(p) < os.path.getsize(UAL)


def test_asf_amc_reader(tmp_path):
    asf = """:version 1.10
:name t
:units
  mass 1.0
  length 0.45
  angle deg
:root
   order TX TY TZ RX RY RZ
   axis XYZ
   position 0 0 0
   orientation 0 0 0
:bonedata
  begin
     id 1
     name lfemur
     direction 0 -1 0
     length 7.5
     axis 0 0 20  XYZ
    dof rx ry rz
    limits (-160.0 20.0)
           (-70.0 70.0)
           (-60.0 70.0)
  end
  begin
     id 2
     name ltibia
     direction 0 -1 0
     length 7.5
     axis 0 0 20  XYZ
    dof rx
    limits (-10.0 170.0)
  end
:hierarchy
  begin
    root lfemur
    lfemur ltibia
  end
"""
    amc = ":FULLY-SPECIFIED\n:DEGREES\n1\nroot 0 10 0 0 0 0\nlfemur 0 0 0\nltibia 0\n2\nroot 0 10 0 0 0 0\nlfemur 90 0 0\nltibia 0\n"
    (tmp_path / "t.asf").write_text(asf)
    (tmp_path / "t_01.amc").write_text(amc)
    m = load_asf_amc(tmp_path / "t.asf", tmp_path / "t_01.amc", bone_map={})
    assert m.skeleton.names == ["root", "lfemur", "ltibia", "ltibia_End"]
    p = m.positions()
    unit = 0.0254 / 0.45
    np.testing.assert_allclose(p[0, 0], [0, 10 * unit, 0], atol=1e-9)
    np.testing.assert_allclose(p[0, 3], [0, (10 - 15) * unit, 0], atol=1e-9)   # straight down
    # thigh turned 90 deg about its axis frame's x: a = (cos 20, sin 20, 0), so the straight
    # leg (0, -1, 0) goes to (-sin cos, -sin^2, -cos)
    c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
    np.testing.assert_allclose(p[1, 3] - p[1, 1], 15 * unit * np.array([-s * c, -s * s, -c]), atol=1e-9)


def test_from_positions_recovers_a_rigid_clip(walk):
    m, _ = walk
    sk = m.skeleton
    pos = m.positions()[:, 1:]                 # drop the static root bone: the pelvis is the root
    parents = [p - 1 for p in sk.parents[1:]]
    back = from_positions(pos, sk.names[1:], parents, m.fps, bone_map="ual")
    assert back.meta["fit_error_mm"] < 0.5
    assert np.abs(back.positions() - pos).max() < 2e-3


def test_smpl_from_rest_joints_and_from_posed_joints():
    rng = np.random.default_rng(0)
    k = 22
    rest = np.zeros((k, 3))
    par = SMPL_PARENTS[:k]
    for j in range(1, k):
        rest[j] = rest[par[j]] + rng.normal(0, 0.1, 3) + np.array([0, 0.1, 0])
    f = 5
    poses = rng.normal(0, 0.2, (f, 3 * k))
    trans = rng.normal(0, 0.1, (f, 3))
    a = from_smpl(poses, trans, 30, rest_joints=rest)
    b = from_smpl(poses, trans, 30, joints=a.positions())
    np.testing.assert_allclose(a.positions(), b.positions(), atol=1e-9)
    assert a.skeleton.names == list(SMPL_JOINTS[:k])
    with pytest.raises(ValueError, match="not included"):
        from_smpl(poses, trans, 30)


def test_load_skeleton_of_ual():
    sk = load_skeleton(UAL)
    assert sk.has_role("hips") and sk.roles["toes_l"] == "ball_l"
    assert 0.8 < sk.leg_length() < 0.9
