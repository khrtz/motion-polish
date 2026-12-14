import numpy as np
import pytest

from motion_polish import synthetic
from motion_polish.stages.retarget import RetargetSettings, leg_scale, retarget


def _dirs(m, pairs):
    p = m.positions()
    sk = m.skeleton
    out = []
    for a, b in pairs:
        d = p[:, sk.role(b)] - p[:, sk.role(a)]
        out.append(d / np.linalg.norm(d, axis=-1, keepdims=True))
    return np.stack(out, 1)


PAIRS = [("upper_leg_l", "lower_leg_l"), ("lower_leg_r", "foot_r"), ("upper_arm_l", "lower_arm_l"),
         ("lower_arm_r", "hand_r"), ("spine", "chest"), ("neck", "head")]


@pytest.mark.parametrize("kw", [dict(), dict(arm_angle_deg=45.0), dict(roll_deg=40.0), dict(scale=1.2)])
def test_bone_directions_follow_the_source(walk, kw):
    m, _ = walk
    tgt = synthetic.humanoid(**kw)
    r = retarget(m, tgt, RetargetSettings(feet="rest", align_facing="none", start_at_origin=False, height="keep"))
    ang = np.degrees(np.arccos(np.clip(np.sum(_dirs(m, PAIRS) * _dirs(r, PAIRS), -1), -1, 1)))
    assert ang.max() < 1e-3


def test_target_bone_lengths_are_kept(walk):
    m, _ = walk
    tgt = synthetic.humanoid(scale=0.8, arm_angle_deg=30)
    r = retarget(m, tgt)
    rest, _ = tgt.rest_world()
    p = r.positions()
    for j, par in enumerate(tgt.parents):
        if par >= 0 and j != r.carrier():      # the hips move away from the root bone
            want = np.linalg.norm(rest[j] - rest[par])
            np.testing.assert_allclose(np.linalg.norm(p[:, j] - p[:, par], axis=-1), want, atol=1e-9)


def test_roll_is_carried(walk):
    """A twisted forearm in the source twists the target forearm by the same amount even when
    the two rest poses roll the bone differently."""
    from motion_polish import quat as Q
    m, _ = walk
    m = m.copy()
    j = m.skeleton.role("lower_arm_l")
    m.rotations[:, j] = Q.mul(m.rotations[:, j], Q.from_axis_angle(np.array([1.0, 0, 0]), np.radians(60)))
    tgt = synthetic.humanoid(roll_deg=35.0)
    r = retarget(m, tgt, RetargetSettings(feet="rest", align_facing="none", start_at_origin=False, height="keep"))
    _, ws = m.fk()
    _, wt = r.fk()
    _, rs = m.skeleton.rest_world()
    _, rt = tgt.rest_world()
    ds = Q.mul(ws[:, j], Q.inv(rs[j]))
    dt = Q.mul(wt[:, tgt.role("lower_arm_l")], Q.inv(rt[tgt.role("lower_arm_l")]))
    assert np.degrees(Q.angle(ds, dt)).max() < 1e-3


def test_hips_path_scales_with_leg_length(walk):
    m, _ = walk
    tgt = synthetic.humanoid(scale=0.5)
    r = retarget(m, tgt, RetargetSettings(height="keep", start_at_origin=False))
    assert leg_scale(m.skeleton, tgt) == pytest.approx(0.5)
    hs, ht = m.hips_world(), r.hips_world()
    np.testing.assert_allclose(ht[-1, 2] - ht[0, 2], 0.5 * (hs[-1, 2] - hs[0, 2]), rtol=1e-6)


def test_missing_roles_are_reported(walk):
    m, _ = walk
    tgt = synthetic.humanoid(bone_map={"hips": "pelvis"})
    with pytest.raises(ValueError, match="lacks roles"):
        retarget(m, tgt)
