import numpy as np

from motion_polish import audit as AU
from motion_polish import degrade, synthetic
from motion_polish.stages.floor import fix_floor
from motion_polish.stages.footlock import contact_point, detect_contacts, lock_feet
from motion_polish.stages.ik import solve_two_bone
from motion_polish.stages.rom import RomSettings, clamp_rom, flexion
from motion_polish.stages.smoothing import SmoothSettings, smooth
from motion_polish.stages.twist import fix_rotations


def planted_motion(m, contacts, axes=(0, 1, 2)):
    """Largest frame-to-frame movement (m) of each contact point while truly planted."""
    p = m.positions()[..., list(axes)]
    out = 0.0
    for s in "lr":
        j = contact_point(m, s)
        c = np.asarray(contacts[s])
        both = c[1:] & c[:-1]
        if both.any():
            out = max(out, float(np.linalg.norm(np.diff(p[:, j], axis=0), axis=-1)[both].max()))
    return out


def test_two_bone_ik_reaches_and_keeps_lengths():
    hip = np.array([[0, 1.0, 0]])
    knee = np.array([[0, 0.55, 0.05]])
    ankle = np.array([[0, 0.1, 0]])
    tgt = np.array([[0.1, 0.2, 0.2]])
    k2, a2 = solve_two_bone(hip, knee, ankle, tgt, np.array([0, 0, 1.0]))
    np.testing.assert_allclose(a2, tgt, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(k2 - hip), np.linalg.norm(knee - hip), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(a2 - k2), np.linalg.norm(ankle - knee), atol=1e-12)
    assert k2[0, 2] > 0.1           # knee in front


def test_stable_pole_keeps_a_straight_knee_from_flipping():
    hip = np.zeros((40, 3)) + [0, 1.0, 0]
    t = np.linspace(0, 1, 40)
    noise = np.random.default_rng(0).normal(0, 1e-4, (40, 3))
    knee = np.stack([np.zeros(40), np.full(40, 0.55), np.zeros(40)], 1) + noise   # straight leg
    ankle = np.stack([np.zeros(40), np.full(40, 0.1), np.zeros(40)], 1)
    tgt = ankle + np.stack([np.zeros(40), 0.02 * t, np.zeros(40)], 1)
    k_free, _ = solve_two_bone(hip, knee, ankle, tgt, None)
    k_pole, _ = solve_two_bone(hip, knee, ankle, tgt, np.array([0, 0, 1.0]))
    flips_free = np.sum(np.sign(k_free[1:, 2]) != np.sign(k_free[:-1, 2]))
    assert flips_free > 3
    assert np.all(k_pole[:, 2] > 0)


def test_contact_detection_matches_truth(walk):
    m, truth = walk
    # a sliding clip, and a sliding noisy clip after the smoothing stage (the pipeline's order)
    for clip in (degrade.slide(m), smooth(degrade.jitter(degrade.slide(m), rot_deg=1.0, pos_mm=3.0, seed=1))):
        d = detect_contacts(clip)
        for s in "lr":
            assert np.mean(d[s] == truth[s]) > 0.9


def test_footlock_holds_planted_feet(walk):
    m, truth = walk
    bad = degrade.slide(m, 0.7)
    assert planted_motion(bad, truth) > 0.01
    fixed, contacts = lock_feet(bad)
    both = {s: np.asarray(truth[s]) & contacts[s] for s in "lr"}
    assert planted_motion(fixed, both) < 1e-6
    assert AU.audit(fixed)["foot_slide_total"].value < 0.25 * AU.audit(bad)["foot_slide_total"].value


def test_smoothing_removes_jitter_and_keeps_contacts(walk):
    m, truth = walk
    noisy = degrade.jitter(m, rot_deg=1.0, pos_mm=3.0, seed=3)
    sm = smooth(noisy)
    assert AU.jitter(sm) < 0.5 * AU.jitter(noisy)
    # the contacts found after smoothing still match the truth ...
    d = detect_contacts(sm)
    for s in "lr":
        assert np.mean(d[s] == truth[s]) > 0.9
    # ... and after the lock the planted feet do not slide; height noise is mostly flattened
    locked, c = lock_feet(sm)
    both = {s: np.asarray(truth[s]) & c[s] for s in "lr"}
    assert planted_motion(locked, both, axes=(0, 2)) < 1e-6
    assert planted_motion(locked, both, axes=(1,)) < 0.005


def test_all_filters_run_and_loops_stay_closed(walk):
    m, _ = walk
    for method in ("savgol", "butterworth", "gaussian", "one_euro"):
        s = smooth(degrade.jitter(m, seed=2), SmoothSettings(method=method))
        assert np.all(np.isfinite(s.rotations))
        np.testing.assert_allclose(np.abs(np.sum(s.rotations[0] * s.rotations[-1], -1)), 1.0, atol=1e-9)


def test_twist_flips_are_repaired(walk):
    m, _ = walk
    bad = degrade.twist_flips(m)
    assert AU.audit(bad)["twist_flip"].value > 150
    fixed = fix_rotations(bad)
    assert AU.audit(fixed)["twist_flip"].value <= AU.audit(m)["twist_flip"].value + 1.0
    assert fixed.meta["twist"]["repaired"] >= 2


def test_quaternion_sign_flips_are_removed(walk):
    m, _ = walk
    bad = m.copy()
    bad.rotations[5::3] *= -1
    fixed = fix_rotations(bad)
    assert np.all(np.sum(fixed.rotations[1:] * fixed.rotations[:-1], -1) > 0)
    np.testing.assert_allclose(fixed.positions(), m.positions(), atol=1e-9)


def test_floor_penetration_is_removed(walk):
    m, _ = walk
    bad = degrade.sink(m, 30.0)
    assert AU.audit(bad)["floor_penetration"].value > 25
    assert AU.audit(fix_floor(bad))["floor_penetration"].value < 0.5


def test_rom_limits_hinges(walk):
    m, _ = walk
    sk = m.skeleton
    out = clamp_rom(m, RomSettings(knee_max_deg=20.0))
    p = out.positions()
    for s in "lr":
        fl = flexion(*(p[:, sk.role(f"{r}_{s}")] for r in ("upper_leg", "lower_leg", "foot")))
        assert fl.max() <= 20.0 + 1e-6
