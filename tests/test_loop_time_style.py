import numpy as np
import pytest

from motion_polish import audit as AU
from motion_polish import degrade, synthetic
from motion_polish.stages.accents import AccentSettings, accentuate
from motion_polish.stages.footlock import lock_feet
from motion_polish.stages.loop import LoopSettings, find_loop, make_loop
from motion_polish.stages.overlap import OverlapSettings, angular_speed, best_lag, overlap
from motion_polish.stages.retime import RetimeSettings, retime, travel_speed


def test_find_loop_finds_whole_cycles():
    m, _ = synthetic.walk(cycles=2.6, loop=False)
    a, b, cost = find_loop(m, LoopSettings(min_s=0.6, max_s=2.6))
    n = b - a
    assert n % 30 in (0, 1, 29)        # a whole number of 1 s cycles at 30 fps
    assert cost < 0.01


def test_make_loop_closes_a_seam():
    m, _ = synthetic.walk(cycles=2.6, loop=False)
    bad = degrade.seam(m, deg=12.0)
    out = make_loop(bad)
    assert out.loop
    assert AU.audit(out)["loop_seam"].value < 0.5
    # the seam blend stays local: the first half of the loop is untouched
    a = out.meta["loop"]["start_frame"]
    half = out.n_frames // 2
    np.testing.assert_allclose(out.rotations[:half], bad.rotations[a:a + half], atol=1e-9)


def test_retime_reaches_the_speed_without_more_slide(walk):
    from motion_polish.stages.footlock import contact_point
    m, truth = walk
    out = retime(m, RetimeSettings(speed=1.4))
    assert travel_speed(out) == pytest.approx(1.4, rel=0.02)
    rate = out.meta["retime"]["rate"]
    # inside every true stance the planted ball still does not move (uniform time scaling); new
    # frames fall between the old ones, and slerping the leg's rotations there moves a planted
    # point by under a millimetre per frame
    p = out.positions()
    for s in "lr":
        c = np.asarray(truth[s])
        inner = c & np.roll(c, 1) & np.roll(c, -1) & np.roll(c, 2) & np.roll(c, -2)
        src_frame = np.arange(out.n_frames) * rate
        k = np.clip(np.round(src_frame).astype(int), 0, len(c) - 1)
        sel = inner[k]
        sel = sel & np.roll(sel, 1) & np.roll(sel, -1)   # central differences stay inside
        v = np.linalg.norm(np.gradient(p[:, contact_point(out, s), :][:, [0, 2]], axis=0), axis=-1) * out.fps
        assert v[sel].max() < 0.02 * 1.4
    # and after the foot lock (the pipeline's order) the audit's slide is no worse than before
    before = AU.audit(m)
    after = AU.audit(lock_feet(out)[0])
    assert after["foot_slide_moving"].value <= before["foot_slide_moving"].value + 1e-3
    assert after["foot_speed_ratio"].passed


def test_retime_beyond_the_rate_limit_uses_stride_then_footlock_holds(walk):
    m, truth = walk
    out = retime(m, RetimeSettings(speed=1.65, max_rate=1.2, max_stride_change=0.15))
    assert out.meta["retime"]["rate"] == pytest.approx(1.2, rel=0.03)
    assert out.meta["retime"]["stride_scale"] > 1.1
    fixed, _ = lock_feet(out)
    assert AU.audit(fixed)["foot_slide_moving"].value < 0.1


def test_overlap_delays_children():
    m = synthetic.swing()
    sk = m.skeleton
    out = overlap(m, OverlapSettings(lag_s=1 / 30, amount=1.0, max_deg=90.0))
    lag = out.meta["overlap"]["lag_frames"]
    key = f"{sk.names[sk.role('lower_arm_r')]}->{sk.names[sk.role('hand_r')]}"
    assert lag[key]["before"] == 0 and lag[key]["after"] >= 1
    # the hand trails the upper arm by more frames than the forearm does
    up, lo, hand = (sk.role(r) for r in ("upper_arm_r", "lower_arm_r", "hand_r"))
    assert best_lag(angular_speed(out, up), angular_speed(out, hand)) > best_lag(angular_speed(out, up), angular_speed(out, lo))


def test_overlap_change_is_capped():
    from motion_polish import quat as Q
    m = synthetic.swing()
    out = overlap(m, OverlapSettings(amount=1.0, lag_s=0.2, max_deg=5.0))
    assert np.degrees(Q.angle(m.rotations, out.rotations)).max() <= 5.0 + 1e-6


def test_accents_add_anticipation_and_overshoot():
    from motion_polish import quat as Q
    m = synthetic.swing()
    j = m.skeleton.role("upper_arm_r")
    out = accentuate(m, AccentSettings(anticipation=0.6, overshoot=0.6, max_deg=30))
    # rotation of the arm away from its start, signed by the move direction
    start = m.rotations[0, j]
    move = Q.log(Q.mul(Q.inv(start), m.rotations[:, j]))
    axis = move[np.argmax(np.linalg.norm(move, axis=-1))]
    axis /= np.linalg.norm(axis)
    x0 = move @ axis
    x1 = Q.log(Q.mul(Q.inv(start), out.rotations[:, j])) @ axis
    t = np.arange(m.n_frames) / m.fps
    pre = (t > 0.1) & (t < 0.25)          # just before the first lift at 0.25 s
    post = (t > 0.45) & (t < 0.7)         # just after it arrives
    assert x1[pre].min() < x0[pre].min() - np.radians(1)    # dips the other way first
    assert x1[post].max() > x0[post].max() + np.radians(1)  # passes the target
    assert np.degrees(Q.angle(m.rotations, out.rotations)).max() <= 30 + 1e-6
