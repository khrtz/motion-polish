"""Overlap (follow-through): each link of a chain trails the one before it.

Animators get drag by offsetting keys: the chest moves a frame after the hips, the neck after the
chest, the head after the neck; the forearm after the upper arm, the hand after the forearm. Link
``k`` of a chain (counting from 1 after the chain's first joint) takes its rotation from
``k * lag_s`` earlier, blended with the original by ``amount``:

* ``mode="world"`` (default) delays the link's *world* rotation, then converts back to local, so a
  link trails everything above it: when the torso turns, the head arrives a little later.
* ``mode="local"`` delays the local rotation curve only (what offsetting the keys of the local
  channels in a DCC does); inherited motion still arrives at once.
 Loops wrap around; non-loops hold
the first frame. The change per joint is capped at ``max_deg`` (the delayed rotation is pulled
back toward the original where it would differ more), so a fast move cannot be bent out of shape.

Legs are left alone (they carry the contacts). The stage measures what it did:
``meta["overlap"]["lag_frames"]`` holds, per chain link, the lag (frames) at which the link's
world angular speed best matches its parent's, before and after.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray


@dataclass(frozen=True)
class OverlapSettings:
    #: Delay per link (s). One frame at 30 fps per link is the common "offset by a frame" rule.
    lag_s: float = 1.0 / 30.0
    #: Blend between the original (0) and the delayed rotation (1).
    amount: float = 0.6
    #: Largest change of any joint's local rotation (deg).
    max_deg: float = 12.0
    #: ``"world"`` or ``"local"`` (see the module notes).
    mode: str = "world"
    #: Chains as lists of roles, root to tip. The first joint is not delayed.
    chains: tuple[tuple[str, ...], ...] = (
        ("hips", "spine", "chest", "upper_chest", "neck", "head"),
        ("upper_chest", "shoulder_l", "upper_arm_l", "lower_arm_l", "hand_l"),
        ("upper_chest", "shoulder_r", "upper_arm_r", "lower_arm_r", "hand_r"),
    )


DEFAULT_OVERLAP = OverlapSettings()


def _delayed(r: FloatArray, shift: float, loop: bool) -> FloatArray:
    """``r`` (F, 4) sampled ``shift`` frames earlier (fractional, slerp)."""
    f = len(r)
    x = np.arange(f) - shift
    if loop:
        period = f - 1
        x = np.mod(x, period)
    else:
        x = np.clip(x, 0, f - 1)
    i0 = np.clip(np.floor(x).astype(int), 0, f - 2)
    u = x - i0
    return Q.slerp(r[i0], r[i0 + 1], u)


def angular_speed(motion: Motion, j: int, world: FloatArray | None = None) -> FloatArray:
    """World angular speed (rad/s) of joint ``j`` per frame."""
    r = (motion.fk()[1] if world is None else world)[:, j]
    return np.concatenate([[0.0], Q.angle(r[:-1], r[1:])]) * motion.fps


def best_lag(a: FloatArray, b: FloatArray, max_lag: int = 8) -> int:
    """Lag (frames) of ``b`` behind ``a`` maximising their correlation."""
    a = a - a.mean()
    b = b - b.mean()
    best, arg = -np.inf, 0
    for k in range(-max_lag, max_lag + 1):
        if k >= 0:
            c = np.dot(a[:len(a) - k], b[k:])
        else:
            c = np.dot(a[-k:], b[:len(b) + k])
        if c > best:
            best, arg = c, k
    return arg


def overlap(motion: Motion, settings: OverlapSettings = DEFAULT_OVERLAP) -> Motion:
    sk = motion.skeleton
    out = motion.copy()
    lag = settings.lag_s * motion.fps
    cap = np.radians(settings.max_deg)
    report: dict[str, dict[str, int]] = {}
    if settings.mode not in ("world", "local"):
        raise ValueError("overlap mode must be 'world' or 'local'")
    _, world = motion.fk()
    plan: dict[int, int] = {}
    for chain in settings.chains:
        joints = [sk.role(r) for r in chain if sk.has_role(r)]
        for k, j in enumerate(joints[1:], start=1):
            plan.setdefault(j, k)
    new_world = world.copy()
    for j in sorted(plan):                       # parents first
        k = plan[j]
        p = sk.parents[j]
        if settings.mode == "world":
            d = _delayed(world[:, j], k * lag, motion.loop)
            want = Q.slerp(world[:, j], d, np.full(motion.n_frames, settings.amount))
            parent = new_world[:, p] if p >= 0 else np.tile(Q.IDENTITY, (motion.n_frames, 1))
            local = Q.mul(Q.inv(parent), want)
        else:
            r = motion.rotations[:, j]
            local = Q.slerp(r, _delayed(r, k * lag, motion.loop), np.full(motion.n_frames, settings.amount))
        r0 = motion.rotations[:, j]
        ang = Q.angle(r0, local)
        scale = np.where(ang > cap, cap / np.maximum(ang, 1e-12), 1.0)
        out.rotations[:, j] = Q.slerp(r0, local, scale)
        # refresh world rotations below j for the next links
        for c in [j] + sk.descendants(j):
            pc = sk.parents[c]
            new_world[:, c] = out.rotations[:, c] if pc < 0 else Q.mul(new_world[:, pc], out.rotations[:, c])
    out.rotations = Q.continuous(out.rotations)
    w0 = motion.fk()[1]
    w1 = out.fk()[1]
    for chain in settings.chains:
        joints = [sk.role(r) for r in chain if sk.has_role(r)]
        for p, c in zip(joints[:-1], joints[1:]):
            key = f"{sk.names[p]}->{sk.names[c]}"
            report[key] = {"before": best_lag(angular_speed(motion, p, w0), angular_speed(motion, c, w0)),
                           "after": best_lag(angular_speed(out, p, w1), angular_speed(out, c, w1))}
    out.meta["overlap"] = {"lag_frames": report}
    return out
