"""Analytic two-bone IK for legs (and arms), vectorised over frames.

The knee stays in the plane it is already bent in, plus a small push toward the body's forward
(``pole_bias`` x upper-bone length). Without that push a nearly straight leg has no defined bend
direction and the knee can swap sides from one frame to the next (the "stable pole" of
godot-locomotion-footlock, measured there: > 10 flips in 40 frames without it, 0 with it).
"""
from __future__ import annotations

import numpy as np

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray


#: Knee directions within this angle of the forward are left alone by ``knee_forward`` (deg).
SOFT_KNEE_DEG = 60.0


def _unit(v: FloatArray) -> FloatArray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def solve_two_bone(hip: FloatArray, knee: FloatArray, ankle: FloatArray, target: FloatArray,
                   forward: FloatArray | None = None, pole_bias: float = 0.15, knee_forward: bool = True,
                   max_reach: float = 0.999, forward_weight: FloatArray | None = None,
                   pole_follow: float = 0.0) -> tuple[FloatArray, FloatArray]:
    """New knee and reached ankle positions ``(F, 3)`` for ankle ``target`` ``(F, 3)``.

    ``forward``: where the knee should point, per frame (or one vector). ``knee_forward``: bend
    directions more than ``SOFT_KNEE_DEG`` away from ``forward`` are pulled toward it, so a
    knee the clip bends backwards ends up at most sideways.
    ``forward_weight`` ``(F,)`` in 0..1 scales both (0 where ``forward`` is not to be trusted).
    ``pole_follow`` in 0..1: how far the bend plane is turned onto ``forward`` itself (1: the knee
    bends exactly toward ``forward``, whatever side the clip bent it to).
    The reach is clamped to ``max_reach`` x (thigh + shin) so the leg never locks straight."""
    l1 = np.linalg.norm(knee - hip, axis=-1)
    l2 = np.linalg.norm(ankle - knee, axis=-1)
    dv = target - hip
    dist = np.linalg.norm(dv, axis=-1)
    d = np.clip(dist, np.abs(l1 - l2) + 1e-4, (l1 + l2) * max_reach)
    direction = _unit(dv)
    # the clip's knee side, measured against the clip's own hip-to-ankle line and turned along
    # with the leg. Projecting the knee onto the plane of the *new* line instead flips the knee
    # when the target is far off that line (a high kick, CMU 02_07 at 14.7 s, turned it 160
    # degrees in one frame).
    kv = knee - hip
    old = _unit(ankle - hip)
    pole = Q.rotate(Q.between(old, direction), kv - old * np.sum(kv * old, axis=-1, keepdims=True))
    if forward is not None:
        fw = np.broadcast_to(np.asarray(forward, float), hip.shape)
        fw = fw - direction * np.sum(fw * direction, axis=-1, keepdims=True)
        fw = _unit(fw)
        fwt = np.ones(hip.shape[:-1]) if forward_weight is None else np.broadcast_to(forward_weight, hip.shape[:-1])
        pole = pole + fw * (l1 * pole_bias * fwt)[..., None]
        if knee_forward:
            # soft limit on how far the knee may point away from the forward: within
            # ``SOFT_KNEE_DEG`` unchanged, beyond it compressed so that straight back maps to
            # sideways. Continuous, unlike mirroring (which made knees jump from one frame to the
            # next where the bend passed sideways).
            side = np.cross(direction, fw)
            th = np.arctan2(np.sum(pole * side, axis=-1), np.sum(pole * fw, axis=-1))
            a0 = np.radians(SOFT_KNEE_DEG)
            mag = np.abs(th)
            th2 = np.where(mag > a0, np.sign(th) * (a0 + (mag - a0) * (np.pi / 2 - a0) / (np.pi - a0)), th)
            th2 = th + (th2 - th) * fwt
            th2 = th2 * (1.0 - pole_follow * fwt)
            pole = np.cos(th2)[..., None] * fw + np.sin(th2)[..., None] * side
    pole = _unit(pole)
    a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    h = np.sqrt(np.maximum(l1 * l1 - a * a, 0.0))
    new_knee = hip + direction * a[..., None] + pole * h[..., None]
    new_ankle = hip + direction * d[..., None]
    return new_knee, new_ankle


def apply_limb_ik(motion: Motion, upper: int, lower: int, end: int, target: FloatArray,
                  forward: FloatArray | None = None, weight: FloatArray | None = None,
                  pole_bias: float = 0.15, knee_forward: bool = True, max_reach: float = 0.999,
                  forward_weight: FloatArray | None = None, pole_follow: float = 0.0) -> Motion:
    """Turn ``upper`` and ``lower`` so joint ``end`` reaches ``target`` ``(F, 3)``; ``end``
    keeps its world rotation (the foot keeps the clip's angle). ``weight`` ``(F,)`` in 0..1 blends
    the target with the current end position. Returns a new motion."""
    out = motion.copy()
    pos, rot = motion.fk()
    hip, knee, ankle = pos[:, upper], pos[:, lower], pos[:, end]
    tgt = target if weight is None else ankle + (target - ankle) * np.asarray(weight, float)[:, None]
    k2, a2 = solve_two_bone(hip, knee, ankle, tgt, forward, pole_bias, knee_forward, max_reach, forward_weight,
                            pole_follow)
    r1 = Q.between(knee - hip, k2 - hip)
    lower_dir = Q.rotate(r1, ankle - knee)
    r2 = Q.between(lower_dir, a2 - k2)
    sk = motion.skeleton
    pu = sk.parents[upper]
    parent_u = rot[:, pu] if pu >= 0 else np.tile(Q.IDENTITY, (motion.n_frames, 1))
    new_upper = Q.mul(r1, rot[:, upper])
    out.rotations[:, upper] = Q.mul(Q.inv(parent_u), new_upper)
    # joints between upper and lower keep their locals, so they turn by r1
    pl = sk.parents[lower]
    parent_l = Q.mul(r1, rot[:, pl])
    new_lower = Q.mul(Q.mul(r2, r1), rot[:, lower])
    out.rotations[:, lower] = Q.mul(Q.inv(parent_l), new_lower)
    pe = sk.parents[end]
    parent_e = Q.mul(Q.mul(r2, r1), rot[:, pe])
    out.rotations[:, end] = Q.mul(Q.inv(parent_e), rot[:, end])
    out.rotations = Q.continuous(out.rotations)
    return out
