"""Rotation continuity: quaternion sign flips and one-frame twist flips.

1. Sign: q and -q are the same rotation, but filtering or blending across a sign change goes the
   long way round. Every joint's track is put in one hemisphere frame to frame.
2. Flips: a joint whose local rotation jumps by more than ``flip_deg`` between two frames
   (Euler-angle wrap in the source, a marker swap in a capture, an IK that picked the other
   solution, a 180 degree twist from a converter). Jumps closer together than ``max_spike_s``
   form one group; the frames inside are replaced by a slerp from the last good frame before to
   the first good frame after. If that bridge itself would still turn faster than half the
   limit (a jump that does not come back), it is widened on both sides, up to ``spread_s``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import quat as Q
from ..motion import Motion


@dataclass(frozen=True)
class TwistSettings:
    #: A local rotation changing more than this between frames is a flip (deg per frame, scaled
    #: to 30 fps: at 120 fps the limit is a quarter). 90 deg per frame at 30 fps is 2700 deg/s;
    #: the fastest local rotations in CMU 02_07 (swordplay, first 16 s, resampled to 30 fps) were
    #: 38 deg per frame on the hips and 22 on a hand.
    flip_deg: float = 90.0
    #: Jumps closer than this (s) belong to one glitch.
    max_spike_s: float = 0.25
    #: Widest bridge across a glitch (s).
    spread_s: float = 0.3


DEFAULT_TWIST = TwistSettings()


def _groups(jump: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """Jumps (indices of frame steps) closer than ``gap`` steps form one group ``(first, last)``."""
    idx = np.flatnonzero(jump)
    out: list[tuple[int, int]] = []
    for i in idx:
        if out and i - out[-1][1] <= gap:
            out[-1] = (out[-1][0], int(i))
        else:
            out.append((int(i), int(i)))
    return out


def fix_rotations(motion: Motion, settings: TwistSettings = DEFAULT_TWIST) -> Motion:
    out = motion.copy()
    r = Q.continuous(out.rotations)
    f = out.n_frames
    lim = np.radians(settings.flip_deg) * 30.0 / motion.fps
    gap = max(1, int(round(settings.max_spike_s * motion.fps)))
    widest = max(2, int(round(settings.spread_s * motion.fps)))
    repaired = []
    for j in range(r.shape[1]):
        ang = Q.angle(r[:-1, j], r[1:, j])
        jump = ang > lim
        if not jump.any():
            continue
        for g0, g1 in _groups(jump, gap):
            # frames g0 + 1 .. g1 are suspect; bridge from the last good frame to the next one,
            # widening the bridge until no step of it is faster than half the limit (or it is as
            # wide as spread_s allows)
            lo, hi = g0, g1 + 1
            while (Q.angle(r[lo, j], r[hi, j]) / (hi - lo) > 0.5 * lim and hi - lo < widest
                   and (lo > 0 or hi < f - 1)):
                lo, hi = max(0, lo - 1), min(f - 1, hi + 1)
            if hi - lo < 2 and Q.angle(r[lo, j], r[hi, j]) > lim:
                continue
            u = (np.arange(lo + 1, hi) - lo) / (hi - lo)
            r[lo + 1:hi, j] = Q.slerp(np.broadcast_to(r[lo, j], (len(u), 4)), np.broadcast_to(r[hi, j], (len(u), 4)), u)
            repaired.append((motion.skeleton.names[j], lo + 1, hi - 1))
    out.rotations = Q.continuous(r)
    out.meta["twist"] = {"repaired": len(repaired), "examples": repaired[:10]}
    return out
