"""Loops: find a good loop range, cut it, and blend the seam.

Finding: every pair of frames (a, b) with a loop length between ``min_s`` and ``max_s`` is scored
by how different the poses are (joint positions relative to the hips, turned to a common heading,
so travel and facing do not count) plus how different the joint velocities are (weighted by
``velocity_weight`` seconds, which converts m/s to m). The best pair wins; ties go to the longer
loop. A clip that was already a loop is searched the same way.

Blending: the cut is ``a .. b`` with frame ``b`` standing for frame ``a`` of the next cycle. The
remaining mismatch at the seam is spread over the last ``blend_s`` of the loop (per joint, a
fraction of the local rotation difference, eased in), so the last frame equals the first. The
hips' height and sideways sway are blended the same way; the travel per cycle is kept (in-place
export removes it later). The loop is stored closed: its last frame repeats its first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray


@dataclass(frozen=True)
class LoopSettings:
    #: Shortest and longest loop considered (s).
    min_s: float = 0.6
    max_s: float = 3.0
    #: Velocity term weight (s). 0.1 s: a 1 m/s difference costs as much as a 10 cm pose
    #: difference. On CMU 35_01 at 30 fps the loop length (1.13 s) is the same for weights 0 to
    #: 0.2; the weight moves where the cut falls (frame 31 at 0 and 0.05, frame 47 at 0.1 and 0.2).
    velocity_weight: float = 0.1
    #: Seam blend length (s).
    blend_s: float = 0.25
    #: Prefer longer loops when scores are this close (relative).
    tie_tolerance: float = 0.05
    #: ``True``: search for the loop range. ``False``: use the clip as it is (already a loop) and
    #: only blend its seam.
    search: bool = True


DEFAULT_LOOP = LoopSettings()


def _features(motion: Motion) -> tuple[FloatArray, FloatArray]:
    sk = motion.skeleton
    pos = motion.positions()
    c = motion.carrier()
    body = [j for j in range(len(sk)) if sk.is_ancestor(c, j)]       # the hips and below
    hips = pos[:, c]
    rel = pos[:, body] - hips[:, None]
    yaw = Q.yaw_of(sk.forward(pos)) if sk.has_role("upper_leg_l") else np.zeros(motion.n_frames)
    q = Q.yaw_quat(-yaw)
    rel = Q.rotate(q[:, None], rel)
    hy = hips[:, 1:2] - hips[:, 1].mean()
    feat = np.concatenate([rel.reshape(len(rel), -1), hy], axis=1)
    vel = np.gradient(feat, axis=0) * motion.fps
    return feat, vel


def find_loop(motion: Motion, settings: LoopSettings = DEFAULT_LOOP) -> tuple[int, int, float]:
    """``(a, b, cost)``: the best loop range in frames and its mean per-joint distance (m)."""
    feat, vel = _features(motion)
    f = motion.n_frames
    n_j = feat.shape[1] // 3
    lo = max(2, int(round(settings.min_s * motion.fps)))
    hi = min(f - 1, int(round(settings.max_s * motion.fps)))
    if hi < lo:
        raise ValueError(f"clip too short for a loop of at least {settings.min_s} s")
    x = np.concatenate([feat, vel * settings.velocity_weight], axis=1)
    sq = np.sum(x * x, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0.0)
    d = np.sqrt(d2 / n_j)
    best = (np.inf, 0, 0)
    cands = []
    for a in range(f):
        for b in range(a + lo, min(f, a + hi + 1)):
            cands.append((d[a, b], a, b))
    cost = np.array([c[0] for c in cands])
    m = cost.min()
    ok = [c for c in cands if c[0] <= m * (1 + settings.tie_tolerance) + 1e-6]
    best = max(ok, key=lambda c: (c[2] - c[1], -c[0]))
    return int(best[1]), int(best[2]), float(best[0])


def make_loop(motion: Motion, settings: LoopSettings = DEFAULT_LOOP) -> Motion:
    if settings.search:
        a, b, cost = find_loop(motion, settings)
    else:
        a, b, cost = 0, motion.n_frames - 1, float("nan")
    out = motion.copy(rotations=motion.rotations[a:b + 1].copy(), translations=motion.translations[a:b + 1].copy())
    out.loop = True
    n = out.n_frames
    w = min(n - 1, max(1, int(round(settings.blend_s * motion.fps))))
    u = np.zeros(n)
    k = np.arange(n - w, n)
    t = (k - (n - 1 - w)) / w
    u[n - w:] = t * t * (3 - 2 * t)
    # rotations: last frame -> first frame
    r = out.rotations
    delta = Q.mul(Q.inv(r[-1]), r[0])                                  # (J, 4)
    out.rotations = Q.continuous(Q.mul(r, Q.power(np.broadcast_to(delta, r.shape), np.broadcast_to(u[:, None], r.shape[:2]))))
    # carrier: keep the travel per cycle, blend the rest (height, sway relative to the straight path)
    j = out.carrier()
    pos = out.positions()
    hp = pos[:, j]
    travel = hp[-1] - hp[0]
    travel[1] = 0.0
    want_end = hp[0] + travel
    err = want_end - hp[-1]
    out.move_joint_world(j, u[:, None] * err[None])
    out.meta["loop"] = {"start_frame": a, "end_frame": b, "cost_m": cost,
                        "seam_rotation_deg_max": float(np.degrees(Q.angle(r[-1], r[0]).max())),
                        "seam_hips_mm": float(np.linalg.norm(err) * 1000), "travel_per_cycle_m": float(np.linalg.norm(travel))}
    return out
