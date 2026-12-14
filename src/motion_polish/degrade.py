"""Deliberate damage, for tests and the demo: the faults generated and captured motion tends to
have, added to a clean clip so that repairs can be measured against known truth.

Every function returns a new clip; ``seed`` makes noise reproducible.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import quat as Q
from .motion import Motion


def jitter(motion: Motion, rot_deg: float = 1.5, pos_mm: float = 4.0, seed: int = 0,
           roles: Sequence[str] | None = None) -> Motion:
    """Frame-to-frame noise: random rotations (standard deviation ``rot_deg`` per axis) on the
    mapped joints and ``pos_mm`` on the hips' position, independent per frame (pose estimators'
    noise is close to this)."""
    rng = np.random.default_rng(seed)
    sk = motion.skeleton
    out = motion.copy()
    joints = [sk.role(r) for r in (roles or sk.roles) if sk.has_role(r) and r != "root"]
    noise = rng.normal(0.0, np.radians(rot_deg), (motion.n_frames, len(joints), 3))
    out.rotations[:, joints] = Q.mul(out.rotations[:, joints], Q.exp(noise))
    d = rng.normal(0.0, pos_mm / 1000.0, (motion.n_frames, 3))
    if motion.loop:
        out.rotations[-1] = out.rotations[0]
        d[-1] = d[0]
    out.move_joint_world(out.carrier(), d)
    return out


def slide(motion: Motion, travel_scale: float = 0.75) -> Motion:
    """Speed mismatch: the body travels ``travel_scale`` times as far as the legs walk, so
    planted feet skate (the most common foot slide in retargeted and generated locomotion)."""
    out = motion.copy()
    j = out.carrier()
    hp = out.positions()[:, j]
    d = (hp - hp[0]) * (travel_scale - 1.0)
    d[:, 1] = 0.0
    out.move_joint_world(j, d)
    return out


def seam(motion: Motion, deg: float = 10.0, roles: Sequence[str] = ("upper_arm_l", "upper_arm_r", "spine", "head"),
         lift_mm: float = 15.0) -> Motion:
    """A loop that does not close: a drift that grows over the clip to ``deg`` on some joints and
    ``lift_mm`` on the hips' height, so the last frame no longer matches the first."""
    out = motion.copy()
    sk = motion.skeleton
    k = np.linspace(0.0, 1.0, motion.n_frames)
    for i, r in enumerate(roles):
        if not sk.has_role(r):
            continue
        j = sk.role(r)
        axis = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]][i % 3])
        out.rotations[:, j] = Q.mul(out.rotations[:, j], Q.from_axis_angle(axis, np.radians(deg) * k))
    d = np.zeros((motion.n_frames, 3))
    d[:, 1] = k * lift_mm / 1000.0
    out.move_joint_world(out.carrier(), d)
    return out


def twist_flips(motion: Motion, roles: Sequence[str] = ("lower_arm_r", "upper_arm_l"), at: Sequence[float] = (0.3, 0.7),
                frames: int = 2, deg: float = 170.0) -> Motion:
    """Twist flips: for ``frames`` frames at the fractions ``at`` of the clip, the joint turns
    ``deg`` about its own bone axis and back (an Euler wrap or a solver picking the other side)."""
    out = motion.copy()
    sk = motion.skeleton
    rest_pos, _ = sk.rest_world()
    for r, a in zip(roles, at):
        if not sk.has_role(r):
            continue
        j = sk.role(r)
        kids = sk.children(j)
        axis = np.asarray(sk.offsets[kids[0]]) if kids else np.array([0.0, 1.0, 0.0])
        f0 = int(a * (motion.n_frames - 1))
        q = Q.from_axis_angle(axis, np.radians(deg))
        out.rotations[f0:f0 + frames, j] = Q.mul(out.rotations[f0:f0 + frames, j], q)
    out.rotations = Q.continuous(out.rotations)
    return out


def sink(motion: Motion, mm: float = 25.0) -> Motion:
    """The whole figure ``mm`` too low (a retarget onto longer legs, a wrong floor height)."""
    out = motion.copy()
    d = np.zeros((motion.n_frames, 3))
    d[:, 1] = -mm / 1000.0
    out.move_joint_world(out.carrier(), d)
    return out


def everything(motion: Motion, seed: int = 0) -> Motion:
    """All of the above at their defaults."""
    m = slide(motion)
    m = jitter(m, seed=seed)
    m = twist_flips(m)
    m = sink(m)
    if motion.loop:
        m = seam(m)
    return m
