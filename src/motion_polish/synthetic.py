"""Synthetic skeletons and clips for tests and figures (no data files needed).

:func:`humanoid` builds a 1.75 m T-pose figure, Y up, facing +Z, with UAL-style joint names.
:func:`walk` builds a walk on it by inverse kinematics from foot paths, so its planted feet do not
move at all (exact contact labels come with it). :func:`swing` is an upper-body move with a fast
arm swing, for overlap / accent / smoothing tests.
"""
from __future__ import annotations

import numpy as np

from . import quat as Q
from .motion import Motion
from .quat import FloatArray
from .skeleton import Skeleton
from .stages.ik import apply_limb_ik

#: (name, parent, offset from parent in metres at rest)
_BONES: tuple[tuple[str, str | None, tuple[float, float, float]], ...] = (
    ("root", None, (0.0, 0.0, 0.0)),
    ("pelvis", "root", (0.0, 0.95, 0.0)),
    ("spine_01", "pelvis", (0.0, 0.10, 0.0)),
    ("spine_02", "spine_01", (0.0, 0.12, 0.0)),
    ("spine_03", "spine_02", (0.0, 0.14, 0.0)),
    ("neck_01", "spine_03", (0.0, 0.16, 0.0)),
    ("Head", "neck_01", (0.0, 0.10, 0.0)),
    ("head_end", "Head", (0.0, 0.18, 0.0)),
    ("clavicle_l", "spine_03", (0.04, 0.12, 0.0)),
    ("upperarm_l", "clavicle_l", (0.14, 0.0, 0.0)),
    ("lowerarm_l", "upperarm_l", (0.28, 0.0, 0.0)),
    ("hand_l", "lowerarm_l", (0.26, 0.0, 0.0)),
    ("hand_end_l", "hand_l", (0.10, 0.0, 0.0)),
    ("clavicle_r", "spine_03", (-0.04, 0.12, 0.0)),
    ("upperarm_r", "clavicle_r", (-0.14, 0.0, 0.0)),
    ("lowerarm_r", "upperarm_r", (-0.28, 0.0, 0.0)),
    ("hand_r", "lowerarm_r", (-0.26, 0.0, 0.0)),
    ("hand_end_r", "hand_r", (-0.10, 0.0, 0.0)),
    ("thigh_l", "pelvis", (0.10, -0.03, 0.0)),
    ("calf_l", "thigh_l", (0.0, -0.42, 0.0)),
    ("foot_l", "calf_l", (0.0, -0.42, 0.0)),
    ("ball_l", "foot_l", (0.0, -0.08, 0.13)),
    ("ball_leaf_l", "ball_l", (0.0, 0.0, 0.06)),
    ("thigh_r", "pelvis", (-0.10, -0.03, 0.0)),
    ("calf_r", "thigh_r", (0.0, -0.42, 0.0)),
    ("foot_r", "calf_r", (0.0, -0.42, 0.0)),
    ("ball_r", "foot_r", (0.0, -0.08, 0.13)),
    ("ball_leaf_r", "ball_r", (0.0, 0.0, 0.06)),
)


def humanoid(scale: float = 1.0, *, names: dict[str, str] | None = None, bone_map: object = "ual",
             arm_angle_deg: float = 0.0, roll_deg: float = 0.0) -> Skeleton:
    """A T-pose figure (``arm_angle_deg`` > 0 lowers the arms into an A-pose; ``roll_deg`` rolls
    every arm and leg bone's rest frame about the bone, as another exporter might). ``names``
    renames joints (e.g. to test bone maps)."""
    nm = [b[0] for b in _BONES]
    idx = {n: i for i, n in enumerate(nm)}
    parents = [idx[p] if p else -1 for _, p, _ in _BONES]
    world = np.zeros((len(nm), 3))
    for i, (_, p, off) in enumerate(_BONES):
        world[i] = (world[idx[p]] if p else 0.0) + np.array(off) * scale
    if arm_angle_deg:
        for side, sgn in (("l", 1.0), ("r", -1.0)):
            q = Q.from_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(-sgn * arm_angle_deg))
            sh = world[idx[f"upperarm_{side}"]].copy()
            for n in (f"lowerarm_{side}", f"hand_{side}", f"hand_end_{side}"):
                world[idx[n]] = sh + Q.rotate(q, world[idx[n]] - sh)
    rest_world = np.tile(Q.IDENTITY, (len(nm), 1))
    if roll_deg:
        for i, n in enumerate(nm):
            if any(n.startswith(p) for p in ("upperarm", "lowerarm", "thigh", "calf")):
                kid = [k for k, p in enumerate(parents) if p == i][0]
                axis = world[kid] - world[i]
                rest_world[i] = Q.from_axis_angle(axis, np.radians(roll_deg))
    offsets = np.zeros_like(world)
    rest_local = np.zeros((len(nm), 4))
    for i, p in enumerate(parents):
        if p < 0:
            offsets[i] = world[i]
            rest_local[i] = rest_world[i]
        else:
            offsets[i] = Q.rotate(Q.inv(rest_world[p]), world[i] - world[p])
            rest_local[i] = Q.mul(Q.inv(rest_world[p]), rest_world[i])
    if names:
        nm = [names.get(n, n) for n in nm]
    return Skeleton(nm, parents, offsets, rest_local, bone_map=bone_map, meta={"source": "synthetic"})


def _aim(motion_world: FloatArray, sk: Skeleton, rest_pos: FloatArray, rest_rot: FloatArray, j: int,
         child: int, target_dir: FloatArray, base: FloatArray) -> FloatArray:
    """World rotation of joint ``j`` that turns its rest bone (toward ``child``) to ``target_dir``
    starting from ``base`` (the world rotation it would have without aiming)."""
    cur = Q.rotate(Q.mul(base, Q.inv(rest_rot[j])[None]), (rest_pos[child] - rest_pos[j])[None])
    return Q.mul(Q.between(cur, target_dir), base)


def walk(skeleton: Skeleton | None = None, *, speed: float = 1.2, cycle_s: float = 1.0, cycles: float = 2.0,
         fps: float = 30.0, stance_share: float = 0.55, step_height: float = 0.06, loop: bool = True,
         arm_swing_deg: float = 20.0, name: str = "walk") -> tuple[Motion, dict[str, np.ndarray]]:
    """A walk along +Z built from foot paths with leg IK. Returns the clip (closed loop when
    ``loop``) and the true contact mask per foot ``{"l", "r"}`` (frames)."""
    sk = skeleton or humanoid()
    n = int(round(cycles * cycle_s * fps)) + 1
    t = np.arange(n) / fps
    rest_pos, rest_rot = sk.rest_world()
    stride = speed * cycle_s                       # distance per full cycle
    hips_h = rest_pos[sk.role("hips"), 1]
    out_rot = np.tile(rest_rot, (n, 1, 1))
    contacts = {}
    feet = {}
    for s, phase0 in (("l", 0.0), ("r", 0.5)):
        ph = (t / cycle_s + phase0) % 1.0          # 0..stance_share: planted
        cyc = np.floor(t / cycle_s + phase0)
        planted = ph < stance_share
        contacts[s] = planted
        ball0 = rest_pos[sk.role(f"toes_{s}")]
        # where the ball is planted during cycle c: the body passes over it mid-stance
        plant_z = (cyc + 0.5 * stance_share - phase0) * stride + ball0[2]
        u = np.clip((ph - stance_share) / (1 - stance_share), 0, 1)
        e = u * u * (3 - 2 * u)
        z = np.where(planted, plant_z, plant_z + e * stride)
        y = np.where(planted, ball0[1], ball0[1] + step_height * np.sin(np.pi * u))
        feet[s] = np.stack([np.full(n, ball0[0]), y, z], axis=1)
    # hips 7 cm below rest (legs bent enough to reach the stride) with a small bob and sway
    hips = np.stack([np.zeros(n), hips_h - 0.085 + 0.015 * np.cos(4 * np.pi * t / cycle_s), speed * t], axis=1)
    hips[:, 0] = 0.02 * np.sin(2 * np.pi * t / cycle_s)
    # FK of a rest pose shifted to the hips gives hip joint positions; legs by IK
    m = Motion.from_root(sk, np.tile(np.asarray(sk.rest_rotations), (n, 1, 1)),
                         np.broadcast_to(np.asarray(sk.offsets)[0], (n, 3)), fps, name=name, loop=loop)
    m.move_joint_world(m.carrier(), hips - rest_pos[sk.role("hips")])
    # torso twist and arm swing
    pos, rot = m.fk()
    fwd = np.array([0.0, 0.0, 1.0])
    for s, sgn in (("l", 1.0), ("r", -1.0)):
        ph = (t / cycle_s + (0.0 if s == "l" else 0.5)) % 1.0
        ang = np.radians(arm_swing_deg) * -np.cos(2 * np.pi * ph)
        ua = sk.role(f"upper_arm_{s}")
        q = Q.from_axis_angle(np.array([1.0, 0.0, 0.0]), ang)
        down = Q.from_axis_angle(np.array([0.0, 0.0, 1.0]), np.full(n, -sgn * np.radians(75.0)))
        rot_ua = Q.mul(Q.mul(q, down), rot[:, ua])
        m.set_world_rotations([ua], rot_ua[:, None], rot)
        pos, rot = m.fk()
    for s in "lr":
        hip, knee, ankle = (pos[:, sk.role(f"{r}_{s}")] for r in ("upper_leg", "lower_leg", "foot"))
        ball = pos[:, sk.role(f"toes_{s}")]
        tgt = ankle + (feet[s] - ball)
        m = apply_limb_ik(m, sk.role(f"upper_leg_{s}"), sk.role(f"lower_leg_{s}"), sk.role(f"foot_{s}"), tgt,
                          forward=np.broadcast_to(fwd, (n, 3)), max_reach=0.9999)
        pos, rot = m.fk()
    m.meta["true_contacts"] = {k: v.tolist() for k, v in contacts.items()}
    return m, contacts


def swing(skeleton: Skeleton | None = None, *, fps: float = 30.0, duration_s: float = 2.0, name: str = "swing",
          peak_deg: float = 110.0) -> Motion:
    """Standing still; the right arm swings up and down twice (fast), the torso turns with it."""
    sk = skeleton or humanoid()
    n = int(round(duration_s * fps)) + 1
    t = np.arange(n) / fps
    m = Motion.from_root(sk, np.tile(np.asarray(sk.rest_rotations), (n, 1, 1)),
                         np.broadcast_to(np.asarray(sk.offsets)[0], (n, 3)), fps, name=name)
    pos, rot = m.fk()
    # a smooth-stepped move: up fast at 0.3 s, down fast at 1.0 s, repeat
    u = np.zeros(n)
    for t0, t1, a, b in ((0.25, 0.45, 0, 1), (0.9, 1.1, 1, 0), (1.3, 1.5, 0, 1), (1.7, 1.9, 1, 0)):
        k = np.clip((t - t0) / (t1 - t0), 0, 1)
        k = k * k * (3 - 2 * k)
        u = np.where(t >= t0, a + (b - a) * k, u)
    ang = np.radians(peak_deg) * u
    ua = sk.role("upper_arm_r")
    down = Q.from_axis_angle(np.array([0.0, 0.0, 1.0]), np.full(n, np.radians(75.0)))
    lift = Q.from_axis_angle(np.array([1.0, 0.0, 0.0]), -ang)
    m.set_world_rotations([ua], Q.mul(Q.mul(lift, down), rot[:, ua])[:, None], rot)
    sp = sk.role("spine")
    pos, rot = m.fk()
    tw = Q.from_axis_angle(np.array([0.0, 1.0, 0.0]), -0.3 * ang)
    m.set_world_rotations([sp], Q.mul(tw, rot[:, sp])[:, None], rot)
    return m
