"""Retargeting: move a clip from its own skeleton onto a target skeleton.

Per mapped role the source bone's world rotation *change from its rest pose* is applied to the
target bone, after a fixed rest correction ``C`` that lines the target's rest bone frame up with
the source's. A bone frame is (bone direction, body forward made perpendicular to it), so ``C``
absorbs both A-pose vs T-pose differences (direction) and different bone rolls (the second axis):

    target_world(t) = D_src(t) * C * target_rest_world,   D_src(t) = src_world(t) * src_rest_world^-1
    C maps target rest frame -> source rest frame

so at every frame the target bone points where the source bone points and turns about its own
axis as the source bone does. Unmapped target joints keep their rest local rotation (fingers,
twist helpers). The hips' path is scaled by the ratio of leg lengths (thigh + shin), so stride
length and hip height fit the target's legs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray
from ..skeleton import CORE_ROLES, ROLES, Skeleton


@dataclass(frozen=True)
class RetargetSettings:
    #: Scale the hips' path by target leg length / source leg length. ``"leg_length"`` or a number
    #: (1.0 keeps the source's metres). Leg length (thigh + shin) rather than height, because the
    #: legs set where the feet land; a long torso should not lengthen the stride.
    scale: str | float = "leg_length"
    #: Turn the clip about the vertical so the body faces the target's forward: ``"mean"`` (the
    #: average heading over the clip), ``"first"`` (the first frame), ``"none"``.
    align_facing: str = "mean"
    #: Put the start of the clip over the origin (horizontally): game clips start at the origin.
    start_at_origin: bool = True
    #: Height handling: ``"floor"`` lifts or lowers the whole clip so the lowest contact point
    #: over the clip sits on the floor at its rest height; ``"keep"`` leaves the scaled height.
    height: str = "floor"
    #: Foot calibration: ``"stance"`` maps the source foot as it is while planted (found in the
    #: clip) to the target's rest foot, so a flat source foot gives a flat target foot even when
    #: the two rest poses pitch the foot differently; ``"rest"`` uses the rest poses like every
    #: other bone. Measured on CMU 35_01 onto UAL: "rest" left the ankle 37 mm below its rest
    #: height in stance (the CMU rest foot is pitched less than UAL's).
    feet: str = "stance"
    #: For ``feet="stance"``: frames whose toe height is within this of the clip's lowest (m) and
    #: whose toe speed is in the slowest third count as planted.
    stance_height_m: float = 0.02


DEFAULT_RETARGET = RetargetSettings()

#: The direction a role's bone frame uses as "the bone" when the role has no mapped child.
_CHILD_ROLE = {
    "hips": "spine", "spine": "chest", "chest": "upper_chest", "upper_chest": "neck", "neck": "head",
    **{f"{a}_{s}": f"{b}_{s}" for s in "lr" for a, b in (
        ("shoulder", "upper_arm"), ("upper_arm", "lower_arm"), ("lower_arm", "hand"),
        ("upper_leg", "lower_leg"), ("lower_leg", "foot"), ("foot", "toes"))},
}


def _bone_dir(sk: Skeleton, pos: FloatArray, role: str) -> FloatArray:
    """Rest direction of a role's bone: toward the mapped child role, else the first child joint,
    else the parent-to-joint direction."""
    j = sk.role(role)
    child = _CHILD_ROLE.get(role)
    if child and sk.has_role(child):
        d = pos[sk.role(child)] - pos[j]
    else:
        kids = sk.children(j)
        if kids:
            d = np.mean([pos[c] for c in kids], axis=0) - pos[j]
        elif sk.parents[j] >= 0:
            d = pos[j] - pos[sk.parents[j]]
        else:
            d = np.array([0.0, 1.0, 0.0])
    if role == "hips" and not (child and sk.has_role(child)):
        d = np.array([0.0, 1.0, 0.0])
    n = np.linalg.norm(d)
    return d / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])


def _rest_dirs(sk: Skeleton, roles: list[str]) -> tuple[FloatArray, FloatArray]:
    pos, _ = sk.rest_world()
    return np.array([_bone_dir(sk, pos, r) for r in roles]), sk.forward(pos)


def _rest_frames(dirs: FloatArray, fwd: FloatArray, use_up: np.ndarray) -> FloatArray:
    """Bone frames: (bone direction, forward) or, for bones that point along the forward
    (feet), (bone direction, up). ``use_up`` is decided for both skeletons together so that the
    two frames of a role are built the same way."""
    up = np.array([0.0, 1.0, 0.0])
    sec = np.where(use_up[:, None], up[None], fwd[None])
    return Q.from_frame(dirs, sec)


def _stance_reference(motion: Motion, pos: FloatArray, rot: FloatArray, role: str,
                      height_m: float) -> FloatArray | None:
    """World rotation of a foot / toes role while planted, turned to the rest facing; None if
    the clip never plants that foot."""
    sk = motion.skeleton
    side = role[-1]
    tip = sk.role(f"toes_{side}") if sk.has_role(f"toes_{side}") else sk.role(f"foot_{side}")
    h = pos[:, tip, 1]
    v = np.linalg.norm(np.gradient(pos[:, tip], axis=0), axis=-1) * motion.fps
    low = h < h.min() + height_m
    if low.sum() < 3:
        return None
    slow = v <= np.percentile(v[low], 33)
    sel = np.flatnonzero(low & slow)
    if len(sel) < 2:
        return None
    heading = Q.yaw_of(sk.forward(pos[sel]))
    rest_heading = Q.yaw_of(sk.forward())
    fix = Q.yaw_quat(rest_heading - heading)
    return Q.mean(Q.mul(fix, rot[sel, sk.role(role)]))


def leg_scale(src: Skeleton, dst: Skeleton) -> float:
    return dst.leg_length() / src.leg_length()


def retarget(motion: Motion, target: Skeleton, settings: RetargetSettings = DEFAULT_RETARGET) -> Motion:
    """The clip on ``target``. Both skeletons need the roles in :data:`CORE_ROLES`."""
    src = motion.skeleton
    for sk, what in ((src, "source"), (target, "target")):
        missing = [r for r in CORE_ROLES if not sk.has_role(r)]
        if missing:
            raise ValueError(f"{what} skeleton lacks roles {missing} (bone map {sk.bone_map!r}); "
                             "pass a bone map {role: joint name}")
    roles = [r for r in ROLES if r != "root" and src.has_role(r) and target.has_role(r)]
    s_idx = [src.role(r) for r in roles]
    t_idx = [target.role(r) for r in roles]
    _, s_rest_rot = src.rest_world()
    _, t_rest_rot = target.rest_world()
    pos, rot = motion.fk()
    ds, fs = _rest_dirs(src, roles)
    dt, ft = _rest_dirs(target, roles)
    use_up = np.maximum(np.abs(ds @ fs), np.abs(dt @ ft)) > 0.7
    c = Q.mul(_rest_frames(ds, fs, use_up), Q.inv(_rest_frames(dt, ft, use_up)))   # target frame -> source frame
    s_ref = s_rest_rot[s_idx].copy()
    calibrated = []
    if settings.feet == "stance":
        y_ts = Q.yaw_quat(np.array(Q.yaw_of(fs) - Q.yaw_of(ft)))
        for k, r in enumerate(roles):
            if not (r.startswith("foot_") or r.startswith("toes_")):
                continue
            ref = _stance_reference(motion, pos, rot, r, settings.stance_height_m)
            if ref is not None:
                s_ref[k] = ref
                c[k] = y_ts
                calibrated.append(r)
    f = motion.n_frames
    d_src = Q.mul(rot[:, s_idx], Q.inv(s_ref)[None])
    want = Q.mul(Q.mul(d_src, c[None]), t_rest_rot[t_idx][None])

    # facing: a yaw applied to everything (positions and world rotations)
    yaw = 0.0
    if settings.align_facing != "none":
        fwd = src.forward(pos)                                     # (F, 3)
        if settings.align_facing == "first":
            h = Q.yaw_of(fwd[0])
        else:
            h = float(np.arctan2(np.mean(np.sin(Q.yaw_of(fwd))), np.mean(np.cos(Q.yaw_of(fwd)))))
        yaw = Q.yaw_of(target.forward()) - h
    qy = Q.yaw_quat(np.array(yaw))
    want = Q.mul(qy[None, None], want)

    # build target locals: mapped joints get their world rotation, others keep rest local
    n = len(target)
    rest_local = np.asarray(target.rest_rotations)
    world = np.zeros((f, n, 4))
    local = np.zeros((f, n, 4))
    k_of = {j: k for k, j in enumerate(t_idx)}
    for j, p in enumerate(target.parents):
        if j in k_of:
            world[:, j] = want[:, k_of[j]]
            local[:, j] = world[:, j] if p < 0 else Q.mul(Q.inv(world[:, p]), world[:, j])
        else:
            local[:, j] = rest_local[j]
            world[:, j] = local[:, j] if p < 0 else Q.mul(world[:, p], local[:, j])
    tr = np.broadcast_to(target.offsets, (f, n, 3)).copy()
    out = Motion(target, local, tr, motion.fps, name=motion.name, loop=motion.loop, meta=dict(motion.meta))

    # hips path: scaled source hips, turned by the facing yaw
    k = leg_scale(src, target) if settings.scale == "leg_length" else float(settings.scale)
    hips_src = pos[:, src.role("hips")]
    path = Q.rotate(qy, hips_src * k)
    if settings.start_at_origin:
        path[:, [0, 2]] -= path[0, [0, 2]]
    th = target.role("hips")
    cur = out.positions()[:, th]
    out.move_joint_world(th, path - cur)
    if settings.height == "floor":
        out = put_on_floor(out)
    out.meta["retarget"] = {"scale": k, "yaw_deg": float(np.degrees(yaw)), "roles": len(roles),
                            "stance_calibrated": calibrated}
    return out


def contact_rest_heights(sk: Skeleton) -> dict[str, float]:
    """Rest height above the floor of each foot joint and the joints below it (toes, toe tips),
    from the skeleton's rest pose with its lowest foot point on the floor."""
    pos, _ = sk.rest_world()
    pts = []
    for s in "lr":
        if sk.has_role(f"foot_{s}"):
            j = sk.role(f"foot_{s}")
            pts += [j] + sk.descendants(j)
    low = min(pos[j, 1] for j in pts)
    return {sk.names[j]: float(pos[j, 1] - low) for j in pts}


def put_on_floor(motion: Motion, floor: float = 0.0, percentile: float = 2.0) -> Motion:
    """Shift the clip vertically so the toes' low point over the clip (``percentile``) sits at
    their rest height above ``floor``. Used after retargeting, where hip height changed."""
    sk = motion.skeleton
    rest = contact_rest_heights(sk)
    pos = motion.positions()
    lows = []
    for s in "lr":
        role = f"toes_{s}" if sk.has_role(f"toes_{s}") else f"foot_{s}"
        j = sk.role(role)
        lows.append(np.percentile(pos[:, j, 1], percentile) - rest[sk.names[j]])
    shift = floor - float(min(lows))
    out = motion.copy()
    d = np.zeros((motion.n_frames, 3))
    d[:, 1] = shift
    out.move_joint_world(out.carrier(), d)
    return out
