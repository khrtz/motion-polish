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
    #: Legs: ``"match"`` re-solves each leg with IK so the ankle sits where the source's ankle
    #: sits relative to its hip joint, scaled like the hips' path; ``"rotations"`` copies the leg
    #: rotations only. With "rotations" a source whose legs differ in length (CMU subject 35: the
    #: right leg 15 mm longer) leaves one target foot floating, and the foot lock then lowers the
    #: hips to reach it (measured: 44 mm, a visible crouch).
    legs: str = "match"
    #: Knees (with ``legs="match"``): ``"over_feet"`` bends each knee toward its foot's heading
    #: (blended with the body's forward where the foot says nothing), ``"source"`` keeps the
    #: source's bend plane. Skeletons put the hip joints in different places: CMU's are 19 cm
    #: apart and its knees sit 37 mm (p95) inside the hip-ankle line in a plain walk, UAL's own
    #: walk 0.6 mm. Copied onto the UAL mannequin that read as knock-knees.
    knees: str = "over_feet"
    #: Toes: ``"source"`` copies the source's toe rotation, ``"rest"`` keeps the toes at their rest
    #: angle to the foot. Either way the floor stage bends the toes up where their tip would go
    #: into the floor (CMU toes bend little at push-off: their tips dive 58 to 82 degrees below
    #: level on a walk). "rest" for sources whose toes are noise; on UAL's own jog it put the tips
    #: 5 cm into the floor, which the floor stage then had to bend back.
    toes: str = "source"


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
    if role == "head":
        # the head ends the chain: its "bone" is whatever joint a rig hangs off it (CMU: the top
        # of the head; UAL: nothing, so the neck's line, 11 degrees forward). Rest heads face
        # forward upright in both, so the head's frame is the world's. Taken from the joints,
        # the UAL head looked 13 degrees further up than the CMU actor's on every walk.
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
    roles = [r for r in ROLES if r != "root" and src.has_role(r) and target.has_role(r)
             and not (settings.toes == "rest" and r.startswith("toes_"))]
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
    # joints without a role (fingers, twist bones, extras) that the source has by the same name
    # take the source's turn from its rest; others stay at rest. Without this a UAL clip run
    # onto the UAL skeleton lost its finger animation (closed hands came out open).
    src_index = {nm: i for i, nm in enumerate(src.names)}
    src_rest_local = np.asarray(src.rest_rotations)
    for j, p in enumerate(target.parents):
        if j in k_of:
            world[:, j] = want[:, k_of[j]]
            local[:, j] = world[:, j] if p < 0 else Q.mul(Q.inv(world[:, p]), world[:, j])
        elif p >= 0 and target.names[j] in src_index:
            i = src_index[target.names[j]]
            turn = Q.mul(Q.inv(src_rest_local[i])[None], motion.rotations[:, i])
            local[:, j] = Q.mul(rest_local[j][None], turn)
            world[:, j] = Q.mul(world[:, p], local[:, j])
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
    if settings.legs == "match":
        out = _match_legs(out, motion, pos, qy, k, settings.knees == "over_feet")
    if settings.height == "floor":
        out = put_on_floor(out)
    out.meta["retarget"] = {"scale": k, "yaw_deg": float(np.degrees(yaw)), "roles": len(roles),
                            "stance_calibrated": calibrated}
    return out


def _match_legs(out: Motion, source: Motion, src_pos: FloatArray, qy: FloatArray, k: float,
                over_feet: bool) -> Motion:
    """Re-solve each target leg so its ankle is where the source's ankle is relative to the hip
    joint, scaled like the hips' path (``k``, one factor for both legs).

    Tried and dropped: carrying the ball of the foot instead of the ankle. Feet differ in length
    (UAL ankle to ball 172 mm, CMU 123 mm after scaling), so with the ball carried the UAL ankle
    sat further back and the legs bent more through the whole clip (knee bend p10 21 -> 35
    degrees on CMU 35_01: a crouch)."""
    from .ik import apply_limb_ik
    tgt, src = out.skeleton, source.skeleton
    tpos = out.positions()
    t_rest = contact_rest_heights(tgt)
    point = "foot"
    # planted, the two feet should differ in height as the target's rest feet do, not as the
    # source's: CMU 02_01's planted ankles are 49 and 65 mm up, which left one UAL foot floating
    # 4 to 6 cm through its stance. Only the left-right difference is corrected here; the common
    # part is the floor placement's job, which moves the whole body.
    off = {s: t_rest[tgt.names[tgt.role(f"{point}_{s}")]]
           - k * _planted_height(src_pos[:, src.role(f"{point}_{s}"), 1], src_pos, src) for s in "lr"}
    mean_off = (off["l"] + off["r"]) / 2
    for s in "lr":
        hip_t = tpos[:, tgt.role(f"upper_leg_{s}")]
        rel = src_pos[:, src.role(f"{point}_{s}")] - src_pos[:, src.role(f"upper_leg_{s}")]
        goal = hip_t + Q.rotate(qy, rel) * k
        goal[:, 1] += off[s] - mean_off
        if over_feet:
            from .footlock import knee_guide, knee_heading
            _, trust = knee_guide(out, s, tpos)
            ref = knee_heading(out, s, tpos)
            out = apply_limb_ik(out, tgt.role(f"upper_leg_{s}"), tgt.role(f"lower_leg_{s}"), tgt.role(f"foot_{s}"),
                                goal, forward=ref, pole_bias=0.0, knee_forward=True, max_reach=1.0,
                                forward_weight=trust, pole_follow=1.0)
        else:
            out = apply_limb_ik(out, tgt.role(f"upper_leg_{s}"), tgt.role(f"lower_leg_{s}"), tgt.role(f"foot_{s}"),
                                goal, pole_bias=0.0, knee_forward=False, max_reach=1.0)
    return out


def _planted_height(y: FloatArray, pos: FloatArray, sk: Skeleton) -> float:
    """Height of a joint above the source's floor (its lowest foot point) while planted: the 5th
    percentile over the clip."""
    pts = [sk.role(f"foot_{s}") for s in "lr"]
    pts += [j for a in list(pts) for j in sk.descendants(a)]
    floor = float(np.percentile(pos[:, pts, 1].min(axis=1), 2))
    return float(np.percentile(y, 5)) - floor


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
