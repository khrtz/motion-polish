"""Floor penetration: feet (and optionally the whole body) kept above the floor.

Each foot joint and the joints below it (toes, toe tips) has a rest height above the floor (from
the skeleton's rest pose). A toe tip below its height is fixed first by bending the toes up at the
ball (what a foot does at push-off). Wherever the ankle or the ball is still lower than its rest
height, the foot is lifted by the deficit with leg IK. The lift is spread over neighbouring frames
(a max filter, then a Gaussian, never less than the deficit) so the foot does not pop up on one
frame.

Lifting the whole leg for a toe tip, as an earlier version did, bent the knees by 20 degrees
through a whole CMU walk (its toes point into the floor) and read as a crouch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .. import quat as Q
from ..motion import Motion
from .footlock import knee_guide, knee_heading
from .ik import apply_limb_ik
from .retarget import contact_rest_heights


@dataclass(frozen=True)
class FloorSettings:
    floor_height: float = 0.0
    #: Time over which a lift is eased in and out (s).
    smooth_s: float = 0.1
    #: Also lift the whole body when any other joint (knee, hand, hips) goes below the floor.
    body: bool = False
    #: For ``body``: joints may sit this far below the floor before the body is lifted (m); joint
    #: centres of a kneeling knee or a hand on the ground are a few cm above the skin.
    body_margin_m: float = 0.0


DEFAULT_FLOOR = FloorSettings()


def ease_up(deficit: np.ndarray, w: int, loop: bool) -> np.ndarray:
    """A smooth curve at least ``deficit`` everywhere (max filter, then Gaussian). Loops are
    stored closed (last frame = first), so they wrap over all frames but the last."""
    x = deficit[:-1] if loop else deficit
    mode = "wrap" if loop else "nearest"
    d = maximum_filter1d(x, size=2 * w + 1, mode=mode)
    d = gaussian_filter1d(d, sigma=w / 2.0, mode=mode)
    d = np.maximum(d, x)
    if loop:
        d = np.append(d, d[0])
        d[0] = d[-1] = max(d[0], deficit[-1])
    return d


def bend_toes(motion: Motion, floor_height: float = 0.0) -> tuple[Motion, dict[str, float]]:
    """Turn each toes joint up about its sideways axis where its tip is below its rest height."""
    sk = motion.skeleton
    rest = contact_rest_heights(sk)
    out = motion
    bent: dict[str, float] = {}
    up = np.array([0.0, 1.0, 0.0])
    for s in "lr":
        if not sk.has_role(f"toes_{s}"):
            continue
        toe = sk.role(f"toes_{s}")
        kids = [c for c in sk.children(toe)]
        if not kids:
            continue
        tip = kids[0]
        pos, rot = out.fk()
        v = pos[:, tip] - pos[:, toe]
        length = np.linalg.norm(v, axis=-1)
        goal_y = floor_height + rest[sk.names[tip]]
        need = goal_y - pos[:, tip, 1]
        if need.max() < 1e-5:
            continue
        cur = np.arcsin(np.clip(v[:, 1] / np.maximum(length, 1e-9), -1.0, 1.0))
        want = np.arcsin(np.clip((goal_y - pos[:, toe, 1]) / np.maximum(length, 1e-9), -1.0, 1.0))
        ang = np.where(need > 0.0, np.maximum(want - cur, 0.0), 0.0)
        # eased in and out over 0.2 s (bent in one frame, the toes turned 40 degrees per frame)
        ang = ease_up(ang, max(1, int(round(0.2 * motion.fps))), motion.loop)
        # the toes' own sideways axis, carried by their rotation (an axis from the toe's
        # heading flips when the foot points down: 44 degrees per frame on a CMU run)
        rpos, rrot = sk.rest_world()
        axis_rest = np.cross(rpos[tip] - rpos[toe], up)
        axis_rest /= max(float(np.linalg.norm(axis_rest)), 1e-12)
        axis = Q.rotate(rot[:, toe], Q.rotate(Q.inv(rrot[toe]), axis_rest)[None])
        dq = Q.from_axis_angle(axis, ang)
        out = out.copy()
        out.set_world_rotations([toe], Q.mul(dq, rot[:, toe])[:, None], rot)
        bent[s] = float(np.degrees(ang.max()))
    return out, bent


def fix_floor(motion: Motion, settings: FloorSettings = DEFAULT_FLOOR) -> Motion:
    sk = motion.skeleton
    rest = contact_rest_heights(sk)
    w = max(1, int(round(settings.smooth_s * motion.fps)))
    out, bent = bend_toes(motion, settings.floor_height)
    out, _ = bend_toes(out, settings.floor_height)          # a second pass takes up the last mm
    lifted = {}
    feet_joints: set[int] = set()
    for s in "lr":
        if not sk.has_role(f"foot_{s}"):
            continue
        foot = sk.role(f"foot_{s}")
        chain = [foot] + sk.descendants(foot)
        feet_joints.update(chain)
        if sk.has_role(f"toes_{s}"):
            # the toe tips were handled by bending the toes; the ball and the ankle are lifted
            toe = sk.role(f"toes_{s}")
            chain = [j for j in chain if j == toe or not sk.is_ancestor(toe, j)]
        pos = out.positions()
        deficit = np.zeros(out.n_frames)
        for j in chain:
            deficit = np.maximum(deficit, settings.floor_height + rest[sk.names[j]] - pos[:, j, 1])
        deficit = np.maximum(deficit, 0.0)
        lifted[s] = float(deficit.max())
        if deficit.max() < 1e-5:
            continue
        lift = ease_up(deficit, w, out.loop)
        tgt = pos[:, foot].copy()
        tgt[:, 1] += lift
        _, trust = knee_guide(out, s, pos)
        ref = knee_heading(out, s, pos)
        out = apply_limb_ik(out, sk.role(f"upper_leg_{s}"), sk.role(f"lower_leg_{s}"), foot, tgt,
                            forward=ref, forward_weight=trust)
    body_lift = 0.0
    if settings.body:
        pos = out.positions()
        others = [j for j in range(len(sk)) if j not in feet_joints]
        low = pos[:, others, 1].min(axis=1)
        deficit = np.maximum(settings.floor_height - settings.body_margin_m - low, 0.0)
        body_lift = float(deficit.max())
        if body_lift > 1e-5:
            lift = ease_up(deficit, w, out.loop)
            out = out.copy()
            vec = np.zeros((out.n_frames, 3))
            vec[:, 1] = lift
            out.move_joint_world(out.carrier(), vec)
    out.meta["floor"] = {"foot_lift_max_m": lifted, "toes_bent_max_deg": bent, "body_lift_max_m": body_lift}
    return out
