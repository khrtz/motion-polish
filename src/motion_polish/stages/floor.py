"""Floor penetration: feet (and optionally the whole body) kept above the floor.

Each foot joint and the joints below it (toes, toe tips) has a rest height above the floor (from
the skeleton's rest pose). Wherever one of them is lower than that, the foot is lifted by the
deficit with leg IK. The lift is spread over neighbouring frames (a max filter, then a Gaussian,
never less than the deficit) so the foot does not pop up on one frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ..motion import Motion
from .footlock import knee_guide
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


def fix_floor(motion: Motion, settings: FloorSettings = DEFAULT_FLOOR) -> Motion:
    sk = motion.skeleton
    rest = contact_rest_heights(sk)
    w = max(1, int(round(settings.smooth_s * motion.fps)))
    out = motion
    lifted = {}
    feet_joints: set[int] = set()
    for s in "lr":
        if not sk.has_role(f"foot_{s}"):
            continue
        foot = sk.role(f"foot_{s}")
        chain = [foot] + sk.descendants(foot)
        feet_joints.update(chain)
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
        ref, trust = knee_guide(out, s, pos)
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
    out.meta["floor"] = {"foot_lift_max_m": lifted, "body_lift_max_m": body_lift}
    return out
