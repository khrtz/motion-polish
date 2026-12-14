"""Range of motion: hinge limits for knees and elbows.

A knee or elbow bent past its limit (0 = straight) is opened to the limit by moving the ankle /
wrist outward along the hip-ankle (shoulder-wrist) line with two-bone IK, keeping the bend plane.
The limits match motion-audit's ``joint_rom`` check (160 degrees) so a clip that passes this stage
passes that check.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..motion import Motion
from .ik import apply_limb_ik


@dataclass(frozen=True)
class RomSettings:
    knee_max_deg: float = 160.0
    elbow_max_deg: float = 160.0


DEFAULT_ROM = RomSettings()

_LIMBS = (("upper_leg", "lower_leg", "foot", "knee_max_deg"), ("upper_arm", "lower_arm", "hand", "elbow_max_deg"))


def flexion(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u = a - b
    v = c - b
    cosang = np.sum(u * v, -1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-12)
    return 180.0 - np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))


def clamp_rom(motion: Motion, settings: RomSettings = DEFAULT_ROM) -> Motion:
    sk = motion.skeleton
    out = motion
    clamped = {}
    for up, lo, end, key in _LIMBS:
        lim = getattr(settings, key)
        for s in "lr":
            roles = [f"{up}_{s}", f"{lo}_{s}", f"{end}_{s}"]
            if not all(sk.has_role(r) for r in roles):
                continue
            iu, il, ie = (sk.role(r) for r in roles)
            pos = out.positions()
            fl = flexion(pos[:, iu], pos[:, il], pos[:, ie])
            bad = fl > lim
            clamped[f"{lo}_{s}"] = int(bad.sum())
            if not bad.any():
                continue
            l1 = np.linalg.norm(pos[:, il] - pos[:, iu], axis=-1)
            l2 = np.linalg.norm(pos[:, ie] - pos[:, il], axis=-1)
            inner = np.radians(180.0 - lim)
            d = np.sqrt(l1 ** 2 + l2 ** 2 - 2 * l1 * l2 * np.cos(inner))
            v = pos[:, ie] - pos[:, iu]
            v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
            tgt = np.where(bad[:, None], pos[:, iu] + v * d[:, None], pos[:, ie])
            fwd = sk.forward(pos) if up == "upper_leg" else None
            out = apply_limb_ik(out, iu, il, ie, tgt, forward=fwd, pole_bias=0.0, knee_forward=False)
    if out is motion:
        out = motion.copy()
    out.meta["rom"] = {"clamped_frames": clamped}
    return out
