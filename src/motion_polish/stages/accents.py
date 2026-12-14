"""Anticipation and overshoot added to joint rotation curves.

Following the idea of the cartoon animation filter (Wang, Drucker, Agrawala, Cohen, SIGGRAPH
2006: subtract a smoothed copy of a curve to exaggerate it), split into its two halves:

* the curve minus a *look-ahead* (anti-causal, half-Gaussian) smoothing of itself is non-zero
  only *before* a move and points against it: added, the joint first dips the other way
  (anticipation);
* the curve minus a *look-back* (causal) smoothing is non-zero only *after* a move and points
  along it: added, the joint passes its target and settles back (overshoot).

Both are computed on each joint's local rotation as the rotation from the smoothed curve to the
curve (a small rotation vector), scaled by ``anticipation`` / ``overshoot`` and capped at
``max_deg``. ``width_s`` sets how long the wind-up and the settle last. Legs are not touched by
default (contacts). The pipeline measures the clip with motion-audit before and after this stage
and halves the amounts until nothing got worse (see ``pipeline``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray


@dataclass(frozen=True)
class AccentSettings:
    #: Strength of the wind-up before a move (fraction of the curve's deviation from its
    #: look-ahead smoothing). 0 disables.
    anticipation: float = 0.5
    #: Strength of the overshoot after a move. 0 disables.
    overshoot: float = 0.5
    #: Half-Gaussian width (s): how long the wind-up and settle last.
    width_s: float = 0.12
    #: Largest added rotation per joint (deg).
    max_deg: float = 10.0
    #: Roles to process.
    roles: tuple[str, ...] = (
        "spine", "chest", "upper_chest", "neck", "head",
        "shoulder_l", "upper_arm_l", "lower_arm_l", "hand_l",
        "shoulder_r", "upper_arm_r", "lower_arm_r", "hand_r",
    )


DEFAULT_ACCENTS = AccentSettings()


def _half_gauss(x: FloatArray, sigma: float, ahead: bool, loop: bool) -> FloatArray:
    """One-sided Gaussian smoothing along axis 0: looking ahead (future frames) or back."""
    n = int(np.ceil(3 * sigma)) + 1
    k = np.exp(-0.5 * (np.arange(n) / max(sigma, 1e-9)) ** 2)
    k /= k.sum()
    f = len(x)
    if loop:
        body = x[:-1]
        reps = int(np.ceil(n / len(body))) + 1
        ext = np.concatenate([body] * (2 * reps + 1), axis=0)
        off = reps * len(body)
    else:
        ext = np.concatenate([np.repeat(x[:1], n, axis=0), x, np.repeat(x[-1:], n, axis=0)], axis=0)
        off = n
    out = np.zeros_like(x)
    for i, w in enumerate(k):
        s = off + (i if ahead else -i)
        out += w * ext[s:s + f]
    return out


def accentuate(motion: Motion, settings: AccentSettings = DEFAULT_ACCENTS) -> Motion:
    sk = motion.skeleton
    out = motion.copy()
    sigma = settings.width_s * motion.fps
    cap = np.radians(settings.max_deg)
    peak = {}
    for role in settings.roles:
        if not sk.has_role(role):
            continue
        j = sk.role(role)
        r = Q.continuous(motion.rotations[:, j])
        add = np.zeros((motion.n_frames, 3))
        for amount, ahead in ((settings.anticipation, True), (settings.overshoot, False)):
            if amount <= 0:
                continue
            sm = Q.normalize(_half_gauss(r, sigma, ahead, motion.loop))
            add += amount * Q.log(Q.mul(Q.inv(sm), r))
        mag = np.linalg.norm(add, axis=-1, keepdims=True)
        add = np.where(mag > cap, add * cap / np.maximum(mag, 1e-12), add)
        out.rotations[:, j] = Q.mul(r, Q.exp(add))
        peak[sk.names[j]] = float(np.degrees(np.linalg.norm(add, axis=-1).max()))
    out.rotations = Q.continuous(out.rotations)
    if motion.loop:
        out.rotations[-1] = out.rotations[0]
    out.meta["accents"] = {"max_added_deg": peak}
    return out
