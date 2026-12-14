"""Retiming to the game's movement speed.

A locomotion clip moves the body at some speed; the game moves the character at another. The
clip is played faster or slower (uniform time scaling) so that its travel speed equals the game
speed. Uniform scaling scales every velocity by the same factor, the hips' and the feet's alike,
so planted feet stay planted: the ratio of foot speed to travel speed, which is what motion-audit
calls slide, does not change (the tests check this).

Cadence changes have limits (``min_rate`` .. ``max_rate``): far outside them a walk stops looking
like a walk. Whatever is left beyond the limits is made up by stride length: the hips' horizontal
path is scaled by the remaining factor, and the foot lock (which runs after this stage) holds the
feet where they land, with leg IK covering the longer or shorter stride. The stride change is
itself limited (``max_stride_change``); past that the clip keeps a speed mismatch, reported.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..motion import Motion


@dataclass(frozen=True)
class RetimeSettings:
    #: The game's movement speed (m/s). None: no retiming.
    speed: float | None = None
    #: Playback rate limits. 0.8 - 1.25: within about a quarter, cadence changes read as the same
    #: gait (a common rule of thumb in locomotion sets, not measured here).
    min_rate: float = 0.8
    max_rate: float = 1.25
    #: Largest relative stride change after the rate limit.
    max_stride_change: float = 0.15
    #: Re-sample to this frame rate after retiming (None: keep).
    fps: float | None = None


DEFAULT_RETIME = RetimeSettings()


def travel_speed(motion: Motion) -> float:
    """Mean horizontal speed of the hips over the clip (m/s)."""
    h = motion.hips_world()
    d = h[-1] - h[0]
    d[1] = 0.0
    return float(np.linalg.norm(d) / max(motion.duration, 1e-9))


def retime(motion: Motion, settings: RetimeSettings = DEFAULT_RETIME) -> Motion:
    if settings.speed is None:
        return motion.copy()
    v = travel_speed(motion)
    if v < 1e-3:
        raise ValueError("the clip does not travel; retiming to a speed needs a locomotion clip")
    want = float(settings.speed) / v
    rate = float(np.clip(want, settings.min_rate, settings.max_rate))
    stride = float(np.clip(want / rate, 1 - settings.max_stride_change, 1 + settings.max_stride_change))
    n = max(2, int(round(motion.duration / rate * motion.fps)) + 1)
    t = np.linspace(0.0, motion.duration, n)          # whole frames: the end (a loop's seam) is kept
    rate = motion.duration * motion.fps / (n - 1)    # the rate actually used
    out = motion.sample(t)
    out.fps = motion.fps
    if abs(stride - 1.0) > 1e-9:
        j = out.carrier()
        hp = out.positions()[:, j]
        d = (hp - hp[0]) * (stride - 1.0)
        d[:, 1] = 0.0
        out.move_joint_world(j, d)
    if settings.fps:
        out = out.resample(settings.fps)
    achieved = travel_speed(out)
    out.meta["retime"] = {"source_speed": v, "target_speed": float(settings.speed), "rate": rate,
                          "stride_scale": stride, "achieved_speed": achieved,
                          "residual_rel_error": abs(achieved - settings.speed) / settings.speed}
    out.meta["expected_speed"] = float(settings.speed)
    return out
