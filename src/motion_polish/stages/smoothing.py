"""Jitter removal: low-pass filters on joint rotations and the hips' path.

Rotations are filtered as hemisphere-aligned quaternion components and renormalised, which for
frame-to-frame changes far below 90 degrees is the same as filtering on the rotation manifold.
Filters are given in seconds / Hz, so the same settings work at any frame rate. Loops wrap.

Four filters are available; ``scripts/bench_filters.py`` measures them (noise removed vs. fast
motion kept); the default is the one that won there (``docs/filters.md``).

* ``savgol``: Savitzky-Golay (local polynomial fit, zero phase). Keeps peaks of fast moves well.
* ``butterworth``: zero-phase Butterworth low-pass (forward-backward).
* ``gaussian``: Gaussian kernel (zero phase).
* ``one_euro``: the 1 euro filter (Casiez et al., 2012): an adaptive low-pass whose cutoff rises
  with speed. Causal (lags), run forward and backward and averaged here to cancel the lag.

Contacts are not this stage's job: the foot lock runs after it and pins planted feet again, so
smoothing cannot make them slide (the tests check this).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt, savgol_filter

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray


@dataclass(frozen=True)
class SmoothSettings:
    #: ``"savgol"``, ``"butterworth"``, ``"gaussian"`` or ``"one_euro"``. Butterworth at 6 Hz had
    #: the lowest position error (mean of light and heavy noise) among the settings that kept at
    #: least 95 % of a fast arm swing's peak speed (docs/filters.md).
    method: str = "butterworth"
    #: savgol: window length (s) and polynomial order.
    window_s: float = 0.2
    polyorder: int = 3
    #: butterworth: cutoff (Hz) and order.
    cutoff_hz: float = 6.0
    order: int = 2
    #: gaussian: standard deviation (s).
    sigma_s: float = 0.025
    #: one_euro: minimum cutoff (Hz) and speed coefficient.
    min_cutoff_hz: float = 1.5
    beta: float = 0.3
    #: Also smooth the translation of the joint that carries the clip's travel (hips).
    translations: bool = True
    #: Filter the ankles' paths as positions and re-solve the legs with IK to follow them.
    #: Filtering hip, knee and ankle rotations separately bends the foot's path: on the
    #: synthetic walk the swing foot's clearance dropped from 6 cm to 2 cm mid-swing (a 6 Hz
    #: low-pass flattens the knee's flexion peak while the thigh keeps swinging); the paths of
    #: the feet themselves are smooth curves that a low-pass keeps.
    feet_ik: bool = True


DEFAULT_SMOOTH = SmoothSettings()


def _pad(x: FloatArray, n: int, loop: bool) -> FloatArray:
    if loop:
        body = x[:-1]
        reps = int(np.ceil(n / max(len(body), 1))) + 1
        ext = np.concatenate([body] * (2 * reps + 1) + [body[:1]], axis=0)
        start = reps * len(body) - n
        return ext[start:start + len(x) + 2 * n]
    if len(x) > n + 1:
        left = 2 * x[:1] - x[n:0:-1]          # odd reflection keeps the slope at the ends
        right = 2 * x[-1:] - x[-2:-n - 2:-1]
    else:
        left = np.repeat(x[:1], n, axis=0)
        right = np.repeat(x[-1:], n, axis=0)
    return np.concatenate([left, x, right], axis=0)


def _one_euro(x: FloatArray, fps: float, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> FloatArray:
    def alpha(cut: FloatArray | float) -> FloatArray:
        tau = 1.0 / (2 * np.pi * np.asarray(cut))
        return 1.0 / (1.0 + tau * fps)

    y = np.empty_like(x)
    dx_prev = np.zeros(x.shape[1:])
    y[0] = x[0]
    for i in range(1, len(x)):
        dx = (x[i] - y[i - 1]) * fps
        a_d = alpha(d_cutoff)
        dx_hat = a_d * dx + (1 - a_d) * dx_prev
        cut = min_cutoff + beta * np.abs(dx_hat)
        a = alpha(cut)
        y[i] = a * x[i] + (1 - a) * y[i - 1]
        dx_prev = dx_hat
    return y


def _pad_len(fps: float, settings: SmoothSettings) -> int:
    m = settings.method
    if m == "savgol":
        return _savgol_window(fps, settings)
    if m == "butterworth":
        return int(round(fps / settings.cutoff_hz)) * 3 + 1
    if m == "gaussian":
        return int(np.ceil(4 * settings.sigma_s * fps)) + 1
    if m == "one_euro":
        return int(round(fps))
    raise ValueError(f"unknown smoothing method {m!r}")


def _savgol_window(fps: float, settings: SmoothSettings) -> int:
    win = max(settings.polyorder + 2, int(round(settings.window_s * fps)))
    return win + 1 if win % 2 == 0 else win


def _core(xp: FloatArray, fps: float, settings: SmoothSettings) -> FloatArray:
    """Filter an already padded ``(N, C)`` array."""
    m = settings.method
    if m == "savgol":
        return savgol_filter(xp, _savgol_window(fps, settings), settings.polyorder, axis=0, mode="interp")
    if m == "butterworth":
        b, a = butter(settings.order, min(settings.cutoff_hz / (0.5 * fps), 0.99))
        return filtfilt(b, a, xp, axis=0, padtype=None)
    if m == "gaussian":
        return gaussian_filter1d(xp, settings.sigma_s * fps, axis=0, mode="nearest")
    fwd = _one_euro(xp, fps, settings.min_cutoff_hz, settings.beta)
    bwd = _one_euro(xp[::-1], fps, settings.min_cutoff_hz, settings.beta)[::-1]
    return 0.5 * (fwd + bwd)


def filter_array(x: FloatArray, fps: float, settings: SmoothSettings, loop: bool = False,
                 quaternions: bool = False) -> FloatArray:
    """Filter ``x`` ``(F, ...)`` along axis 0. ``quaternions``: ``x`` is ``(F, J, 4)``; signs are
    made continuous over the padded sequence (a loop can come back to -q of where it started)
    and the result is renormalised."""
    shp = x.shape
    n = _pad_len(fps, settings)
    if quaternions:
        xp = _pad(Q.continuous(x), n, loop)
        xp = Q.continuous(xp)
        if not loop:
            xp = Q.normalize(xp)
        y = _core(xp.reshape(len(xp), -1), fps, settings)[n:n + shp[0]].reshape(shp)
        y = Q.normalize(y)
    else:
        xp = _pad(x.reshape(shp[0], -1), n, loop)
        y = _core(xp, fps, settings)[n:n + shp[0]].reshape(shp)
    if loop:
        y[-1] = y[0]
    return y


def smooth(motion: Motion, settings: SmoothSettings = DEFAULT_SMOOTH) -> Motion:
    _pad_len(motion.fps, settings)                       # validates the method
    sk = motion.skeleton
    legs = [s for s in "lr" if all(sk.has_role(f"{r}_{s}") for r in ("upper_leg", "lower_leg", "foot"))]
    ankle_paths = {}
    if settings.feet_ik and legs:
        pos = motion.positions()
        for s in legs:
            a = pos[:, sk.role(f"foot_{s}")]
            if motion.loop:
                k = np.linspace(0.0, 1.0, motion.n_frames)[:, None]
                trend = a[0] + k * (a[-1] - a[0])
                ankle_paths[s] = filter_array(a - trend, motion.fps, settings, True) + trend
            else:
                ankle_paths[s] = filter_array(a, motion.fps, settings, False)
    out = motion.copy()
    out.rotations = Q.continuous(filter_array(out.rotations, motion.fps, settings, motion.loop, quaternions=True))
    if settings.translations:
        j = out.carrier()
        t = out.translations[:, j]
        if motion.loop:
            # remove the travel so the wrapped signal is continuous, filter, put it back
            k = np.linspace(0.0, 1.0, out.n_frames)[:, None]
            trend = t[0] + k * (t[-1] - t[0])
            out.translations[:, j] = filter_array(t - trend, motion.fps, settings, True) + trend
        else:
            out.translations[:, j] = filter_array(t, motion.fps, settings, False)
    if ankle_paths:
        from .ik import apply_limb_ik
        # the knee stays in the filtered leg's plane (no pull toward a reference direction: with
        # one, the knee moved 45 mm from the truth on the bench walk, see docs/filters.md)
        for s, path in ankle_paths.items():
            out = apply_limb_ik(out, sk.role(f"upper_leg_{s}"), sk.role(f"lower_leg_{s}"), sk.role(f"foot_{s}"), path,
                                pole_bias=0.0, knee_forward=False, max_reach=1.0)
        if motion.loop:
            out.rotations[-1] = out.rotations[0]     # keep the loop closed exactly
    return out
