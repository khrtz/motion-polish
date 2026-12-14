"""Quaternion helpers on numpy arrays. Quaternions are ``(..., 4)`` in (w, x, y, z) order, unit
length; vectors are ``(..., 3)``. Angles are radians unless a name says ``deg``."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

FloatArray = NDArray[np.float64]

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def normalize(q: ArrayLike) -> FloatArray:
    qa = np.asarray(q, float)
    return qa / np.maximum(np.linalg.norm(qa, axis=-1, keepdims=True), 1e-12)


def mul(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Hamilton product ``a * b`` (apply ``b`` first, then ``a``)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def inv(q: ArrayLike) -> FloatArray:
    """Inverse of a unit quaternion (its conjugate)."""
    out = np.array(q, float, copy=True)
    out[..., 1:] *= -1.0
    return out


def rotate(q: ArrayLike, v: ArrayLike) -> FloatArray:
    """Rotate vectors ``v`` by ``q``."""
    q = np.asarray(q, float)
    v = np.asarray(v, float)
    u = q[..., 1:]
    w = q[..., :1]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def from_axis_angle(axis: ArrayLike, angle: ArrayLike) -> FloatArray:
    ax = np.asarray(axis, float)
    ax = ax / np.maximum(np.linalg.norm(ax, axis=-1, keepdims=True), 1e-12)
    a = np.asarray(angle, float)[..., None] * 0.5
    return np.concatenate([np.cos(a), np.sin(a) * ax], axis=-1)


def exp(v: ArrayLike) -> FloatArray:
    """Rotation vector (axis * angle) to quaternion."""
    va = np.asarray(v, float)
    ang = np.linalg.norm(va, axis=-1, keepdims=True)
    half = 0.5 * ang
    s = np.where(ang > 1e-9, np.sin(half) / np.maximum(ang, 1e-12), 0.5 - ang * ang / 48.0)
    return np.concatenate([np.cos(half), s * va], axis=-1)


def log(q: ArrayLike) -> FloatArray:
    """Quaternion to rotation vector (axis * angle), angle in [0, pi]."""
    qa = np.asarray(q, float)
    qa = np.where(qa[..., :1] < 0, -qa, qa)
    w = np.clip(qa[..., :1], -1.0, 1.0)
    vn = np.linalg.norm(qa[..., 1:], axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(vn, w)
    s = np.where(vn > 1e-9, ang / np.maximum(vn, 1e-12), 2.0)
    return s * qa[..., 1:]


def angle(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Angle (rad) of the rotation taking ``a`` to ``b``."""
    d = np.abs(np.sum(np.asarray(a, float) * np.asarray(b, float), axis=-1))
    return 2.0 * np.arccos(np.clip(d, 0.0, 1.0))


def power(q: ArrayLike, t: ArrayLike) -> FloatArray:
    """``q ** t`` (the rotation scaled along the shortest path)."""
    return exp(log(q) * np.asarray(t, float)[..., None])


def slerp(a: ArrayLike, b: ArrayLike, t: ArrayLike) -> FloatArray:
    """Spherical interpolation, shortest path. ``t`` broadcasts against the leading axes."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    t = np.asarray(t, float)
    d = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.abs(d)
    th = np.arccos(np.clip(d, -1.0, 1.0))
    s = np.sin(th)
    tt = t[..., None]
    small = s < 1e-6
    w0 = np.where(small, 1 - tt, np.sin((1 - tt) * th) / np.where(small, 1, s))
    w1 = np.where(small, tt, np.sin(tt * th) / np.where(small, 1, s))
    return normalize(w0 * a + w1 * b)


def between(u: ArrayLike, v: ArrayLike) -> FloatArray:
    """Shortest rotation taking direction ``u`` to direction ``v``."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    d = np.sum(u * v, axis=-1, keepdims=True)
    c = np.cross(u, v)
    q = np.concatenate([1.0 + d, c], axis=-1)
    # opposite vectors: rotate 180 degrees about any axis perpendicular to u
    opp = (d[..., 0] < -1 + 1e-9)
    if np.any(opp):
        alt = np.cross(u, np.array([1.0, 0.0, 0.0]))
        bad = np.linalg.norm(alt, axis=-1) < 1e-6
        alt = np.where(bad[..., None], np.cross(u, np.array([0.0, 1.0, 0.0])), alt)
        q = np.where(opp[..., None], np.concatenate([np.zeros_like(d), alt], axis=-1), q)
    return normalize(q)


def from_frame(primary: ArrayLike, secondary: ArrayLike) -> FloatArray:
    """The rotation whose image of +Y is ``primary`` and of +Z is ``secondary`` made orthogonal
    to it. A bone frame: Y along the bone, Z a reference direction such as the body's forward."""
    y = np.asarray(primary, float)
    y = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
    z = np.asarray(secondary, float)
    z = z - y * np.sum(z * y, axis=-1, keepdims=True)
    z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
    x = np.cross(y, z)
    m = np.stack([x, y, z], axis=-1)
    return from_matrix(m)


def to_matrix(q: ArrayLike) -> FloatArray:
    qa = normalize(q)
    w, x, y, z = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3]
    out = np.empty(qa.shape[:-1] + (3, 3))
    out[..., 0, 0] = 1 - 2 * (y * y + z * z)
    out[..., 0, 1] = 2 * (x * y - z * w)
    out[..., 0, 2] = 2 * (x * z + y * w)
    out[..., 1, 0] = 2 * (x * y + z * w)
    out[..., 1, 1] = 1 - 2 * (x * x + z * z)
    out[..., 1, 2] = 2 * (y * z - x * w)
    out[..., 2, 0] = 2 * (x * z - y * w)
    out[..., 2, 1] = 2 * (y * z + x * w)
    out[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def from_matrix(m: ArrayLike) -> FloatArray:
    ma = np.asarray(m, float)
    shp = ma.shape[:-2]
    xyzw = Rotation.from_matrix(ma.reshape(-1, 3, 3)).as_quat()
    return xyzw[:, [3, 0, 1, 2]].reshape(shp + (4,))


def to_xyzw(q: ArrayLike) -> FloatArray:
    return np.asarray(q, float)[..., [1, 2, 3, 0]]


def from_xyzw(q: ArrayLike) -> FloatArray:
    return normalize(np.asarray(q, float)[..., [3, 0, 1, 2]])


def from_euler(order: str, deg: ArrayLike) -> FloatArray:
    """Intrinsic rotations in ``order`` (e.g. ``"ZXY"`` for BVH channels Z, X, Y), degrees."""
    d = np.asarray(deg, float)
    shp = d.shape[:-1]
    r = Rotation.from_euler(order.upper(), d.reshape(-1, len(order)), degrees=True)
    return r.as_quat()[:, [3, 0, 1, 2]].reshape(shp + (4,))


def to_euler(order: str, q: ArrayLike) -> FloatArray:
    """Inverse of :func:`from_euler`; degrees, unwrapped along axis 0 so curves stay continuous."""
    qa = np.asarray(q, float)
    shp = qa.shape[:-1]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # gimbal lock warnings: the result is still a valid rotation
        e = Rotation.from_quat(to_xyzw(qa).reshape(-1, 4)).as_euler(order.upper(), degrees=True)
    e = e.reshape(shp + (len(order),))
    if e.ndim >= 2:
        e = np.degrees(np.unwrap(np.radians(e), axis=0))
    return e


def continuous(q: ArrayLike, axis: int = 0) -> FloatArray:
    """Flip signs along ``axis`` so consecutive quaternions lie in the same hemisphere (q and -q are
    the same rotation; interpolating or filtering across a sign change goes the long way round)."""
    qa = np.array(q, float, copy=True)
    qa = np.moveaxis(qa, axis, 0)
    for i in range(1, qa.shape[0]):
        d = np.sum(qa[i] * qa[i - 1], axis=-1)
        qa[i] = np.where((d < 0)[..., None], -qa[i], qa[i])
    return np.moveaxis(qa, 0, axis)


def swing_twist(q: ArrayLike, axis: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Split ``q`` into ``swing * twist`` with ``twist`` about ``axis`` (in the rotated frame's
    parent space before the rotation, i.e. ``axis`` is the bone axis in the bone's own frame)."""
    qa = np.asarray(q, float)
    ax = np.asarray(axis, float)
    ax = ax / np.maximum(np.linalg.norm(ax, axis=-1, keepdims=True), 1e-12)
    p = np.sum(qa[..., 1:] * ax, axis=-1, keepdims=True) * ax
    tw = np.concatenate([qa[..., :1], p], axis=-1)
    n = np.linalg.norm(tw, axis=-1, keepdims=True)
    tw = np.where(n > 1e-9, tw / np.maximum(n, 1e-12), IDENTITY)
    sw = mul(qa, inv(tw))
    return sw, tw


def mean(q: ArrayLike) -> FloatArray:
    """Average rotation of ``(n, 4)`` quaternions (eigenvector method)."""
    qa = continuous(np.asarray(q, float))
    m = qa.T @ qa
    w, v = np.linalg.eigh(m)
    out = v[:, -1]
    return out if out[0] >= 0 else -out


def yaw_of(fwd: ArrayLike) -> FloatArray:
    """Heading (rad) of forward vectors about +Y: 0 for +Z, pi/2 for +X."""
    f = np.asarray(fwd, float)
    return np.arctan2(f[..., 0], f[..., 2])


def yaw_quat(yaw: ArrayLike) -> FloatArray:
    """Rotation by ``yaw`` radians about +Y."""
    return from_axis_angle(np.array([0.0, 1.0, 0.0]), yaw)
