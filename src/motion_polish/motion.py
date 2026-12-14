"""A clip on a skeleton: local joint rotations and translations over time."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import quat as Q
from .quat import FloatArray
from .skeleton import Skeleton


@dataclass
class Motion:
    """One animation clip.

    Args:
        skeleton: the joint tree.
        rotations: ``(F, J, 4)`` local rotations (w, x, y, z), relative to the parent joint.
        translations: ``(F, J, 3)`` local translations (m, parent frame). None = the rest offsets
            on every frame except the root, whose translation must then be given by ``root``.
        fps: samples per second.
        name: clip name (used for outputs).
        loop: the clip is a loop. Loops are stored closed: the last frame repeats the first.
        meta: free-form notes carried to the report (``root_velocity`` of an in-place clip ...).
    """

    skeleton: Skeleton
    rotations: FloatArray
    translations: FloatArray
    fps: float
    name: str = "clip"
    loop: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        r = Q.normalize(np.asarray(self.rotations, float))
        n = len(self.skeleton)
        if r.ndim != 3 or r.shape[1:] != (n, 4):
            raise ValueError(f"rotations must be (frames, {n}, 4), got {r.shape}")
        t = np.asarray(self.translations, float)
        if t.shape != r.shape[:2] + (3,):
            raise ValueError(f"translations must be (frames, {n}, 3), got {t.shape}")
        if r.shape[0] < 2:
            raise ValueError("a clip needs at least 2 frames")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        self.rotations = Q.continuous(r)
        self.translations = t

    # ------------------------------------------------------------------ basics
    @classmethod
    def from_root(cls, skeleton: Skeleton, rotations: ArrayLike, root_translation: ArrayLike, fps: float,
                  **kw: Any) -> Motion:
        """Build with rest offsets everywhere but the root joint(s), which take ``root_translation``
        ``(F, 3)``."""
        r = np.asarray(rotations, float)
        t = np.broadcast_to(skeleton.offsets, r.shape[:2] + (3,)).copy()
        rt = np.asarray(root_translation, float)
        for j, p in enumerate(skeleton.parents):
            if p < 0:
                t[:, j] = rt
        return cls(skeleton, r, t, fps, **kw)

    @property
    def n_frames(self) -> int:
        return int(self.rotations.shape[0])

    @property
    def dt(self) -> float:
        return 1.0 / self.fps

    @property
    def duration(self) -> float:
        return (self.n_frames - 1) / self.fps

    def copy(self, **changes: Any) -> Motion:
        kw: dict[str, Any] = dict(skeleton=self.skeleton, rotations=self.rotations.copy(),
                                  translations=self.translations.copy(), fps=self.fps, name=self.name,
                                  loop=self.loop, meta=dict(self.meta))
        kw.update(changes)
        return Motion(**kw)

    # ------------------------------------------------------------------ kinematics
    def fk(self) -> tuple[FloatArray, FloatArray]:
        """World positions ``(F, J, 3)`` and rotations ``(F, J, 4)``."""
        f, n = self.rotations.shape[:2]
        pos = np.zeros((f, n, 3))
        rot = np.zeros((f, n, 4))
        for j, p in enumerate(self.skeleton.parents):
            if p < 0:
                pos[:, j] = self.translations[:, j]
                rot[:, j] = self.rotations[:, j]
            else:
                pos[:, j] = pos[:, p] + Q.rotate(rot[:, p], self.translations[:, j])
                rot[:, j] = Q.mul(rot[:, p], self.rotations[:, j])
        return pos, rot

    def positions(self) -> FloatArray:
        return self.fk()[0]

    def set_world_rotations(self, joints: Sequence[int], world: FloatArray, rot: FloatArray | None = None) -> None:
        """Set world rotations ``(F, len(joints), 4)`` of some joints, keeping every other joint's
        local rotation. ``rot``: the current world rotations (from :meth:`fk`), if at hand. The
        joints are processed parents first."""
        if rot is None:
            rot = self.fk()[1]
        rot = rot.copy()
        order = np.argsort(joints)
        for k in order:
            j = joints[k]
            p = self.skeleton.parents[j]
            parent = rot[:, p] if p >= 0 else np.tile(Q.IDENTITY, (self.n_frames, 1))
            self.rotations[:, j] = Q.mul(Q.inv(parent), world[:, k])
            # children's world rotations follow
            rot[:, j] = world[:, k]
            for c in self.skeleton.descendants(j):
                pc = self.skeleton.parents[c]
                rot[:, c] = Q.mul(rot[:, pc], self.rotations[:, c])
        self.rotations = Q.continuous(self.rotations)

    def move_joint_world(self, j: int, delta: ArrayLike) -> None:
        """Translate joint ``j`` (and everything below it) by world vectors ``delta`` ``(F, 3)``."""
        p = self.skeleton.parents[j]
        d = np.asarray(delta, float)
        if p < 0:
            self.translations[:, j] += d
        else:
            prot = self.fk()[1][:, p]
            self.translations[:, j] += Q.rotate(Q.inv(prot), d)

    def carrier(self) -> int:
        """The joint that carries the clip's travel: the hips if mapped, else the first root."""
        sk = self.skeleton
        return sk.role("hips") if sk.has_role("hips") else sk.parents.index(-1)

    def loop_travel_local(self) -> tuple[int, FloatArray]:
        """For a loop: the carrier joint and its horizontal travel per cycle in its parent's frame."""
        j = self.carrier()
        pos, rot = self.fk()
        d = pos[-1, j] - pos[0, j]
        d[1] = 0.0
        p = self.skeleton.parents[j]
        if p >= 0:
            d = Q.rotate(Q.inv(rot[0, p]), d)
        return j, d

    def close_loop(self) -> None:
        """For a loop: make the last frame repeat the first exactly (rotations, and translations
        plus the travel per cycle on the carrier). Stages that work frame by frame can leave the
        two a fraction of a millimetre apart."""
        if not self.loop:
            return
        j, travel = self.loop_travel_local()
        self.rotations[-1] = self.rotations[0]
        t = self.translations[0].copy()
        t[j] = self.translations[0, j] + travel
        self.translations[-1] = t

    def hips_world(self) -> FloatArray:
        return self.positions()[:, self.skeleton.role("hips")]

    # ------------------------------------------------------------------ time
    def sample(self, times: ArrayLike) -> Motion:
        """Resample at ``times`` (s from the first frame): slerp rotations, linear translations.
        Loops wrap (times beyond the end continue from the start, root travel included)."""
        t = np.asarray(times, float)
        f = self.n_frames
        x = t * self.fps
        if self.loop:
            period = f - 1
            cyc = np.floor(np.maximum(x - 1e-6, 0.0) / period)   # the last frame stays the last frame
            xr = x - cyc * period
        else:
            cyc = np.zeros_like(x)
            xr = np.clip(x, 0, f - 1)
        i0 = np.clip(np.floor(xr).astype(int), 0, f - 2)
        u = xr - i0
        rot = Q.slerp(self.rotations[i0], self.rotations[i0 + 1], np.broadcast_to(u[:, None], (len(t), len(self.skeleton))))
        tr = (1 - u)[:, None, None] * self.translations[i0] + u[:, None, None] * self.translations[i0 + 1]
        if self.loop and np.any(cyc != 0):
            j, local_travel = self.loop_travel_local()
            tr[:, j] = tr[:, j] + cyc[:, None] * local_travel[None]
        return self.copy(rotations=rot, translations=tr)

    def resample(self, fps: float) -> Motion:
        """The clip at another frame rate (same duration; the last frame is kept)."""
        if abs(fps - self.fps) < 1e-9:
            return self.copy()
        n = int(round(self.duration * fps)) + 1
        t = np.arange(n) / fps
        t[-1] = min(t[-1], self.duration)
        out = self.sample(t)
        out.fps = float(fps)
        return out

    def trim(self, start_s: float = 0.0, end_s: float | None = None) -> Motion:
        a = int(round(start_s * self.fps))
        b = self.n_frames - 1 if end_s is None else int(round(end_s * self.fps))
        a = max(0, min(a, self.n_frames - 2))
        b = max(a + 1, min(b, self.n_frames - 1))
        return self.copy(rotations=self.rotations[a:b + 1], translations=self.translations[a:b + 1])

    # ------------------------------------------------------------------ npz cache
    def to_arrays(self) -> dict[str, np.ndarray]:
        sk = self.skeleton
        return {"rotations": self.rotations, "translations": self.translations, "fps": np.array(self.fps),
                "loop": np.array(self.loop), "name": np.array(self.name),
                "sk_names": np.array(sk.names), "sk_parents": np.array(sk.parents),
                "sk_offsets": sk.offsets, "sk_rest": np.asarray(sk.rest_rotations)}
