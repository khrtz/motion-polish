"""Clips from arrays: SMPL-family joint rotations, or joint positions only.

Video pose estimators and text-to-motion models usually hand out one of:

* SMPL / SMPL-X / SMPL-H parameters: per frame axis-angle rotations of the body joints
  (``poses`` ``(F, 3 * J)``, or AMASS-style ``root_orient`` + ``pose_body``) and the pelvis
  translation ``trans``. Turning these into joint positions needs the body model's rest joints.
  The SMPL models are licensed separately and are **not** shipped here: pass the rest joints you
  computed with your own copy (``rest_joints`` ``(J, 3)``) or the posed joints the tool exported
  (``joints`` ``(F, J, 3)``); the rest offsets are recovered from those.
* Joint positions only ``(F, J, 3)`` (HumanML3D-style 22-joint output, many estimators): the
  rotations are solved here (:func:`from_positions`).
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray
from ..skeleton import SMPL_JOINTS, SMPL_PARENTS, Skeleton

#: Z-up (AMASS) to Y-up: (x, y, z) -> (x, z, -y).
_Z_TO_Y = Q.from_axis_angle(np.array([1.0, 0.0, 0.0]), -np.pi / 2)


def _to_y_up(up: str) -> FloatArray:
    if up == "y":
        return Q.IDENTITY.copy()
    if up == "z":
        return _Z_TO_Y
    raise ValueError("up must be 'y' or 'z'")


def _kabsch(a: FloatArray, b: FloatArray, w: FloatArray | None = None) -> FloatArray:
    """Rotations ``(F, 4)`` best taking vectors ``a`` ``(K, 3)`` onto ``b`` ``(F, K, 3)``."""
    w = np.ones(a.shape[0]) if w is None else w
    h = np.einsum("k,ki,fkj->fij", w, a, b)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(np.einsum("fij,fjk->fik", u, vt)))
    dm = np.tile(np.eye(3), (len(h), 1, 1))
    dm[:, 2, 2] = d
    r = np.einsum("fji,fjk,fkl->fil", vt, dm, np.transpose(u, (0, 2, 1)))
    return Q.from_matrix(r)


def from_positions(positions: ArrayLike, names: Sequence[str], parents: Sequence[int], fps: float, *,
                   up: str = "y", bone_map: Any = "auto", name: str = "clip", loop: bool = False,
                   rest_frame: int = 0) -> Motion:
    """Solve joint rotations from joint positions ``(F, J, 3)`` (m).

    The rest pose is frame ``rest_frame`` with every bone set to its median length. A joint with
    several children is turned by the best fit of all of them (Kabsch); a joint with one child by
    the shortest turn from its parent's frame, so a twist that positions cannot show stays at
    zero instead of being guessed. Bone lengths are made rigid; ``motion.meta["fit_error_mm"]``
    reports how far the rigid skeleton lands from the given points."""
    p = np.asarray(positions, float)
    q_up = _to_y_up(up)
    p = Q.rotate(q_up, p)
    f, n, _ = p.shape
    par = [int(x) for x in parents]
    for j, pj in enumerate(par):
        if pj >= j:
            raise ValueError("parents must come before children")
    vec = np.zeros((f, n, 3))
    for j, pj in enumerate(par):
        if pj >= 0:
            vec[:, j] = p[:, j] - p[:, pj]
    length = np.median(np.linalg.norm(vec, axis=-1), axis=0)
    rest_dir = vec[rest_frame] / np.maximum(np.linalg.norm(vec[rest_frame], axis=-1, keepdims=True), 1e-9)
    offsets = rest_dir * length[:, None]
    for j, pj in enumerate(par):
        if pj < 0:
            offsets[j] = p[rest_frame, j]
    sk = Skeleton(list(names), par, offsets, bone_map=bone_map, meta={"source": "positions"})
    world = np.tile(Q.IDENTITY, (f, n, 1))
    for j in range(n):
        kids = sk.children(j)
        pj = par[j]
        base = world[:, pj] if pj >= 0 else np.tile(Q.IDENTITY, (f, 1))
        if len(kids) >= 2:
            world[:, j] = _kabsch(offsets[kids], vec[:, kids], length[kids])
        elif len(kids) == 1:
            c = kids[0]
            cur = Q.rotate(base, offsets[c])
            world[:, j] = Q.mul(Q.between(cur, vec[:, c]), base)
        else:
            world[:, j] = base
    world = Q.continuous(world)
    local = np.zeros_like(world)
    for j, pj in enumerate(par):
        local[:, j] = world[:, j] if pj < 0 else Q.mul(Q.inv(world[:, pj]), world[:, j])
    root = [j for j, pj in enumerate(par) if pj < 0]
    tr = np.broadcast_to(offsets, (f, n, 3)).copy()
    for r in root:
        tr[:, r] = p[:, r]
    m = Motion(sk, local, tr, fps, name=name, loop=loop)
    err = np.linalg.norm(m.positions() - p, axis=-1)
    m.meta["fit_error_mm"] = float(np.mean(err) * 1000)
    return m


def from_smpl(poses: ArrayLike, trans: ArrayLike, fps: float, *, rest_joints: ArrayLike | None = None,
              joints: ArrayLike | None = None, n_joints: int | None = None, up: str = "y",
              name: str = "clip", loop: bool = False) -> Motion:
    """SMPL-family parameters to a clip on the SMPL body joints (22 for SMPL-X / SMPL-H bodies,
    24 for SMPL).

    Args:
        poses: ``(F, 3 * K)`` axis-angle per joint in SMPL order (K >= the joints used); extra
            joints (jaw, eyes, fingers) are ignored.
        trans: ``(F, 3)`` pelvis translation (m).
        rest_joints: ``(K, 3)`` joint positions of the body model at rest for the subject's shape
            (from your own copy of the model). Either this or ``joints``.
        joints: ``(F, K, 3)`` posed joint positions as exported with the parameters; the rest
            offsets are recovered from them.
        n_joints: how many body joints to use (default: 24 if both hands' joints are present in
            ``rest_joints`` / ``joints`` and poses, else 22).
        up: ``"y"`` or ``"z"`` (AMASS is Z up).
    """
    aa = np.asarray(poses, float)
    f = aa.shape[0]
    aa = aa.reshape(f, -1, 3)
    if rest_joints is None and joints is None:
        raise ValueError("SMPL parameters need the body model's joints: pass rest_joints (J, 3) computed with "
                         "your own SMPL model, or the posed joints (F, J, 3) the tool exported. "
                         "The SMPL models are licensed separately and are not included.")
    k_avail = aa.shape[1]
    src = np.asarray(rest_joints if rest_joints is not None else joints, float)
    k_pts = src.shape[-2]
    k = n_joints or (24 if min(k_avail, k_pts) >= 24 else 22)
    names = list(SMPL_JOINTS[:k])
    par = list(SMPL_PARENTS[:k])
    local = Q.exp(aa[:, :k])
    if rest_joints is not None:
        rj = np.asarray(rest_joints, float)[:k]
        offsets = np.zeros((k, 3))
        for j, pj in enumerate(par):
            offsets[j] = rj[j] - (rj[pj] if pj >= 0 else 0.0)
    else:
        pj_ = np.asarray(joints, float)[:, :k]
        world = np.zeros((f, k, 4))
        for j, pj in enumerate(par):
            world[:, j] = local[:, j] if pj < 0 else Q.mul(world[:, pj], local[:, j])
        offs = np.zeros((f, k, 3))
        for j, pj in enumerate(par):
            if pj >= 0:
                offs[:, j] = Q.rotate(Q.inv(world[:, pj]), pj_[:, j] - pj_[:, pj])
        offsets = np.median(offs, axis=0)
        offsets[0] = pj_[0, 0] - np.asarray(trans, float)[0]
    q_up = _to_y_up(up)
    tr = np.broadcast_to(offsets, (f, k, 3)).copy()
    # the pelvis sits at trans + its rest position; turn the whole clip to Y up
    tr[:, 0] = Q.rotate(q_up, np.asarray(trans, float) + offsets[0])
    local[:, 0] = Q.mul(q_up[None], local[:, 0])
    offs_world = offsets.copy()
    offs_world[0] = Q.rotate(q_up, offsets[0])
    sk = Skeleton(names, par, offs_world, bone_map="smpl", meta={"source": "smpl"})
    # SMPL's rest frame is Z/Y up depending on the data; the root rotation already includes q_up,
    # so non-root offsets stay in the model's own frame (rest rotation of the root = q_up).
    sk.rest_rotations = np.tile(Q.IDENTITY, (k, 1))
    sk.rest_rotations[0] = q_up
    return Motion(sk, local, tr, fps, name=name, loop=loop)


def load_npz(path: str | os.PathLike[str], *, fps: float | None = None, up: str = "y", bone_map: Any = "auto",
             names: Sequence[str] | None = None, parents: Sequence[int] | None = None,
             name: str | None = None, loop: bool = False) -> Motion:
    """Read a ``.npz`` / ``.npy`` of SMPL parameters or joint positions. Keys looked for:

    * ``poses`` (or ``root_orient`` + ``pose_body``), ``trans``, and ``rest_joints`` or ``joints``
      -> :func:`from_smpl`;
    * ``joints`` / ``positions`` only, or a bare ``.npy`` ``(F, J, 3)`` -> :func:`from_positions`
      (22 or 24 joints are taken to be SMPL body joints unless ``names`` / ``parents`` are given).

    ``fps`` falls back to the file's ``mocap_framerate`` / ``fps`` / 30."""
    path = os.fspath(path)
    nm = name or os.path.splitext(os.path.basename(path))[0]
    if path.lower().endswith(".npy"):
        data: Mapping[str, Any] = {"joints": np.load(path)}
    else:
        data = dict(np.load(path, allow_pickle=False))
    rate = fps or float(data.get("mocap_framerate", data.get("fps", 30.0)))
    poses = data.get("poses")
    if poses is None and "pose_body" in data:
        poses = np.concatenate([data["root_orient"], data["pose_body"]], axis=1)
    pts = data.get("joints", data.get("positions"))
    if poses is not None and "trans" in data:
        return from_smpl(poses, data["trans"], rate, rest_joints=data.get("rest_joints"), joints=pts, up=up,
                         name=nm, loop=loop)
    if pts is None:
        raise ValueError(f"{path}: no 'poses'+'trans' or 'joints'/'positions' arrays")
    pts = np.asarray(pts, float)
    if names is None or parents is None:
        k = pts.shape[1]
        if k not in (22, 24):
            raise ValueError(f"{path}: {k} joints; pass names= and parents=")
        names, parents = SMPL_JOINTS[:k], SMPL_PARENTS[:k]
        bone_map = "smpl" if bone_map == "auto" else bone_map
    return from_positions(pts, names, parents, rate, up=up, bone_map=bone_map, name=nm, loop=loop)
