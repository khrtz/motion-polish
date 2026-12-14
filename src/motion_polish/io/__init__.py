"""Readers and writers. :func:`load` picks a reader from the file extension."""
from __future__ import annotations

import glob
import os
import tempfile
from typing import Any

from ..motion import Motion
from ..skeleton import Skeleton
from .arrays import from_positions, from_smpl, load_npz
from .asf_amc import load_asf_amc
from .bvh import load_bvh, write_bvh
from .fbx import fbx_to_glb, find_blender
from .gltf import animation_names, load_gltf, load_skeleton_gltf, write_glb

__all__ = [
    "animation_names", "fbx_to_glb", "find_blender", "from_positions", "from_smpl", "load", "load_asf_amc",
    "load_bvh", "load_gltf", "load_npz", "load_skeleton", "load_skeleton_gltf", "write_bvh", "write_glb",
]


def _find_asf(amc: str) -> str:
    d = os.path.dirname(amc) or "."
    stem = os.path.basename(amc).split("_")[0]
    cand = os.path.join(d, stem + ".asf")
    if os.path.exists(cand):
        return cand
    found = sorted(glob.glob(os.path.join(d, "*.asf")))
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(f"no ASF skeleton for {amc} (looked for {cand}); pass asf=")


def load(path: str | os.PathLike[str], **kw: Any) -> Motion:
    """Read a clip: ``.bvh``, ``.glb`` / ``.gltf`` / ``.vrm`` (``animation=`` name or index),
    ``.amc`` (the subject's ``.asf`` is found next to it, or ``asf=``), ``.npz`` / ``.npy``
    (SMPL parameters or joint positions), ``.fbx`` (through Blender; ``blender=``). Keyword
    arguments go to the reader."""
    p = os.fspath(path)
    ext = os.path.splitext(p)[1].lower()
    if ext == ".bvh":
        return load_bvh(p, **kw)
    if ext in (".glb", ".gltf", ".vrm"):
        return load_gltf(p, **kw)
    if ext == ".amc":
        asf = kw.pop("asf", None) or _find_asf(p)
        return load_asf_amc(asf, p, **kw)
    if ext in (".npz", ".npy"):
        return load_npz(p, **kw)
    if ext == ".fbx":
        blender = kw.pop("blender", None)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "converted.glb")
            fbx_to_glb(p, out, blender=blender)
            kw.setdefault("name", os.path.splitext(os.path.basename(p))[0])
            return load_gltf(out, **kw)
    raise ValueError(f"unsupported file type {ext!r}: {p}")


def load_skeleton(path: str | os.PathLike[str], **kw: Any) -> Skeleton:
    """A skeleton at rest from a ``.glb`` / ``.gltf`` / ``.vrm`` (rest pose) or any clip file
    (the clip's skeleton)."""
    p = os.fspath(path)
    if os.path.splitext(p)[1].lower() in (".glb", ".gltf", ".vrm"):
        return load_skeleton_gltf(p, **kw)
    return load(p, **kw).skeleton
