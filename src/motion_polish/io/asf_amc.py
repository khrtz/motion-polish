"""Acclaim ASF / AMC reader (the CMU Graphics Lab Motion Capture Database format).

The ASF file holds a subject's calibrated skeleton (bones with a direction, length and an
``axis`` frame); each AMC file holds one motion of that subject (degrees, 120 fps for CMU).
Bones become joints placed where each bone starts; leaf bones get an extra ``<bone>_End`` joint
at their tip. Lengths are converted to metres: CMU files declare ``length 0.45``, meaning one
unit is 1 / 0.45 inch.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray
from ..skeleton import Skeleton

_INCH = 0.0254


def _sections(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    cur = ""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.startswith(":"):
            parts = line.split(None, 1)
            cur = parts[0][1:].lower()
            out.setdefault(cur, [])
            if len(parts) > 1:
                out[cur].append(parts[1])
        else:
            out.setdefault(cur, []).append(line.strip())
    return out


def parse_asf(text: str) -> dict[str, Any]:
    sec = _sections(text)
    units = {"length": 1.0, "angle": "deg"}
    for ln in sec.get("units", []):
        k, v = ln.split()[:2]
        units[k] = float(v) if k in ("length", "mass") else v
    root: dict[str, Any] = {"order": ["TX", "TY", "TZ", "RX", "RY", "RZ"], "axis": "XYZ",
                            "position": np.zeros(3), "orientation": np.zeros(3)}
    for ln in sec.get("root", []):
        p = ln.split()
        if p[0] == "order":
            root["order"] = [x.upper() for x in p[1:]]
        elif p[0] == "axis":
            root["axis"] = p[1].upper()
        elif p[0] in ("position", "orientation"):
            root[p[0]] = np.array([float(x) for x in p[1:4]])
    bones: dict[str, dict[str, Any]] = {}
    cur: dict[str, Any] | None = None
    in_limits = False
    for ln in sec.get("bonedata", []):
        p = ln.split()
        if p[0] == "begin":
            cur = {"dof": [], "axis": np.zeros(3), "axis_order": "XYZ", "direction": np.zeros(3), "length": 0.0}
            in_limits = False
        elif p[0] == "end":
            if cur is not None:
                bones[cur["name"]] = cur
            cur = None
        elif cur is None:
            continue
        elif p[0] == "name":
            cur["name"] = p[1]
        elif p[0] == "direction":
            cur["direction"] = np.array([float(x) for x in p[1:4]])
        elif p[0] == "length":
            cur["length"] = float(p[1])
        elif p[0] == "axis":
            cur["axis"] = np.array([float(x) for x in p[1:4]])
            cur["axis_order"] = p[4].upper() if len(p) > 4 else "XYZ"
        elif p[0] == "dof":
            cur["dof"] = [x.upper() for x in p[1:]]
            in_limits = False
        elif p[0] == "limits":
            in_limits = True
        elif in_limits:
            continue
    hierarchy: dict[str, list[str]] = {}
    for ln in sec.get("hierarchy", []):
        p = ln.split()
        if p[0] in ("begin", "end"):
            continue
        hierarchy.setdefault(p[0], []).extend(p[1:])
    return {"units": units, "root": root, "bones": bones, "hierarchy": hierarchy}


def parse_amc(text: str) -> list[dict[str, FloatArray]]:
    frames: list[dict[str, FloatArray]] = []
    cur: dict[str, FloatArray] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(":"):
            continue
        p = line.split()
        if len(p) == 1 and p[0].isdigit():
            cur = {}
            frames.append(cur)
        elif cur is not None:
            cur[p[0]] = np.array([float(x) for x in p[1:]])
    return frames


def _euler_xyz(order: str, deg: FloatArray) -> FloatArray:
    """ASF rotations are extrinsic about the listed axes (lower-case scipy order)."""
    return Q.from_euler(order.lower(), deg)


def load_asf_amc(asf_path: str | os.PathLike[str], amc_path: str | os.PathLike[str], *, fps: float = 120.0,
                 bone_map: Any = "cmu", name: str | None = None, loop: bool = False) -> Motion:
    """Read an ASF skeleton and one AMC motion of it (CMU: 120 fps)."""
    with open(asf_path, encoding="utf-8", errors="replace") as fh:
        asf = parse_asf(fh.read())
    with open(amc_path, encoding="utf-8", errors="replace") as fh:
        frames = parse_amc(fh.read())
    if not frames:
        raise ValueError(f"{amc_path}: no frames")
    scale = _INCH / float(asf["units"].get("length", 1.0))
    deg = str(asf["units"].get("angle", "deg")).lower().startswith("deg")
    bones = asf["bones"]
    # joints in tree order: root first, then bones depth first; leaves get a tip joint
    names: list[str] = ["root"]
    parents: list[int] = [-1]
    bone_of: list[str] = ["root"]

    def walk(bone: str, parent_idx: int) -> None:
        for child in asf["hierarchy"].get(bone, []):
            names.append(child)
            parents.append(parent_idx)
            bone_of.append(child)
            idx = len(names) - 1
            if asf["hierarchy"].get(child):
                walk(child, idx)
            else:
                names.append(child + "_End")
                parents.append(idx)
                bone_of.append("")

    walk("root", 0)
    n = len(names)
    f = len(frames)
    offsets = np.zeros((n, 3))
    for j in range(1, n):
        pb = bone_of[parents[j]]
        if pb != "root":
            b = bones[pb]
            offsets[j] = b["direction"] * b["length"] * scale
    rot = np.tile(Q.IDENTITY, (f, n, 1))
    tr = np.broadcast_to(offsets, (f, n, 3)).copy()

    # root: translation and rotation from the AMC "root" line in the declared order
    rv = np.stack([fr.get("root", np.zeros(6)) for fr in frames])
    order = asf["root"]["order"]
    t = np.zeros((f, 3))
    r = np.zeros((f, 3))
    for k, ch in enumerate(order):
        if k >= rv.shape[1]:
            break
        if ch.startswith("T"):
            t[:, "XYZ".index(ch[1])] = rv[:, k]
        else:
            r[:, "XYZ".index(ch[1])] = rv[:, k] if deg else np.degrees(rv[:, k])
    tr[:, 0] = t * scale
    raxis = asf["root"]["axis"]
    rot[:, 0] = _euler_xyz(raxis, r[:, ["XYZ".index(a) for a in raxis]])

    for j in range(1, n):
        bn = bone_of[j]
        if not bn:
            continue
        b = bones[bn]
        c = _euler_xyz(b["axis_order"], b["axis"][None])[0]
        ang = np.zeros((f, 3))
        vals = np.stack([fr.get(bn, np.zeros(len(b["dof"]))) for fr in frames]) if b["dof"] else np.zeros((f, 0))
        for k, d in enumerate(b["dof"]):
            if d.startswith("R"):
                ang[:, "XYZ".index(d[1])] = vals[:, k] if deg else np.degrees(vals[:, k])
        m = Q.from_euler("xyz", ang)
        rot[:, j] = Q.mul(Q.mul(c[None], m), Q.inv(c)[None])
    sk = Skeleton(names, parents, offsets, bone_map=bone_map, meta={"source": "asf_amc"})
    nm = name or os.path.splitext(os.path.basename(os.fspath(amc_path)))[0]
    return Motion(sk, rot, tr, fps, name=nm, loop=loop)
