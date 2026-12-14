"""BVH read and write (own parser, numpy only)."""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray
from ..skeleton import Skeleton


def _parse(text: str) -> tuple[list[dict[str, Any]], FloatArray, float]:
    tok = text.split()
    i = 0
    joints: list[dict[str, Any]] = []
    n_ch = 0

    def expect(word: str) -> None:
        nonlocal i
        if tok[i] != word:
            raise ValueError(f"BVH: expected {word!r} at token {i}, got {tok[i]!r}")
        i += 1

    def offset() -> FloatArray:
        nonlocal i
        expect("OFFSET")
        v = np.array([float(x) for x in tok[i:i + 3]])
        i += 3
        return v

    def node(parent: int) -> None:
        nonlocal i, n_ch
        kind = tok[i]
        i += 1
        if kind == "End":
            expect("Site")
            expect("{")
            off = offset()
            expect("}")
            joints.append({"name": joints[parent]["name"] + "_End", "parent": parent, "offset": off,
                           "channels": [], "first": 0})
            return
        name = tok[i]
        i += 1
        expect("{")
        idx = len(joints)
        joints.append({"name": name, "parent": parent, "offset": offset(), "channels": [], "first": 0})
        if tok[i] == "CHANNELS":
            k = int(tok[i + 1])
            joints[idx]["channels"] = tok[i + 2:i + 2 + k]
            joints[idx]["first"] = n_ch
            n_ch += k
            i += 2 + k
        while tok[i] != "}":
            if tok[i] not in ("JOINT", "End"):
                raise ValueError(f"BVH: unexpected token {tok[i]!r}")
            node(idx)
        i += 1

    expect("HIERARCHY")
    while tok[i] == "ROOT":
        node(-1)
    expect("MOTION")
    expect("Frames:")
    n_frames = int(tok[i])
    i += 1
    expect("Frame")
    expect("Time:")
    frame_time = float(tok[i])
    i += 1
    vals = np.array(tok[i:i + n_frames * n_ch], float)
    if vals.size != n_frames * n_ch:
        raise ValueError(f"BVH: expected {n_frames * n_ch} motion values, found {vals.size}")
    return joints, vals.reshape(n_frames, n_ch), frame_time


def load_bvh(path: str | os.PathLike[str], *, scale: float | None = None, end_sites: bool = True,
             bone_map: Any = "auto", name: str | None = None, loop: bool = False) -> Motion:
    """Read a BVH file. ``scale`` converts file units to metres; None guesses (a figure taller
    than 10 units is in centimetres). End Sites become joints named ``<parent>_End``."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        joints, motion, frame_time = _parse(fh.read())
    keep = [k for k, jt in enumerate(joints) if end_sites or not jt["name"].endswith("_End")]
    remap = {old: new for new, old in enumerate(keep)}
    f = motion.shape[0]
    n = len(keep)
    rot = np.tile(Q.IDENTITY, (f, n, 1))
    tr = np.zeros((f, n, 3))
    offsets = np.zeros((n, 3))
    for new, old in enumerate(keep):
        jt = joints[old]
        offsets[new] = jt["offset"]
        tr[:, new] = jt["offset"]
        chans = jt["channels"]
        pos_ch = [(c, k) for k, c in enumerate(chans) if c.lower().endswith("position")]
        for c, k in pos_ch:
            tr[:, new, "XYZ".index(c[0].upper())] = motion[:, jt["first"] + k]
        rch = [(c, k) for k, c in enumerate(chans) if c.lower().endswith("rotation")]
        if rch:
            order = "".join(c[0].upper() for c, _ in rch)
            ang = np.stack([motion[:, jt["first"] + k] for _, k in rch], axis=1)
            rot[:, new] = Q.from_euler(order, ang)
    parents = [remap.get(joints[k]["parent"], -1) for k in keep]
    if scale is None:
        sk0 = Skeleton([joints[k]["name"] for k in keep], parents, offsets, bone_map={})
        h = sk0.rest_world()[0][:, 1]
        scale = 0.01 if (h.max() - h.min()) > 10.0 else 1.0
    sk = Skeleton([joints[k]["name"] for k in keep], parents, offsets * scale, bone_map=bone_map,
                  meta={"source": "bvh"})
    nm = name or os.path.splitext(os.path.basename(os.fspath(path)))[0]
    return Motion(sk, rot, tr * scale, 1.0 / frame_time, name=nm, loop=loop)


def write_bvh(motion: Motion, path: str | os.PathLike[str], *, units: str = "cm", order: str = "ZXY",
              end_sites: bool = True) -> None:
    """Write a BVH file. BVH joints have no rest rotation, so each joint's rotation is written
    relative to its rest world orientation; offsets are the rest pose in world axes. Roots and
    joints whose translation is animated get position channels. ``units``: ``"cm"``
    or ``"m"``. Joints named ``*_End`` without children become End Sites."""
    sk = motion.skeleton
    k = 100.0 if units == "cm" else 1.0
    rest_pos, rest_rot = sk.rest_world()
    pos, rot = motion.fk()
    g = Q.mul(rot, Q.inv(rest_rot)[None])          # world rotation relative to rest
    local = np.empty_like(g)
    for j, p in enumerate(sk.parents):
        local[:, j] = g[:, j] if p < 0 else Q.mul(Q.inv(g[:, p]), g[:, j])
    is_end = [end_sites and sk.names[j].endswith("_End") and not sk.children(j) for j in range(len(sk))]
    moving = [bool(np.max(np.abs(motion.translations[:, j] - sk.offsets[j])) > 1e-6) for j in range(len(sk))]
    lines = ["HIERARCHY"]
    cols: list[FloatArray] = []

    def emit(j: int, depth: int) -> None:
        ind = "  " * depth
        p = sk.parents[j]
        off = (rest_pos[j] - (rest_pos[p] if p >= 0 else 0.0)) * k
        if p < 0:
            off = rest_pos[j] * k
        if is_end[j]:
            lines.extend([f"{ind}End Site", f"{ind}{{", f"{ind}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}", f"{ind}}}"])
            return
        lines.append(f"{ind}{'ROOT' if p < 0 else 'JOINT'} {sk.names[j]}")
        lines.append(f"{ind}{{")
        lines.append(f"{ind}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
        rch = " ".join(f"{a}rotation" for a in order)
        if p < 0:
            lines.append(f"{ind}  CHANNELS 6 Xposition Yposition Zposition {rch}")
            cols.append(pos[:, j] * k)
        elif moving[j]:
            lines.append(f"{ind}  CHANNELS 6 Xposition Yposition Zposition {rch}")
            cols.append(Q.rotate(Q.inv(g[:, p]), pos[:, j] - pos[:, p]) * k)
        else:
            lines.append(f"{ind}  CHANNELS 3 {rch}")
        cols.append(Q.to_euler(order, local[:, j]))
        kids = sk.children(j)
        for c in kids:
            emit(c, depth + 1)
        if not kids:
            lines.extend([f"{ind}  End Site", f"{ind}  {{", f"{ind}    OFFSET 0.000000 0.000000 0.000000", f"{ind}  }}"])
        lines.append(f"{ind}}}")

    for j, p in enumerate(sk.parents):
        if p < 0:
            emit(j, 0)
    data = np.concatenate(cols, axis=1)
    lines += ["MOTION", f"Frames: {motion.n_frames}", f"Frame Time: {1.0 / motion.fps:.8f}"]
    lines += [" ".join(f"{v:.5f}" for v in row) for row in data]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
