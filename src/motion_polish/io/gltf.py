"""glTF 2.0 / GLB read and write (numpy only).

Reading: the skeleton is the joints of one skin (or, without skins, the animated nodes and their
ancestors). Node transforms above the skeleton (an ``Armature`` node with a rotation or a 0.01
scale) are folded in, so the result is in world space, Y up, metres.

Writing has two modes:

* :func:`write_glb` with ``template=None``: a GLB with just the skeleton (nodes + a skin) and the
  animations. Godot, Unity, Unreal and Blender import it as a skeleton with clips.
* :func:`write_glb` with ``template="character.glb"``: a copy of that character file (mesh,
  materials, skin) whose animations are replaced by the given clips, which must be on that
  file's skeleton (the retarget target). This is what you drop into a game project.
"""
from __future__ import annotations

import base64
import json
import os
import struct
from collections.abc import Sequence
from typing import Any

import numpy as np

from .. import quat as Q
from ..motion import Motion
from ..quat import FloatArray
from ..skeleton import Skeleton

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


# ============================================================================ low level
def read_document(path: str | os.PathLike[str]) -> tuple[dict[str, Any], list[bytes]]:
    path = os.fspath(path)
    with open(path, "rb") as fh:
        raw = fh.read()
    base = os.path.dirname(path)
    bin_chunk = b""
    if raw[:4] == b"glTF":
        off = 12
        doc: dict[str, Any] = {}
        while off < len(raw):
            length, kind = struct.unpack_from("<II", raw, off)
            data = raw[off + 8:off + 8 + length]
            if kind == 0x4E4F534A:
                doc = json.loads(data)
            elif kind == 0x004E4942:
                bin_chunk = data
            off += 8 + length
    else:
        doc = json.loads(raw.decode("utf-8"))
    buffers = []
    for b in doc.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(bin_chunk)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            with open(os.path.join(base, uri), "rb") as fh:
                buffers.append(fh.read())
    return doc, buffers


def accessor(doc: dict[str, Any], buffers: list[bytes], k: int) -> FloatArray:
    acc = doc["accessors"][k]
    dtype = np.dtype(_COMP[acc["componentType"]])
    nc = _NCOMP[acc["type"]]
    count = acc["count"]
    if "bufferView" not in acc:
        out = np.zeros((count, nc))
    else:
        bv = doc["bufferViews"][acc["bufferView"]]
        data = buffers[bv["buffer"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride") or dtype.itemsize * nc
        arr = np.ndarray((count, nc), dtype=dtype, buffer=data, offset=start, strides=(stride, dtype.itemsize))
        out = arr.astype(float)
        if acc.get("normalized") and dtype.kind in "iu":
            out = np.maximum(out / float(np.iinfo(dtype.name).max), -1.0)
    if "sparse" in acc:
        sp = acc["sparse"]
        ib = doc["bufferViews"][sp["indices"]["bufferView"]]
        idt = np.dtype(_COMP[sp["indices"]["componentType"]])
        idx = np.frombuffer(buffers[ib["buffer"]], idt, sp["count"],
                            ib.get("byteOffset", 0) + sp["indices"].get("byteOffset", 0))
        vb = doc["bufferViews"][sp["values"]["bufferView"]]
        vals = np.frombuffer(buffers[vb["buffer"]], dtype, sp["count"] * nc,
                             vb.get("byteOffset", 0) + sp["values"].get("byteOffset", 0)).reshape(-1, nc)
        out = out.copy()
        out[idx.astype(int)] = vals
    return out


def _sample(times: FloatArray, values: FloatArray, interp: str, t: FloatArray, is_rot: bool) -> FloatArray:
    n = len(times)
    if interp == "CUBICSPLINE":
        values = values.reshape(n, 3, -1)
        tan_in, v, tan_out = values[:, 0], values[:, 1], values[:, 2]
    else:
        v = values
    if n == 1:
        return np.repeat(v[:1], len(t), axis=0)
    k = np.clip(np.searchsorted(times, t, side="right") - 1, 0, n - 2)
    t0, t1 = times[k], times[k + 1]
    td = np.maximum(t1 - t0, 1e-12)
    u = np.clip((t - t0) / td, 0.0, 1.0)
    if interp == "STEP":
        out = np.where(u[:, None] >= 1.0, v[k + 1], v[k])
    elif interp == "CUBICSPLINE":
        uu = u[:, None]
        u2, u3 = uu * uu, uu * uu * uu
        out = ((2 * u3 - 3 * u2 + 1) * v[k] + (u3 - 2 * u2 + uu) * td[:, None] * tan_out[k]
               + (-2 * u3 + 3 * u2) * v[k + 1] + (u3 - u2) * td[:, None] * tan_in[k + 1])
        if is_rot:
            out = out / np.linalg.norm(out, axis=-1, keepdims=True)
    elif is_rot:
        out = Q.to_xyzw(Q.slerp(Q.from_xyzw(v[k]), Q.from_xyzw(v[k + 1]), u))
    else:
        out = (1 - u)[:, None] * v[k] + u[:, None] * v[k + 1]
    return out


def _trs(t: FloatArray, q_xyzw: FloatArray, s: FloatArray) -> FloatArray:
    m = np.zeros(t.shape[:-1] + (4, 4))
    m[..., :3, :3] = Q.to_matrix(Q.from_xyzw(q_xyzw)) * s[..., None, :]
    m[..., :3, 3] = t
    m[..., 3, 3] = 1.0
    return m


def animation_names(path: str | os.PathLike[str]) -> list[str]:
    doc, _ = read_document(path)
    return [a.get("name", f"animation_{i}") for i, a in enumerate(doc.get("animations", []))]


def vrm_bone_map(doc: dict[str, Any]) -> dict[str, str] | None:
    """VRM 0.x / 1.0 humanoid bones as ``{role: node name}``, or None."""
    from ..skeleton import VRM
    names = {i: nd.get("name", f"node_{i}") for i, nd in enumerate(doc.get("nodes", []))}
    by_vrm: dict[str, int] = {}
    ext = doc.get("extensions", {})
    if "VRMC_vrm" in ext:
        for bone, v in ext["VRMC_vrm"].get("humanoid", {}).get("humanBones", {}).items():
            by_vrm[bone] = int(v["node"])
    elif "VRM" in ext:
        for v in ext["VRM"].get("humanoid", {}).get("humanBones", []):
            by_vrm[v["bone"]] = int(v["node"])
    if not by_vrm:
        return None
    return {role: names[by_vrm[b]] for role, b in VRM.items() if b in by_vrm}


# ============================================================================ read
def _node_tree(doc: dict[str, Any]) -> list[int]:
    parent = [-1] * len(doc.get("nodes", []))
    for i, nd in enumerate(doc.get("nodes", [])):
        for c in nd.get("children", []):
            parent[c] = i
    return parent


def _rest_local(nd: dict[str, Any]) -> FloatArray:
    if "matrix" in nd:
        return np.array(nd["matrix"], float).reshape(4, 4).T
    return _trs(np.array(nd.get("translation", [0, 0, 0]), float), np.array(nd.get("rotation", [0, 0, 0, 1]), float),
                np.array(nd.get("scale", [1, 1, 1]), float))


def _world_static(doc: dict[str, Any], parent: list[int], i: int) -> FloatArray:
    m = np.eye(4)
    while i >= 0:
        m = _rest_local(doc["nodes"][i]) @ m
        i = parent[i]
    return m


def _split(m: FloatArray) -> tuple[FloatArray, FloatArray]:
    lin = m[..., :3, :3]
    rot = lin / np.maximum(np.linalg.norm(lin, axis=-2, keepdims=True), 1e-12)
    return m[..., :3, 3], Q.from_matrix(rot)


def load_skeleton_gltf(path: str | os.PathLike[str], *, skin: int = 0, bone_map: Any = "auto") -> Skeleton:
    """Only the skeleton (rest pose) of a glTF / GLB file."""
    doc, _ = read_document(path)
    return _skeleton(doc, skin, bone_map, os.fspath(path))


def _skeleton(doc: dict[str, Any], skin: int, bone_map: Any, path: str,
              animated: set[int] | None = None) -> Skeleton:
    nodes = doc["nodes"]
    parent = _node_tree(doc)
    skins = doc.get("skins", [])
    if skins:
        joints = list(skins[skin]["joints"])
    else:
        anim = set(animated or [])
        joints = sorted(anim | {a for n in anim for a in _ancestors(parent, n)})
    jset = set(joints)

    def jparent(j: int) -> int:
        p = parent[j]
        while p >= 0 and p not in jset:
            p = parent[p]
        return p

    # parents first
    order: list[int] = []
    seen: set[int] = set()

    def visit(j: int) -> None:
        if j in seen:
            return
        p = jparent(j)
        if p >= 0:
            visit(p)
        seen.add(j)
        order.append(j)

    for j in joints:
        visit(j)
    idx = {j: k for k, j in enumerate(order)}
    world = {j: _world_static(doc, parent, j) for j in order}
    pos, rot = {}, {}
    for j in order:
        pos[j], rot[j] = _split(world[j])
    offsets = np.zeros((len(order), 3))
    rest = np.zeros((len(order), 4))
    parents = []
    for k, j in enumerate(order):
        p = jparent(j)
        parents.append(idx[p] if p >= 0 else -1)
        if p >= 0:
            offsets[k] = Q.rotate(Q.inv(rot[p]), pos[j] - pos[p])
            rest[k] = Q.mul(Q.inv(rot[p]), rot[j])
        else:
            offsets[k] = pos[j]
            rest[k] = rot[j]
    names = [nodes[j].get("name", f"node_{j}") for j in order]
    if bone_map == "vrm":
        bone_map = vrm_bone_map(doc) or "vrm"
    elif bone_map == "auto":
        vm = vrm_bone_map(doc)
        if vm:
            bone_map = vm
    top = [j for j in order if jparent(j) < 0]
    meta = {"source": "gltf", "path": path, "nodes": order,
            "above": {int(j): _world_static(doc, parent, parent[j]).tolist() if parent[j] >= 0 else np.eye(4).tolist()
                      for j in top}}
    return Skeleton(names, parents, offsets, rest, bone_map=bone_map, meta=meta)


def _ancestors(parent: list[int], n: int) -> list[int]:
    out = []
    p = parent[n]
    while p >= 0:
        out.append(p)
        p = parent[p]
    return out


def load_gltf(path: str | os.PathLike[str], animation: str | int = 0, *, fps: float = 30.0, skin: int = 0,
              bone_map: Any = "auto", name: str | None = None, loop: bool | None = None) -> Motion:
    """Read one animation of a ``.gltf`` / ``.glb``, sampled every ``1 / fps`` s (last key
    included). ``loop=None`` marks clips whose name starts or ends with ``loop`` / ``cycle`` as
    loops (Godot's import rule)."""
    path = os.fspath(path)
    doc, buffers = read_document(path)
    anims = doc.get("animations", [])
    if not anims:
        raise ValueError(f"{path}: no animations")
    if isinstance(animation, str):
        names = [a.get("name", f"animation_{i}") for i, a in enumerate(anims)]
        if animation not in names:
            raise KeyError(f"no animation {animation!r}; have {names}")
        anim = anims[names.index(animation)]
        aname = animation
    else:
        anim = anims[animation]
        aname = anim.get("name", f"animation_{animation}")
    animated = {ch["target"]["node"] for ch in anim["channels"] if "node" in ch["target"]}
    sk = _skeleton(doc, skin, bone_map, path, animated)
    nodes = doc["nodes"]
    parent = _node_tree(doc)
    end = 0.0
    for s in anim["samplers"]:
        end = max(end, float(accessor(doc, buffers, s["input"])[:, 0].max()))
    n = int(np.floor(end * fps + 1e-6)) + 1
    t = np.arange(n) / fps
    if n < 2:
        t = np.array([0.0, max(end, 1.0 / fps)])
    T: dict[int, FloatArray] = {}
    R: dict[int, FloatArray] = {}
    S: dict[int, FloatArray] = {}
    for ch in anim["channels"]:
        tgt = ch["target"]
        if "node" not in tgt or tgt["path"] not in ("translation", "rotation", "scale"):
            continue
        smp = anim["samplers"][ch["sampler"]]
        times = accessor(doc, buffers, smp["input"])[:, 0]
        vals = accessor(doc, buffers, smp["output"])
        out = _sample(times, vals, smp.get("interpolation", "LINEAR"), t, tgt["path"] == "rotation")
        {"translation": T, "rotation": R, "scale": S}[tgt["path"]][tgt["node"]] = out
    order = sk.meta["nodes"]
    f = len(t)
    world: dict[int, FloatArray] = {}

    def world_of(i: int) -> FloatArray:
        if i in world:
            return world[i]
        nd = nodes[i]
        if i in T or i in R or i in S:
            m = _trs(T.get(i, np.broadcast_to(np.array(nd.get("translation", [0, 0, 0]), float), (f, 3))),
                     R.get(i, np.broadcast_to(np.array(nd.get("rotation", [0, 0, 0, 1]), float), (f, 4))),
                     S.get(i, np.broadcast_to(np.array(nd.get("scale", [1, 1, 1]), float), (f, 3))))
        else:
            m = np.broadcast_to(_rest_local(nd), (f, 4, 4))
        if parent[i] >= 0:
            m = world_of(parent[i]) @ m
        world[i] = m
        return m

    pos = np.stack([_split(world_of(j))[0] for j in order], axis=1)
    rot = np.stack([_split(world_of(j))[1] for j in order], axis=1)
    rot = Q.continuous(rot)
    lrot = np.zeros_like(rot)
    ltr = np.zeros_like(pos)
    for k, p in enumerate(sk.parents):
        if p < 0:
            lrot[:, k] = rot[:, k]
            ltr[:, k] = pos[:, k]
        else:
            lrot[:, k] = Q.mul(Q.inv(rot[:, p]), rot[:, k])
            ltr[:, k] = Q.rotate(Q.inv(rot[:, p]), pos[:, k] - pos[:, p])
    if loop is None:
        low = aname.lower()
        loop = any(low.startswith(w) or low.endswith(w) for w in ("loop", "cycle"))
    return Motion(sk, lrot, ltr, fps, name=name or aname, loop=bool(loop))


# ============================================================================ write
class _Bin:
    def __init__(self) -> None:
        self.data = bytearray()
        self.views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def add_view(self, raw: bytes) -> int:
        while len(self.data) % 4:
            self.data.append(0)
        self.views.append({"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)})
        self.data.extend(raw)
        return len(self.views) - 1

    def add(self, arr: FloatArray, kind: str, minmax: bool = False) -> int:
        a = np.ascontiguousarray(np.asarray(arr, np.float32))
        view = self.add_view(a.tobytes())
        acc: dict[str, Any] = {"bufferView": view, "componentType": 5126, "count": int(a.shape[0]), "type": kind}
        if minmax:
            flat = a.reshape(a.shape[0], -1)
            acc["min"] = [float(x) for x in flat.min(axis=0)]
            acc["max"] = [float(x) for x in flat.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def _node_tracks(motion: Motion, node_frames: dict[int, FloatArray] | None = None,
                 tol: float = 1e-6) -> list[tuple[int, str, FloatArray]]:
    """Per joint (index into the skeleton) the rotation track and, where it moves, the
    translation track, in the node-local space of the file. ``node_frames``: for top joints the
    static world matrix of their parent node (folded in when reading)."""
    sk = motion.skeleton
    out: list[tuple[int, str, FloatArray]] = []
    pos, rot = motion.fk()
    for j, p in enumerate(sk.parents):
        if p >= 0:
            r = motion.rotations[:, j]
            t = motion.translations[:, j]
        else:
            above = np.asarray((node_frames or {}).get(j, np.eye(4)), float)
            a_t, a_r = _split(above)
            a_s = float(np.linalg.norm(above[:3, 0]))
            r = Q.mul(Q.inv(a_r)[None], rot[:, j])
            t = Q.rotate(Q.inv(a_r)[None], pos[:, j] - a_t) / a_s
        out.append((j, "rotation", Q.to_xyzw(Q.continuous(r))))
        moving = np.max(np.abs(t - t[0])) > tol or np.max(np.abs(t[0] - sk.offsets[j])) > tol
        if p < 0 or moving:
            out.append((j, "translation", t))
    return out


def _add_animation(b: _Bin, motion: Motion, node_of: Sequence[int], node_frames: dict[int, FloatArray] | None,
                   scale_of: dict[int, float] | None = None) -> dict[str, Any]:
    times = np.arange(motion.n_frames) / motion.fps
    t_acc = b.add(times[:, None], "SCALAR", minmax=True)
    samplers, channels = [], []
    for j, path, vals in _node_tracks(motion, node_frames):
        if path == "translation" and scale_of and j in scale_of and motion.skeleton.parents[j] >= 0:
            vals = vals / scale_of[j]
        acc = b.add(vals, "VEC4" if path == "rotation" else "VEC3")
        samplers.append({"input": t_acc, "output": acc, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": int(node_of[j]), "path": path}})
    return {"name": motion.name, "samplers": samplers, "channels": channels}


def _glb_bytes(doc: dict[str, Any], data: bytes) -> bytes:
    js = json.dumps(doc, separators=(",", ":"), sort_keys=False).encode("utf-8")
    js += b" " * ((4 - len(js) % 4) % 4)
    data = bytes(data) + b"\0" * ((4 - len(data) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(data)
    return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(data), 0x004E4942) + data)


def write_glb(motions: Motion | Sequence[Motion], path: str | os.PathLike[str], *,
              template: str | os.PathLike[str] | None = None, extras: dict[str, Any] | None = None) -> None:
    """Write clips to a GLB. All clips must share one skeleton. ``template``: a glTF / GLB
    character whose skeleton the clips are on (see the module notes). ``extras`` is stored in
    ``asset.extras`` (the run's settings and version)."""
    ms = [motions] if isinstance(motions, Motion) else list(motions)
    if not ms:
        raise ValueError("no clips")
    sk = ms[0].skeleton
    for m in ms[1:]:
        if m.skeleton.names != sk.names:
            raise ValueError("all clips in one file must share a skeleton")
    if template is None:
        _write_skeleton_glb(ms, path, extras)
    else:
        _write_into_template(ms, path, template, extras)


def _write_skeleton_glb(ms: list[Motion], path: str | os.PathLike[str], extras: dict[str, Any] | None) -> None:
    sk = ms[0].skeleton
    b = _Bin()
    nodes: list[dict[str, Any]] = []
    for j, nm in enumerate(sk.names):
        nd: dict[str, Any] = {"name": nm}
        t = sk.offsets[j]
        r = Q.to_xyzw(np.asarray(sk.rest_rotations)[j])
        if np.any(np.abs(t) > 0):
            nd["translation"] = [float(x) for x in t]
        if abs(r[3] - 1.0) > 1e-9:
            nd["rotation"] = [float(x) for x in r]
        kids = sk.children(j)
        if kids:
            nd["children"] = kids
        nodes.append(nd)
    rest_pos, rest_rot = sk.rest_world()
    ibm = np.zeros((len(sk), 4, 4))
    for j in range(len(sk)):
        m = np.eye(4)
        m[:3, :3] = Q.to_matrix(rest_rot[j])
        m[:3, 3] = rest_pos[j]
        ibm[j] = np.linalg.inv(m)
    ibm_acc = b.add(np.transpose(ibm, (0, 2, 1)).reshape(len(sk), 16), "MAT4")
    roots = [j for j, p in enumerate(sk.parents) if p < 0]
    anims = [_add_animation(b, m, list(range(len(sk))), None) for m in ms]
    asset: dict[str, Any] = {"version": "2.0", "generator": "motion-polish"}
    if extras:
        asset["extras"] = extras
    doc = {"asset": asset, "scene": 0, "scenes": [{"nodes": roots}], "nodes": nodes,
           "skins": [{"name": "skeleton", "joints": list(range(len(sk))), "inverseBindMatrices": ibm_acc,
                      "skeleton": roots[0]}],
           "animations": anims, "accessors": b.accessors, "bufferViews": b.views,
           "buffers": [{"byteLength": len(b.data)}]}
    with open(path, "wb") as fh:
        fh.write(_glb_bytes(doc, bytes(b.data)))


def _write_into_template(ms: list[Motion], path: str | os.PathLike[str], template: str | os.PathLike[str],
                         extras: dict[str, Any] | None) -> None:
    doc, buffers = read_document(template)
    sk = ms[0].skeleton
    tsk = _skeleton(doc, 0, "auto", os.fspath(template))
    if tsk.names != sk.names:
        raise ValueError("the clips are not on the template's skeleton (retarget to it first)")
    node_of = tsk.meta["nodes"]
    above = {int(k): np.asarray(v) for k, v in tsk.meta["above"].items()}
    node_frames = {tsk.meta["nodes"].index(n): m for n, m in above.items()}
    parent = _node_tree(doc)
    # scale of each joint's parent space (an Armature node may scale everything below it)
    scale_of = {}
    for j, n in enumerate(node_of):
        w = _world_static(doc, parent, parent[n]) if parent[n] >= 0 else np.eye(4)
        scale_of[j] = float(np.linalg.norm(w[:3, 0]))
    # keep everything but the old animations: copy the buffer views still referenced
    doc.pop("animations", None)
    used_acc: set[int] = set()
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            used_acc.update(prim.get("attributes", {}).values())
            if "indices" in prim:
                used_acc.add(prim["indices"])
            for tg in prim.get("targets", []):
                used_acc.update(tg.values())
    for s in doc.get("skins", []):
        if "inverseBindMatrices" in s:
            used_acc.add(s["inverseBindMatrices"])
    used_views: set[int] = set()
    old_acc = doc.get("accessors", [])
    for a in used_acc:
        acc = old_acc[a]
        if "bufferView" in acc:
            used_views.add(acc["bufferView"])
        if "sparse" in acc:
            used_views.add(acc["sparse"]["indices"]["bufferView"])
            used_views.add(acc["sparse"]["values"]["bufferView"])
    for img in doc.get("images", []):
        if "bufferView" in img:
            used_views.add(img["bufferView"])
    b = _Bin()
    view_map: dict[int, int] = {}
    for v in sorted(used_views):
        bv = doc["bufferViews"][v]
        raw = buffers[bv.get("buffer", 0)][bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        nv = b.add_view(raw)
        for k in ("byteStride", "target", "name"):
            if k in bv:
                b.views[nv][k] = bv[k]
        view_map[v] = nv
    acc_map: dict[int, int] = {}
    for a in sorted(used_acc):
        acc = json.loads(json.dumps(old_acc[a]))
        if "bufferView" in acc:
            acc["bufferView"] = view_map[acc["bufferView"]]
        if "sparse" in acc:
            acc["sparse"]["indices"]["bufferView"] = view_map[acc["sparse"]["indices"]["bufferView"]]
            acc["sparse"]["values"]["bufferView"] = view_map[acc["sparse"]["values"]["bufferView"]]
        b.accessors.append(acc)
        acc_map[a] = len(b.accessors) - 1
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            prim["attributes"] = {k: acc_map[v] for k, v in prim.get("attributes", {}).items()}
            if "indices" in prim:
                prim["indices"] = acc_map[prim["indices"]]
            if "targets" in prim:
                prim["targets"] = [{k: acc_map[v] for k, v in tg.items()} for tg in prim["targets"]]
    for s in doc.get("skins", []):
        if "inverseBindMatrices" in s:
            s["inverseBindMatrices"] = acc_map[s["inverseBindMatrices"]]
    for img in doc.get("images", []):
        if "bufferView" in img:
            img["bufferView"] = view_map[img["bufferView"]]
    doc["animations"] = [_add_animation(b, m, node_of, node_frames, scale_of) for m in ms]
    doc["accessors"] = b.accessors
    doc["bufferViews"] = b.views
    doc["buffers"] = [{"byteLength": len(b.data)}]
    doc.setdefault("asset", {})["generator"] = "motion-polish"
    if extras:
        doc["asset"]["extras"] = extras
    with open(path, "wb") as fh:
        fh.write(_glb_bytes(doc, bytes(b.data)))
