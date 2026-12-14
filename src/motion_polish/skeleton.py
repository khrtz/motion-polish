"""Skeletons and bone naming.

A :class:`Skeleton` is a joint tree in its rest pose: per joint a parent, a rest offset (the
translation from the parent joint, in the parent's rest frame, metres) and a rest rotation (local,
relative to the parent). Joints are stored parents first. World space is Y up, metres; a character
faces +Z at rest when it comes from glTF, but nothing depends on that (retargeting measures each
skeleton's own forward).

Roles name the joints the stages need (``hips``, ``upper_leg_l`` ...). A *bone map* is
``{role: joint name}``; built-in maps cover Mixamo, Quaternius UAL (Unreal-mannequin style), CMU
ASF/AMC, CMU BVH conversions, SMPL / SMPL-X and VRM humanoid names.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import quat as Q
from .quat import FloatArray

#: Roles, VRM-humanoid style in snake case. ``toes`` is the ball of the foot (the toe base).
#: ``root`` is an optional joint above the hips that carries root motion (UAL, UE mannequin).
ROLES: tuple[str, ...] = (
    "root", "hips", "spine", "chest", "upper_chest", "neck", "head",
    "shoulder_l", "upper_arm_l", "lower_arm_l", "hand_l",
    "shoulder_r", "upper_arm_r", "lower_arm_r", "hand_r",
    "upper_leg_l", "lower_leg_l", "foot_l", "toes_l",
    "upper_leg_r", "lower_leg_r", "foot_r", "toes_r",
)

#: Roles a retarget must find in both skeletons (the rest is optional).
CORE_ROLES: tuple[str, ...] = (
    "hips", "upper_leg_l", "lower_leg_l", "foot_l", "upper_leg_r", "lower_leg_r", "foot_r",
)


def _sided(base: Mapping[str, str], sides: Mapping[str, tuple[str, str]]) -> dict[str, str]:
    out = dict(base)
    for role, (left, right) in sides.items():
        out[role + "_l"] = left
        out[role + "_r"] = right
    return out


MIXAMO = _sided(
    {"hips": "Hips", "spine": "Spine", "chest": "Spine1", "upper_chest": "Spine2", "neck": "Neck", "head": "Head"},
    {"shoulder": ("LeftShoulder", "RightShoulder"), "upper_arm": ("LeftArm", "RightArm"),
     "lower_arm": ("LeftForeArm", "RightForeArm"), "hand": ("LeftHand", "RightHand"),
     "upper_leg": ("LeftUpLeg", "RightUpLeg"), "lower_leg": ("LeftLeg", "RightLeg"),
     "foot": ("LeftFoot", "RightFoot"), "toes": ("LeftToeBase", "RightToeBase")},
)

UAL = _sided(
    {"root": "root", "hips": "pelvis", "spine": "spine_01", "chest": "spine_02", "upper_chest": "spine_03",
     "neck": "neck_01", "head": "Head"},
    {"shoulder": ("clavicle_l", "clavicle_r"), "upper_arm": ("upperarm_l", "upperarm_r"),
     "lower_arm": ("lowerarm_l", "lowerarm_r"), "hand": ("hand_l", "hand_r"),
     "upper_leg": ("thigh_l", "thigh_r"), "lower_leg": ("calf_l", "calf_r"),
     "foot": ("foot_l", "foot_r"), "toes": ("ball_l", "ball_r")},
)

#: CMU Graphics Lab ASF/AMC bone names (a joint sits where its bone starts).
CMU = _sided(
    {"hips": "root", "spine": "lowerback", "chest": "upperback", "upper_chest": "thorax", "neck": "lowerneck",
     "head": "head"},
    {"shoulder": ("lclavicle", "rclavicle"), "upper_arm": ("lhumerus", "rhumerus"),
     "lower_arm": ("lradius", "rradius"), "hand": ("lwrist", "rwrist"),
     "upper_leg": ("lfemur", "rfemur"), "lower_leg": ("ltibia", "rtibia"),
     "foot": ("lfoot", "rfoot"), "toes": ("ltoes", "rtoes")},
)

#: The widely used BVH conversions of the CMU database (Hips, LHipJoint, LeftUpLeg, LowerBack ...).
CMU_BVH = _sided(
    {"hips": "Hips", "spine": "LowerBack", "chest": "Spine", "upper_chest": "Spine1", "neck": "Neck",
     "head": "Head"},
    {"shoulder": ("LeftShoulder", "RightShoulder"), "upper_arm": ("LeftArm", "RightArm"),
     "lower_arm": ("LeftForeArm", "RightForeArm"), "hand": ("LeftHand", "RightHand"),
     "upper_leg": ("LeftUpLeg", "RightUpLeg"), "lower_leg": ("LeftLeg", "RightLeg"),
     "foot": ("LeftFoot", "RightFoot"), "toes": ("LeftToeBase", "RightToeBase")},
)

#: SMPL / SMPL-X / SMPL-H body joint names (the first 22 joints are the same in all three).
SMPL = _sided(
    {"hips": "pelvis", "spine": "spine1", "chest": "spine2", "upper_chest": "spine3", "neck": "neck",
     "head": "head"},
    {"shoulder": ("left_collar", "right_collar"), "upper_arm": ("left_shoulder", "right_shoulder"),
     "lower_arm": ("left_elbow", "right_elbow"), "hand": ("left_wrist", "right_wrist"),
     "upper_leg": ("left_hip", "right_hip"), "lower_leg": ("left_knee", "right_knee"),
     "foot": ("left_ankle", "right_ankle"), "toes": ("left_foot", "right_foot")},
)

#: VRM 0.x / 1.0 humanoid bone names (VRM files carry their own map; see ``io.gltf``).
VRM = _sided(
    {"hips": "hips", "spine": "spine", "chest": "chest", "upper_chest": "upperChest", "neck": "neck",
     "head": "head"},
    {"shoulder": ("leftShoulder", "rightShoulder"), "upper_arm": ("leftUpperArm", "rightUpperArm"),
     "lower_arm": ("leftLowerArm", "rightLowerArm"), "hand": ("leftHand", "rightHand"),
     "upper_leg": ("leftUpperLeg", "rightUpperLeg"), "lower_leg": ("leftLowerLeg", "rightLowerLeg"),
     "foot": ("leftFoot", "rightFoot"), "toes": ("leftToes", "rightToes")},
)

#: SMPL joint order (24 joints) with parents; SMPL-X / SMPL-H share the first 22.
SMPL_JOINTS: tuple[str, ...] = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
    "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hand", "right_hand",
)
SMPL_PARENTS: tuple[int, ...] = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)

BONE_MAPS: dict[str, dict[str, str]] = {
    "mixamo": MIXAMO, "ual": UAL, "cmu": CMU, "cmu_bvh": CMU_BVH, "smpl": SMPL, "vrm": VRM,
}

#: motion-audit role -> our role.
AUDIT_ROLES: dict[str, str] = {
    "hips": "hips",
    **{f"{a}_{s}": f"{b}_{s}" for s in "lr" for a, b in (
        ("hip", "upper_leg"), ("knee", "lower_leg"), ("ankle", "foot"), ("toe", "toes"),
        ("shoulder", "upper_arm"), ("elbow", "lower_arm"), ("wrist", "hand"))},
}


def normalize_name(name: str) -> str:
    """Lower-case and drop namespace prefixes (``mixamorig:Hips`` -> ``hips``, ``Armature|pelvis``
    -> ``pelvis``, ``mixamorig1_Hips`` -> ``hips``)."""
    n = name
    for sep in (":", "|"):
        if sep in n:
            n = n.rsplit(sep, 1)[1]
    if n.lower().startswith("mixamorig"):
        n = n[len("mixamorig"):].lstrip("0123456789").lstrip("_")
    return n.lower()


def match(names: Iterable[str], mapping: Mapping[str, str]) -> dict[str, str]:
    """Roles of ``mapping`` whose joint is in ``names`` (compared after :func:`normalize_name`)."""
    by_norm: dict[str, str] = {}
    for n in names:
        by_norm.setdefault(normalize_name(n), n)
    out = {}
    for role, bone in mapping.items():
        hit = by_norm.get(normalize_name(bone))
        if hit is not None:
            out[role] = hit
    return out


def resolve(names: Sequence[str], bone_map: str | Mapping[str, str] = "auto") -> dict[str, str]:
    """Role map for a list of joint names. ``bone_map``: ``"auto"`` (the built-in map that finds
    the most roles), a built-in name (``"mixamo"``, ``"ual"``, ``"cmu"``, ``"cmu_bvh"``,
    ``"smpl"``, ``"vrm"``), or a mapping ``{role: joint name}`` (it may also hold a ``"base"`` key
    naming a built-in map that it overrides)."""
    names = list(names)
    if isinstance(bone_map, Mapping):
        base = dict(bone_map)
        start: dict[str, str] = {}
        if "base" in base:
            start = resolve(names, str(base.pop("base")))
        unknown = [r for r in base if r not in ROLES]
        if unknown:
            raise KeyError(f"unknown roles {unknown}; roles are {list(ROLES)}")
        m = match(names, base)
        missing = [b for r, b in base.items() if r not in m]
        if missing:
            raise KeyError(f"joints not in the skeleton: {missing}")
        start.update(m)
        return start
    if bone_map == "auto":
        best: dict[str, str] = {}
        for mapping in BONE_MAPS.values():
            m = match(names, mapping)
            if len(m) > len(best):
                best = m
        return best
    if bone_map not in BONE_MAPS:
        raise KeyError(f"unknown bone map {bone_map!r}; built-in: {sorted(BONE_MAPS)}, 'auto'")
    return match(names, BONE_MAPS[bone_map])


@dataclass
class Skeleton:
    """A joint tree at rest.

    Args:
        names: joint names, parents before children.
        parents: parent index per joint, -1 for a root.
        offsets: ``(J, 3)`` rest translation from the parent joint in the parent's frame (m).
        rest_rotations: ``(J, 4)`` rest local rotations (w, x, y, z); identity when None.
        bone_map: how to find the roles; see :func:`resolve`.
        meta: loader details kept for writing back (glTF node indices, BVH channel orders ...).
    """

    names: list[str]
    parents: list[int]
    offsets: FloatArray
    rest_rotations: FloatArray | None = None
    bone_map: str | Mapping[str, str] = "auto"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.names = [str(n) for n in self.names]
        self.parents = [int(p) for p in self.parents]
        n = len(self.names)
        if len(self.parents) != n:
            raise ValueError("one parent per joint")
        for j, p in enumerate(self.parents):
            if p >= j:
                raise ValueError(f"joint {self.names[j]!r}: parents must come before children")
        self.offsets = np.asarray(self.offsets, float).reshape(n, 3)
        if self.rest_rotations is None:
            self.rest_rotations = np.tile(Q.IDENTITY, (n, 1))
        self.rest_rotations = Q.normalize(np.asarray(self.rest_rotations, float).reshape(n, 4))
        self._index = {nm: i for i, nm in enumerate(self.names)}
        self.roles: dict[str, str] = resolve(self.names, self.bone_map)

    # ----------------------------------------------------------------- lookup
    def __len__(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        if name in self._index:
            return self._index[name]
        raise KeyError(f"no joint {name!r}")

    def has_role(self, role: str) -> bool:
        return role in self.roles

    def role(self, role: str) -> int:
        """Joint index of a role (``"upper_leg_l"``) or, failing that, of a joint name."""
        if role in self.roles:
            return self._index[self.roles[role]]
        if role in self._index:
            return self._index[role]
        raise KeyError(f"role {role!r} not mapped (bone map {self.bone_map!r})")

    def children(self, j: int) -> list[int]:
        return [k for k, p in enumerate(self.parents) if p == j]

    def descendants(self, j: int) -> list[int]:
        out: list[int] = []
        stack = [j]
        while stack:
            k = stack.pop()
            for c in self.children(k):
                out.append(c)
                stack.append(c)
        return sorted(out)

    def is_ancestor(self, a: int, b: int) -> bool:
        """True when ``a`` is ``b`` or above it."""
        while b >= 0:
            if b == a:
                return True
            b = self.parents[b]
        return False

    # ----------------------------------------------------------------- rest pose
    def rest_world(self) -> tuple[FloatArray, FloatArray]:
        """World positions ``(J, 3)`` and rotations ``(J, 4)`` at rest."""
        n = len(self)
        pos = np.zeros((n, 3))
        rot = np.zeros((n, 4))
        rr = np.asarray(self.rest_rotations)
        for j, p in enumerate(self.parents):
            if p < 0:
                pos[j] = self.offsets[j]
                rot[j] = rr[j]
            else:
                pos[j] = pos[p] + Q.rotate(rot[p], self.offsets[j])
                rot[j] = Q.mul(rot[p], rr[j])
        return pos, rot

    def bone_length(self, role: str) -> float:
        """Distance from a role's joint to its parent at rest."""
        return float(np.linalg.norm(self.offsets[self.role(role)]))

    def leg_length(self) -> float:
        """Thigh + shin length at rest, mean of both sides (the retarget's scale)."""
        pos, _ = self.rest_world()
        out = []
        for s in "lr":
            h, k, a = (pos[self.role(f"{r}_{s}")] for r in ("upper_leg", "lower_leg", "foot"))
            out.append(np.linalg.norm(k - h) + np.linalg.norm(a - k))
        return float(np.mean(out))

    def forward(self, pos: FloatArray | None = None) -> FloatArray:
        """Horizontal forward of the body from the hip joints ``(left - right) x up`` (Y up)."""
        if pos is None:
            pos, _ = self.rest_world()
        side = pos[..., self.role("upper_leg_l"), :] - pos[..., self.role("upper_leg_r"), :]
        f = np.cross(side, np.array([0.0, 1.0, 0.0]))
        f[..., 1] = 0.0
        return f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)

    def subset_map(self) -> dict[str, str]:
        """motion-audit role map ``{audit role: joint name}`` for the roles this skeleton has."""
        return {a: self.roles[r] for a, r in AUDIT_ROLES.items() if r in self.roles}

    def copy(self) -> Skeleton:
        return Skeleton(list(self.names), list(self.parents), self.offsets.copy(),
                        np.asarray(self.rest_rotations).copy(), self.bone_map, dict(self.meta))
