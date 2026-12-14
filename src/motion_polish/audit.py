"""Measuring with motion-audit: before / after reports and regression checks."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .motion import Motion

try:
    import motion_audit as MA
except ImportError as e:  # pragma: no cover
    raise ImportError("motion-polish needs motion-audit: pip install git+https://github.com/khrtz/motion-audit") from e

#: Checks where a smaller value is better (the rest are informational or "higher is better").
LOWER_IS_BETTER = {
    "foot_slide_total", "foot_slide_moving", "foot_slide_standing", "stance_speed_spread", "speed_match",
    "loop_seam", "floor_penetration", "knee_reversal", "knee_flip", "twist_flip", "joint_rom",
}
HIGHER_IS_BETTER = {"foot_speed_ratio"}


def to_audit_clip(motion: Motion, *, root_velocity: Any = None) -> MA.Clip:
    """A motion-audit ``Clip`` of the motion in world space. The contact points' ground offsets
    are their rest heights (skeleton rest pose, lowest foot point on the floor). Joints above the
    hips (a ``root`` bone at the origin) have no body and are left out: a root that stays at the
    origin while the hips travel would read as a loop seam of one stride."""
    from . import quat as Q
    from .stages.retarget import contact_rest_heights
    sk = motion.skeleton
    pos, rot = motion.fk()
    keep = list(range(len(sk)))
    if sk.has_role("hips"):
        h = sk.role("hips")
        keep = [j for j in keep if not (sk.is_ancestor(j, h) and j != h)]
    remap = {old: new for new, old in enumerate(keep)}
    parents = []
    for j in keep:
        p = sk.parents[j]
        while p >= 0 and p not in remap:
            p = sk.parents[p]
        parents.append(remap.get(p, -1))
    mats = Q.to_matrix(rot[:, keep])
    go = contact_rest_heights(sk) if sk.has_role("foot_l") else {}
    rv = root_velocity if root_velocity is not None else motion.meta.get("root_velocity")
    return MA.Clip(pos[:, keep], [sk.names[j] for j in keep], motion.fps, skeleton=sk.subset_map(), rotations=mats,
                   parents=parents, up="y", loop=motion.loop, loop_closed=True, root_velocity=rv,
                   ground_offset=go, name=motion.name)


def audit(motion: Motion, thresholds: MA.Thresholds = MA.DEFAULT, *, expected_speed: float | None = None,
          root_velocity: Any = None) -> MA.Report:
    return MA.audit(to_audit_clip(motion, root_velocity=root_velocity), thresholds, expected_speed=expected_speed)


def values(report: MA.Report) -> dict[str, dict[str, Any]]:
    """``{check: {"value", "unit", "status"}}`` with NaN / skipped as None (JSON friendly)."""
    out = {}
    for c in report.checks:
        v = c.value
        if v is not None and (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            v = None
        out[c.name] = {"value": None if v is None else float(v), "unit": c.unit, "status": c.status,
                       "limit": c.limit}
    return out


@dataclass
class Comparison:
    before: dict[str, dict[str, Any]]
    after: dict[str, dict[str, Any]]
    regressions: list[str] = field(default_factory=list)
    newly_failed: list[str] = field(default_factory=list)
    fixed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"before": self.before, "after": self.after, "regressions": self.regressions,
                "newly_failed": self.newly_failed, "fixed": self.fixed}


def compare(before: MA.Report, after: MA.Report, *, rel_tol: float = 0.05, abs_tol: dict[str, float] | None = None,
            only: set[str] | None = None) -> Comparison:
    """Which checks got worse. A check regresses when its gate passed before and fails after, or
    when a lower-is-better value grew by more than ``rel_tol`` (and more than its absolute
    tolerance, default 1e-6), or a higher-is-better value shrank by as much."""
    b, a = values(before), values(after)
    tol = {"foot_slide_total": 0.005, "loop_seam": 0.2, "floor_penetration": 0.5, "twist_flip": 1.0,
           "foot_slide_moving": 0.005, "foot_slide_standing": 0.002, "stance_speed_spread": 0.01,
           "speed_match": 0.01, "foot_speed_ratio": 0.01,
           # motion-audit judges a knee against its foot's heading; early in a swing the foot points
           # down and slightly back and a knee bent forward reads as reversed (seen on CMU walks and
           # runs). A frame or two more or less of that is not a regression.
           "knee_reversal": 2.0}
    tol.update(abs_tol or {})
    cmp = Comparison(b, a)
    for name, av in a.items():
        if only is not None and name not in only:
            continue
        bv = b.get(name)
        if bv is None:
            continue
        if bv["status"] == "PASS" and av["status"] == "FAIL":
            cmp.newly_failed.append(name)
        if bv["status"] == "FAIL" and av["status"] == "PASS":
            cmp.fixed.append(name)
        x, y = bv["value"], av["value"]
        if x is None or y is None:
            continue
        if ({"info", "skipped"} & {bv["status"], av["status"]}) and name != "foot_slide_total":
            continue  # an informational value (e.g. speed_match without an expected speed)
        t = tol.get(name, 1e-6)
        if name in LOWER_IS_BETTER and y > x * (1 + rel_tol) and y - x > t:
            cmp.regressions.append(name)
        elif name in HIGHER_IS_BETTER and y < x * (1 - rel_tol) and x - y > t:
            cmp.regressions.append(name)
    return cmp


def summary_numbers(report: MA.Report) -> dict[str, float | None]:
    """The headline values (for tables): slide, seam, penetration, twist, knee flips."""
    v = values(report)
    keys = ["foot_slide_total", "foot_slide_moving", "foot_speed_ratio", "loop_seam", "floor_penetration",
            "twist_flip", "knee_flip", "knee_reversal", "joint_rom"]
    return {k: v[k]["value"] if k in v else None for k in keys}


def jitter(motion: Motion) -> float:
    """Mean joint acceleration magnitude (m/s^2) of the major joints after removing the hips'
    path: a plain measure of high-frequency noise (motion-audit has no jitter check)."""
    sk = motion.skeleton
    pos = motion.positions()
    hips = pos[:, sk.role("hips")] if sk.has_role("hips") else pos[:, 0]
    roles = [r for r in ("head", "hand_l", "hand_r", "foot_l", "foot_r", "lower_arm_l", "lower_arm_r",
                         "lower_leg_l", "lower_leg_r") if sk.has_role(r)]
    rel = pos[:, [sk.role(r) for r in roles]] - hips[:, None]
    acc = (rel[2:] - 2 * rel[1:-1] + rel[:-2]) * motion.fps ** 2
    return float(np.mean(np.linalg.norm(acc, axis=-1)))
