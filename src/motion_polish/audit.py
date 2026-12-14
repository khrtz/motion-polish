"""Measuring with motion-audit: before / after reports and regression checks."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .motion import Motion
from . import quat as Q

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


# ------------------------------------------------------------------ pose checks
#: Pose checks motion-audit does not have. Each compares the result with the plain transfer
#: (the same clip on the same skeleton), so they catch what a cleanup stage does to a pose, not
#: the style of the source. Allowed growth per check (units as in ``pose``).
POSE_TOLERANCE = {
    "knee_inward_mm": 15.0,      # p95 of how far a knee sits toward the midline from its hip-ankle line
    "feet_cross_mm": 15.0,       # p95 of how far an ankle crosses the body's midline (0 when it never does)
    "crouch_pct": 2.0,           # median hip-joint height drop, % of leg length
    "toe_turn_deg": 8.0,         # median change of a foot's heading against the body's forward
    # p10 of the knee bend (a leg that never straightens reads as a crouch). Measured: the floor
    # stage's crouch on CMU 35_01 raised it by 15 degrees; holding the feet of the synthetic walk
    # (whose legs straighten to 8 degrees) raises it by 8.5 without a visible crouch.
    "knee_straight_deg": 10.0,
}


def pose(motion: Motion) -> dict[str, float]:
    """Pose numbers of a clip on a humanoid skeleton (legs and hips roles needed):

    - ``knee_inward_mm``: p95 over frames and legs of the knee's offset toward the body's midline
      from the line hip joint - ankle (knock-knees, legs folding inward);
    - ``feet_cross_mm``: p95 of how far an ankle goes past the midline to the other side;
    - ``hip_height_leg``: median height of the hip joints above the lowest foot point, in leg lengths;
    - ``toe_out_deg``: median heading of each planted foot (ankle to toes, frames with the ball
      within 3 cm of its low) against the body's forward, positive outward, mean of both feet;
    - ``knee_bend_p10_deg``: 10th percentile of the knee bend (how straight the legs get)."""
    sk = motion.skeleton
    p = motion.positions()
    hl, hr = p[:, sk.role("upper_leg_l")], p[:, sk.role("upper_leg_r")]
    side = hl - hr
    side[:, 1] = 0.0
    side /= np.maximum(np.linalg.norm(side, axis=-1, keepdims=True), 1e-12)
    mid = (hl + hr) / 2
    fwd = sk.forward(p)
    feet = [sk.role(f"foot_{s}") for s in "lr"]
    pts = feet + [j for f in feet for j in sk.descendants(f)]
    floor = p[:, pts, 1].min(axis=1)
    inward, cross, bend, toe = [], [], [], []
    for s, sg in (("l", 1.0), ("r", -1.0)):
        h, k, a = (p[:, sk.role(f"{r}_{s}")] for r in ("upper_leg", "lower_leg", "foot"))
        d = a - h
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
        off = (k - h) - d * np.sum((k - h) * d, -1, keepdims=True)
        inward.append(-sg * np.sum(off * side, -1))
        cross.append(np.maximum(-sg * np.sum((a - mid) * side, -1), 0.0))
        u, v = k - h, a - k
        cosb = np.sum(u * v, -1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-12)
        bend.append(np.degrees(np.arccos(np.clip(cosb, -1.0, 1.0))))
        if sk.has_role(f"toes_{s}"):
            ball = p[:, sk.role(f"toes_{s}")]
            fd = ball - a
            fd[:, 1] = 0.0
            fd /= np.maximum(np.linalg.norm(fd, axis=-1, keepdims=True), 1e-12)
            ang = np.degrees(np.arctan2(np.cross(fwd, fd)[:, 1], np.sum(fwd * fd, -1)))
            down = ball[:, 1] - floor < np.percentile(ball[:, 1] - floor, 5) + 0.03   # planted frames only
            toe.append(np.median((-ang if s == "l" else ang)[down]))
    hip_h = (hl[:, 1] + hr[:, 1]) / 2 - floor
    return {
        "knee_inward_mm": float(np.percentile(np.concatenate(inward), 95) * 1000),
        "feet_cross_mm": float(np.percentile(np.concatenate(cross), 95) * 1000),
        "hip_height_leg": float(np.median(hip_h) / sk.leg_length()),
        "toe_out_deg": float(np.mean(toe)) if toe else float("nan"),
        "knee_bend_p10_deg": float(np.percentile(np.concatenate(bend), 10)),
    }


def pose_regressions(before: dict[str, float], after: dict[str, float]) -> list[str]:
    """Pose checks the result is worse in than the plain transfer, beyond ``POSE_TOLERANCE``."""
    t = POSE_TOLERANCE
    bad = []
    # mm checks also allow 10 % of the value before: a sword clip's turning steps cross the feet
    # 357 mm (p95) in the plain transfer, where 15 mm more is not a new problem
    if after["knee_inward_mm"] - before["knee_inward_mm"] > max(t["knee_inward_mm"], 0.1 * before["knee_inward_mm"]):
        bad.append("knee_inward")
    if after["feet_cross_mm"] - before["feet_cross_mm"] > max(t["feet_cross_mm"], 0.1 * before["feet_cross_mm"]):
        bad.append("feet_cross")
    if (before["hip_height_leg"] - after["hip_height_leg"]) * 100 > t["crouch_pct"]:
        bad.append("crouch")
    if abs(after["toe_out_deg"] - before["toe_out_deg"]) > t["toe_turn_deg"]:
        bad.append("toe_turn")
    if after["knee_bend_p10_deg"] - before["knee_bend_p10_deg"] > t["knee_straight_deg"]:
        bad.append("knee_never_straight")
    return bad


#: Bone pairs (parent -> child roles) compared by ``bone_directions``.
DIRECTION_PAIRS = [(f"{a}_{s}", f"{b}_{s}") for s in "lr" for a, b in
                   (("upper_leg", "lower_leg"), ("lower_leg", "foot"), ("foot", "toes"),
                    ("shoulder", "upper_arm"), ("upper_arm", "lower_arm"), ("lower_arm", "hand"))]
DIRECTION_PAIRS += [("hips", "head"), ("upper_leg_r", "upper_leg_l"), ("upper_arm_r", "upper_arm_l")]


def bone_directions(source: Motion, result: Motion) -> dict[str, dict[str, float]]:
    """How far each bone of a retargeted clip points from the same bone of its source: the angle
    between the world directions parent joint -> child joint, per frame, after turning the source
    by the retarget's facing turn (``result.meta["retarget"]["yaw_deg"]``). Both clips must have
    the same frame times. Returns ``{"upper_leg_l->lower_leg_l": {"mean", "p95", "max"}, ...}``
    in degrees, for the pairs of ``DIRECTION_PAIRS`` both skeletons have.

    A plain copy of directions gives 0 on every bone; motion-polish's own transfer changes the
    legs on purpose (``RetargetSettings.legs``, ``knees``, ``feet``), so leg numbers show how much."""
    yaw = np.radians(result.meta.get("retarget", {}).get("yaw_deg", 0.0))
    ps = Q.rotate(Q.yaw_quat(np.array(yaw)), source.positions())
    pt = result.positions()
    out = {}
    for a, b in DIRECTION_PAIRS:
        sks, skt = source.skeleton, result.skeleton
        if not all(sk.has_role(r) for sk in (sks, skt) for r in (a, b)):
            continue
        ds = ps[:, sks.role(b)] - ps[:, sks.role(a)]
        dt = pt[:, skt.role(b)] - pt[:, skt.role(a)]
        ds /= np.maximum(np.linalg.norm(ds, axis=-1, keepdims=True), 1e-12)
        dt /= np.maximum(np.linalg.norm(dt, axis=-1, keepdims=True), 1e-12)
        ang = np.degrees(np.arccos(np.clip(np.sum(ds * dt, -1), -1.0, 1.0)))
        out[f"{a}->{b}"] = {"mean": float(ang.mean()), "p95": float(np.percentile(ang, 95)), "max": float(ang.max())}
    return out
