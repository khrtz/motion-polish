"""The stage pipeline for one clip: ``polish(motion, settings, target) -> Result``.

Stages run in a fixed order; each can be switched off. Order and why:

1. ``in_place``  - give an in-place source clip its travel back (from its planted feet), so the
   stages below see the world the game will show.
2. ``twist``     - sign continuity and flip repair, on the source at its own frame rate: a glitch
   a few frames long at 120 fps becomes a smeared turn once resampled, and filtering smears it
   further.
3. ``resample``  - to the output frame rate.
4. ``retarget``  - onto the target skeleton.
5. ``smooth``    - jitter removal.
6. ``retime``    - to the game's speed (time scaling, then stride).
7. ``loop``      - loop range, seam blend.
8. ``overlap``   - chain lag (upper body).
9. ``accents``   - anticipation / overshoot (upper body).
10. ``rom``       - knee / elbow limits.
11. ``footlock`` - contacts and leg IK, after everything that moves the body.
12. ``floor``    - feet above the floor.
13. ``root_motion`` - how the travel is stored for export: on the hips, removed (in place), or
    on a root bone.

Style stages (``overlap``, ``accents``) are guarded: the clip is measured with motion-audit
before and after; if a check got worse, the stage's strength is halved and it is tried again
(``guard_tries`` times), then skipped with a warning.
"""
from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import audit as AU
from .motion import Motion
from .skeleton import Skeleton
from .stages.accents import AccentSettings, accentuate
from .stages.floor import FloorSettings, fix_floor
from .stages.footlock import FootLockSettings, lock_feet
from .stages.loop import LoopSettings, make_loop
from .stages.overlap import OverlapSettings, overlap
from .stages.retarget import RetargetSettings, retarget
from .stages.retime import RetimeSettings, retime
from .stages.rom import RomSettings, clamp_rom
from .stages.smoothing import SmoothSettings, smooth
from .stages.twist import TwistSettings, fix_rotations


@dataclass(frozen=True)
class InPlaceSettings:
    #: ``"auto"``: attach travel only when the hips barely move (< ``still_speed``) and the feet
    #: step; ``True``: always (an in-place clip); ``False``: never.
    mode: Any = "auto"
    #: Hips speed below which a clip counts as in place (m/s).
    still_speed: float = 0.1
    #: A given travel velocity (m/s, x y z) instead of estimating it from the feet.
    velocity: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class ResampleSettings:
    #: Output frame rate (Hz). Games commonly sample at 30; engines interpolate between keys.
    fps: float = 30.0


def _resample(m: Motion, s: ResampleSettings) -> Motion:
    return m.resample(s.fps)


@dataclass(frozen=True)
class RootMotionSettings:
    #: ``"keep"``: the travel stays on the hips. ``"in_place"``: the clip's average travel
    #: velocity is removed (the sway stays) and written to ``meta["root_velocity"]``.
    #: ``"root_bone"``: the average travel moves to the skeleton's ``root`` joint (UAL, UE).
    mode: str = "keep"


@dataclass(frozen=True)
class Stage:
    name: str
    settings_type: type
    fn: Callable[..., Any]
    default_enabled: bool
    guarded: bool = False
    doc: str = ""


def _footlock(m: Motion, s: FootLockSettings) -> Motion:
    return lock_feet(m, s)[0]


def _noop(m: Motion, s: Any) -> Motion:
    return m


STAGES: tuple[Stage, ...] = (
    Stage("in_place", InPlaceSettings, _noop, True, doc="travel for in-place sources"),
    Stage("twist", TwistSettings, fix_rotations, True, doc="quaternion continuity, flip repair"),
    Stage("resample", ResampleSettings, _resample, True, doc="to the output frame rate"),
    Stage("retarget", RetargetSettings, _noop, True, doc="onto the target skeleton"),
    Stage("smooth", SmoothSettings, smooth, True, doc="jitter removal"),
    Stage("retime", RetimeSettings, retime, False, doc="match the game's movement speed"),
    Stage("loop", LoopSettings, make_loop, False, doc="loop range and seam"),
    Stage("overlap", OverlapSettings, overlap, False, guarded=True, doc="chain lag (follow-through)"),
    Stage("accents", AccentSettings, accentuate, False, guarded=True, doc="anticipation and overshoot"),
    Stage("rom", RomSettings, clamp_rom, True, doc="knee and elbow limits"),
    Stage("footlock", FootLockSettings, _footlock, True, doc="contacts and leg IK"),
    Stage("floor", FloorSettings, fix_floor, True, doc="feet above the floor"),
    Stage("root_motion", RootMotionSettings, _noop, True, doc="how travel is stored"),
)
STAGE_NAMES = tuple(s.name for s in STAGES)


@dataclass
class StageSpec:
    enabled: bool
    settings: Any


@dataclass
class PolishSettings:
    """Per stage: enabled flag and settings. Build with :func:`default_settings` and
    ``settings.stages["loop"] = StageSpec(True, LoopSettings(...))``, or from a config file."""

    stages: dict[str, StageSpec] = field(default_factory=dict)
    thresholds: Any = None
    expected_speed: float | None = None
    guard_tries: int = 3

    def __post_init__(self) -> None:
        for st in STAGES:
            self.stages.setdefault(st.name, StageSpec(st.default_enabled, st.settings_type()))
        if self.thresholds is None:
            self.thresholds = AU.MA.DEFAULT

    def enable(self, name: str, settings: Any = None, enabled: bool = True) -> PolishSettings:
        cur = self.stages[name]
        self.stages[name] = StageSpec(enabled, settings if settings is not None else cur.settings)
        return self


def default_settings() -> PolishSettings:
    return PolishSettings()


@dataclass
class StageRecord:
    name: str
    status: str                 # "ok", "skipped", "disabled", "cached", "guard_reduced", "guard_skipped"
    seconds: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Result:
    motion: Motion
    stages: list[StageRecord]
    baseline: Any               # motion-audit Report of the plain transfer: resample + retarget only
    final: Any                  # motion-audit Report of the result
    source: Any = None          # motion-audit Report of the source on its own skeleton
    warnings: list[str] = field(default_factory=list)
    before: Motion | None = None  # the plain transfer itself
    #: For each check the result is worse in than the plain transfer: the first stage after which
    #: it was worse (only stages run in this call; cached ones are not re-measured).
    attribution: dict[str, str] = field(default_factory=dict)
    #: ``audit.pose`` numbers of the plain transfer and of the result, and the pose checks the
    #: result is worse in (``audit.pose_regressions``).
    pose: dict[str, Any] = field(default_factory=dict)

    def comparison(self) -> AU.Comparison:
        return AU.compare(self.baseline, self.final)


# ------------------------------------------------------------------ in place / root motion
def estimate_travel_velocity(motion: Motion) -> np.ndarray:
    """Travel velocity of an in-place locomotion clip from its planted feet: while planted, a
    foot moves backwards relative to the hips at the travel speed. Contacts are found by height
    alone here: in an in-place clip a planted foot sweeps back at the travel speed (several m/s
    for a jog), which the speed limits of the normal contact test would reject."""
    from .stages.footlock import ContactSettings, contact_point, detect_contacts
    pos = motion.positions()
    hips = pos[:, motion.carrier()]
    cs = detect_contacts(motion, ContactSettings(speed_on_mps=50.0, speed_off_mps=50.0, speed_rel_travel=0.0), pos)
    vs = []
    for s in "lr":
        j = contact_point(motion, s)
        rel = pos[:, j] - hips
        v = np.gradient(rel, axis=0) * motion.fps
        if cs[s].any():
            vs.append(v[cs[s]])
    if not vs:
        return np.zeros(3)
    v = -np.median(np.concatenate(vs), axis=0)
    v[1] = 0.0
    return v


def attach_travel(motion: Motion, settings: InPlaceSettings) -> tuple[Motion, dict[str, Any]]:
    from .stages.retime import travel_speed
    speed = travel_speed(motion)
    if settings.mode is False or (settings.mode == "auto" and speed >= settings.still_speed):
        return motion, {"attached": False, "hips_speed": speed}
    v = np.asarray(settings.velocity, float) if settings.velocity is not None else estimate_travel_velocity(motion)
    if settings.mode == "auto" and np.linalg.norm(v) < settings.still_speed:
        return motion, {"attached": False, "hips_speed": speed}
    out = motion.copy()
    t = np.arange(out.n_frames)[:, None] / out.fps
    out.move_joint_world(out.carrier(), t * v[None])
    return out, {"attached": True, "velocity": [float(x) for x in v]}


def store_root_motion(motion: Motion, settings: RootMotionSettings) -> tuple[Motion, dict[str, Any]]:
    from .stages.retime import travel_speed
    if settings.mode == "keep":
        return motion, {"mode": "keep"}
    out = motion.copy()
    j = out.carrier()
    hp = out.positions()[:, j]
    v = (hp[-1] - hp[0]) / max(out.duration, 1e-9)
    v[1] = 0.0
    trend = (np.arange(out.n_frames) / out.fps)[:, None] * v[None] + np.array([hp[0, 0], 0.0, hp[0, 2]])[None]
    out.move_joint_world(j, -trend)
    if settings.mode == "in_place":
        out.meta["root_velocity"] = [float(x) for x in v]
        return out, {"mode": "in_place", "velocity": [float(x) for x in v], "speed": float(np.linalg.norm(v))}
    if settings.mode == "root_bone":
        sk = out.skeleton
        if not sk.has_role("root") or not sk.is_ancestor(sk.role("root"), j) or sk.role("root") == j:
            raise ValueError("root_motion 'root_bone' needs a 'root' joint above the hips (bone map role 'root')")
        out.move_joint_world(sk.role("root"), trend)
        return out, {"mode": "root_bone", "velocity": [float(x) for x in v], "speed": travel_speed(motion)}
    raise ValueError(f"unknown root_motion mode {settings.mode!r}")


# ------------------------------------------------------------------ polish
def plain_transfer(motion: Motion, settings: PolishSettings, target: Skeleton | None) -> Motion:
    """What a plain transfer gives, the "before" of every comparison: the in-place travel (if
    that stage is on, so both are judged in the same world), resampling and retargeting, and
    nothing else."""
    m = motion
    if settings.stages["in_place"].enabled:
        m = attach_travel(m, settings.stages["in_place"].settings)[0]
    if settings.stages["resample"].enabled:
        m = m.resample(settings.stages["resample"].settings.fps)
    if target is not None and settings.stages["retarget"].enabled:
        m = retarget(m, target, settings.stages["retarget"].settings)
    return m


def _scaled(settings: Any, k: float) -> Any:
    if isinstance(settings, OverlapSettings):
        return dataclasses.replace(settings, amount=settings.amount * k, max_deg=settings.max_deg * k)
    if isinstance(settings, AccentSettings):
        return dataclasses.replace(settings, anticipation=settings.anticipation * k,
                                   overshoot=settings.overshoot * k, max_deg=settings.max_deg * k)
    return settings


#: Checks a style stage must not make worse (contacts are judged after the foot lock).
GUARD_CHECKS = {"twist_flip", "knee_flip", "knee_reversal", "joint_rom", "floor_penetration", "loop_seam"}


def polish(motion: Motion, settings: PolishSettings | None = None, target: Skeleton | None = None,
           *, on_stage: Callable[[str, Motion], Motion | None] | None = None,
           resume: Callable[[str], Motion | None] | None = None) -> Result:
    """Run the enabled stages on one clip.

    ``target``: the skeleton to retarget to (None: keep the clip's skeleton; ``retarget`` is then
    skipped). ``on_stage(name, motion)`` is called after each stage (the batch runner caches
    there); ``resume(name)`` may return a cached result for a stage, which is then not run."""
    st = settings or PolishSettings()
    th = st.thresholds
    records: list[StageRecord] = []
    warnings: list[str] = []
    expected = st.expected_speed
    rt = st.stages["retime"]
    if expected is None and rt.enabled and rt.settings.speed is not None:
        expected = float(rt.settings.speed)
    try:
        source_report = AU.audit(motion, th)
    except Exception as e:  # noqa: BLE001 - a source skeleton without roles cannot be audited
        source_report = None
        warnings.append(f"source not audited: {e}")
    m = motion
    before = plain_transfer(motion, st, target)
    baseline = AU.audit(before, th, expected_speed=expected)

    def active(stage: Stage) -> bool:
        return st.stages[stage.name].enabled and not (stage.name == "retarget" and target is None)

    start = 0
    if resume:
        for i in range(len(STAGES) - 1, -1, -1):
            if active(STAGES[i]):
                c = resume(STAGES[i].name)
                if c is not None:
                    m, start = c, i + 1
                    break
    trail: list[tuple[str, Motion]] = []
    for i, stage in enumerate(STAGES):
        spec = st.stages[stage.name]
        if not active(stage):
            records.append(StageRecord(stage.name, "disabled"))
            continue
        t0 = time.perf_counter()
        if i < start:
            records.append(StageRecord(stage.name, "cached", 0.0, dict(m.meta.get("_stage_info", {}).get(stage.name, {}))))
            if stage.name == "retime" and expected is None and "retime" in m.meta:
                expected = m.meta["retime"]["target_speed"]
            continue
        info: dict[str, Any] = {}
        status = "ok"
        if stage.name == "in_place":
            m, info = attach_travel(m, spec.settings)
        elif stage.name == "retarget":
            m = retarget(m, target, spec.settings)
            info = dict(m.meta.get("retarget", {}))
        elif stage.name == "root_motion":
            m, info = store_root_motion(m, spec.settings)
        elif stage.guarded:
            pre = AU.audit(m, th)
            k = 1.0
            done = False
            first_worse: list[str] = []
            for _ in range(max(1, st.guard_tries)):
                cand = stage.fn(m, _scaled(spec.settings, k))
                cmp = AU.compare(pre, AU.audit(cand, th), only=GUARD_CHECKS)
                if not cmp.regressions and not cmp.newly_failed:
                    info = {"strength": k, **{kk: v for kk, v in cand.meta.items() if kk == stage.name}}
                    if k < 1.0:
                        status = "guard_reduced"
                        info["worse_at_full_strength"] = first_worse
                        warnings.append(f"{stage.name}: strength reduced to {k:g}; at full strength "
                                        f"{', '.join(first_worse)} got worse")
                    m = cand
                    done = True
                    break
                info = {"regressions": cmp.regressions + cmp.newly_failed}
                first_worse = first_worse or sorted(set(info["regressions"]))
                k *= 0.5
            if not done:
                status = "guard_skipped"
                warnings.append(f"{stage.name}: skipped, it made {info.get('regressions')} worse at every strength tried")
        else:
            m = stage.fn(m, spec.settings)
            info = dict(m.meta.get(stage.name, {}))
        if stage.name == "retime" and expected is None and "retime" in m.meta:
            expected = m.meta["retime"]["target_speed"]
        if m.loop and stage.name not in ("in_place", "resample", "retarget", "root_motion"):
            m.close_loop()
        rec = StageRecord(stage.name, status, time.perf_counter() - t0, _jsonable(info))
        records.append(rec)
        m.meta.setdefault("_stage_info", {})[stage.name] = rec.info
        trail.append((stage.name, m))
        if on_stage:
            on_stage(stage.name, m)
    final = AU.audit(m, th, expected_speed=expected)
    attribution = _attribute(baseline, final, trail, th, expected)
    pose = _pose(before, m, trail, attribution)
    for check, where in attribution.items():
        warnings.append(f"{check} is worse than the plain transfer from the {where} stage on")
    return Result(m, records, baseline, final, source_report, warnings, before, attribution, pose)


def _pose(before: Motion, after: Motion, trail: list[tuple[str, Motion]], attribution: dict[str, str]) -> dict[str, Any]:
    """Pose numbers before and after, and the first stage each pose regression appears at."""
    try:
        b, a = AU.pose(before), AU.pose(after)
    except (KeyError, ValueError):          # a skeleton without legs
        return {}
    bad = AU.pose_regressions(b, a)
    for name, mm in trail:
        if not bad or all(x in attribution for x in bad):
            break
        if mm.skeleton.names != after.skeleton.names:
            continue
        for x in AU.pose_regressions(b, AU.pose(mm)):
            if x in bad:
                attribution.setdefault(x, name)
    return {"before": b, "after": a, "regressions": bad}


def _attribute(baseline: Any, final: Any, trail: list[tuple[str, Motion]], th: Any,
               expected: float | None) -> dict[str, str]:
    """The first stage after which each regressed check was worse than in the plain transfer."""
    cmp = AU.compare(baseline, final)
    bad = list(dict.fromkeys(cmp.regressions + cmp.newly_failed))
    out: dict[str, str] = {}
    if not bad or not trail:
        return out
    names = trail[-1][1].skeleton.names
    for name, mm in trail:
        if len(out) == len(bad):
            break
        if mm.skeleton.names != names:
            continue        # before the retarget: not comparable with the plain transfer
        c = AU.compare(baseline, AU.audit(mm, th, expected_speed=expected), only=set(bad) - set(out))
        for check in c.regressions + c.newly_failed:
            out.setdefault(check, name)
    return out



def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    return str(x)
