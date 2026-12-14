"""Batch runs: every clip a configuration names, with per-stage caching, resume, isolation of
failures, progress logging, a JSON summary and an exit code.

Exit codes (``run(...).exit_code`` and the CLI):

* 0 - every clip was processed and passed the audit policy;
* 1 - some clip did not pass the audit policy (``audit.fail_on``);
* 2 - some clip could not be processed (its error is in ``failures``; the others still ran);
* 3 - the configuration is invalid (raised as :class:`~motion_polish.config.ConfigError`).
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from . import __version__
from . import audit as AU
from .config import ClipJob, RunConfig, config_hash, expand_inputs, load_config, stage_settings, thresholds
from .motion import Motion
from .pipeline import STAGES, PolishSettings, Result, polish
from .skeleton import Skeleton

log = logging.getLogger("motion_polish")


@dataclass
class Summary:
    data: dict[str, Any]
    exit_code: int
    results: dict[str, Any] = field(default_factory=dict)

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.data, **kw)


def _sha(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=repr).encode())
        h.update(b"\0")
    return h.hexdigest()[:20]


def _file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def code_hash() -> str:
    """Hash of this package's source and of motion-audit's version: part of every cache key, so a
    changed library never reuses stale stage results."""
    h = hashlib.sha256(__version__.encode())
    root = os.path.dirname(os.path.abspath(__file__))
    for d, _, files in sorted(os.walk(root)):
        for f in sorted(files):
            if f.endswith(".py"):
                with open(os.path.join(d, f), "rb") as fh:
                    h.update(f.encode() + fh.read())
    h.update(str(getattr(AU.MA, "__version__", "")).encode())
    return h.hexdigest()[:16]


@functools.lru_cache(maxsize=8)
def _target(path: str, bone_map_json: str) -> Skeleton:
    from .io import load_skeleton
    return load_skeleton(path, bone_map=json.loads(bone_map_json))


def _load_clip(cfg: RunConfig, job: ClipJob) -> Motion:
    from .io import load
    spec = job.spec
    kw: dict[str, Any] = {"bone_map": spec.bone_map}
    ext = os.path.splitext(job.path)[1].lower()
    if ext in (".glb", ".gltf", ".vrm", ".fbx"):
        kw["animation"] = job.animation if job.animation is not None else 0
        if spec.fps:
            kw["fps"] = spec.fps
        if ext == ".fbx" and cfg.blender:
            kw["blender"] = cfg.blender
    elif ext == ".amc" and spec.fps:
        kw["fps"] = spec.fps
    elif ext in (".npz", ".npy"):
        kw["up"] = spec.up
        if spec.fps:
            kw["fps"] = spec.fps
    elif ext == ".bvh" and spec.scale is not None:
        kw["scale"] = spec.scale
    m = load(job.path, **kw)
    m.name = job.name
    if spec.loop is not None:
        m.loop = bool(spec.loop)
    if spec.trim is not None:
        m = m.trim(*spec.trim)
    return m


def _godot_name(name: str, loop: bool, suffix: str) -> str:
    low = name.lower()
    if loop and suffix and not any(low.startswith(w) or low.endswith(w) for w in ("loop", "cycle")):
        return name + suffix
    return name


def _settings_for(cfg: RunConfig, job: ClipJob) -> PolishSettings:
    st = stage_settings(job.spec.stages, stage_settings(cfg.stages), "inputs.stages")
    st.thresholds = thresholds(cfg)
    return st


def process_clip(config_path: str, index: int, use_cache: bool = True) -> dict[str, Any]:
    """Process one clip of a configuration (runs in a worker process). Never raises: errors are
    returned in the result."""
    t0 = time.perf_counter()
    cfg = load_config(config_path)
    job = expand_inputs(cfg)[index]
    rec: dict[str, Any] = {"clip": job.name, "source": {"path": os.path.relpath(job.path, cfg.root).replace(os.sep, "/"),
                                                         "animation": job.animation}}
    stage_name = "load"
    try:
        settings = _settings_for(cfg, job)
        target = _target(cfg.resolve(cfg.target), json.dumps(cfg.target_bone_map, sort_keys=True)) if cfg.target else None
        key0 = _sha(code_hash(), _file_hash(job.path), job.animation, json.dumps(cfg.raw.get("inputs", []), sort_keys=True, default=str),
                    job.name, _file_hash(cfg.resolve(cfg.target)) if cfg.target else "")
        keys: dict[str, str] = {}
        k = key0
        for stg in STAGES:
            spec = settings.stages[stg.name]
            k = _sha(k, stg.name, spec.enabled, repr(spec.settings), repr(settings.thresholds))
            keys[stg.name] = k
        out_key = _sha(k, cfg.raw.get("output", {}), cfg.raw.get("audit", {}))
        cache_dir = os.path.join(cfg.resolve(cfg.cache_dir), job.name)
        out_dir = cfg.resolve(cfg.output.dir)
        report_path = os.path.join(out_dir, job.name + ".report.json")
        # up to date: same output key and every output present
        if use_cache and os.path.exists(report_path):
            with open(report_path, encoding="utf-8") as fh:
                old = json.load(fh)
            if old.get("output_key") == out_key and all(os.path.exists(os.path.join(out_dir, o)) for o in old.get("outputs", [])):
                old["status_this_run"] = "up_to_date"
                old["seconds"] = time.perf_counter() - t0
                return old

        def cache_file(name: str) -> str:
            i = [s.name for s in STAGES].index(name)
            return os.path.join(cache_dir, f"{i:02d}_{name}_{keys[name]}.pkl")

        def resume(name: str) -> Motion | None:
            if not use_cache:
                return None
            p = cache_file(name)
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    m: Motion = pickle.load(fh)
                return m
            return None

        def on_stage(name: str, m: Motion) -> None:
            nonlocal stage_name
            stage_name = name
            if not use_cache:
                return
            os.makedirs(cache_dir, exist_ok=True)
            p = cache_file(name)
            tmp = p + ".tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(m, fh, protocol=4)
            os.replace(tmp, p)

        stage_name = "load"
        motion = _load_clip(cfg, job)
        stage_name = "polish"
        res: Result = polish(motion, settings, target, on_stage=on_stage, resume=resume)
        stage_name = "write"
        rec.update(_write_outputs(cfg, job, res, out_key, out_dir))
        rec["seconds"] = time.perf_counter() - t0
        rec["status_this_run"] = rec["status"]
        os.makedirs(cache_dir, exist_ok=True)       # the combined GLB is built from these
        with open(os.path.join(cache_dir, "final.pkl"), "wb") as fh:
            pickle.dump(res.motion, fh, protocol=4)
        return rec
    except Exception as e:  # noqa: BLE001 - one clip must not stop the run
        rec.update({"status": "error", "status_this_run": "error", "stage": stage_name,
                    "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=8),
                    "seconds": time.perf_counter() - t0})
        return rec


def _policy(cfg: RunConfig, cmp: AU.Comparison, final: Any, pose_bad: list[str] | None = None) -> tuple[str, list[str]]:
    why: list[str] = []
    if cfg.audit.fail_on == "regression":
        why = sorted(set(cmp.regressions) | set(cmp.newly_failed) | set(pose_bad or []))
    elif cfg.audit.fail_on == "gate":
        why = [c.name for c in final.failures]
    return ("audit_failed" if why else "ok"), why


def _write_outputs(cfg: RunConfig, job: ClipJob, res: Result, out_key: str, out_dir: str) -> dict[str, Any]:
    from .io import write_bvh, write_glb
    os.makedirs(out_dir, exist_ok=True)
    m = res.motion.copy()
    m.name = _godot_name(job.name, m.loop, cfg.output.loop_suffix)
    extras = {"motion_polish": __version__, "config_hash": cfg.hash, "clip": job.name}
    outputs: list[str] = []
    if "glb" in cfg.output.formats and not cfg.output.combine:
        p = os.path.join(out_dir, job.name + ".glb")
        tmpl = cfg.resolve(cfg.target) if (cfg.output.glb == "template" and cfg.target and
                                         cfg.target.lower().endswith((".glb", ".gltf", ".vrm"))) else None
        write_glb(m, p, template=tmpl, extras=extras)
        outputs.append(os.path.basename(p))
    if "bvh" in cfg.output.formats:
        p = os.path.join(out_dir, job.name + ".bvh")
        write_bvh(m, p, units=cfg.output.bvh_units)
        outputs.append(os.path.basename(p))
    cmp = res.comparison()
    status, why = _policy(cfg, cmp, res.final, res.pose.get("regressions"))
    root = res.motion.meta.get("_stage_info", {}).get("root_motion", {})
    godot = {
        "animation": m.name,
        "loop": m.loop,
        "loop_note": ("named to import as a loop (Godot: names starting or ending with 'loop'/'cycle'); "
                      "the last key repeats the first") if m.loop else "not a loop",
        "root_motion": root.get("mode", "keep"),
        "root_velocity": res.motion.meta.get("root_velocity"),
        "root_motion_track": (res.motion.skeleton.roles.get("root") if root.get("mode") == "root_bone" else None),
    }
    rec: dict[str, Any] = {
        "status": status,
        "policy": cfg.audit.fail_on,
        "policy_reasons": why,
        "motion_polish": __version__,
        "code_hash": code_hash(),
        "config_hash": cfg.hash,
        "output_key": out_key,
        "frames": res.motion.n_frames,
        "fps": res.motion.fps,
        "duration_s": res.motion.duration,
        "loop": res.motion.loop,
        "outputs": outputs,
        "stages": [{"name": s.name, "status": s.status, "seconds": round(s.seconds, 4), "info": s.info}
                   for s in res.stages],
        "audit": {"source": AU.values(res.source) if res.source is not None else None, **cmp.to_dict(),
                  "worse_from_stage": res.attribution},
        "pose": res.pose,
        "jitter_mps2": {"before": AU.jitter(res.before) if res.before is not None else None,
                        "after": AU.jitter(res.motion)},
        "warnings": res.warnings,
        "godot": godot,
    }
    if cfg.output.reports:
        with open(os.path.join(out_dir, job.name + ".report.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump({**rec, "clip": job.name}, fh, indent=2, sort_keys=False)
        with open(os.path.join(out_dir, job.name + ".report.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(report_markdown(job.name, rec))
    return rec


def report_markdown(name: str, rec: dict[str, Any]) -> str:
    a = rec["audit"]
    lines = [f"# {name}", "", f"status: **{rec['status']}** (policy: {rec['policy']})", "",
             "| check | before | after | limit |", "|---|---:|---:|---|"]
    for k, av in a["after"].items():
        bv = a["before"].get(k, {})

        def f(v: dict[str, Any]) -> str:
            x = v.get("value")
            if x is None:
                return "-"
            return f"{x:.3g} {v.get('unit', '')} ({v.get('status')})".strip()
        lines.append(f"| {k} | {f(bv)} | {f(av)} | {av.get('limit', '')} |")
    pose = rec.get("pose") or {}
    if pose:
        lines += ["", "| pose | before | after |", "|---|---:|---:|"]
        lines += [f"| {k} | {pose['before'][k]:.3g} | {pose['after'][k]:.3g} |" for k in pose["after"]]
        if pose.get("regressions"):
            lines += ["", "pose worse than the plain transfer: " + ", ".join(pose["regressions"])]
    lines += ["", "| stage | status | s |", "|---|---|---:|"]
    lines += [f"| {s['name']} | {s['status']} | {s['seconds']:.3f} |" for s in rec["stages"]]
    if rec["warnings"]:
        lines += ["", "warnings:", *[f"- {w}" for w in rec["warnings"]]]
    return "\n".join(lines) + "\n"


def _headline(rec: dict[str, Any]) -> str:
    a = rec.get("audit") or {}
    b, f = a.get("before", {}), a.get("after", {})

    def v(d: dict[str, Any], k: str) -> str:
        x = d.get(k, {}).get("value")
        return "-" if x is None else f"{x:.3g}"
    return (f"slide {v(b, 'foot_slide_total')} -> {v(f, 'foot_slide_total')} m, "
            f"floor {v(b, 'floor_penetration')} -> {v(f, 'floor_penetration')} mm, "
            f"twist {v(b, 'twist_flip')} -> {v(f, 'twist_flip')} deg/frame")


def run(config: str | os.PathLike[str], *, jobs: int | None = None, only: str | None = None, use_cache: bool = True,
        summary_path: str | None = None) -> Summary:
    """Process every clip of a configuration file. ``only``: a glob on clip names."""
    import fnmatch
    cfg = load_config(config)
    all_jobs = expand_inputs(cfg)
    idx = [i for i, j in enumerate(all_jobs) if only is None or fnmatch.fnmatchcase(j.name, only)]
    n = len(idx)
    workers = max(1, jobs if jobs is not None else cfg.jobs)
    out_dir = cfg.resolve(cfg.output.dir)
    os.makedirs(out_dir, exist_ok=True)
    log.info("motion-polish %s: %d clip(s), config %s (%s), %d worker(s)", __version__, n,
             os.path.basename(cfg.path), cfg.hash, workers)
    t0 = time.perf_counter()
    results: dict[int, dict[str, Any]] = {}

    def report(k: int, i: int, rec: dict[str, Any]) -> None:
        st = rec.get("status_this_run", rec.get("status"))
        extra = rec.get("error", "") if st == "error" else _headline(rec)
        log.info("[%d/%d] %s: %s (%.2f s) %s", k, n, rec["clip"], st, rec.get("seconds", 0.0), extra)
        for w in rec.get("warnings", []) if st != "up_to_date" else []:
            log.warning("    %s: %s", rec["clip"], w)

    if workers == 1:
        for k, i in enumerate(idx, 1):
            results[i] = process_clip(cfg.path, i, use_cache)
            report(k, i, results[i])
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(process_clip, cfg.path, i, use_cache): i for i in idx}
            for k, fut in enumerate(as_completed(futs), 1):
                i = futs[fut]
                try:
                    results[i] = fut.result()
                except Exception as e:  # noqa: BLE001 - a crashed worker
                    results[i] = {"clip": all_jobs[i].name, "status": "error", "status_this_run": "error",
                                  "stage": "worker", "error": f"{type(e).__name__}: {e}"}
                report(k, i, results[i])
    ordered = [results[i] for i in idx]
    combined = None
    if cfg.output.combine and "glb" in cfg.output.formats:
        combined = _write_combined(cfg, [all_jobs[i] for i in idx], ordered, out_dir)
    failures = [{"clip": r["clip"], "stage": r.get("stage"), "error": r.get("error"), "traceback": r.get("traceback")}
                for r in ordered if r.get("status") == "error"]
    failed_audit = [r["clip"] for r in ordered if r.get("status") == "audit_failed"]
    code = 2 if failures else (1 if failed_audit else 0)
    data = {
        "motion_polish": __version__,
        "run": cfg.name,
        "config": os.path.basename(cfg.path),
        "config_hash": cfg.hash,
        "config_resolved": cfg.raw,
        "exit_code": code,
        "counts": {"clips": n, "ok": sum(r.get("status") == "ok" for r in ordered),
                   "audit_failed": len(failed_audit), "errors": len(failures),
                   "up_to_date": sum(r.get("status_this_run") == "up_to_date" for r in ordered)},
        "combined_output": combined,
        "clips": [{"clip": r["clip"], "status": r.get("status"), "this_run": r.get("status_this_run"),
                   "outputs": r.get("outputs", []), "policy_reasons": r.get("policy_reasons", []),
                   "before": {k: v["value"] for k, v in (r.get("audit") or {}).get("before", {}).items()},
                   "after": {k: v["value"] for k, v in (r.get("audit") or {}).get("after", {}).items()},
                   "regressions": (r.get("audit") or {}).get("regressions", []),
                   "warnings": r.get("warnings", [])} for r in ordered],
        "failures": failures,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    sp = summary_path or os.path.join(out_dir, "summary.json")
    with open(sp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=2)
    log.info("done: %d ok, %d audit failed, %d errors, exit code %d (%.1f s). Summary: %s",
             data["counts"]["ok"], len(failed_audit), len(failures), code, data["seconds"], sp)
    return Summary(data, code, {r["clip"]: r for r in ordered})


def _write_combined(cfg: RunConfig, jobs: list[ClipJob], recs: list[dict[str, Any]], out_dir: str) -> str | None:
    from .io import write_glb
    ms = []
    for job, rec in zip(jobs, recs):
        if rec.get("status") == "error":
            continue
        p = os.path.join(cfg.resolve(cfg.cache_dir), job.name, "final.pkl")
        if not os.path.exists(p):
            continue
        with open(p, "rb") as fh:
            m: Motion = pickle.load(fh)
        m.name = _godot_name(job.name, m.loop, cfg.output.loop_suffix)
        ms.append(m)
    if not ms:
        return None
    path = os.path.join(out_dir, cfg.name + ".glb")
    tmpl = cfg.resolve(cfg.target) if (cfg.output.glb == "template" and cfg.target) else None
    write_glb(ms, path, template=tmpl, extras={"motion_polish": __version__, "config_hash": config_hash(cfg.raw)})
    return os.path.basename(path)
