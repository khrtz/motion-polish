"""Run configuration: one TOML (or YAML) file declares inputs, target skeleton, stages, thresholds
and outputs. See ``examples/`` and ``motion-polish init``.

Unknown keys are errors (a typo must not silently fall back to a default). Paths are relative to
the configuration file. The resolved configuration and its hash are written into every output.
"""
from __future__ import annotations

import dataclasses
import fnmatch
import glob
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from . import audit as AU
from .pipeline import STAGES, PolishSettings, StageSpec

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


class ConfigError(ValueError):
    """The configuration is invalid (exit code 3)."""


@dataclass
class InputSpec:
    """One ``[[inputs]]`` entry: a file or glob, with per-input options."""

    path: str = ""
    name: str = "{stem}"
    animation: str = "*"
    bone_map: Any = "auto"
    loop: bool | None = None
    trim: tuple[float, float] | None = None
    fps: float | None = None
    up: str = "y"
    scale: float | None = None
    stages: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutputSpec:
    dir: str = "out"
    #: ``"glb"``, ``"bvh"``.
    formats: tuple[str, ...] = ("glb",)
    #: ``"template"``: the target character file with the new clips (needs a ``.glb`` / ``.gltf``
    #: target); ``"skeleton"``: skeleton and clips only.
    glb: str = "template"
    #: One GLB holding every clip (an animation library) instead of one GLB per clip.
    combine: bool = False
    #: Suffix added to loop clip names (Godot imports clips whose name starts or ends with
    #: ``loop`` / ``cycle`` as looping). Empty to leave names alone.
    loop_suffix: str = "_loop"
    #: BVH units: ``"cm"`` or ``"m"``.
    bvh_units: str = "cm"
    #: Write per-clip reports (JSON and Markdown).
    reports: bool = True


@dataclass
class AuditSpec:
    #: ``"regression"``: a clip fails when a check got worse than the plain transfer;
    #: ``"gate"``: when any motion-audit gate fails after polishing; ``"never"``.
    fail_on: str = "regression"
    thresholds: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunConfig:
    path: str
    root: str
    name: str = "run"
    inputs: list[InputSpec] = field(default_factory=list)
    target: str | None = None
    target_bone_map: Any = "auto"
    stages: dict[str, Any] = field(default_factory=dict)
    output: OutputSpec = field(default_factory=OutputSpec)
    audit: AuditSpec = field(default_factory=AuditSpec)
    cache_dir: str = ".motion-polish-cache"
    jobs: int = 1
    blender: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def resolve(self, p: str) -> str:
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.root, p))

    @property
    def hash(self) -> str:
        return config_hash(self.raw)


def config_hash(raw: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(raw, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _read(path: str) -> dict[str, Any]:
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as fh:
        data = fh.read()
    if ext == ".toml":
        try:
            return tomllib.loads(data.decode("utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path}: {e}") from e
    if ext in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:  # pragma: no cover
            raise ConfigError("YAML configs need PyYAML: pip install 'motion-polish[yaml]'") from e
        out = yaml.safe_load(data)
        if not isinstance(out, dict):
            raise ConfigError(f"{path}: the top level must be a mapping")
        return out
    raise ConfigError(f"{path}: use a .toml or .yaml file")


def _check_keys(where: str, given: Mapping[str, Any], allowed: set[str]) -> None:
    bad = sorted(set(given) - allowed)
    if bad:
        raise ConfigError(f"{where}: unknown keys {bad}; allowed: {sorted(allowed)}")


def _build_dataclass(cls: type, values: Mapping[str, Any], where: str) -> Any:
    fields = {f.name: f for f in dataclasses.fields(cls)}
    _check_keys(where, values, set(fields))
    kw: dict[str, Any] = {}
    defaults = cls()
    for k, v in values.items():
        cur = getattr(defaults, k)
        if dataclasses.is_dataclass(cur) and isinstance(v, Mapping):
            kw[k] = _build_dataclass(type(cur), v, f"{where}.{k}")
        elif isinstance(cur, tuple) and isinstance(v, list):
            kw[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
        else:
            kw[k] = v
    try:
        return dataclasses.replace(defaults, **kw)
    except TypeError as e:  # pragma: no cover
        raise ConfigError(f"{where}: {e}") from e


def stage_settings(stages: Mapping[str, Any], base: PolishSettings | None = None, where: str = "stages") -> PolishSettings:
    """Apply ``{stage: {enabled: bool, <setting>: value}}`` on top of ``base``."""
    out = PolishSettings(stages=dict(base.stages) if base else {})
    by_name = {s.name: s for s in STAGES}
    _check_keys(where, stages, set(by_name))
    for name, values in stages.items():
        if not isinstance(values, Mapping):
            raise ConfigError(f"{where}.{name} must be a table")
        vals = dict(values)
        cur = out.stages[name]
        enabled = bool(vals.pop("enabled", cur.enabled))
        cfg = _merge_settings(cur.settings, vals, f"{where}.{name}")
        out.stages[name] = StageSpec(enabled, cfg)
    return out


def _merge_settings(cur: Any, vals: Mapping[str, Any], where: str) -> Any:
    fields = {f.name for f in dataclasses.fields(cur)}
    _check_keys(where, vals, fields)
    kw: dict[str, Any] = {}
    for k, v in vals.items():
        c = getattr(cur, k)
        if dataclasses.is_dataclass(c) and isinstance(v, Mapping):
            kw[k] = _merge_settings(c, v, f"{where}.{k}")
        elif isinstance(c, tuple) and isinstance(v, list):
            kw[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
        else:
            kw[k] = v
    return dataclasses.replace(cur, **kw)


def load_config(path: str | os.PathLike[str]) -> RunConfig:
    path = os.path.abspath(os.fspath(path))
    raw = _read(path)
    _check_keys("config", raw, {"run", "inputs", "target", "stages", "output", "audit"})
    run = dict(raw.get("run", {}))
    _check_keys("run", run, {"name", "cache_dir", "jobs", "blender"})
    cfg = RunConfig(path=path, root=os.path.dirname(path), raw=raw)
    cfg.name = str(run.get("name", os.path.splitext(os.path.basename(path))[0]))
    cfg.cache_dir = str(run.get("cache_dir", cfg.cache_dir))
    cfg.jobs = int(run.get("jobs", 1))
    cfg.blender = run.get("blender")
    ins = raw.get("inputs", [])
    if not isinstance(ins, list) or not ins:
        raise ConfigError("config: [[inputs]] needs at least one entry")
    for k, e in enumerate(ins):
        if "path" not in e:
            raise ConfigError(f"inputs[{k}]: 'path' is required")
        spec = _build_dataclass(InputSpec, e, f"inputs[{k}]")
        if spec.trim is not None:
            spec.trim = tuple(spec.trim)
        cfg.inputs.append(spec)
    tgt = dict(raw.get("target", {}))
    _check_keys("target", tgt, {"skeleton", "bone_map"})
    cfg.target = tgt.get("skeleton")
    cfg.target_bone_map = tgt.get("bone_map", "auto")
    cfg.stages = dict(raw.get("stages", {}))
    stage_settings(cfg.stages)                     # validate now
    for k, e in enumerate(cfg.inputs):
        stage_settings(e.stages, stage_settings(cfg.stages), f"inputs[{k}].stages")
    out = dict(raw.get("output", {}))
    cfg.output = _build_dataclass(OutputSpec, out, "output")
    cfg.output.formats = tuple(cfg.output.formats)
    for f in cfg.output.formats:
        if f not in ("glb", "bvh"):
            raise ConfigError(f"output.formats: unknown format {f!r} (glb, bvh)")
    if cfg.output.glb not in ("template", "skeleton"):
        raise ConfigError("output.glb must be 'template' or 'skeleton'")
    au = dict(raw.get("audit", {}))
    cfg.audit = _build_dataclass(AuditSpec, au, "audit")
    if cfg.audit.fail_on not in ("regression", "gate", "never"):
        raise ConfigError("audit.fail_on must be 'regression', 'gate' or 'never'")
    thresholds(cfg)                                # validate
    return cfg


def thresholds(cfg: RunConfig) -> Any:
    try:
        return dataclasses.replace(AU.MA.DEFAULT, **cfg.audit.thresholds)
    except TypeError as e:
        raise ConfigError(f"audit.thresholds: {e}") from e


@dataclass
class ClipJob:
    """One clip to process: a file (and animation) with its settings."""

    name: str
    path: str
    animation: str | int | None
    spec: InputSpec


def expand_inputs(cfg: RunConfig) -> list[ClipJob]:
    """Every clip the inputs name, in a stable order (sorted paths, file order of animations)."""
    from .io import animation_names
    jobs: list[ClipJob] = []
    seen: set[str] = set()
    for spec in cfg.inputs:
        pattern = cfg.resolve(spec.path)
        files = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
        if not files:
            raise ConfigError(f"inputs: nothing matches {spec.path!r}")
        for f in files:
            stem = os.path.splitext(os.path.basename(f))[0]
            anims: list[str | int | None] = [None]
            if os.path.splitext(f)[1].lower() in (".glb", ".gltf", ".vrm"):
                if not os.path.exists(f):
                    raise ConfigError(f"inputs: {f} does not exist")
                names = animation_names(f)
                anims = [a for a in names if fnmatch.fnmatchcase(a, spec.animation)]
                if not anims:
                    raise ConfigError(f"inputs: no animation of {f} matches {spec.animation!r} (have {names})")
            for a in anims:
                name = spec.name.format(stem=stem, animation=a if a is not None else stem)
                if name in seen:
                    raise ConfigError(f"inputs: two clips are named {name!r}; set 'name' (e.g. '{{stem}}_{{animation}}')")
                seen.add(name)
                jobs.append(ClipJob(name, f, a, spec))
    return jobs


EXAMPLE = '''# motion-polish run configuration. Paths are relative to this file.
[run]
name = "locomotion"
cache_dir = ".motion-polish-cache"
jobs = 1

# One [[inputs]] table per file or glob. glTF files: one clip per animation matching `animation`.
[[inputs]]
path = "mocap/*.bvh"
name = "{stem}"
bone_map = "auto"          # mixamo | ual | cmu | cmu_bvh | smpl | vrm | auto | {role = "joint"}
# trim = [0.5, 4.0]        # seconds
# loop = true
# [inputs.stages.retime]   # per-input stage overrides
# enabled = true
# speed = 1.4

[target]
skeleton = "characters/hero.glb"
bone_map = "auto"

# Every stage has `enabled` and named settings; `motion-polish stages` lists them with defaults.
[stages.smooth]
method = "butterworth"
cutoff_hz = 6.0

[stages.loop]
enabled = true

[stages.footlock.contacts]
height_on_m = 0.03

[output]
dir = "out"
formats = ["glb"]
glb = "template"           # template: the target character with the new clips; skeleton: bones only
combine = false
loop_suffix = "_loop"

[audit]
fail_on = "regression"     # regression | gate | never
[audit.thresholds]
contact_height_m = 0.012
'''
