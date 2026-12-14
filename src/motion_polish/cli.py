"""Command line: ``motion-polish run|init|stages|inspect``."""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
from typing import Any

from . import __version__


def _setup_logging(verbose: bool, log_file: str | None) -> None:
    logger = logging.getLogger("motion_polish")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(h)
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(fh)


def _cmd_run(a: argparse.Namespace) -> int:
    from .batch import run
    from .config import ConfigError, load_config
    try:
        cfg = load_config(a.config)
    except (ConfigError, FileNotFoundError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 3
    log_file = a.log or os.path.join(cfg.resolve(cfg.output.dir), "run.log")
    _setup_logging(a.verbose, log_file)
    try:
        s = run(a.config, jobs=a.jobs, only=a.only, use_cache=not a.no_cache, summary_path=a.summary)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 3
    if a.json:
        print(s.to_json(indent=2))
    return s.exit_code


def _cmd_init(a: argparse.Namespace) -> int:
    from .config import EXAMPLE
    if os.path.exists(a.path) and not a.force:
        print(f"{a.path} exists (use --force)", file=sys.stderr)
        return 3
    with open(a.path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(EXAMPLE)
    print(f"wrote {a.path}")
    return 0


def _defaults(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {f.name: _defaults(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, tuple):
        return [_defaults(x) for x in obj]
    return obj


def _cmd_stages(a: argparse.Namespace) -> int:
    from .pipeline import STAGES
    out = [{"stage": s.name, "enabled_by_default": s.default_enabled, "guarded": s.guarded, "what": s.doc,
            "settings": _defaults(s.settings_type())} for s in STAGES]
    if a.json:
        print(json.dumps(out, indent=2))
    else:
        for s in out:
            print(f"[stages.{s['stage']}]  # {s['what']}; {'on' if s['enabled_by_default'] else 'off'} by default"
                  + ("; audit-guarded" if s["guarded"] else ""))
            for k, v in s["settings"].items():
                print(f"# {k} = (not set)" if v is None else f"{k} = {_toml_value(v)}")
            print()
    return 0


def _toml_value(v: Any) -> str:
    """A TOML literal for the ``stages`` listing (so it can be pasted into a config)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items() if x is not None) + " }"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v))


def _cmd_inspect(a: argparse.Namespace) -> int:
    from .audit import audit, values
    from .io import animation_names, load
    kw: dict[str, Any] = {}
    if a.animation is not None:
        kw["animation"] = int(a.animation) if a.animation.isdigit() else a.animation
    if a.bone_map:
        kw["bone_map"] = a.bone_map
    m = load(a.path, **kw)
    sk = m.skeleton
    info: dict[str, Any] = {"clip": m.name, "frames": m.n_frames, "fps": m.fps, "duration_s": m.duration,
                            "loop": m.loop, "joints": len(sk), "roles": sk.roles,
                            "missing_roles": [r for r in ("hips", "upper_leg_l", "lower_leg_l", "foot_l", "toes_l",
                                                          "upper_leg_r", "lower_leg_r", "foot_r", "toes_r")
                                              if not sk.has_role(r)]}
    if a.path.lower().endswith((".glb", ".gltf", ".vrm")):
        info["animations"] = animation_names(a.path)
    try:
        info["audit"] = {k: v["value"] for k, v in values(audit(m)).items()}
    except Exception as e:  # noqa: BLE001
        info["audit_error"] = str(e)
    print(json.dumps(info, indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="motion-polish", description="Clean up and retarget animation clips for games.")
    ap.add_argument("--version", action="version", version=f"motion-polish {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process every clip a config file names")
    r.add_argument("config")
    r.add_argument("--jobs", "-j", type=int, help="worker processes (default: run.jobs)")
    r.add_argument("--only", help="glob on clip names")
    r.add_argument("--no-cache", action="store_true", help="ignore and do not write the stage cache")
    r.add_argument("--summary", help="where to write the JSON summary (default: <output dir>/summary.json)")
    r.add_argument("--json", action="store_true", help="also print the summary to stdout")
    r.add_argument("--log", help="log file (default: <output dir>/run.log)")
    r.add_argument("--verbose", "-v", action="store_true")
    r.set_defaults(fn=_cmd_run)
    i = sub.add_parser("init", help="write an example config")
    i.add_argument("path", nargs="?", default="motion-polish.toml")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=_cmd_init)
    s = sub.add_parser("stages", help="list stages and their default settings")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_cmd_stages)
    n = sub.add_parser("inspect", help="show a clip's skeleton roles and audit")
    n.add_argument("path")
    n.add_argument("--animation")
    n.add_argument("--bone-map")
    n.set_defaults(fn=_cmd_inspect)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
