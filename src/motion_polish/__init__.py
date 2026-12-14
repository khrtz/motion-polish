"""motion-polish: retarget and clean up animation clips (motion capture, generated motion, video
pose estimates, library clips) into game-ready clips, measured with motion-audit."""
from __future__ import annotations

__version__ = "0.1.0"

from .motion import Motion  # noqa: E402
from .skeleton import BONE_MAPS, ROLES, Skeleton  # noqa: E402

__all__ = [
    "BONE_MAPS", "Motion", "PolishSettings", "ROLES", "Result", "STAGES", "Skeleton", "StageSpec", "Summary",
    "__version__", "audit", "load", "load_config", "load_skeleton", "polish", "run", "write_bvh", "write_glb",
]


_LAZY = {
    "load": "io", "load_skeleton": "io", "write_bvh": "io", "write_glb": "io",
    "polish": "pipeline", "PolishSettings": "pipeline", "Result": "pipeline", "STAGES": "pipeline",
    "StageSpec": "pipeline", "run": "batch", "Summary": "batch", "load_config": "config",
}
_SUBMODULES = {"audit", "batch", "config", "io", "motion", "pipeline", "quat", "skeleton", "stages", "synthetic",
               "degrade", "cli"}


def __getattr__(name: str):  # lazy: keep `import motion_polish` light
    import importlib
    if name in _LAZY:
        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(name)
