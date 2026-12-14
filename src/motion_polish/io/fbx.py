"""FBX through Blender (optional): Blender is run in the background (``-b``, no window) to turn the
FBX into a GLB, which is then read with :mod:`motion_polish.io.gltf`.

Blender is found from, in order: the ``blender`` argument, ``$MOTION_POLISH_BLENDER``, ``blender``
on ``PATH``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

_SCRIPT = r"""
import sys, bpy
argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src, automatic_bone_orientation=False)
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", export_animations=True,
                          export_animation_mode="ACTIONS", export_force_sampling=True,
                          export_yup=True, export_apply=False)
"""


def find_blender(blender: str | None = None) -> str:
    for cand in (blender, os.environ.get("MOTION_POLISH_BLENDER"), shutil.which("blender")):
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError("Blender not found: pass blender=, set MOTION_POLISH_BLENDER or put blender on PATH")


def fbx_to_glb(src: str | os.PathLike[str], dst: str | os.PathLike[str], *, blender: str | None = None,
               timeout: float = 600.0) -> None:
    """Convert an FBX file to GLB with Blender in the background."""
    exe = find_blender(blender)
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "fbx_to_glb.py")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(_SCRIPT)
        cmd = [exe, "-b", "--factory-startup", "--python", script, "--", os.fspath(src), os.fspath(dst)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0 or not os.path.exists(dst):
            tail = (res.stdout + res.stderr)[-2000:]
            raise RuntimeError(f"Blender could not convert {src}:\n{tail}")
