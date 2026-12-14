"""End-to-end runs on real data; skipped by default (see conftest)."""
import os
import subprocess

import numpy as np
import pytest

from motion_polish import audit as AU
from motion_polish.io import load, load_skeleton
from motion_polish.pipeline import PolishSettings, polish
from motion_polish.stages.retime import RetimeSettings

from conftest import CMU_DIR, UAL


@pytest.mark.cmu
@pytest.mark.parametrize("clip", ["35_01", "02_01"])
def test_cmu_walk_onto_ual(clip):
    m = load(os.path.join(CMU_DIR, clip + ".amc"))
    st = PolishSettings()
    st.enable("loop")
    st.enable("retime", RetimeSettings(speed=1.4))
    res = polish(m, st, load_skeleton(UAL))
    a = AU.summary_numbers(res.final)
    assert a["foot_slide_total"] < 0.01
    assert a["floor_penetration"] < 1.0
    assert a["loop_seam"] < 1.0
    assert not res.comparison().regressions


@pytest.mark.blender
def test_fbx_through_blender(tmp_path):
    from motion_polish.io import find_blender
    exe = find_blender()
    fbx = tmp_path / "walk.fbx"
    script = tmp_path / "to_fbx.py"
    script.write_text(
        "import sys, bpy\n"
        "a = sys.argv[sys.argv.index('--') + 1:]\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "bpy.ops.import_scene.gltf(filepath=a[0])\n"
        "bpy.ops.export_scene.fbx(filepath=a[1], bake_anim=True)\n")
    subprocess.run([exe, "-b", "--factory-startup", "--python", str(script), "--", UAL, str(fbx)], check=True,
                   capture_output=True, timeout=600)
    m = load(fbx, animation=0)
    assert m.skeleton.has_role("hips") and m.n_frames > 10
    assert np.isfinite(m.positions()).all()
