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
    assert not res.pose["regressions"]
    # the knees stay over the line hip - ankle and the feet do not cross (the plain CMU transfer
    # had the knees 37 mm inside and read as knock-knees)
    assert res.pose["after"]["knee_inward_mm"] < 25
    assert res.pose["after"]["feet_cross_mm"] < 5


@pytest.mark.cmu
@pytest.mark.parametrize("clip", ["35_01", "02_01", "35_17", "02_07"])
def test_cmu_bone_directions_onto_ual(clip):
    """Copying rotations onto UAL points every bone where the CMU bone points (rest poses, roll,
    ASF axes and sides handled); the default transfer changes only the legs, by a few degrees."""
    from motion_polish.pipeline import plain_transfer
    from motion_polish.stages.retarget import RetargetSettings
    from motion_polish.stages.twist import fix_rotations
    src = load(os.path.join(CMU_DIR, clip + ".amc")).trim(0.0, 10.0)
    tgt = load_skeleton(UAL)
    for legs, leg_limit in (("rotations", 0.1), ("match", 12.0)):
        st = PolishSettings()
        st.enable("retarget", RetargetSettings(legs=legs, feet="rest"))
        out = plain_transfer(src, st, tgt)
        d = AU.bone_directions(fix_rotations(src).resample(out.fps), out)
        for name, v in d.items():
            if name == "hips->head":
                limit = 8.0      # CMU bends its spine over 5 joints, UAL over 3: the line differs a little
            elif "leg" in name or "foot" in name:
                limit = leg_limit
            else:
                limit = 0.5
            assert v["p95"] < limit, (name, v)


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
