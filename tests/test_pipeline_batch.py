import dataclasses
import json
import os

import numpy as np
import pytest

from motion_polish import audit as AU
from motion_polish import degrade, synthetic
from motion_polish.batch import run
from motion_polish.cli import main
from motion_polish.config import ConfigError, load_config
from motion_polish.io import load, write_bvh, write_glb
from motion_polish.io.gltf import read_document
from motion_polish.pipeline import PolishSettings, polish
from motion_polish.stages.accents import AccentSettings


def test_polish_repairs_a_damaged_walk(walk):
    m, _ = walk
    bad = degrade.everything(m, seed=4)
    st = PolishSettings()
    st.enable("loop")
    res = polish(bad, st, synthetic.humanoid(scale=0.9, arm_angle_deg=30))
    b, a = AU.summary_numbers(res.baseline), AU.summary_numbers(res.final)
    assert a["foot_slide_total"] < 0.2 * b["foot_slide_total"]
    assert a["floor_penetration"] < 1.0 < b["floor_penetration"]
    assert a["twist_flip"] < 90 < b["twist_flip"]
    assert a["loop_seam"] < 0.5
    assert not res.comparison().regressions
    assert [s.name for s in res.stages][:4] == ["in_place", "twist", "resample", "retarget"]


def test_guard_reduces_a_stage_that_makes_things_worse(walk):
    m, _ = walk
    st = PolishSettings()
    st.enable("accents", AccentSettings(anticipation=40.0, overshoot=40.0, max_deg=170.0, width_s=0.3))
    res = polish(m, st, None)
    rec = {s.name: s for s in res.stages}["accents"]
    assert rec.status in ("guard_reduced", "guard_skipped")
    assert res.warnings


def test_in_place_clip_gets_its_travel_back(walk):
    from motion_polish.pipeline import InPlaceSettings, attach_travel
    m, _ = walk
    hp = m.hips_world()
    still = m.copy()
    d = hp - hp[0]
    d[:, 1] = 0
    still.move_joint_world(still.carrier(), -d)
    back, info = attach_travel(still, InPlaceSettings())
    assert info["attached"]
    assert np.linalg.norm(np.array(info["velocity"]) - [0, 0, 1.2]) < 0.06


@pytest.fixture()
def project(tmp_path, walk):
    m, _ = walk
    (tmp_path / "in").mkdir()
    write_bvh(degrade.everything(m, seed=1), tmp_path / "in" / "walk_bad.bvh")
    write_bvh(m, tmp_path / "in" / "walk_clean.bvh")
    (tmp_path / "in" / "broken.bvh").write_text("HIERARCHY\nROOT x\n{\n")
    tgt = synthetic.humanoid(scale=0.92, arm_angle_deg=35)
    from motion_polish.motion import Motion
    rest = Motion.from_root(tgt, np.tile(tgt.rest_rotations, (2, 1, 1)), np.zeros((2, 3)), 30.0, name="rest")
    write_glb(rest, tmp_path / "target.glb")
    cfg = tmp_path / "polish.toml"
    cfg.write_text('''
[run]
name = "test"
cache_dir = "cache"

[[inputs]]
path = "in/*.bvh"
bone_map = "ual"
loop = true

[target]
skeleton = "target.glb"
bone_map = "ual"

[stages.loop]
enabled = true

[output]
dir = "out"
formats = ["glb", "bvh"]
''')
    return tmp_path


def test_batch_isolates_failures_and_writes_a_summary(project):
    s = run(project / "polish.toml")
    assert s.exit_code == 2
    d = json.loads((project / "out" / "summary.json").read_text())
    assert d["counts"] == {"clips": 3, "ok": 2, "audit_failed": 0, "errors": 1, "up_to_date": 0}
    assert d["failures"][0]["clip"] == "broken" and d["failures"][0]["stage"] == "load"
    for n in ("walk_bad", "walk_clean"):
        for ext in (".glb", ".bvh", ".report.json", ".report.md"):
            assert (project / "out" / (n + ext)).exists()
    rep = json.loads((project / "out" / "walk_bad.report.json").read_text())
    for k in ("twist_flip", "loop_seam"):
        assert rep["audit"]["after"][k]["value"] < rep["audit"]["before"][k]["value"]
    assert rep["godot"]["animation"] == "walk_bad_loop" and rep["godot"]["loop"]
    doc, _ = read_document(project / "out" / "walk_bad.glb")
    assert doc["asset"]["extras"]["config_hash"] == d["config_hash"]
    assert load(project / "out" / "walk_bad.glb").loop


def test_rerun_is_cached_and_identical(project):
    run(project / "polish.toml")
    first = (project / "out" / "walk_bad.glb").read_bytes()
    s = run(project / "polish.toml")
    assert s.data["counts"]["up_to_date"] == 2
    os.remove(project / "out" / "walk_bad.glb")          # resume: rebuilt from the stage cache
    s = run(project / "polish.toml")
    assert (project / "out" / "walk_bad.glb").read_bytes() == first
    s = run(project / "polish.toml", use_cache=False)    # recomputed from scratch: same bytes
    assert (project / "out" / "walk_bad.glb").read_bytes() == first


def test_parallel_run_matches(project):
    run(project / "polish.toml", use_cache=False)
    a = (project / "out" / "walk_clean.glb").read_bytes()
    s = run(project / "polish.toml", jobs=2, use_cache=False)
    assert s.exit_code == 2
    assert (project / "out" / "walk_clean.glb").read_bytes() == a


def test_cli_exit_codes(project, capsys):
    assert main(["run", str(project / "polish.toml"), "--only", "walk_*"]) == 0
    bad = project / "bad.toml"
    bad.write_text('[[inputs]]\npath = "in/*.bvh"\n[stages.smooth]\nmethd = "x"\n')
    assert main(["run", str(bad)]) == 3
    assert "unknown keys" in capsys.readouterr().err
    assert main(["stages"]) == 0
    assert main(["init", str(project / "new.toml")]) == 0
    with pytest.raises(ConfigError):
        load_config(project / "new.toml").inputs and __import__("motion_polish.config").config.expand_inputs(load_config(project / "new.toml"))


def test_audit_policy_gate(project):
    p = project / "polish.toml"
    p.write_text(p.read_text() + '\n[audit]\nfail_on = "gate"\n[audit.thresholds]\nloop_seam_mm_max = 0.0\nfloor_penetration_mm_max = -1.0\n')
    s = run(p, only="walk_*")
    assert s.exit_code == 1
    assert s.data["counts"]["audit_failed"] == 2


def test_regression_is_traced_to_its_stage(walk, monkeypatch):
    """A stage that breaks a check is named in Result.attribution and in the warnings."""
    from motion_polish import pipeline as P
    from motion_polish import quat as Q

    m, _ = walk
    def spin_arm(motion, settings):
        out = motion.copy()
        j = out.skeleton.role("upper_arm_l")
        f = out.n_frames // 2
        out.rotations[f:, j] = Q.mul(Q.from_axis_angle([0.0, 1.0, 0.0], np.radians(170.0)), out.rotations[f:, j])
        return out
    stages = [s if s.name != "rom" else dataclasses.replace(s, fn=spin_arm) for s in P.STAGES]
    monkeypatch.setattr(P, "STAGES", stages)
    res = P.polish(m, P.PolishSettings())
    assert res.attribution.get("twist_flip") == "rom"
    assert any("twist_flip" in w and "rom" in w for w in res.warnings)


def test_pose_checks_catch_a_crouch(walk, monkeypatch):
    """A stage that lowers the hips (legs bent to keep the feet) is reported as a crouch."""
    from motion_polish import pipeline as P
    from motion_polish.stages.ik import apply_limb_ik

    m, _ = walk
    def crouch(motion, settings):
        sk = motion.skeleton
        pos = motion.positions()
        out = motion.copy()
        vec = np.zeros((out.n_frames, 3))
        vec[:, 1] = -0.08
        out.move_joint_world(out.carrier(), vec)
        for s in "lr":
            out = apply_limb_ik(out, sk.role(f"upper_leg_{s}"), sk.role(f"lower_leg_{s}"), sk.role(f"foot_{s}"),
                                pos[:, sk.role(f"foot_{s}")], pole_bias=0.0, knee_forward=False)
        return out
    stages = [s if s.name != "rom" else dataclasses.replace(s, fn=crouch) for s in P.STAGES]
    monkeypatch.setattr(P, "STAGES", stages)
    res = P.polish(m, P.PolishSettings())
    assert "crouch" in res.pose["regressions"]
    assert res.attribution.get("crouch") == "rom"
    assert AU.pose(res.motion)["hip_height_leg"] < AU.pose(res.before)["hip_height_leg"] - 0.05
