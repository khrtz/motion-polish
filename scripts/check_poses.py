"""Check poses by number and by eye: one clip as the source (stick figure), the plain transfer and
the polished result on the UAL mannequin, at the same frames.

    python scripts/check_poses.py data/cmu/35_01.amc --frames 0,6,12,18,24,30 [--trim 0 4]
        [--loop] [--blender PATH] [--out docs/images/_work/check]

Writes, under ``--out``: ``plain.glb``, ``polished.glb``, ``sticks.png`` (source, plain, polished
as stick figures from the front and the side), ``look/<view>_<frame>.png`` (Blender renders of
the two mannequins side by side: front, side, three-quarter) and prints the pose numbers
(``audit.pose``) of the source, the plain transfer and every stage, and how far each bone of the
plain transfer points from the source's (``audit.bone_directions``).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from motion_polish import audit as AU  # noqa: E402
from motion_polish import quat as Q  # noqa: E402
from motion_polish.io import load, load_skeleton, write_glb  # noqa: E402
from motion_polish.io.fbx import find_blender  # noqa: E402
from motion_polish.pipeline import PolishSettings, plain_transfer, polish  # noqa: E402
from motion_polish.stages.loop import LoopSettings  # noqa: E402

UAL = os.path.join(ROOT, "demo", "assets", "quaternius_ual", "UAL1_Standard.glb")
LEFT = ("upper_leg_l", "lower_leg_l", "foot_l", "toes_l", "upper_arm_l", "lower_arm_l", "hand_l")


def sticks(motions: list, titles: list[str], frames: list[int], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2 * len(frames), len(motions), figsize=(3.4 * len(motions), 3.6 * 2 * len(frames)))
    for c, (m, yaw) in enumerate(motions):
        sk = m.skeleton
        p = Q.rotate(Q.yaw_quat(np.array(yaw)), m.positions())
        left = {sk.role(r) for r in LEFT if sk.has_role(r)}
        for fi, f in enumerate(frames):
            f2 = min(f, m.n_frames - 1)
            hip = p[f2, sk.role("hips")]
            floor = p[f2, :, 1].min()
            for view in range(2):
                ax = axes[2 * fi + view, c]
                h = 0 if view == 0 else 2
                for j, par in enumerate(sk.parents):
                    if par < 0 or sk.names[par] == sk.names[0] and sk.roles.get("root") == sk.names[0]:
                        continue
                    if sk.is_ancestor(sk.role("hand_l"), j) and j != sk.role("hand_l"):
                        continue
                    if sk.is_ancestor(sk.role("hand_r"), j) and j != sk.role("hand_r"):
                        continue
                    a, b = p[f2, par], p[f2, j]
                    col = "#f47230" if (j in left or any(sk.is_ancestor(x, j) for x in left)) else "#333333"
                    ax.plot([a[h] - hip[h], b[h] - hip[h]], [a[1] - floor, b[1] - floor], color=col, lw=2)
                ax.set_aspect("equal")
                ax.set_xlim(-0.8, 0.8)
                ax.set_ylim(-0.05, 1.85)
                ax.axhline(0, color="#bbbbbb", lw=1)
                ax.set_title(f"{titles[c]}  f{f}  {'front' if view == 0 else 'side'}", fontsize=9)
                ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=60)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--frames", default="0,6,12,18,24,30")
    ap.add_argument("--trim", nargs=2, type=float, default=None)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--bone-map", default=None)
    ap.add_argument("--blender", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "images", "_work", "check"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    frames = [int(x) for x in a.frames.split(",")]
    kw = {"bone_map": a.bone_map} if a.bone_map else {}
    src = load(a.clip, **kw)
    if a.trim:
        src = src.trim(*a.trim)
    tgt = load_skeleton(UAL)
    st = PolishSettings()
    if a.loop:
        src.loop = True
        st.enable("loop", LoopSettings(search=False))
    stages = {}
    res = polish(src, st, tgt, on_stage=lambda n, m: stages.__setitem__(n, m))
    before = plain_transfer(src, st, tgt)
    after = res.motion
    src30 = src.resample(after.fps)
    rows = [("source", AU.pose(src30)), ("plain", AU.pose(before))]
    rows += [(n, AU.pose(m)) for n, m in stages.items() if m.skeleton.names == after.skeleton.names]
    print(f"{'':12s}" + "".join(f"{k:>20s}" for k in rows[0][1]))
    for n, d in rows:
        print(f"{n:12s}" + "".join(f"{v:20.3f}" for v in d.values()))
    print("bone directions, plain transfer against the source (deg, p95 / max):")
    for k, v in AU.bone_directions(src30, before).items():
        print(f"  {k:28s} {v['p95']:6.1f} {v['max']:6.1f}")
    print("pose regressions:", AU.pose_regressions(rows[1][1], AU.pose(after)), "| warnings:", res.warnings)
    write_glb(before, os.path.join(a.out, "plain.glb"), template=UAL)
    write_glb(after, os.path.join(a.out, "polished.glb"), template=UAL)
    yaw = np.radians(before.meta["retarget"]["yaw_deg"])
    sticks([(src30, yaw), (before, 0.0), (after, 0.0)], ["source", "plain transfer", "motion-polish"], frames,
           os.path.join(a.out, "sticks.png"))
    exe = find_blender(a.blender)
    subprocess.run([exe, "-b", "--factory-startup", "--python", os.path.join(ROOT, "scripts", "blender_look.py"), "--",
                    "--out", os.path.join(a.out, "look"), "--frames", a.frames,
                    os.path.join(a.out, "plain.glb"), os.path.join(a.out, "polished.glb")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
