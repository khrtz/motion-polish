"""Regenerate the README figures in docs/images/ (except the 3D hero: scripts/render_hero.py).

Needs the CMU files and the demo runs (the script runs them through the Python API if their
summaries are missing):

    pip install -e ".[figures]"
    python scripts/fetch_cmu.py && python scripts/make_degraded.py
    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from motion_polish import audit as AU  # noqa: E402
from motion_polish import synthetic  # noqa: E402
from motion_polish.batch import run  # noqa: E402
from motion_polish.io import load, load_skeleton  # noqa: E402
from motion_polish.pipeline import STAGES, PolishSettings, plain_transfer, polish  # noqa: E402
from motion_polish.stages.accents import AccentSettings, accentuate  # noqa: E402
from motion_polish.stages.footlock import _runs, detect_contacts  # noqa: E402
from motion_polish.stages.loop import LoopSettings  # noqa: E402
from motion_polish.stages.overlap import OverlapSettings, angular_speed, overlap  # noqa: E402
from motion_polish.stages.retarget import contact_rest_heights  # noqa: E402

OUT = os.path.join(ROOT, "docs", "images")
UAL = os.path.join(ROOT, "demo", "assets", "quaternius_ual", "UAL1_Standard.glb")
ACCENT = "#f47230"
INK = "#191919"
INK2 = "#666666"
GREY = "#b8b8b8"
LIGHT = "#e6e6e6"
DPI = 100

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.edgecolor": GREY, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig: plt.Figure, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=DPI)
    plt.close(fig)
    print("wrote", os.path.join("docs", "images", name))


def summaries() -> tuple[dict, dict]:
    out = {}
    for name in ("degraded", "cmu_to_ual"):
        p = os.path.join(ROOT, "out", name, "summary.json")
        if not os.path.exists(p):
            run(os.path.join(ROOT, "examples", name + ".toml"))
        with open(p, encoding="utf-8") as fh:
            out[name] = json.load(fh)
    return out["degraded"], out["cmu_to_ual"]


# ------------------------------------------------------------------------------------ pipeline
def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    groups = [
        ("read", ["BVH", "glTF / GLB / VRM", "ASF / AMC", "SMPL arrays,\njoint positions", "FBX\n(via Blender -b)"]),
        ("transfer", ["in_place", "twist", "resample", "retarget"]),
        ("clean up", ["smooth", "retime", "loop"]),
        ("weight", ["overlap", "accents", "rom"]),
        ("contacts", ["footlock", "floor", "root_motion"]),
        ("write", ["GLB (character\nfile + clips)", "BVH", "reports\n(.json, .md)", "summary.json,\nexit code"]),
    ]
    x0, w, gap = 0.12, 1.95, 0.2
    for gi, (title, items) in enumerate(groups):
        x = x0 + gi * (w + gap)
        ax.text(x + w / 2, 5.25, title, ha="center", va="center", fontsize=15, color=INK, weight="bold")
        n = len(items)
        h = 0.62
        for i, it in enumerate(items):
            y = 4.55 - i * (h + 0.2)
            stage = it in {s.name for s in STAGES}
            fc = "white"
            ec = ACCENT if stage else GREY
            ax.add_patch(Rectangle((x, y - h), w, h, fc=fc, ec=ec, lw=2 if stage else 1.4))
            ax.text(x + w / 2, y - h / 2, it, ha="center", va="center", fontsize=12.5,
                    color=INK if stage else INK2)
        if gi < len(groups) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, 3.0), (x + w + gap - 0.02, 3.0), arrowstyle="-|>",
                                         mutation_scale=16, color=INK2, lw=1.4))
    left = x0 + (w + gap)
    right = x0 + 5 * (w + gap) - gap
    ax.add_patch(Rectangle((left, 0.05), right - left, 0.72, fc="white", ec=INK2, lw=1.2, ls="--"))
    ax.text((left + right) / 2, 0.41, "motion-audit on every clip: plain transfer (before) vs result (after)\n"
            "overlap and accents are retried at half strength while a check gets worse", ha="center", va="center",
            fontsize=12, color=INK2, linespacing=1.4)
    save(fig, "pipeline.png")


# ------------------------------------------------------------------------------------ bars
def bars(deg: dict, cmu: dict) -> None:
    order = ["walk_clean", "walk_jitter", "walk_slide", "walk_seam", "walk_twist", "walk_sink", "walk_everything",
             "walk_35_01", "walk_02_01", "run_35_17", "run_09_01", "punch_02_05", "sword_02_07",
             "ual_Walk_Loop", "ual_Jog_Fwd_Loop"]
    clips = {c["clip"]: c for c in deg["clips"] + cmu["clips"]}
    labels = [n for n in order if n in clips]
    metrics = [("foot_slide_total", "foot slide, total (m)", 1.0), ("floor_penetration", "floor penetration (mm)", 1.0),
               ("loop_seam", "loop seam (mm, n/a: not a loop)", 1.0), ("twist_flip", "largest turn per frame (deg)", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 8.2), sharey=True)
    y = np.arange(len(labels))[::-1]
    for ax, (key, title, k) in zip(axes, metrics):
        b = np.array([np.nan if clips[n]["before"].get(key) is None else clips[n]["before"][key] * k for n in labels])
        a = np.array([np.nan if clips[n]["after"].get(key) is None else clips[n]["after"][key] * k for n in labels])
        ax.barh(y + 0.19, np.nan_to_num(b), 0.36, color=GREY, label="plain transfer")
        ax.barh(y - 0.19, np.nan_to_num(a), 0.36, color=ACCENT, label="motion-polish")
        top = np.nanmax(np.concatenate([b, a]))
        for yi, bv, av in zip(y, b, a):
            if np.isnan(bv):
                ax.text(top * 0.02, yi + 0.19, "n/a", va="center", fontsize=10, color=INK2)
            if np.isnan(av):
                ax.text(top * 0.02, yi - 0.19, "n/a", va="center", fontsize=10, color=INK2)
            elif av < 1e-9:
                ax.text(top * 0.015, yi - 0.19, "0", va="center", fontsize=10, color=ACCENT)
            elif av < top * 0.02:      # too short to see: print the value
                ax.text(top * 0.025, yi - 0.19, f"{av:.2g}", va="center", fontsize=10, color=ACCENT)
        if key == "twist_flip":
            ax.axvline(90, color=INK2, lw=1, ls="--")
            ax.text(91, y[-1] - 0.9, "limit 90", fontsize=11, color=INK2)
        if key == "loop_seam":
            ax.axvline(2, color=INK2, lw=1, ls="--")
        ax.set_title(title, fontsize=14, color=INK)
        ax.set_xlim(0, top * 1.12)
        ax.grid(axis="x", color=LIGHT, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=12)
    axes[0].legend(loc="lower right", fontsize=11, frameon=False)
    for i in (6.5, ):
        for ax in axes:
            ax.axhline(y[0] - i, color=LIGHT, lw=1)
    fig.suptitle("motion-audit before / after on UAL (top 7: one CMU walk cycle with added damage; "
                 "below: CMU clips and UAL library clips)", fontsize=13.5, color=INK2, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "audit_before_after.png")


# ------------------------------------------------------------------------------------ feet
def feet() -> None:
    tgt = load_skeleton(UAL)
    m = load(os.path.join(ROOT, "data", "degraded", "walk_everything.bvh"), bone_map="cmu", loop=True)
    st = PolishSettings()
    st.enable("loop", LoopSettings(search=False))
    res = polish(m, st, tgt)
    before = plain_transfer(m, st, tgt)
    after = res.motion
    # three cycles of each so the paths show several steps
    reps = 3
    t3 = np.arange(int(round(before.duration * reps * before.fps)) + 1) / before.fps
    before3, after3 = before.sample(t3), after.sample(t3)
    rest = contact_rest_heights(tgt)
    fig = plt.figure(figsize=(13, 7.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.45, wspace=0.3, bottom=0.14)
    for col, (title, mm) in enumerate((("plain transfer", before3), ("motion-polish", after3))):
        ax = fig.add_subplot(gs[0, col])
        p = mm.positions()
        contacts = detect_contacts(mm, pos=p)
        for s, c in (("l", ACCENT), ("r", INK)):
            j = mm.skeleton.role(f"toes_{s}")
            planted = contacts[s]
            ax.plot(p[:, j, 2], p[:, j, 0], color=GREY, lw=1, zorder=1)
            ax.scatter(p[planted, j, 2], p[planted, j, 0], s=14, color=c, zorder=2,
                       label=f"{'left' if s == 'l' else 'right'} ball, in contact")
        ax.set_title(f"{title}: ball paths, 3 cycles from above", color=INK, fontsize=14)
        ax.set_xlabel("forward (m)")
        ax.set_ylabel("side (m)")
        ax.set_ylim(-0.3, 0.3)
        if col == 0:
            ax.legend(fontsize=11, frameon=False, loc="lower right")
    for col, (title, mm) in enumerate((("plain transfer", before), ("motion-polish", after))):
        ax = fig.add_subplot(gs[1, col])
        p = mm.positions()
        j = mm.skeleton.role("toes_l")
        h = (p[:, j, 1] - rest[mm.skeleton.names[j]]) * 100
        t = np.arange(mm.n_frames) / mm.fps
        v = np.linalg.norm(np.gradient(p[:, j][:, [0, 2]], axis=0), axis=-1) * mm.fps
        for a, b in _runs(detect_contacts(mm, pos=p)["l"]):
            ax.axvspan(t[a], t[min(b + 1, len(t) - 1)], color=LIGHT, lw=0, zorder=0)
        ax.plot(t, h, color=ACCENT, lw=2, label="height (cm, left axis)")
        ax.axhline(0, color=GREY, lw=1)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("height (cm)")
        ax.set_ylim(-3, 12)
        ax2 = ax.twinx()
        ax2.plot(t, v, color=INK2, lw=1.4, label="horizontal speed (m/s, right axis)")
        ax2.set_ylim(-1.25, 5.0)
        ax2.set_ylabel("speed (m/s)")
        ax2.spines["right"].set_visible(True)
        ax2.spines["top"].set_visible(False)
        ax.set_title(f"{title}: left ball, one cycle (grey band: contact)", color=INK, fontsize=13)
        if col == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            fig.legend(h1 + h2, l1 + l2, fontsize=11, frameon=False, loc="lower center", ncol=2)
    fig.suptitle("One CMU walk cycle with all damage added (slide, jitter, twist flips, sunk, open seam), on UAL",
                 fontsize=13.5, color=INK2, y=0.99)
    save(fig, "feet_before_after.png")


# ------------------------------------------------------------------------------------ weight
def weight() -> None:
    m = synthetic.swing()
    sk = m.skeleton
    o = overlap(m, OverlapSettings())
    t = np.arange(m.n_frames) / m.fps
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    ax = axes[0]
    for role, ls in (("upper_arm_r", "-"), ("lower_arm_r", "--"), ("hand_r", ":")):
        j = sk.role(role)
        ax.plot(t, np.degrees(angular_speed(m, j)), color=GREY, lw=2, ls=ls)
        ax.plot(t, np.degrees(angular_speed(o, j)), color=ACCENT, lw=2, ls=ls, label=role.replace("_r", ""))
    ax.set_xlim(0.15, 0.75)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("world angular speed (deg/s)")
    ax.set_title("overlap: the forearm and hand trail (grey = before)", color=INK)
    ax.legend(fontsize=11, frameon=False)
    lines = []
    win = (t > 0.15) & (t < 0.75)
    for role in ("upper_arm_r", "lower_arm_r", "hand_r"):
        j = sk.role(role)
        tb = t[win][np.argmax(angular_speed(m, j)[win])]
        ta = t[win][np.argmax(angular_speed(o, j)[win])]
        lines.append(f"{role.replace('_r', '')} peak: {1000 * (ta - tb):+.0f} ms")
    ax.text(0.98, 0.6, "\n".join(lines), transform=ax.transAxes, ha="right", fontsize=11, color=INK2,
            linespacing=1.4)
    ax = axes[1]
    a = accentuate(m, AccentSettings())
    j = sk.role("upper_arm_r")
    from motion_polish import quat as Q
    start = m.rotations[0, j]
    mv = Q.log(Q.mul(Q.inv(start), m.rotations[:, j]))
    axis = mv[np.argmax(np.linalg.norm(mv, axis=-1))].copy()
    axis /= np.linalg.norm(axis)
    x0 = np.degrees(mv @ axis)
    x1 = np.degrees(Q.log(Q.mul(Q.inv(start), a.rotations[:, j])) @ axis)
    ax.plot(t, x0, color=GREY, lw=2.2, label="before")
    ax.plot(t, x1, color=ACCENT, lw=2.2, label="accents (anticipation 0.5, overshoot 0.5)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("upper arm lift (deg)")
    ax.set_title("accents: wind-up before, overshoot after (cap 10 deg)", color=INK)
    ax.legend(fontsize=11, frameon=False, loc="lower center")
    fig.suptitle("Synthetic fast arm lift (synthetic.swing), 30 fps, default settings", fontsize=13.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "weight.png")


def main() -> int:
    deg, cmu = summaries()
    pipeline()
    bars(deg, cmu)
    feet()
    weight()
    return 0


if __name__ == "__main__":
    sys.exit(main())
