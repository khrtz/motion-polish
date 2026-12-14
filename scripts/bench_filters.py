"""Compare the smoothing filters on synthetic clips with known truth; writes docs/filters.md.

Clean clips: the synthetic walk (1.2 m/s, 30 fps) and the synthetic fast arm swing (110 degrees
in 0.2 s). Noise: ``degrade.jitter`` (independent per frame Gaussian rotation noise on every
mapped joint and position noise on the hips), three seeds, two levels. For each filter setting:

* ``rmse_mm``: joint position error against the clean clip after filtering (lower is better);
* ``peak_kept``: peak angular speed of the swinging upper arm after filtering the *clean* swing,
  over the clean peak (1 = the fast move is kept; lower = it was blunted);
* ``contacts``: share of frames whose contact state (``detect_contacts``) matches the truth on the
  noisy walk after filtering.

    python scripts/bench_filters.py            # prints the table, writes docs/filters.md
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motion_polish import degrade, synthetic  # noqa: E402
from motion_polish.stages.footlock import detect_contacts  # noqa: E402
from motion_polish.stages.overlap import angular_speed  # noqa: E402
from motion_polish.stages.smoothing import SmoothSettings, smooth  # noqa: E402

SETTINGS = [
    ("savgol", dict(window_s=0.2, polyorder=3)),
    ("savgol", dict(window_s=0.3, polyorder=3)),
    ("savgol", dict(window_s=0.4, polyorder=3)),
    ("savgol", dict(window_s=0.3, polyorder=2)),
    ("butterworth", dict(cutoff_hz=4.0)),
    ("butterworth", dict(cutoff_hz=6.0)),
    ("butterworth", dict(cutoff_hz=8.0)),
    ("gaussian", dict(sigma_s=0.025)),
    ("gaussian", dict(sigma_s=0.04)),
    ("gaussian", dict(sigma_s=0.06)),
    ("one_euro", dict(min_cutoff_hz=1.0, beta=0.3)),
    ("one_euro", dict(min_cutoff_hz=1.5, beta=0.5)),
    ("one_euro", dict(min_cutoff_hz=3.0, beta=0.5)),
]
LEVELS = [("light", dict(rot_deg=0.5, pos_mm=2.0)), ("heavy", dict(rot_deg=1.5, pos_mm=4.0))]
SEEDS = (0, 1, 2)


def pick(rows: list[dict]) -> str:
    """The default rule: among settings that keep at least 95 % of the fast swing's peak, the
    lowest position error summed over both noise levels."""
    ok = sorted((r for r in rows if r["peak_kept"] >= 0.95), key=lambda r: r["rmse_light"] + r["rmse_heavy"])
    best = ok[0]
    lines = ["Rule for the default: among settings that keep at least 0.95 of the fast swing peak, the lowest",
             "light + heavy position RMSE. Ranking:", ""]
    for r in ok:
        lines.append(f"- {r['method']} ({r['params']}): {r['rmse_light'] + r['rmse_heavy']:.1f} mm")
    lines += ["", f"Best by the rule: {best['method']} ({best['params']}). The default in `SmoothSettings` is",
              "butterworth, cutoff_hz=6.0 (chosen on an earlier run of this bench); it is kept while it is",
              "within 0.5 mm of the best."]
    return "\n".join(lines)


def main() -> int:
    walk, truth = synthetic.walk(cycles=3.0)
    swing = synthetic.swing()
    arm = swing.skeleton.role("upper_arm_r")
    clean_pos = walk.positions()
    peak_clean = angular_speed(swing, arm).max()
    rows = []
    for method, kw in SETTINGS:
        st = SmoothSettings(method=method, **kw)
        row = {"method": method, "params": ", ".join(f"{k}={v}" for k, v in kw.items())}
        for lvl, nk in LEVELS:
            errs, cons = [], []
            for seed in SEEDS:
                noisy = degrade.jitter(walk, seed=seed, **nk)
                f = smooth(noisy, st)
                errs.append(np.sqrt(np.mean(np.sum((f.positions() - clean_pos) ** 2, -1))) * 1000)
                d = detect_contacts(f)
                cons.append(np.mean([np.mean(d[s] == truth[s]) for s in "lr"]))
            row[f"rmse_{lvl}"] = float(np.mean(errs))
            row[f"contacts_{lvl}"] = float(np.mean(cons))
        row["peak_kept"] = float(angular_speed(smooth(swing, st), arm).max() / peak_clean)
        rows.append(row)
    base = {}
    for lvl, nk in LEVELS:
        errs = []
        cons = []
        for seed in SEEDS:
            noisy = degrade.jitter(walk, seed=seed, **nk)
            errs.append(np.sqrt(np.mean(np.sum((noisy.positions() - clean_pos) ** 2, -1))) * 1000)
            d = detect_contacts(noisy)
            cons.append(np.mean([np.mean(d[s] == truth[s]) for s in "lr"]))
        base[lvl] = (float(np.mean(errs)), float(np.mean(cons)))
    hdr = ("| filter | settings | position RMSE, light noise (mm) | heavy noise (mm) | contacts right, light | heavy "
           "| fast swing peak kept |")
    lines = [hdr, "|---|---|---:|---:|---:|---:|---:|",
             f"| none | | {base['light'][0]:.1f} | {base['heavy'][0]:.1f} | {base['light'][1]:.2f} | {base['heavy'][1]:.2f} | 1.00 |"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['params']} | {r['rmse_light']:.1f} | {r['rmse_heavy']:.1f} | "
                     f"{r['contacts_light']:.2f} | {r['contacts_heavy']:.2f} | {r['peak_kept']:.2f} |")
    table = "\n".join(lines)
    print(table)
    out = os.path.join(os.path.dirname(__file__), "..", "docs", "filters.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Smoothing filters compared\n\n"
                 "Generated by `python scripts/bench_filters.py` (synthetic clips, numbers are reproducible).\n\n"
                 "Clean clips: the synthetic walk (`synthetic.walk(cycles=3)`, 1.2 m/s, 30 fps) and the synthetic\n"
                 "fast arm swing (`synthetic.swing()`, 110 degrees in 0.2 s). Noise: `degrade.jitter`, independent\n"
                 "per frame; light = 0.5 deg per joint axis + 2 mm on the hips, heavy = 1.5 deg + 4 mm; mean of\n"
                 "seeds 0, 1, 2.\n\n"
                 "- position RMSE: all joints, filtered noisy walk against the clean walk;\n"
                 "- contacts right: share of frames whose detected contact state matches the truth;\n"
                 "- fast swing peak kept: peak angular speed of the swinging upper arm after filtering the clean\n"
                 "  swing, over the clean peak (how much a fast, intended move is blunted).\n\n"
                 + table + "\n\n" + pick(rows) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
