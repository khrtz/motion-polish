"""Damaged versions of one CMU walk cycle, for examples/degraded.toml.

The base is one loop of CMU 35_01 (walk) at 30 fps, cut where motion-polish's loop finder puts
it, on the CMU skeleton. Each variant adds one kind of damage with ``motion_polish.degrade``
(and ``everything`` adds them all). Written as BVH to data/degraded/ (generated, not tracked).

    python scripts/fetch_cmu.py && python scripts/make_degraded.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motion_polish import degrade  # noqa: E402
from motion_polish.io import load, write_bvh  # noqa: E402
from motion_polish.stages.loop import LoopSettings, find_loop  # noqa: E402
from motion_polish.stages.twist import fix_rotations  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")

VARIANTS = {
    "clean": lambda m: m,
    "jitter": lambda m: degrade.jitter(m, rot_deg=1.0, pos_mm=3.0, seed=0),
    "slide": lambda m: degrade.slide(m, 0.75),
    "seam": lambda m: degrade.seam(m, deg=10.0),
    "twist": lambda m: degrade.twist_flips(m, at=(0.3, 0.7)),
    "sink": lambda m: degrade.sink(m, 25.0),
    "everything": lambda m: degrade.everything(m, seed=0),
}


def base_cycle():
    m = fix_rotations(load(os.path.join(ROOT, "data", "cmu", "35_01.amc"))).resample(30)
    a, b, _ = find_loop(m, LoopSettings(min_s=0.8, max_s=1.6))
    out = m.copy(rotations=m.rotations[a:b + 1].copy(), translations=m.translations[a:b + 1].copy())
    out.loop = True
    return out


def main() -> int:
    dest = os.path.join(ROOT, "data", "degraded")
    os.makedirs(dest, exist_ok=True)
    base = base_cycle()
    # make the cut exactly closed (the damage is what the demo measures, not the cut)
    base.rotations[-1] = base.rotations[0]
    for name, fn in VARIANTS.items():
        p = os.path.join(dest, f"walk_{name}.bvh")
        write_bvh(fn(base), p)
        print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
