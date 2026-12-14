"""The README hero: a damaged walk vs the same walk after motion-polish, on the Quaternius UAL
mannequin, rendered by Blender in the background (``-b``, no window), plus a looping GIF.

The clip is UAL's own Walk_Loop (CC0, made for this skeleton, so no transfer is involved), given
its travel back from its planted feet and then damaged with ``degrade.everything`` (foot slide,
jitter, two twist flips, sunk 25 mm into the floor, a seam that does not close), played three
cycles. Orange marks: where the ball of each foot is on each frame the contact detector counts as
planted (a smear means the foot slides).

    python scripts/render_hero.py [--blender PATH] [--samples 96]

Writes docs/images/hero.png and docs/images/hero.gif. Work files go to docs/images/_work/ (ignored).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from motion_polish import degrade  # noqa: E402
from motion_polish.io import load, write_glb  # noqa: E402
from motion_polish.io.fbx import find_blender  # noqa: E402
from motion_polish.pipeline import InPlaceSettings, PolishSettings, attach_travel, polish  # noqa: E402
from motion_polish.stages.footlock import detect_contacts  # noqa: E402
from motion_polish.stages.loop import LoopSettings  # noqa: E402

UAL = os.path.join(ROOT, "demo", "assets", "quaternius_ual", "UAL1_Standard.glb")
WORK = os.path.join(ROOT, "docs", "images", "_work")
OUT = os.path.join(ROOT, "docs", "images")
ACCENT = (244, 114, 48)
INK = (25, 25, 25)
CYCLES = 3


def prepare() -> dict:
    os.makedirs(WORK, exist_ok=True)
    clean = load(UAL, animation="Walk_Loop", bone_map="ual", loop=True)
    clean, _ = attach_travel(clean, InPlaceSettings(mode=True))
    before = degrade.everything(clean, seed=0)
    st = PolishSettings()
    st.enable("loop", LoopSettings(search=False))
    after = polish(before, st).motion
    info = {"fps": before.fps, "clips": {}}
    for name, mo in (("before", before), ("after", after)):
        t = np.arange(int(round(mo.duration * CYCLES * mo.fps)) + 1) / mo.fps
        long = mo.sample(t)
        long.loop = False
        long.name = name
        path = os.path.join(WORK, f"hero_{name}.glb")
        write_glb(long, path, template=UAL)
        p = long.positions()
        c = detect_contacts(long, pos=p)
        marks = []
        for s in "lr":
            j = long.skeleton.role(f"toes_{s}")
            for f in np.flatnonzero(c[s]):
                x, _, z = p[f, j]
                marks.append([int(f), float(x), float(z)])
        info["clips"][name] = {"glb": path, "frames": int(long.n_frames), "marks": marks}
    with open(os.path.join(WORK, "hero.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh)
    return info


def blender(exe: str, args: list[str]) -> None:
    cmd = [exe, "-b", "--factory-startup", "--python", os.path.join(ROOT, "scripts", "blender_hero.py"), "--"]
    subprocess.run(cmd + args, check=True, stdout=subprocess.DEVNULL if "--quiet" in sys.argv else None)


def font(size: int) -> ImageFont.FreeTypeFont:
    import matplotlib
    path = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
    return ImageFont.truetype(path, size)


def label(img: Image.Image, heads: list, scale: float) -> Image.Image:
    """Names above each mannequin (``heads``: their head tips in the frame, 0..1 from top left)."""
    img = img.convert("RGB")
    d = ImageDraw.Draw(img)
    w, h = img.size
    f = font(int(26 * scale))
    for text, (x, y), color in zip(("damaged walk", "motion-polish"), heads, (INK, ACCENT)):
        tw = d.textlength(text, font=f)
        d.text((w * x - tw / 2, max(4.0, h * y - 78 * scale)), text, font=f, fill=color)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", default=None)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="hide Blender's output")
    a = ap.parse_args()
    info = prepare()
    exe = find_blender(a.blender)
    frames = info["clips"]["before"]["frames"]
    still = int(frames * 0.86)
    if not a.skip_render:
        blender(exe, ["--json", os.path.join(WORK, "hero.json"), "--out", os.path.join(WORK, "still"),
                      "--frames", str(still), "--width", "1600", "--height", "800", "--samples", str(a.samples)])
        blender(exe, ["--json", os.path.join(WORK, "hero.json"), "--out", os.path.join(WORK, "gif"),
                      "--frames", f"0:{frames}:2", "--width", "720", "--height", "360", "--samples", "48",
                      "--follow"])
    heads = {}
    for part in ("still", "gif"):
        with open(os.path.join(WORK, part, "heads.json"), encoding="utf-8") as fh:
            heads[part] = json.load(fh)
    img = label(Image.open(os.path.join(WORK, "still", f"{still:04d}.png")), heads["still"][str(still)], 1.3)
    img.save(os.path.join(OUT, "hero.png"), optimize=True)
    seq = [label(Image.open(os.path.join(WORK, "gif", f"{f:04d}.png")), heads["gif"][str(f)], 0.6)
           for f in range(0, frames, 2)]
    # one palette for all frames, from a few frames plus the label colours
    sheet = Image.new("RGB", (seq[0].width, seq[0].height * 3 + 8))
    for i, k in enumerate((0, len(seq) // 2, len(seq) - 1)):
        sheet.paste(seq[k], (0, i * seq[0].height))
    sheet.paste(Image.new("RGB", (seq[0].width // 2, 8), ACCENT), (0, seq[0].height * 3))
    sheet.paste(Image.new("RGB", (seq[0].width // 2, 8), INK), (seq[0].width // 2, seq[0].height * 3))
    palette = sheet.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    pal = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in seq]
    pal[0].save(os.path.join(OUT, "hero.gif"), save_all=True, append_images=pal[1:], loop=0,
                duration=int(round(2000 / info["fps"])), optimize=True)
    for name in ("hero.png", "hero.gif"):
        print("wrote", os.path.join("docs", "images", name),
              f"{os.path.getsize(os.path.join(OUT, name)) / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
