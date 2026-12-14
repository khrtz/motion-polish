"""Blender side of scripts/render_hero.py (run with ``blender -b --python``; no window).

    blender -b --factory-startup --python scripts/blender_hero.py -- --json hero.json --out DIR
        --frames 90 | 0:103:2  [--width 1600 --height 800 --samples 96]

Two UAL mannequins side by side (left: the damaged walk, right: motion-polish), a light floor, a sun
and an area light, Cycles on the GPU when there is one. Orange discs on the floor mark the ball of
each foot on planted frames up to the current frame. With --follow the camera moves along with them.
Writes DIR/NNNN.png per frame and DIR/heads.json (where the heads are in the frame, for labels).
"""
import json
import math
import os
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None, cast=str):
    if name in argv:
        return cast(argv[argv.index(name) + 1])
    return default


INFO = json.load(open(arg("--json"), encoding="utf-8"))
OUT = os.path.abspath(arg("--out"))
W = arg("--width", 1600, int)
H = arg("--height", 800, int)
SAMPLES = arg("--samples", 96, int)
LANE = 0.75                      # each mannequin's sideways offset from the middle (m)
MARK_R = 0.026


def frames():
    spec = arg("--frames")
    if ":" in spec:
        a, b, s = (int(x) for x in spec.split(":"))
        return list(range(a, b, s))
    return [int(spec)]


def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def material(name, rgb, rough=0.5, spec=0.5, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in b.inputs:
        b.inputs["Specular IOR Level"].default_value = spec
    if coat > 0 and "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.25
    return m


def setup_render(scene):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    device = "CPU"
    for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                device = "GPU"
                break
        except TypeError:
            continue
    scene.cycles.device = device
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = True
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.3
    scene.render.fps = int(round(INFO["fps"]))
    print("render device:", device)


def setup_world(scene):
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*srgb("#dfe2e6"), 1.0)
    bg.inputs["Strength"].default_value = 0.9
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, 0))
    floor = bpy.context.object
    floor.data.materials.append(material("floor", srgb("#f3f4f5"), rough=0.6, spec=0.3))
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 6))
    sun = bpy.context.object
    sun.data.energy = 3.0
    sun.data.angle = math.radians(8)
    sun.rotation_euler = (math.radians(42), 0, math.radians(-150))
    bpy.ops.object.light_add(type="AREA", location=(3.5, -6.0, 3.2))
    fill = bpy.context.object
    fill.data.energy = 400
    fill.data.size = 4.0
    fill.rotation_euler = (Vector((0, -1.5, 0.8)) - fill.location).to_track_quat("-Z", "Y").to_euler()


CAM_OFFSET = Vector((3.4, -4.8, 3.1))


def setup_camera(scene, target, lens):
    loc = target + CAM_OFFSET
    bpy.ops.object.camera_add(location=loc)
    cam = bpy.context.object
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    scene.camera = cam


def import_clip(path, dx, mat):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.parent is None:
            o.location.x += dx
        if o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(mat)
            for poly in o.data.polygons:
                poly.use_smooth = True
    return new


def marks(clip, dx, mesh):
    out = []
    for f, x, z in clip["marks"]:
        o = bpy.data.objects.new("mark", mesh)
        o.location = (x + dx, -z, 0.0012)
        bpy.context.scene.collection.objects.link(o)
        out.append((f, o))
    return out


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_render(scene)
    setup_world(scene)
    clay = material("clay", srgb("#8f959d"), rough=0.42, spec=0.5, coat=0.15)
    accent = material("mark", srgb("#f47230"), rough=0.5)
    glow = accent.node_tree.nodes["Principled BSDF"]
    glow.inputs["Emission Color"].default_value = (*srgb("#f47230"), 1.0)
    glow.inputs["Emission Strength"].default_value = 0.4
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=MARK_R, depth=0.002)
    disc = bpy.context.object
    mesh = disc.data
    mesh.materials.append(accent)
    bpy.data.objects.remove(disc)
    all_marks = []
    rigs = []
    for name, dx in (("before", -LANE), ("after", LANE)):
        clip = INFO["clips"][name]
        rigs += [o for o in import_clip(clip["glb"], dx, clay) if o.type == "ARMATURE"]
        all_marks += marks(clip, dx, mesh)
    scene.frame_start = 0
    scene.frame_end = INFO["clips"]["before"]["frames"] - 1
    xs = [m[1] for c in INFO["clips"].values() for m in c["marks"]]
    zs = [m[2] for c in INFO["clips"].values() for m in c["marks"]]
    follow = "--follow" in argv
    if follow:      # the camera moves along with the mannequins (same angle)
        setup_camera(scene, Vector((0.0, 0.0, 0.95)), 46)
    else:
        setup_camera(scene, Vector((0.0, -(min(zs) + max(zs)) / 2 - 0.7, 0.72)), 36)
    os.makedirs(OUT, exist_ok=True)
    heads = {}
    for f in frames():
        scene.frame_set(f)
        if follow:
            mid = sum(((r.matrix_world @ r.pose.bones["pelvis"].head).y for r in rigs)) / len(rigs)
            scene.camera.location = Vector((0.0, mid - 0.3, 0.95)) + CAM_OFFSET
            bpy.context.view_layer.update()
        heads[f] = []
        for rig in rigs:
            p = rig.matrix_world @ rig.pose.bones["Head"].tail
            v = world_to_camera_view(scene, scene.camera, p)
            heads[f].append([v.x, 1.0 - v.y])
        for mf, o in all_marks:
            o.hide_render = mf > f
        scene.render.filepath = os.path.join(OUT, f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    with open(os.path.join(OUT, "heads.json"), "w", encoding="utf-8") as fh:
        json.dump(heads, fh)
    print("rendered", len(frames()), "frames to", OUT, "| marks x range", min(xs), max(xs))


main()
