"""Look at clips as a viewer would: every GLB given is imported side by side and rendered from the
front, the side and a 3/4 view at the listed frames (Blender ``-b``, no window). For checking poses
by eye (knees, crossing legs, hip height, feet), not for the README.

    blender -b --factory-startup --python scripts/blender_look.py -- --out DIR --frames 0,5,10
        a.glb b.glb ...

Writes DIR/<view>_<frame>.png (front and q34: all clips; side0, side1, ...: one clip each). The
camera follows the mean hips position of the clips.
"""
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]


def take(flag, default=None):
    if flag in argv:
        i = argv.index(flag)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


OUT = os.path.abspath(take("--out", "look"))
FRAMES = [int(x) for x in take("--frames", "0").split(",")]
SPACING = float(take("--spacing", "1.1"))
FILES = argv
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 360 * len(FILES)
scene.render.resolution_y = 520
scene.render.fps = 30
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.8, 0.8, 0.82, 1)
bpy.ops.mesh.primitive_plane_add(size=40)
grid = bpy.context.object
mat = bpy.data.materials.new("floor")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.9, 0.9, 0.9, 1)
grid.data.materials.append(mat)
bpy.ops.object.light_add(type="SUN")
bpy.context.object.rotation_euler = (math.radians(40), 0, math.radians(30))
bpy.context.object.data.energy = 3
clay = bpy.data.materials.new("clay")
clay.use_nodes = True
clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.45, 0.47, 0.5, 1)
rigs = []
objects = []           # per file
for i, f in enumerate(FILES):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f)
    objects.append(list(set(bpy.data.objects) - before))
    for o in objects[-1]:
        if o.parent is None:
            o.location.x += (i - (len(FILES) - 1) / 2) * SPACING
        if o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(clay)
        if o.type == "ARMATURE":
            rigs.append(o)
bpy.ops.object.camera_add()
cam = bpy.context.object
scene.camera = cam
cam.data.type = "ORTHO"
cam.data.ortho_scale = 2.2 * max(1, len(FILES) * SPACING / 1.6)
VIEWS = {"front": Vector((0, -6, 0)), "side": Vector((6, 0, 0)), "q34": Vector((4.2, -4.2, 1.5))}
os.makedirs(OUT, exist_ok=True)
for f in FRAMES:
    scene.frame_set(f)
    hips = [r.matrix_world @ r.pose.bones["pelvis"].head for r in rigs]
    mid = sum(hips, Vector()) / len(hips)
    target = Vector((0.0, mid.y, 0.9))
    for name, off in VIEWS.items():
        cam.location = target + off
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        if name == "side":
            # from the side the clips stand behind each other: one image per clip
            scene.render.resolution_x = 400
            cam.data.ortho_scale = 2.1
            for i in range(len(FILES)):
                for k, objs in enumerate(objects):
                    for o in objs:
                        o.hide_render = k != i
                cam.location = Vector((0.0, (rigs[i].matrix_world @ rigs[i].pose.bones["pelvis"].head).y, 0.95)) + off
                scene.render.filepath = os.path.join(OUT, f"side{i}_{f:04d}.png")
                bpy.ops.render.render(write_still=True)
            for objs in objects:
                for o in objs:
                    o.hide_render = False
            scene.render.resolution_x = 360 * len(FILES)
            continue
        cam.data.ortho_scale = 2.3 * max(1, len(FILES) * SPACING / 1.6)
        scene.render.filepath = os.path.join(OUT, f"{name}_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
print("look done", len(FRAMES), "frames")
