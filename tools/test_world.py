"""End-to-end: preset terrain + water + Populate, optionally synced to Resonite (left in the world to look at).

  blender -b --factory-startup --python tools/test_world.py -- [ws://localhost:PORT] [--preview out.png]
         [--preset ISLAND] [--size 128]
"""
import math
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import scatter, sync, water  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
url = next((a for a in args if a.startswith("ws://")), None)
opt = lambda k, d: args[args.index(k) + 1] if k in args else d  # noqa: E731
preview = opt("--preview", None)
preset = opt("--preset", "ISLAND")
size = float(opt("--size", 128))
failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
world = bpy.data.collections.new("World")
bpy.context.scene.collection.children.link(world)
bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection.children["World"]

t0 = time.perf_counter()
bpy.ops.resobuild.add_terrain(size=size, preset=preset)
terrain = bpy.context.active_object
water.add_water(bpy.context, terrain, level=-1.0)
layers = scatter.populate(bpy.context, terrain, seed=1)
dg = bpy.context.evaluated_depsgraph_get()
tris = {}
for obj in layers:
    me = obj.evaluated_get(dg).to_mesh()
    tris[obj.name] = sum(len(p.vertices) - 2 for p in me.polygons)
    obj.evaluated_get(dg).to_mesh_clear()
build_t = time.perf_counter() - t0
print(f"built {preset} {size:.0f} m world in {build_t:.2f} s; scatter triangles: {tris}")
check("every scatter layer placed something", all(v > 0 for v in tris.values()), tris)
total = sum(tris.values())
check("scatter stays under 400k triangles", total < 400_000, total)
# nothing below the water line
import numpy as np  # noqa: E402
low = 0
for obj in layers:
    me = obj.evaluated_get(dg).to_mesh()
    z = np.array([v.co.z for v in me.vertices]) if len(me.vertices) else np.zeros(1)
    low += int((z.max() if len(z) else 0) < -1.0)
    obj.evaluated_get(dg).to_mesh_clear()
check("scatter placed above the water line", low == 0, low)

if url:
    t1 = time.perf_counter()
    st = sync.sync(url, world)
    print("first sync:", st, f"({time.perf_counter() - t1:.2f} s)")
    st = sync.sync(url, world)
    print("no-op sync:", st)
    check("no-op resync sends nothing", not st.get("chunks sent") and not st.get("meshes imported"), st)

if preview:
    scene = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.location = (size * 0.55, -size * 0.55, size * 0.32)
    cam.rotation_euler = (math.radians(66), 0, math.radians(45))
    cam.data.lens = 28
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(30))
    sun.data.energy = 3.5
    scene.collection.objects.link(sun)
    scene.world = bpy.data.worlds.new("w")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.55, 0.7, 0.9, 1)
    bg.inputs[1].default_value = 0.8
    scene.render.resolution_x, scene.render.resolution_y = 1200, 720
    scene.render.filepath = os.path.abspath(preview)
    bpy.ops.render.render(write_still=True)

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
