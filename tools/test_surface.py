"""Surface layer test (no Resonite needed).

  blender -b --factory-startup --python tools/test_surface.py -- [--preview out.png]

Builds a terrain with the default surface layers and checks that each rule paints the faces it should.
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
preview = args[args.index("--preview") + 1] if "--preview" in args else None
failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def faces(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.polygons)
    mi = np.empty(n, np.int32)
    me.polygons.foreach_get("material_index", mi)
    nz = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("normal", nz)
    cz = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("center", cz)
    ev.to_mesh_clear()
    return mi, np.degrees(np.arccos(np.clip(nz.reshape(-1, 3)[:, 2], -1, 1))), cz.reshape(-1, 3)[:, 2]


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
bpy.ops.resobuild.add_terrain(size=96, height=24, preset="NONE")  # modifier noise only: tests the rules alone
t = bpy.context.active_object
names = [ly.name for ly in t.reso_surface.layers]
check("default layers", names == ["Grass", "Dirt", "Sand", "Snow", "Rock"], names)
check("materials match layers", [m.name for m in t.data.materials] ==
      ["Terrain Grass", "Terrain Dirt", "Terrain Sand", "Terrain Snow", "Terrain Rock"],
      [m.name for m in t.data.materials])
check("surface modifier is last", t.modifiers[-1].name == "ResoBuild Surface", [m.name for m in t.modifiers])

mi, slope, z = faces(t)
counts = {names[i]: int((mi == i).sum()) for i in range(len(names))}
print("faces per layer:", counts, "height range", float(z.min()), float(z.max()))
check("grass, sand, rock present", counts["Grass"] > 0 and counts["Sand"] > 0 and counts["Rock"] > 0, counts)
check("dirt absent without a flow attribute", counts["Dirt"] == 0, counts)
rock = mi == 4
check("rock only on steep faces (>= 48° - 10° breakup)", rock.any() and slope[rock].min() >= 48 - 10 * 0.25 - 0.5,
      float(slope[rock].min()) if rock.any() else None)
check("no steep face left as grass", not ((mi == 0) & (slope > 48 + 10 * 0.25 + 0.5)).any())
sand = mi == 2
check("sand only low", sand.any() and z[sand].max() <= -3 + 0.6 + 2 * 0.3 + 0.01, float(z[sand].max()) if sand.any() else None)
snow = mi == 3
if snow.any():
    check("snow only high", z[snow].min() >= 12 - 2 * 0.5 - 0.01, float(z[snow].min()))

# reorder: move Rock above Snow -> snow may now win on steep high faces; still a valid partition
s = t.reso_surface
s.active = 4
bpy.ops.resobuild.surface_move(direction="UP")
check("reorder updates materials", [m.name for m in t.data.materials][3] == "Terrain Rock")
mi2, _, _ = faces(t)
check("reorder keeps every face assigned", mi2.max() < len(t.data.materials))
bpy.ops.resobuild.surface_move(direction="DOWN")

# custom attribute mask: paint dirt where a test attribute is high
attr = t.data.attributes.new("rb_flow", "FLOAT", "POINT")
co = np.empty(len(t.data.vertices) * 3, np.float32)
t.data.vertices.foreach_get("co", co)
attr.data.foreach_set("value", (co.reshape(-1, 3)[:, 0] > 20).astype(np.float32))
t.data.update()
mi3, slope3, _ = faces(t)
check("dirt appears where rb_flow is set", (mi3 == 1).sum() > 0, int((mi3 == 1).sum()))

if preview:
    scene = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.location = (70, -70, 60)
    cam.rotation_euler = (math.radians(55), 0, math.radians(45))
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.rotation_euler = (math.radians(40), math.radians(20), math.radians(30))
    sun.data.energy = 3
    scene.collection.objects.link(sun)
    scene.world = bpy.data.worlds.new("w")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.7, 0.9, 1)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    scene.render.resolution_x, scene.render.resolution_y = 960, 640
    scene.render.filepath = os.path.abspath(preview)
    bpy.ops.render.render(write_still=True)

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
