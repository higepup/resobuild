"""Add Scatter Layer source choice test (no Resonite needed).

  blender -b --factory-startup --python tools/test_scatter_source.py

With the terrain's own collection active, Add Scatter Layer must not pick it as the source (the new layer is
linked into it, which Collection Info refuses as a cycle). It falls back to a generated asset collection, or to
none. The Collection property's poll and build_group refuse such collections too.
"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import assets, scatter  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def instance_count(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    n = sum(1 for i in dg.object_instances if i.is_instance and i.parent and i.parent.original == obj)
    ev = obj.evaluated_get(dg)
    return n, len(ev.data.vertices) if ev.type == "MESH" else 0


def activate(coll):
    def find(lc):
        if lc.collection == coll:
            return lc
        for c in lc.children:
            r = find(c)
            if r:
                return r
    bpy.context.view_layer.active_layer_collection = find(bpy.context.view_layer.layer_collection)


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()

# terrain in its own collection "World", with a prop so the collection has more than the terrain
world = bpy.data.collections.new("World")
bpy.context.scene.collection.children.link(world)
activate(world)
bpy.ops.resobuild.add_terrain(size=64, height=12, preset="NONE")
terrain = bpy.context.active_object
bpy.ops.mesh.primitive_cube_add(location=(0, 0, 50))
bpy.context.view_layer.objects.active = terrain
terrain.select_set(True)
check("terrain is in the active collection", terrain.name in world.objects and bpy.context.collection == world)

# 1) no other source: no collection, warning, no cycle
bpy.ops.resobuild.add_scatter()
lay1 = bpy.context.active_object
s1 = lay1.reso_scatter
check("layer 1 created", lay1 is not terrain and lay1.modifiers.get(scatter.MOD) is not None)
check("layer 1 source is not the terrain's collection", s1.collection is None, s1.collection)

# 2) with generated assets: falls back to them and instances appear
assets.generate_assets("rock", variants=2, seed=1)
activate(world)
bpy.context.view_layer.objects.active = terrain
bpy.ops.resobuild.add_scatter()
lay2 = bpy.context.active_object
s2 = lay2.reso_scatter
check("layer 2 source is a generated asset collection",
      s2.collection is not None and s2.collection.name.startswith(assets.ROOT), s2.collection)
check("layer 2 source doesn't contain the scatter object",
      s2.collection is not None and lay2 not in list(s2.collection.all_objects))
check("layer 2 source doesn't contain the terrain",
      s2.collection is not None and terrain not in list(s2.collection.all_objects))
s2.density = 0.05
n, verts = instance_count(lay2)
print("layer 2 merged verts:", verts, "instances:", n)
check("layer 2 evaluates to scattered geometry", verts > 0 or n > 0, (n, verts))

# 3) a safe non-empty active collection is still used as before
trees = bpy.data.collections.new("Trees")
bpy.context.scene.collection.children.link(trees)
bpy.ops.mesh.primitive_cone_add()
cone = bpy.context.active_object
for c in cone.users_collection:
    c.objects.unlink(cone)
trees.objects.link(cone)
activate(trees)
bpy.context.view_layer.objects.active = terrain
bpy.ops.resobuild.add_scatter()
lay3 = bpy.context.active_object
check("safe active collection is used", lay3.reso_scatter.collection == trees, lay3.reso_scatter.collection)

# 4) poll and build_group guard
check("poll refuses the terrain's collection", not scatter._is_source(s2, world))
check("poll refuses the scene collection", not scatter._is_source(s2, bpy.context.scene.collection))
check("poll accepts an asset collection", scatter._is_source(s2, s2.collection))
s2.collection = world  # set from Python, bypassing the UI poll
n, verts = instance_count(lay2)
check("cyclic collection set from Python gives empty output, no instances", n == 0 and verts == 0, (n, verts))

print("FAILURES:", failures if failures else "none")
sys.exit(1 if failures else 0)
