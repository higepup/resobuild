"""Pixel-sharp textures button test (no Resonite needed).

  blender -b --factory-startup --python tools/test_pixel_setup.py
"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import splat  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def cube(name, n_mats):
    """A cube with n materials of one Linear image texture each; returns (object, texture nodes)."""
    bpy.ops.mesh.primitive_cube_add()
    ob = bpy.context.active_object
    ob.name, nodes = name, []
    for i in range(n_mats):
        m = bpy.data.materials.new(f"{name} {i}")
        m.use_nodes = True
        nodes.append(m.node_tree.nodes.new("ShaderNodeTexImage"))
        ob.data.materials.append(m)
    return ob, nodes


def select(active, *objs):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = active


def modes(nodes):
    return [n.interpolation for n in nodes]


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
(a, na), (b, nb), (c, nc) = cube("A", 2), cube("B", 3), cube("C", 1)
a.active_material_index = 1
select(a, a, b)
bpy.ops.resobuild.pixel_setup()
check("every material of every selected object", modes(na + nb) == ["Closest"] * 5, modes(na + nb))
check("unselected objects are left alone", modes(nc) == ["Linear"], modes(nc))
select(c)
bpy.ops.resobuild.pixel_setup()
check("the active object when nothing is selected", modes(nc) == ["Closest"], modes(nc))

# a blended terrain's slots show preview materials: it's the layer materials that must change
bpy.ops.resobuild.add_terrain(size=32, preset="NONE")
t = bpy.context.active_object
layers = [ly.material for ly in t.reso_surface.layers]
tex = [n for m in layers for n in m.node_tree.nodes if n.type == "TEX_IMAGE"]
for n in tex:
    n.interpolation = "Linear"
splat.refresh_preview(t)
previews = [s.material for s in t.material_slots]
check("the terrain shows preview materials", previews and all(m.get("rb_preview_of") for m in previews))
select(t, t)
bpy.ops.resobuild.pixel_setup()
check("a blended terrain's layer materials", tex and set(modes(tex)) == {"Closest"}, modes(tex))

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
