"""Material settings for all materials at once (no Resonite needed).

  blender -b --factory-startup --python tools/test_material_settings.py
"""
import os
import sys
from types import SimpleNamespace

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import lightgroups, splat  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def cube(name, images):
    """A cube with a material per entry, with an image texture where the entry is true."""
    bpy.ops.mesh.primitive_cube_add()
    ob = bpy.context.active_object
    ob.name = name
    for i, has_image in enumerate(images):
        m = bpy.data.materials.new(f"{name} {i}")
        m.use_nodes = True
        if has_image:
            nt = m.node_tree
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = bpy.data.images.new(m.name, 2, 2)
            nt.links.new(t.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
        ob.data.materials.append(m)
    return ob, list(ob.data.materials)


def select(active, *objs):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = active


class Layout:
    """Records what the panel draws. buttons(): the "All" row as {setting: (depressed, value it would set)}."""
    def __init__(self):
        self.ops, self.props = [], []

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "operator":
                op = SimpleNamespace()
                self.ops.append((args[0], kw, op))
                return op
            if name == "prop":
                self.props.append((args[0], args[1]))
            return 0 if name == "icon" else self
        return call

    def buttons(self):
        return {op.setting: (kw["depress"], op.value) for idn, kw, op in self.ops if idn == "resobuild.material_setting" and not op.source}


def drawn():
    lay = Layout()
    resobuild.ui.RESOBUILD_PT_materials.draw(SimpleNamespace(layout=lay), bpy.context)
    return lay


def panel():
    return drawn().buttons()


def rows(lay):
    """Materials the panel shows toggles for, in order."""
    return [m for m, key in lay.props if key == "reso_unlit"]


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
(a, ma), (b, mb), (c, mc) = cube("A", [1, 1, 0]), cube("B", [1]), cube("C", [1])
everything = ma + mb
select(a, a, b)
setting = bpy.ops.resobuild.material_setting
for key in ("reso_unlit", "reso_cutout", "reso_alpha"):
    setting(setting=key, value=True)
    check(f"{key} on for every material of the selected objects", all(getattr(m, key) for m in everything))
    check("  others are left alone", not getattr(mc[0], key))
    check("  the button now turns it off", panel()[key] == (True, False), panel())
    setattr(ma[1], key, False)
    check("  with one off it turns all on", panel()[key] == (False, True), panel())
    setting(setting=key, value=False)
    check("  off for all", not any(getattr(m, key) for m in everything))

check("several materials are folded away, the row for all stays", rows(drawn()) == [] and len(panel()) == 4
      and any(k == "reso_show_materials" for _, k in drawn().props))
bpy.context.scene.reso_show_materials = True
check("every material has its own toggles, the active object's first in slot order",
      rows(drawn()) == everything and all((m, k) in drawn().props for m in everything
                                          for k in ("reso_cutout", "reso_alpha", "reso_pan")))
ma[1].reso_cutout = True
check("setting one leaves the others", [m.reso_cutout for m in everything] == [False, True, False, False])


def values(m):
    return tuple(m.reso_pan_speed), tuple(m.reso_pan_repeat), m.reso_pan_ping_pong


ma[1].reso_pan_speed, ma[1].reso_pan_repeat, ma[1].reso_pan_ping_pong = (0.5, -0.25), (1, 2), True
mb[0].reso_pan_speed = (0.0, 0.75)
setting(setting="reso_pan", value=True)
scrolling = [ma[0], ma[1], mb[0]]
check("Scroll for all keeps each material's values", all(m.reso_pan for m in scrolling)
      and [values(m)[0] for m in scrolling[1:]] == [(0.5, -0.25), (0.0, 0.75)], [values(m) for m in scrolling])
check("and skips materials without an image", not ma[2].reso_pan)
check("the Scroll button can turn it off again", panel()["reso_pan"] == (True, False), panel())
lay = drawn()
check("each scrolling material shows its own values and can be copied to all",
      [m for m, k in lay.props if k == "reso_pan_speed"] == scrolling
      and [op.source for _, _, op in lay.ops if getattr(op, "source", "")] == [m.name for m in scrolling])
setting(setting="reso_pan", value=True, source=ma[1].name)
check("copying gives all of them one material's values", all(
    values(m) == ((0.5, -0.25), (1, 2), True) and m.node_tree.nodes.get("ResoBuild Pan") for m in scrolling))
setting(setting="reso_pan", value=False)
check("Scroll off", not any(m.reso_pan or m.node_tree.nodes.get("ResoBuild Pan") for m in everything))

bpy.context.scene.reso_show_materials = False
select(c, c)
check("a single material shows only its own toggles", panel() == {} and rows(drawn()) == mc)
bpy.ops.resobuild.add_terrain(size=32, preset="NONE")
t = bpy.context.active_object
layers = [ly.material for ly in t.reso_surface.layers]
splat.refresh_preview(t)
setting(setting="reso_unlit", value=True)
check("a blended terrain's layer materials, not its previews", all(m.reso_unlit for m in layers)
      and not any(s.material.reso_unlit for s in t.material_slots if s.material.get("rb_preview_of")))
select(a, a)
a.reso_lightmap = bpy.data.images.new("light", 4, 4)
lightgroups.add_group(bpy.context.scene, [a])
react = {}
for is_open in (False, True):
    bpy.context.scene.reso_show_react = is_open
    lay = Layout()
    lightgroups.RESOBUILD_PT_light.draw(SimpleNamespace(layout=lay), bpy.context)
    react[is_open] = [m for m, k in lay.props if k == "reso_light_react"]
check("React to real lights folds too", react == {False: [], True: ma}, react)
bpy.ops.object.empty_add()
panel()
check("the panel copes with an object without materials", True)

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
