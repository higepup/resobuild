"""Light groups: who is in them, their own settings, baking one or all (small, on the CPU), files from before groups.

  blender -b --factory-startup --python tools/test_lightgroups.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fakeworld import URL, WORLD, sync  # noqa: E402
import resobuild  # noqa: E402
from resobuild import lightbake, lightgroups  # noqa: E402

failures = []
ops = bpy.ops.resobuild


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def cube(name, x, mat):
    bpy.ops.mesh.primitive_cube_add(location=(x, 0, 0))
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    return o


def select(*objs):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[0] if objs else None


def names(group):
    return [o.name for o in lightgroups.members(scene, group)]


def states():
    live = sorted(o.name for o in lightbake.live_lamps(scene))
    return [lightgroups.state(g, lightgroups.members(scene, g), live) for g in scene.reso_light_groups]


def uid(o):
    return o.reso_lightmap["rb_light_uid"]


class Layout:
    """Records what the panel draws."""
    def __init__(self):
        self.ops, self.props, self.labels = [], [], []

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "operator":
                op = SimpleNamespace(idname=args[0], text=kw.get("text"))
                self.ops.append(op)
                return op
            if name == "prop":
                getattr(args[0], args[1])  # exists
                self.props.append(args[1])
            if name == "label":
                self.labels.append(kw["text"])
            return self
        return call


def panel():
    lay = Layout()
    lightgroups.RESOBUILD_PT_light.draw(SimpleNamespace(layout=lay), bpy.context)
    return lay


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene
mat = bpy.data.materials.new("Shared")
mat.use_nodes = True
a, b, c, d = (cube(n, i * 3, mat) for i, n in enumerate("ABCD"))
lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", "POINT"))
lamp.location, lamp.data.energy = (4, -3, 3), 500
scene.collection.objects.link(lamp)
ops.add_terrain(size=8, preset="NONE")
terrain = bpy.context.active_object

# ------------------------------------------------------------------------------------------ who is in
select(a)
check("without groups the panel offers one", any(o.text == "New Group from Selected" for o in panel().ops))
check("no group, nothing to bake", not ops.bake_light.poll())
scene.reso_light_samples = 3
select(a, b, terrain, lamp)
ops.light_group_add()
g1 = scene.reso_light_groups[0]
check("a group of the selected meshes", names(g1) == ["A", "B"], names(g1))
check("the first starts with the scene's settings", g1.samples == 3 and g1.layout == "PACKED")
g1.size, g1.samples, g1.ao = "512", 2, False
select(c)
ops.light_group_add()
g1, g2 = scene.reso_light_groups
check("the next with the current group's", (g2.size, g2.samples, g2.ao) == ("512", 2, False) and g2.name != g1.name)
g2.samples = 1
check("then each has its own", g1.samples == 2)
check("the new group is current", lightgroups.active(scene) == g2)
select(b, d)
ops.light_group_objects(action="ADD")
check("adding moves objects from their old group", names(g1) == ["A"] and names(g2) == ["B", "C", "D"], (names(g1), names(g2)))
ops.light_group_objects(action="REMOVE", object="D")
check("one object can be taken out", names(g2) == ["B", "C"] and d.reso_light_group == "")
select()
ops.light_group_objects(action="SELECT")
check("Select selects the group", set(bpy.context.selected_objects) == {b, c})
select(a)
ops.light_group_objects(action="SHOW")
check("Show goes to the active object's group", scene.reso_light_group_index == 0)
b.name = "Bench"
check("a renamed object stays in", names(g2) == ["Bench", "C"])
select(c)
bpy.ops.object.duplicate()
check("a duplicate joins", names(g2) == ["Bench", "C", "C.001"], names(g2))
bpy.data.objects.remove(bpy.context.active_object)
check("a deleted one is gone", names(g2) == ["Bench", "C"])
select(terrain)
scene.reso_light_group_index = 1
ops.light_group_objects(action="ADD")
check("terrain can't join", names(g2) == ["Bench", "C"] and not terrain.reso_light_group)

# ------------------------------------------------------------------------------------------ baking
check("nothing is baked yet", states() == ["NEW", "NEW"], states())
select()
check("a bake needs no selection", ops.bake_light(all_groups=True) == {"FINISHED"} and states() == ["OK", "OK"], states())
check("each group has its own map", b.reso_lightmap == c.reso_lightmap != a.reso_lightmap and not d.reso_lightmap
      and a.reso_lightmap.size[0] == 512 and not a.reso_lightmap_ao)
check("the map is named after its group", a.reso_lightmap.name == f"RB Light {g1.name}", a.reso_lightmap.name)
old = a.reso_lightmap
scene.reso_light_group_index = 1
ops.bake_light()
check("baking one leaves the others", a.reso_lightmap == old)

scene.reso_light_group_index = 0
a.reso_lightmap.reso_light_strength, a.reso_lightmap.reso_light_filter = 0.5, "LINEAR"
keep = uid(a)
select(d)
ops.light_group_objects(action="ADD")
check("a group whose objects changed says so", states() == ["CHANGED", "OK"], states())
ops.bake_light()
check("a bake then includes the new object", states() == ["OK", "OK"] and d.reso_lightmap == a.reso_lightmap)
check("Strength, Filter and ID survive that", abs(a.reso_lightmap.reso_light_strength - 0.5) < 1e-6
      and a.reso_lightmap.reso_light_filter == "LINEAR" and uid(a) == keep)

# an object taken out keeps showing its old light, apart from the group's new bake
ops.light_group_objects(action="REMOVE", object="D")
before = d.reso_lightmap
ops.bake_light()
check("an object taken out keeps its light", d.reso_lightmap == before and before["rb_light_hash"])
check("and shares no ID with the new bake", uid(a) != uid(d))
bpy.context.view_layer.update()
sync.sync(URL, log=lambda *x: None)
mats = [x for x in WORLD.comps.values() if x["type"].endswith("PBS_MultiUV_Metallic")]
check("so a shared material is sent once per bake", len(mats) == 3
      and len({m["members"]["EmissiveMap"]["targetId"] for m in mats}) == 3, len(mats))

g1.use = False
check("Use Baked Light is for the whole group", not a.reso_lightmap_on and b.reso_lightmap_on and not g1.use and g2.use)
g1.use = True
g1.layout = "TEXTURE"
check("another layout asks for a bake", states()[0] == "CHANGED")
g1.layout = "PACKED"
lamp.data.reso_light_mode = "LIVE"
check("so do live lamps", states() == ["LAMPS", "LAMPS"], states())
lamp.data.reso_light_mode = "BAKED"
c.hide_set(True)
scene.reso_light_group_index = 1
check("hidden objects stay in the bake", ops.bake_light() == {"FINISHED"} and states()[1] == "OK" and c.hide_get())
c.hide_set(False)

# ------------------------------------------------------------------------------------------ the panel
scene.reso_show_light_objects = scene.reso_show_react = True
for active in (a, d, terrain, lamp, None):
    select(*([active] if active else []))
    for i in (0, 1):
        scene.reso_light_group_index = i
        lay = panel()
        check(f"the panel draws ({active and active.name}, group {i + 1})", "samples" in lay.props and "use" in lay.props
              and sum(getattr(o, "object", "") != "" for o in lay.ops) == 2 * len(names(scene.reso_light_groups[i])))
select(a)
check("it says where the active object is", any(t == f"A is in {g1.name}" for t in lay.labels + panel().labels))

# ------------------------------------------------------------------------------------------ deleting, older files
scene.reso_light_group_index = 0
ops.light_group_remove()
g = scene.reso_light_groups[0]
check("deleting a group keeps objects and light", len(scene.reso_light_groups) == 1 and a.reso_lightmap
      and not a.reso_light_group and names(g) == ["Bench", "C"])
check("the panel offers a group for its bake", any(getattr(o, "from_bakes", False) for o in panel().ops))
ops.light_group_remove()
check("the last one too", not len(scene.reso_light_groups) and lightgroups.active(scene) is None)
lightgroups.upgrade()
check("deleted groups don't come back", not len(scene.reso_light_groups))

scene.reso_light_upgraded = False  # as in a file from before groups
path = os.path.join(tempfile.mkdtemp(), "old.blend")
bpy.ops.wm.save_as_mainfile(filepath=path)
bpy.ops.wm.open_mainfile(filepath=path)
scene = bpy.context.scene
got = {tuple(names(x)): (x.layout, x.split, x.size, x.ao, x.samples) for x in scene.reso_light_groups}
check("opening an older file makes a group per bake", set(got) == {("A",), ("Bench", "C"), ("D",)}
      and set(got.values()) == {("PACKED", False, "512", False, 3)}, got)
check("they count as baked", states() == ["OK", "OK", "CHANGED"], states())  # D was baked together with A

resobuild.unregister()
resobuild.register()
resobuild.unregister()
print("FAILED: " + ", ".join(failures) if failures else "all ok")
sys.exit(1 if failures else 0)
