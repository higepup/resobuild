"""Baked vertex light (the Vertex Colours layout): a small CPU bake, and against the fake world the meshes' colours,
the materials, Strength, re-bakes, switching layouts, Live and Avatars and Props lamps.

  blender -b --factory-startup --python tools/test_vertexlight.py
"""
import os
import sys
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fakeworld import URL, WORLD, sync  # noqa: E402
import resobuild  # noqa: E402
from resobuild import convert, diagnostics as diag, lightbake, lightgroups, vertexlight  # noqa: E402

failures = []
ops = bpy.ops.resobuild
ATTR = vertexlight.ATTR


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def run(**kw):
    notes = []
    bpy.context.view_layer.update()
    return sync.sync(URL, log=notes.append, **kw), notes


def comps(short):
    return {i: c for i, c in WORLD.comps.items() if c["type"].split(".")[-1] == short}


def material(name, color, image=None):
    m = bpy.data.materials.new(name)
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    if image:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = image
        m.node_tree.links.new(t.outputs[0], p.inputs["Base Color"])
    return m


def light(obj):
    """(corners, 3) baked light of an object."""
    c = np.empty(len(obj.data.loops) * 4, np.float32)
    obj.data.color_attributes[ATTR].data.foreach_get("color", c)
    return c.reshape(-1, 4)[:, :3]


def at(obj, point, normal=(0, 0, 1)):
    """Light of the corners at a point (object space) on faces facing `normal`."""
    me = obj.data
    co = np.array([me.vertices[lp.vertex_index].co for lp in me.loops])
    facing = np.array([np.dot(p.normal, normal) > 0.99 for p in me.polygons for _ in p.loop_indices])
    near = (np.linalg.norm(co - np.array(point), axis=1) < 1e-4) & facing
    assert near.any(), point
    return light(obj)[near].mean(axis=0)


def meshes(name_part=None):
    """Decoded meshes sent since the last clear: (header, colours (n, 4) or None, [(material index, tris)])."""
    out = []
    for h, p in zip(WORLD.imports, WORLD.payloads):
        if h.get("$type") != "importMeshRawData":
            continue
        n, at_ = h["vertexCount"], h["vertexCount"] * 24
        col = None
        if h["hasColors"]:
            col = np.frombuffer(p, "<f4", n * 4, at_).reshape(-1, 4)
            at_ += n * 16
        at_ += n * 8 * len(h["uvChannelDimensions"])
        subs = []
        for s in h["submeshes"]:
            subs.append(np.frombuffer(p, "<i4", s["triangleCount"] * 3, at_).reshape(-1, 3))
            at_ += s["triangleCount"] * 12
        out.append((h, col, subs))
    return out


class Layout:
    """Records what the panel draws."""
    def __init__(self):
        self.ops, self.props = [], []

    def __getattr__(self, name):
        def call(*args, **kw):
            if name == "operator":
                op = SimpleNamespace(idname=args[0], text=kw.get("text"))
                self.ops.append(op)
                return op
            if name == "prop":
                getattr(args[0], args[1])  # exists
                self.props.append(args[1])
            return self
        return call


def panel():
    lay = Layout()
    lightgroups.RESOBUILD_PT_light.draw(SimpleNamespace(layout=lay), bpy.context)
    return lay


def states():
    live = sorted(o.name for o in lightbake.live_lamps(scene))
    return lightgroups.state(group, lightgroups.members(scene, group), live)


def leftovers():
    return [d.name for c in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.worlds,
                             bpy.data.scenes, bpy.data.node_groups) for d in c if d.name.startswith("RB ")]


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene

# ------------------------------------------------------------------------------------------ a floor, a box, a lamp
# a finely meshed floor (0.4 m faces) with a box on it and a lamp above; the floor's left end is unlit and has
# the user's own vertex colours
bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=4)
floor = bpy.context.active_object
floor.name = "Floor"
tex = bpy.data.images.new("Planks", 4, 4)
tex.pixels.foreach_set(np.full(64, 0.8, np.float32))
floor.data.materials.append(material("Planks", (1, 1, 1), tex))
floor.data.materials.append(material("Sign", (1, 1, 1)))
floor.data.materials[1].reso_unlit = True
for p in floor.data.polygons:
    p.material_index = 1 if p.center.x < -1.5 else 0
user = floor.data.color_attributes.new("Col", "BYTE_COLOR", "CORNER")
user.data.foreach_set("color_srgb", np.tile([0.2, 0.4, 0.6, 1.0], len(floor.data.loops)).astype(np.float32))
floor.data.color_attributes.active_color = user
floor.data.color_attributes.render_color_index = floor.data.color_attributes.active_color_index
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.5))
box = bpy.context.active_object
box.name = "Box"
box.modifiers.new("Triangulate", "TRIANGULATE")  # light through a modifier that changes the topology
box.data.materials.append(material("Red", (0.8, 0.1, 0.1)))
box.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", "POINT"))
lamp.data.energy, lamp.data.shadow_soft_size = 200, 0.05
lamp.location = (0, 0, 3)
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy = 1000
blocker = bpy.data.objects.new("Roof_col", bpy.data.meshes.new("roof"))
blocker.data.from_pydata([(-3, -3, 2), (3, -3, 2), (3, 3, 2), (-3, 3, 2)], [], [(0, 1, 2, 3)])
for o in (lamp, sun, blocker):
    scene.collection.objects.link(o)

group = lightgroups.add_group(scene, [floor, box], "Props", layout="VERTEX", samples=8)
data_before = {k: len(getattr(bpy.data, k)) for k in ("objects", "meshes", "materials", "images", "worlds", "scenes")}
state_before = (scene.render.engine, scene.cycles.samples, sun.hide_render, blocker.hide_render, scene.world)
lay = panel()
check("the panel offers the layout, without map settings or lightmap UVs",
      "layout" in lay.props and not {"size", "split", "ao", "ao_distance"} & set(lay.props)
      and not any(o.idname == "resobuild.light_uv" for o in lay.ops), lay.props)
check("a new group isn't baked", states() == "NEW")
try:
    ops.light_uv()
    check("lightmap UVs are refused", False)
except RuntimeError as e:
    check("lightmap UVs are refused", "needs no lightmap UVs" in str(e))

# ------------------------------------------------------------------------------------------ the bake
check("the group bakes", ops.bake_light() == {"FINISHED"})
check("the scene is put back", state_before == (scene.render.engine, scene.cycles.samples, sun.hide_render,
                                                blocker.hide_render, scene.world))
check("nothing is left behind", not leftovers() and data_before == {
    k: len(getattr(bpy.data, k)) for k in data_before}, (leftovers(), data_before))
check("no lightmap UVs and no images", not any(convert.LIGHTMAP_UV in o.data.uv_layers for o in (floor, box))
      and not floor.reso_lightmap and not [i for i in bpy.data.images if i.name.startswith("RB ")])
ca = floor.data.color_attributes
check("the light is a linear corner colour", ca[ATTR].data_type == "FLOAT_COLOR" and ca[ATTR].domain == "CORNER")
check("the user's colours stay active", ca.active_color_name == "Col" and ca.default_color_name == "Col"
      and box.data.color_attributes.active_color_name == "", (ca.active_color_name, ca.default_color_name))
check("the group is baked", states() == "OK", states())
check("both share one bake", floor["rb_vlight_uid"] == box["rb_vlight_uid"])
under, out = at(floor, (0, 0, 0)), at(floor, (1.6, 1.6, 0))
check("a lit corner is brighter than a shadowed one", out.mean() > 0.05 and under.mean() < out.mean() * 0.2,
      (under, out))
d = np.linalg.norm([0.5, 0.5, 2.0])
direct = 200 / (4 * np.pi ** 2 * d * d) * (2.0 / d)  # the box's top corners: Blender's point lamp, without colour
top = at(box, (0.5, 0.5, 0.5))
check("brightness matches the lamp", direct * 0.8 < top.mean() < direct * 1.6, (top, direct))
check("the light has no colour (the red box)", np.ptp(top) < 0.2 * top.mean(), top)
check("the sun and the collider are left out", at(floor, (-1.6, 1.6, 0)).mean() > 0.02)

# ------------------------------------------------------------------------------------------ sync
WORLD.imports.clear()
WORLD.payloads.clear()
stats, notes = run()
vc = comps("PBS_VertexColorMetallic")
check("one vertex-lit material per lit material", len(vc) == 2 and not comps("PBS_MultiUV_Metallic"), len(vc))
check("no unknown members", not notes, notes)
planks = next(c["members"] for c in vc.values() if c["members"]["AlbedoTexture"]["targetId"])
check("the emission map is the albedo texture",
      planks["EmissiveMap"]["targetId"] == planks["AlbedoTexture"]["targetId"] and planks["EmissiveMap"]["targetId"])
check("emission reads the vertex colours, linear", planks["VertexColorTarget"]["value"] == "Emissive"
      and planks["VertexColorInterpolationSpace"]["value"] == "Linear"
      and planks["EmissiveColor"]["value"]["profile"] == "Linear" and planks["EmissiveColor"]["value"]["r"] == 1.0)
red = next(c["members"] for c in vc.values() if not c["members"]["AlbedoTexture"]["targetId"])
check("the emission colour is the tint, linear", abs(red["EmissiveColor"]["value"]["r"] - 0.8) < 1e-4
      and abs(red["EmissiveColor"]["value"]["g"] - 0.1) < 1e-4, red["EmissiveColor"])
check("unlit faces keep their material", len(comps("UnlitMaterial")) == 1)
check("only the texture is imported: no light maps", stats.get("textures imported") == 1, stats)
sent = meshes()
coloured = [h for h, _, _ in sent if h["hasColors"]]
check("the meshes carry colours, one UV channel", len(coloured) == 2 and all(
    h["uvChannelDimensions"] == [2] for h in coloured), [h["uvChannelDimensions"] for h, *_ in sent])
fh, fcol, fsubs = next(m for m in sent if len(m[2]) == 2)  # the floor: lit and unlit faces
lit_v, sign_v = np.unique(fsubs[0]), np.unique(fsubs[1])
check("lit faces get the light (above 1 kept)", abs(fcol[lit_v, :3].max() - light(floor)[
    [p.material_index == 0 for p in floor.data.polygons for _ in p.loop_indices]].max()) < 1e-3, fcol[lit_v].max())
check("unlit faces keep the user's colours", np.allclose(fcol[sign_v], [0.2, 0.4, 0.6, 1.0], atol=0.01), fcol[sign_v][:2])
renderers = [c for c in comps("MeshRenderer").values()]
used = {e["targetId"] for c in renderers for e in c["members"]["Materials"]["elements"]}
check("renderers use the vertex-lit materials", set(vc) <= used)
stats, _ = run()
check("a second sync sends nothing", not {"rebuilt", "meshes imported", "textures imported", "materials changed"} & set(stats),
      stats)

ids = set(comps("PBS_VertexColorMetallic"))
floor.reso_vlight_strength = 0.5
check("Strength is the same on the whole bake", box.reso_vlight_strength == 0.5)
stats, _ = run()
red = next(c["members"] for c in comps("PBS_VertexColorMetallic").values() if not c["members"]["AlbedoTexture"]["targetId"])
check("Strength updates the materials in place, without a bake", stats.get("materials changed") == 2
      and not stats.get("rebuilt") and not stats.get("meshes imported") and set(comps("PBS_VertexColorMetallic")) == ids
      and abs(red["EmissiveColor"]["value"]["r"] - 0.4) < 1e-4, stats)
box.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.1, 0.8, 0.1, 1)
stats, _ = run()
red = next(c["members"] for c in comps("PBS_VertexColorMetallic").values() if not c["members"]["AlbedoTexture"]["targetId"])
check("a material edit reaches the vertex-lit version", abs(red["EmissiveColor"]["value"]["g"] - 0.4) < 1e-4, red)

# ------------------------------------------------------------------------------------------ re-bake
uid = floor["rb_vlight_uid"]
lamp.data.energy = 20
check("the lamp change isn't a new layout", states() == "OK")
ops.bake_light()
check("a re-bake keeps ID and Strength", floor["rb_vlight_uid"] == uid and floor.reso_vlight_strength == 0.5)
check("a weaker lamp bakes darker", at(box, (0.5, 0.5, 0.5)).mean() < top.mean() * 0.2)
WORLD.imports.clear()
WORLD.payloads.clear()
stats, _ = run()
check("a re-bake updates the meshes, the materials stay", set(comps("PBS_VertexColorMetallic")) == ids
      and stats.get("meshes imported") == 2 and not stats.get("textures imported"), stats)
lamp.data.energy = 200

# ------------------------------------------------------------------------------------------ live lamps
lamp.data.reso_light_mode = "LIVE"
check("a live lamp asks for a new bake", states() == "LAMPS")
ops.bake_light()
check("a live lamp leaves only its bounce", at(box, (0.5, 0.5, 0.5)).mean() < top.mean() * 0.2
      and at(floor, (1.6, 1.6, 0)).mean() < out.mean() * 0.3, at(box, (0.5, 0.5, 0.5)))
check("and the group is baked again", states() == "OK")
stats, _ = run()
check("the lamp becomes a light", len(comps("Light")) == 1)
lamp.data.reso_light_mode = "AVATARS"
lamp.data.reso_light_range = 5  # it is 2 m above the box; the default 1 m wouldn't reach it
stats, notes = run()
spec = comps("PBS_VertexColorSpecular")
check("faces an avatar lamp would light twice get baked light only", len(spec) >= 1 and all(
    c["members"]["AlbedoColor"]["value"]["r"] == 0 and c["members"]["SpecularColor"]["value"]["a"] == 0
    and c["members"]["VertexColorTarget"]["value"] == "Emissive" for c in spec.values()) and not notes, (len(spec), notes))
lamp.data.reso_light_mode = "BAKED"
run()
check("and back", not comps("PBS_VertexColorSpecular"))

# ------------------------------------------------------------------------------------------ switching layouts
group.layout, group.size = "PACKED", "512"
check("another layout asks for a bake", states() == "CHANGED")
lay = panel()
check("the panel shows map settings again", {"size", "ao"} <= set(lay.props))
ops.bake_light()
check("a light map replaces the vertex light", floor.reso_lightmap and ATTR not in floor.data.color_attributes
      and "rb_vlight_uid" not in floor and floor.data.color_attributes.active_color_name == "Col")
run()
check("sync switches to the light map materials", comps("PBS_MultiUV_Metallic") and not comps("PBS_VertexColorMetallic"))
group.layout = "VERTEX"
check("and back asks for a bake", states() == "CHANGED")
ops.bake_light()
check("the vertex light replaces the light map", not floor.reso_lightmap and ATTR in floor.data.color_attributes
      and not [i for i in bpy.data.images if i.name.startswith("RB ")] and states() == "OK")
stats, _ = run()
check("sync switches back", comps("PBS_VertexColorMetallic") and not comps("PBS_MultiUV_Metallic"), stats)
check("the light map's textures are gone from the world", stats.get("materials changed", 0) >= 2
      and len(comps("StaticTexture2D")) == 1, len(comps("StaticTexture2D")))
check("nothing is left behind after switching", not leftovers(), leftovers())

floor.reso_lightmap_on = box.reso_lightmap_on = False
run()
check("switched off: plain materials", not comps("PBS_VertexColorMetallic") and len(comps("PBS_Metallic")) == 2)
floor.reso_lightmap_on = box.reso_lightmap_on = True

# ------------------------------------------------------------------------------------------ diagnostics
report = diag.analyze(scene.collection)
s = diag.summary(report, ["Floor", "Box"])
check("diagnostics count no baked light textures", s["kinds"]["Baked light"] == (0, 0)
      and s["kinds"]["Baked occlusion"] == (0, 0) and s["kinds"]["Textures"][0] == 1, s["kinds"])

# ------------------------------------------------------------------------------------------ texture glow
dark = bpy.data.images.new("dark", 4, 4)
dark.pixels.foreach_set(np.tile([0.05, 0.05, 0.05, 1.0], 16).astype(np.float32))
spots = bpy.data.images.new("spots", 4, 4)
spots.pixels.foreach_set(np.array([[1.0] * 4 if i % 2 else [0, 0, 0, 1.0] for i in range(16)], np.float32).ravel())
lamp_mat = material("Lamp", (1, 1, 1), dark)
p = lamp_mat.node_tree.nodes["Principled BSDF"]
em = lamp_mat.node_tree.nodes.new("ShaderNodeTexImage")
em.image = spots
lamp_mat.node_tree.links.new(em.outputs[0], p.inputs["Emission Color"])
p.inputs["Emission Strength"].default_value = 1.0
plain_glow = material("Plain glow", (0.5, 0.5, 0.5), dark)
plain_glow.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1.0
check("glow through its own texture is texture glow", vertexlight.texture_glow(lamp_mat))
check("uniform glow isn't", not vertexlight.texture_glow(plain_glow) and not vertexlight.texture_glow(None))
bpy.ops.mesh.primitive_cube_add(size=0.2, location=(5, 5, 0.1))
jar = bpy.context.active_object
jar.name = "Jar"
jar.data.materials.append(lamp_mat)
notes = []
vertexlight.bake(bpy.context, [jar], 4, log=notes.append)
check("texture glow is left out of vertex light", float(light(jar).max()) < 2.0, float(light(jar).max()))
check("and reported", any("Jar" in n and "Lamp" in n and "emission texture" in n for n in notes), notes)
bpy.data.objects.remove(jar)

# ------------------------------------------------------------------------------------------ big faces
bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -0.01))
wall = bpy.context.active_object
wall.name = "Wall"
notes = []
vertexlight.bake(bpy.context, [wall], 4, log=notes.append)
check("big faces are reported", any("Subdivide" in n and "Wall" in n for n in notes), notes)
check("finely meshed ones aren't", vertexlight.coarse_faces(floor, bpy.context.evaluated_depsgraph_get()) < 0.25)
notes.clear()
select = [floor]
for o in bpy.context.view_layer.objects:
    o.select_set(o in select)
ops.clear_light(selected=True)
check("Remove Baked Light removes it", ATTR not in floor.data.color_attributes and "rb_vlight_uid" not in floor
      and floor.data.color_attributes.active_color_name == "Col")

resobuild.unregister()
resobuild.register()
resobuild.unregister()
print("RESULT " + ("FAIL " + ", ".join(failures) if failures else "PASS"))
sys.exit(1 if failures else 0)
