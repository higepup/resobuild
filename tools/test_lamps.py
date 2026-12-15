"""Synced lamps and the texture layout of baked light, against the fake world (small CPU bakes).

  blender -b --factory-startup --python tools/test_lamps.py
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fakeworld import URL, WORLD, sync  # noqa: E402
import resobuild  # noqa: E402
from resobuild import lamps, lightbake, lightgroups  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def run(**kw):
    notes = []
    bpy.context.view_layer.update()
    return sync.sync(URL, log=notes.append, **kw), notes


def comps(short):
    return [c for c in WORLD.comps.values() if c["type"].split(".")[-1] == short]


def material(name, size=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    if size:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image, t.interpolation = bpy.data.images.new(name, *size), "Closest"
        t.image.pixels.foreach_set(np.ones(size[0] * size[1] * 4, np.float32))
        m.node_tree.links.new(t.outputs[0], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def mesh(name, quads, uvs, mat, loc=(0, 0, 0)):
    me = bpy.data.meshes.new(name)
    me.from_pydata([p for q in quads for p in q], [], [tuple(range(4 * i, 4 * i + 4)) for i in range(len(quads))])
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(uvs, np.float32).ravel())
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    o.location = loc
    bpy.context.scene.collection.objects.link(o)
    return o


def texels(objs, size):
    hits = np.zeros((size, size), np.int32)
    for o in objs:
        uv, _, _ = lightbake._triangles(o, lightbake.UV_NAME)
        idx = lightbake.lightlayout._texels((uv * size).tolist(), size, size)
        np.add.at(hits.ravel(), idx, 1)
    return hits


def aligned(o, size, tile):
    """Lightmap pixels lie exactly on texture pixels: the two UVs differ by whole pixels."""
    a = lightbake._read_uv(o.data.uv_layers[lightbake.UV_NAME]).astype(np.float64) * size
    b = lightbake._read_uv(o.data.uv_layers["UVMap"]).astype(np.float64) * tile
    d = a - b
    return np.abs(d - np.round(d)).max() < 2e-3


def value(obj, img, face):
    uv = lightbake._read_uv(obj.data.uv_layers[lightbake.UV_NAME])[list(obj.data.polygons[face].loop_indices)].mean(axis=0)
    px = lightbake._pixels(img)[int(uv[1] * img.size[1]), int(uv[0] * img.size[0]), :3]
    return float((np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4) * img["rb_light_peak"]).mean())


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene
Q = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
SQ = [(0, 0), (1, 0), (1, 1), (0, 1)]


def at(x):
    return [(a + x, b, c) for a, b, c in Q]


# ------------------------------------------------------------------------------------------ texture layout
one = mesh("One", [at(0)], [SQ], material("One", (32, 16)))
lightbake.make_uvs(bpy.context, [one], 1024, layout="TEXTURE")
check("a map is as small as it can be", lightbake.texture_size(one) == 64, lightbake.texture_size(one))
check("pixels line up with the texture", aligned(one, 64, (32, 16)))

half = [[(0, 0), (.5, 0), (.5, 1), (0, 1)], [(.5, 0), (1, 0), (1, 1), (.5, 1)]]
plain = mesh("Plain", [at(0), at(2)], half, material("Plain", (64, 64)))
lightbake.make_uvs(bpy.context, [plain], 1024, layout="TEXTURE")
check("free texture UVs are kept exactly", np.allclose(
    lightbake._read_uv(plain.data.uv_layers[lightbake.UV_NAME]), np.array(half).reshape(-1, 2), atol=1e-6))

shared = material("Shared", (64, 64))
stack = mesh("Stack", [at(0), at(2), at(4)], [SQ] * 3, shared)
tiled = mesh("Tiled", [at(0)], [[(-.25, 0), (2.5, 0), (2.5, 2), (-.25, 2)]], shared)
bpy.ops.mesh.primitive_plane_add()
fold = bpy.context.active_object
fold.data.materials.append(shared)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.subdivide(number_cuts=1)
bpy.ops.object.mode_set(mode="OBJECT")
uv = lightbake._read_uv(fold.data.uv_layers["UVMap"])  # mirrored over the middle: one island folded onto itself
uv[:, 0] = np.abs(uv[:, 0] - 0.5)
fold.data.uv_layers["UVMap"].data.foreach_set("uv", uv.ravel())
objs = [stack, tiled, fold]
notes = []
lightbake.make_uvs(bpy.context, objs, 1024, notes.append, layout="TEXTURE")
size = lightbake.texture_size(stack)
hits = texels(objs, size)
check("stacked, tiled and mirrored faces get their own pixels", hits.max() == 1 and
      abs(hits.sum() - (3 * 64 * 64 + 176 * 128 + 64 * 64)) < 400, (hits.max(), hits.sum()))
check("all of them line up", all(aligned(o, size, 64) for o in objs) and not notes, notes)
check("the layout is part of the set", lightbake.has_uvs(objs, "TEXTURE", 1024) and not lightbake.has_uvs(objs, "PACKED")
      and not lightbake.has_uvs(objs, "TEXTURE", size // 2))
notes = []
lightbake.make_uvs(bpy.context, objs, size // 2, notes.append, layout="TEXTURE")
check("too big: half the resolution, still aligned", any("1/2" in n for n in notes)
      and all(aligned(o, lightbake.texture_size(o), 32) for o in objs), notes)
check("and still no overlap", texels(objs, lightbake.texture_size(stack)).max() == 1)

for label, bad, word in (("palette UVs", mesh("Pal", [at(0)], [[(.5, .5)] * 4], shared), "palette"),
                         ("too many repeats", mesh("Many", [at(0)], [np.array(SQ) * 5000], shared), "repeat")):
    try:
        lightbake.make_uvs(bpy.context, [bad], 1024, layout="TEXTURE")
        check(f"{label} are refused", False)
    except ValueError as e:
        check(f"{label} are refused", word in str(e), e)
    bpy.data.objects.remove(bad)
for o in (one, plain, *objs):
    bpy.data.objects.remove(o)

# ------------------------------------------------------------------------------------------ lamps as lights
lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", "POINT"))
lamp.data.energy, lamp.data.color, lamp.location = 60, (1, .5, .25), (0, 0, 1)
scene.collection.objects.link(lamp)
stats, _ = run()
check("a lamp makes no light by default", not comps("Light"))
lamp.data.reso_light_mode = "LIVE"
stats, notes = run()
light = comps("Light")
check("Live makes a light", len(light) == 1 and not notes and stats.get("lights changed") == 1, (stats, notes))
check("its range is 1 m by default", light[0]["members"]["Range"]["value"] == 1, light[0]["members"]["Range"])
lamp.data.reso_light_range = 0  # automatic, from the lamp's power
stats, notes = run()
light = comps("Light")
m = light[0]["members"]
check("its colour is sRGB", abs(m["Color"]["value"]["g"] - 0.7354) < 1e-3 and m["Color"]["value"]["r"] == 1)
d, r = 2.0, m["Range"]["value"]
check("a surface 2 m away gets the same light", abs(
    m["Intensity"]["value"] ** 2.2 / (1 + 25 * d * d / r / r) - 60 / (4 * math.pi ** 2 * d * d)) < 1e-3)
slot = WORLD.slots[light[0]["slot"]]
x, y, z, w = (slot["rotation"][k] for k in "xyzw")
forward = (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
check("it shines down, like the lamp", np.allclose(forward, (0, -1, 0), atol=1e-6), forward)
check("a second sync changes nothing", not {"lights changed", "updated"} & set(run()[0]))
lamp.data.type = "SPOT"
bpy.context.view_layer.update()
lamp = bpy.data.objects["Lamp"]
lamp.data.spot_size, lamp.data.reso_light_shadows, lamp.data.reso_light_range = math.radians(60), True, 7
run()
m = comps("Light")[0]["members"]
check("edits replace the light", len(comps("Light")) == 1 and m["LightType"]["value"] == "Spot" and abs(
    m["SpotAngle"]["value"] - 60) < 1e-3 and m["ShadowType"]["value"] == "Soft" and m["Range"]["value"] == 7, m)
lamp.hide_render = True
run()
check("a hidden lamp's slot is off", not WORLD.slots[WORLD.slots[comps("Light")[0]["slot"]]["parent"]]["isActive"])
lamp.hide_render = False
lamp.data.type = "POINT"
lamp = bpy.data.objects["Lamp"]

# its range: in metres in the world, whatever the lamp's scale (Resonite multiplies Range by the slot's scale)
lamp.data.reso_light_range, lamp.scale = 3, (2, 2, 2)
bpy.context.view_layer.update()
run()
check("a scaled lamp's range is divided by its scale", abs(comps("Light")[0]["members"]["Range"]["value"] - 1.5) < 1e-4,
      comps("Light")[0]["members"]["Range"])
pts = lamps.range_lines(lamp)
dist = np.linalg.norm(pts - np.array(lamp.matrix_world.translation), axis=1)
check("a point lamp's range is drawn as a sphere of its range", len(pts) and np.allclose(dist, 3, atol=1e-4), dist.min())
lamp.data.type, lamp.data.spot_size, lamp.rotation_euler = "SPOT", math.radians(60), (0.4, 0.2, 0)
bpy.context.view_layer.update()
lamp = bpy.data.objects["Lamp"]
pts = lamps.range_lines(lamp)
rel = pts - np.array(lamp.matrix_world.translation)
dist = np.linalg.norm(rel, axis=1)
down = np.array(lamp.matrix_world.to_3x3().normalized() @ Vector((0, 0, -1)))
cosang = (rel[dist > 1e-6] @ down) / dist[dist > 1e-6]
check("a spot's range is drawn as a cone of its angle, no further than its range",
      dist.max() < 3 + 1e-4 and abs(dist.max() - 3) < 1e-4 and cosang.min() > math.cos(math.radians(30)) - 1e-4,
      (dist.max(), cosang.min()))
lamp.data.reso_light_mode = "BAKED"
check("a Baked Only lamp draws no range", not len(lamps.range_lines(lamp)))
lamp.data.reso_light_mode = "LIVE"
lamp.data.type, lamp.scale, lamp.rotation_euler = "POINT", (1, 1, 1), (0, 0, 0)
bpy.context.view_layer.update()
lamp = bpy.data.objects["Lamp"]
lamp.data.reso_light_range = 0

# ------------------------------------------------------------------------------------------ with baked light
# a house: a room with inner walls facing in and an outer shell facing out
bpy.ops.mesh.primitive_cube_add(size=4)
house = bpy.context.active_object
house.name = "House"
house.data.flip_normals()
inner = house.data.copy()
bpy.ops.mesh.primitive_cube_add(size=4.4)
shell = bpy.context.active_object
for o in (house, shell):
    o.select_set(True)
for o in (house, shell):  # one material inside and outside
    o.data.materials.append(material("Wall", (16, 16)) if o == house else house.data.materials[0])
bpy.context.view_layer.objects.active = house
bpy.ops.object.join()
top = next(p.index for p in house.data.polygons if p.normal.z < -0.9 and abs(p.center.z - 2) < 0.01)  # ceiling

lamp.data.energy = 15
lamp.data.reso_light_mode = "AVATARS"
lightbake.AO_MIN = 4  # small maps here: let occlusion halve them too
full = lightbake.bake(bpy.context, [house], 256, 64, layout="TEXTURE")
check("occlusion at half the size", house.reso_lightmap_ao.size[0] * 2 == full.size[0],
      (house.reso_lightmap_ao.size[0], full.size[0]))
check("the texture layout bakes", full.size[0] == lightbake.texture_size(house) and value(house, full, top) > 0.12,
      (full.size[0], value(house, full, top)))
bright = value(house, full, top)
run()
kinds = {c["type"].split(".")[-1]: c["members"] for c in WORLD.comps.values() if "MultiUV" in c["type"]}
check("inside shows only the bake, outside still reacts", set(kinds) == {"PBS_MultiUV_Specular", "PBS_MultiUV_Metallic"}, kinds)
heads = [h["submeshes"] for h in WORLD.imports if "submeshes" in h][-1]
check("split by which way faces point", [s["triangleCount"] for s in heads] == [12, 12], heads)
check("baked only: black albedo and specular", all(
    kinds["PBS_MultiUV_Specular"][k]["value"][c] == 0 for k in ("AlbedoColor", "SpecularColor") for c in "rgb"))
check("the light for avatars is there", len(comps("Light")) == 1)
stats, _ = run()
check("nothing to do the second time", not {"rebuilt", "materials changed", "lights changed"} & set(stats), stats)
inside = house.material_slots[0].material
inside.reso_light_react = "REACT"
run()
check("the material can overrule it", not comps("PBS_MultiUV_Specular") and len(comps("PBS_MultiUV_Metallic")) == 1)
used = {e["targetId"] for c in comps("MeshRenderer") for e in c["members"]["Materials"]["elements"]}
check("renderers follow the replaced material", all(u in WORLD.comps for u in used) and len(used) == 1)
inside.reso_light_react = "BAKED"
run()
check("or show baked light everywhere", len(comps("PBS_MultiUV_Specular")) == 1 and not comps("PBS_MultiUV_Metallic"))
inside.reso_light_react = "AUTO"
run()
lamp.location.z = 3
stats, _ = run()
check("moving the lamp moves the split", stats.get("meshes imported") == 1, stats)
lamp.location.z = 1
lamp.data.reso_light_mode = "BAKED"
run()
check("back to Baked Only: no light, normal materials", not comps("Light") and not comps("PBS_MultiUV_Specular"))

glow = material("Glow")
glow.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (1, 1, 1, 1)
glow.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1e-3
bulb = mesh("Bulb", [at(0)], [SQ], glow)
lamp.data.reso_light_mode = "LIVE"
part = lightbake.bake(bpy.context, [house], 256, 64, layout="TEXTURE")
# a pixel there covers 1 x 1 m next to the spot 1 m above the lamp: the average of cos / d2 over it
g = (np.arange(100) + 0.5) / 100
direct = 15 * (1 + .5 + .25) / 3 / (4 * math.pi ** 2) * float(np.mean(1 / (1 + g[:, None] ** 2 + g ** 2) ** 1.5))
check("Live leaves out the direct light and keeps the bounce", abs(bright - value(house, part, top) - direct) < direct * 0.2
      and value(house, part, top) > 0.025, (bright, value(house, part, top), direct))
check("the scene is put back", not lamp.hide_render and not house.hide_render and abs(
    glow.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value - 1e-3) < 1e-9)
check("the bake remembers its live lamps", list(part["rb_light_live"]) == ["Lamp"])
run()
check("with a live lamp the inside reacts to it", not comps("PBS_MultiUV_Specular"))

lightgroups.add_group(scene, [house], layout="TEXTURE", size="512", samples=4)
check("the operators use the layout", bpy.ops.resobuild.light_uv() == {"FINISHED"}
      and lightbake.texture_size(house) > 0 and bpy.ops.resobuild.bake_light() == {"FINISHED"})

# ------------------------------------------------------------------------------------------ one map per material
lamp.data.reso_light_mode = "BAKED"
lamp.data.energy = 15
bulb.hide_render = True
a, b_, glass = material("A", (32, 32)), material("B", (16, 16)), material("Glass", (16, 16))
glass.reso_alpha = True
two = mesh("Two", [at(0), at(2), at(4), at(6)], [SQ] * 4, a, (0, 0, -1))
two.data.materials.append(b_)
two.data.materials.append(glass)
for k, m_ in enumerate((0, 1, 1, 2)):
    two.data.polygons[k].material_index = m_
also = mesh("Also", [at(0)], [SQ], b_, (0, 2, -1))
pair = [two, also]
group = lightgroups.add_group(scene, pair, size="1024", split=True)
check("a new group starts with the current one's settings", (group.layout, group.samples) == ("TEXTURE", 4))
check("the operator bakes a map per material", bpy.ops.resobuild.bake_light() == {"FINISHED"})
maps = {i.material.name: i for i in two.reso_lightmaps}
check("only materials that show baked light get one", set(maps) == {"A", "B"}, maps)
check("a map has its texture's size, or more with copies", maps["A"].light.size[0] == 32 and maps["B"].light.size[0] == 32,
      [tuple(i.light.size) for i in maps.values()])
uv2 = lightbake._read_uv(two.data.uv_layers[lightbake.UV_NAME])
check("without copies its layout is the texture's", np.allclose(uv2[:4], SQ, atol=1e-6), uv2[:4])
check("objects share the map of a shared material", also.reso_lightmaps[0].light == maps["B"].light)
check("the maps are lit", all(lightbake._pixels(i.light)[..., :3].max() > 0.2 for i in maps.values()))
check("each occlusion map has half its light map's size", all(i.ao.size[0] * 2 == i.light.size[0] for i in maps.values()),
      [(i.light.size[0], i.ao.size[0]) for i in maps.values()])
stats, notes = run()
def emissive():
    return {WORLD.slots[c["slot"]]["name"]: c["members"] for c in comps("PBS_MultiUV_Metallic")}
got = {k: v for k, v in emissive().items() if k in ("A (baked light)", "B (baked light)")}
check("each material is sent with its own map", len(got) == 2 and len({v["EmissiveMap"]["targetId"] for v in got.values()}) == 2
      and all(v["EmissionMapUV"]["value"] == 1 for v in got.values()) and not notes, (got, notes))
check("glass stays a normal material", len([c for c in comps("PBS_Metallic") if WORLD.slots[c["slot"]]["name"] == "Glass"]) == 1)
check("nothing to do the second time", not {"rebuilt", "materials changed"} & set(run()[0]))
two.reso_lightmap.reso_light_strength = 0.5
check("Strength is one for the whole bake", maps["B"].light.reso_light_strength == 0.5)
run()
gain = {v["EmissiveColor"]["value"]["r"] for k, v in emissive().items() if k in got}
check("and reaches every material", len(gain) == 1)
before = set(WORLD.comps)
uid = two.reso_lightmap["rb_light_uid"]
bpy.ops.resobuild.bake_light()
run()
check("a re-bake keeps UVs, ID and Strength", np.array_equal(uv2, lightbake._read_uv(two.data.uv_layers[lightbake.UV_NAME]))
      and two.reso_lightmap["rb_light_uid"] == uid and two.reso_lightmap.reso_light_strength == 0.5)
check("old maps don't pile up", len([i for i in bpy.data.images if i.get("rb_light_uid") == uid]) == 4,
      [i.name for i in bpy.data.images])
run()
def sent():
    urls = {}
    for k, v in emissive().items():
        urls[k] = v["EmissiveMap"]["targetId"]
    return urls
old_maps, paint = sent(), two.reso_lightmaps[0].light
check("a fresh bake isn't seen as painted", not paint.is_dirty)
paint.pixels[0:4] = (1, 0, 0, 1)
run()
new_maps = sent()
check("painting on a map sends that map", new_maps["A (baked light)"] != old_maps["A (baked light)"]
      and new_maps["B (baked light)"] == old_maps["B (baked light)"])
paint.pack()
run()
check("also once it is saved in the .blend", sent()["B (baked light)"] == old_maps["B (baked light)"]
      and lightbake._pixels(paint)[0, 0, 0] == 1 and sent()["A (baked light)"] != old_maps["A (baked light)"])
two.data.polygons[1].material_index = 0
check("giving faces another material asks for new UVs", not lightbake.has_uvs(pair, "MATERIAL", 1024))
two.data.polygons[1].material_index = 1
late = material("Late", (16, 16))
two.material_slots[0].material = late
run()
check("a material added later has no baked light yet", "Late (baked light)" not in emissive()
      and any(WORLD.slots[c["slot"]]["name"] == "Late" for c in comps("PBS_Metallic")))
two.material_slots[0].material = a
group.split = False
bpy.ops.resobuild.bake_light()
check("switching it off goes back to one map", not len(two.reso_lightmaps) and two.reso_lightmap == also.reso_lightmap)
run()
check("and both materials use it", len({v["EmissiveMap"]["targetId"] for k, v in emissive().items() if k in got}) == 1)

# resolution given up for a small map comes back when a larger one is allowed
lightbake.make_uvs(bpy.context, pair, 64, layout="TEXTURE")
check("raising Largest Map makes new UVs only if it helps", lightbake.has_uvs(pair, "TEXTURE", 64)
      and lightbake.has_uvs(pair, "TEXTURE", 1024))
lightbake.make_uvs(bpy.context, pair, 32, layout="MATERIAL")
lightbake.make_uvs(bpy.context, pair, 16, layout="MATERIAL")
check("reduced maps ask for new UVs", lightbake.has_uvs(pair, "MATERIAL", 16) and not lightbake.has_uvs(pair, "MATERIAL", 1024))

resobuild.unregister()
resobuild.register()
resobuild.unregister()
print("FAILED: " + ", ".join(failures) if failures else "all ok")
sys.exit(1 if failures else 0)
