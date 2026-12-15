"""Baked lighting test: lightmap UVs, the bake itself (small, on the CPU) and sync against the fake world.

  blender -b --factory-startup --python tools/test_lightbake.py
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fakeworld import URL, WORLD, sync  # noqa: E402
import resobuild  # noqa: E402
from resobuild import convert, lightbake, lightgroups  # noqa: E402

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
    return [(i, c) for i, c in WORLD.comps.items() if c["type"].endswith(short)]


def material(name, color, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    if image:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image, t.interpolation = image, "Closest"
        m.node_tree.links.new(t.outputs[0], p.inputs["Base Color"])
    return m


def select(*objs):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[0]


def overlap(objs, res=512):
    """Share of covered texels that more than one triangle covers, over all objects."""
    hits = np.zeros((res, res), np.int32)
    for o in objs:
        me = o.data
        me.calc_loop_triangles()
        uv = lightbake._read_uv(me.uv_layers[lightbake.UV_NAME]) * res
        for t in me.loop_triangles:
            a, b, c = uv[list(t.loops)].astype(np.float64)
            d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            lo = np.floor(np.min((a, b, c), axis=0)).astype(int).clip(0, res)
            hi = np.ceil(np.max((a, b, c), axis=0)).astype(int).clip(0, res)
            if abs(d) < 1e-9 or (hi <= lo).any():
                continue
            x, y = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5)
            u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d
            v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d
            hits[lo[1]:hi[1], lo[0]:hi[0]] += (u > 1e-6) & (v > 1e-6) & (u + v < 1 - 1e-6)
    return (hits > 1).sum() / max((hits > 0).sum(), 1), (hits > 0).mean()


def texel(obj, img, face, value=True):
    """Average linear emission (image x peak) at a face's centre in the lightmap."""
    me = obj.data
    uv = lightbake._read_uv(me.uv_layers[lightbake.UV_NAME])[list(me.polygons[face].loop_indices)].mean(axis=0)
    w, h = img.size
    px = lightbake._pixels(img)[int(uv[1] * h), int(uv[0] * w), :3]
    lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
    return lin * (img["rb_light_peak"] if value else 1)


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene

# ------------------------------------------------------------------------------------------ the image helpers
a = np.zeros((8, 8, 3), np.float32)
m = np.zeros((8, 8), bool)
a[2, 2], m[2, 2] = (1, 2, 3), True
check("gaps take the colour of the islands", np.allclose(lightbake.fill_gaps(a, m), (1, 2, 3)))
ramp = np.repeat(np.arange(4, dtype=np.float32)[None, :, None], 4, 0).repeat(3, 2)
up = lightbake.upscale2(ramp)
check("upscale is bilinear at texel centres", up.shape == (8, 8, 3) and np.allclose(
    up[0, :, 0], [0, .25, .75, 1.25, 1.75, 2.25, 2.75, 3]), up[0, :, 0])

# ------------------------------------------------------------------------------------------ a closed room
# a room seen from inside (normals inwards), a red and a white box in it, a lamp, and a sun outside
bpy.ops.mesh.primitive_cube_add(size=4)
room = bpy.context.active_object
room.name = "Room"
room.data.flip_normals()
checker = bpy.data.images.new("half", 2, 2)
checker.pixels.foreach_set(np.array([1, 1, 1, 1] * 4, np.float32))
room.data.materials.append(material("Wall", (1, 1, 1), checker))
bpy.ops.mesh.primitive_cube_add(size=0.8, location=(1, 0, -1.2))
red = bpy.context.active_object
red.name = "Red"
red.data.materials.append(material("Red", (0.8, 0, 0)))
red.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
twin = bpy.data.objects.new("Twin", red.data)
twin.location = (-1, 0, -1.2)
scene.collection.objects.link(twin)
lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", "POINT"))
lamp.data.energy = 15
lamp.location = (0, 0, 1)
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy = 1000
for o in (lamp, sun):
    scene.collection.objects.link(o)
blocker_mesh = bpy.data.meshes.new("b")
blocker_mesh.from_pydata([(-1.9, -1.9, 0), (1.9, -1.9, 0), (1.9, 1.9, 0), (-1.9, 1.9, 0)], [], [(0, 1, 2, 3)])
blocker = bpy.data.objects.new("Blocker_col", blocker_mesh)
scene.collection.objects.link(blocker)

objs = [room, red, twin]
base_before = lightbake._read_uv(room.data.uv_layers["UVMap"]).copy()
notes = []
density = lightbake.make_uvs(bpy.context, objs, 256, notes.append)
ov, cov = overlap(objs)
check("lightmap UVs don't overlap across objects", ov == 0, ov)
check("lightmap UVs use the space", cov > 0.4, cov)
check("density is reported", 10 < density < 60, density)
check("a shared mesh is split", red.data != twin.data and any("its own copy" in n for n in notes), notes)
check("texture UVs are untouched", np.array_equal(base_before, lightbake._read_uv(room.data.uv_layers["UVMap"])))
check("texture UVs stay active", room.data.uv_layers.active.name == "UVMap" and
      room.data.uv_layers["UVMap"].active_render)
check("the set is recognised", lightbake.has_uvs(objs) and not lightbake.has_uvs(objs[:2]))
check("nothing is left behind", not [o for o in bpy.data.objects if o.name.startswith("RB ")] and
      bpy.context.mode == "OBJECT")

# 8 UV maps: an empty one is reused; all in use: an error
me = bpy.data.meshes.new("eight")
me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0)], [], [(0, 1, 2)])
for k in range(8):
    me.uv_layers.new(name=f"U{k}", do_init=False).data.foreach_set("uv", [0, 0, 1, 0, 1, 1] if k != 5 else [0, 1] * 3)
me.uv_layers.active_index = 0
layer, reused = lightbake._uv_layer(me)
check("an empty UV map is reused when all 8 are taken", reused == "U5" and len(me.uv_layers) == 8)
me.uv_layers[lightbake.UV_NAME].name = "U5"
me.uv_layers["U5"].data.foreach_set("uv", [0, 0, 1, 0, 1, 1])
try:
    lightbake._uv_layer(me)
    check("8 used UV maps are refused", False)
except ValueError as e:
    check("8 used UV maps are refused", "remove one" in str(e))

# ------------------------------------------------------------------------------------------ sync without a bake
stats, _ = run()
plain = [c for _, c in comps("PBS_MultiUV_Metallic")]
check("UVs alone change nothing in Resonite", not plain)
hdr = [h["uvChannelDimensions"] for h in WORLD.imports if "uvChannelDimensions" in h]

# ------------------------------------------------------------------------------------------ the bake
select(*objs)
state = (scene.render.engine, scene.cycles.samples, sun.hide_render, blocker.hide_render, room.hide_render, scene.world)
uvs = lightbake._read_uv(room.data.uv_layers[lightbake.UV_NAME]).copy()
img = lightbake.bake(bpy.context, objs, 256, 32, log=notes.append)
check("the scene is put back", state == (scene.render.engine, scene.cycles.samples, sun.hide_render,
                                         blocker.hide_render, room.hide_render, scene.world))
check("temporary data is gone", not [d for c in (bpy.data.objects, bpy.data.materials, bpy.data.scenes, bpy.data.images)
                                     for d in c if d.name.startswith(("RB bake", "RB denoise", "RB unwrap"))])
check("selection is kept", set(bpy.context.selected_objects) == set(objs))
check("existing lightmap UVs are kept", np.array_equal(uvs, lightbake._read_uv(room.data.uv_layers[lightbake.UV_NAME])))
check("every object has the map", all(o.reso_lightmap == img and o.reso_lightmap_ao for o in objs))
check("occlusion has half the light map's size", tuple(room.reso_lightmap_ao.size) == (128, 128)
      and lightbake.occlusion_size(256) == 128 and lightbake.occlusion_size(64) == 64 and lightbake.occlusion_size(8) == 8,
      tuple(room.reso_lightmap_ao.size))
face = {round(p.normal.z): p.index for p in room.data.polygons}
floor, ceiling = texel(room, img, face[1]), texel(room, img, face[-1])
check("the lamp lights the room, sun and colliders don't", 0.03 < floor.mean() < 1 and ceiling.mean() > floor.mean(),
      (floor, ceiling))
# lamp 1 m below the ceiling: radiance = 15 W / (4 pi^2 d^2) x albedo, plus bounces
direct = 15 / (4 * np.pi ** 2)
check("brightness matches the lamp", direct * 0.9 < ceiling.mean() < direct * 3, (ceiling, direct))
top = next(p.index for p in red.data.polygons if p.normal.z > 0.9)
t = texel(red, img, top)
check("the bake holds the texture colour, metallic or not", t[0] > 0.01 and t[1] < t[0] * 0.05, t)

# ------------------------------------------------------------------------------------------ sync with baked light
WORLD.imports.clear()
stats, notes = run()
mats = [c for _, c in comps("PBS_MultiUV_Metallic")]
check("one baked material per material", len(mats) == 2, len(mats))
check("no unknown members", not notes, notes)
w = mats[0]["members"]
check("emission and occlusion read the second UV channel",
      (w["AlbedoUV"]["value"], w["EmissionMapUV"]["value"], w["OcclusionMapUV"]["value"]) == (0, 1, 1))
check("emission colour restores the peak", abs(w["EmissiveColor"]["value"]["r"] - img["rb_light_peak"]) < 1e-5
      and w["EmissiveColor"]["value"]["profile"] == "Linear")
check("emission and occlusion maps are set", all(w[k]["targetId"] in WORLD.comps for k in ("EmissiveMap", "OcclusionMap")))
heads = str(WORLD.imports)
check("meshes have two UV channels", heads.count("'uvChannelDimensions': [2, 2]") == 3, heads[:300])
used = {e["targetId"] for _, c in comps("MeshRenderer") for e in c["members"]["Materials"]["elements"]}
ids = {i for i, _ in comps("PBS_MultiUV_Metallic")}
check("renderers use the baked materials", ids <= used)


def maps():
    """(tag, StaticTexture2D members, its Texture2DAssetMetadata or None) of the baked maps, by member."""
    out = {}
    for _, c in comps("PBS_MultiUV_Metallic"):
        for k in ("EmissiveMap", "OcclusionMap"):
            tid = c["members"][k]["targetId"]
            if tid:
                slot = WORLD.slots[WORLD.comps[tid]["slot"]]
                meta = [WORLD.comps[x] for x in slot["components"] if WORLD.comps[x]["type"].endswith("Texture2DAssetMetadata")]
                out.setdefault(k, {})[slot["tag"]] = (WORLD.comps[tid]["members"], meta[0] if meta else None)
    return out


small = maps()
check("maps up to 256 go uncompressed with DirectLoad, without a format or a watcher", all(
    m["Uncompressed"]["value"] and m["DirectLoad"]["value"] and "PreferredFormat" not in m and meta is None
    and tag.endswith((":PC", ":BC")) for v in small.values() for tag, (m, meta) in v.items()), small)



def filters():
    """Filter modes of every texture on the baked materials, by member."""
    out = {}
    for _, c in comps("PBS_MultiUV_Metallic"):
        for k in ("AlbedoTexture", "EmissiveMap", "OcclusionMap"):
            if c["members"][k]["targetId"]:
                t = WORLD.comps[c["members"][k]["targetId"]]["members"]
                out.setdefault(k, set()).add(t["FilterMode"]["value"])
    return out


wall = room.data.materials[0].node_tree.nodes["Image Texture"]
check("baked maps are point filtered like the texture", filters()["EmissiveMap"] >= {"Point"}
      and filters()["OcclusionMap"] >= {"Point"} and filters()["AlbedoTexture"] == {"Point"}, filters())
wall.interpolation = "Linear"
stats, _ = run()
check("and bilinear when it is smooth", all(v == {"Bilinear"} for v in filters().values())
      and not stats.get("rebuilt"), (filters(), stats))
wall.interpolation = "Closest"
run()
ids = {i for i, _ in comps("PBS_MultiUV_Metallic")}
check("a textureless material follows the others on its object", lightbake.point_filter(None, room)
      and not lightbake.point_filter(None, red))

stats, _ = run()
check("a second sync sends nothing", not {"rebuilt", "meshes imported", "textures imported", "materials changed"} & set(stats),
      stats)
img.reso_light_strength = 0.5
stats, _ = run()
check("Strength updates the materials in place", stats.get("materials changed") == 2 and not stats.get("rebuilt")
      and {i for i, _ in comps("PBS_MultiUV_Metallic")} == ids, stats)
red.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0, 0.8, 0, 1)
stats, _ = run()
check("a material edit reaches the baked version", any(
    c["members"]["AlbedoColor"]["value"]["g"] > 0.8 and c["members"]["AlbedoColor"]["value"]["r"] < 0.1
    for _, c in comps("PBS_MultiUV_Metallic")), stats)

lamp.data.energy = 1.2
img2 = lightbake.bake(bpy.context, objs, 256, 32, ao=False)
check("a re-bake keeps ID and Strength", img2.reso_light_strength == 0.5
      and img2["rb_light_uid"] == room.reso_lightmap["rb_light_uid"])
check("the old images are gone", len([i for i in bpy.data.images if i.name.startswith("RB ")]) == 1)
check("a weaker lamp bakes darker", texel(room, img2, face[-1]).mean() < ceiling.mean() * 0.2)
stats, _ = run()
check("a re-bake updates the materials, no mesh", {i for i, _ in comps("PBS_MultiUV_Metallic")} == ids
      and not stats.get("meshes imported"), stats)

# saved with the .blend: the PNG is written again when the temp folder was cleaned
path = lightbake.image_file(img2)
data = open(path, "rb").read()
os.remove(path)
check("the map survives a cleaned temp folder", open(lightbake.image_file(img2), "rb").read() == data)

red.data.materials[0].reso_unlit = True
run()
check("an unlit material has no baked version", len(comps("PBS_MultiUV_Metallic")) == 1 and len(comps("UnlitMaterial")) == 1)
room.reso_chunk = 2.0
room.reso_lod = 1
WORLD.imports.clear()
run()
check("chunks and LODs keep the lightmap channel", "[2]" not in str(
    [h for h in WORLD.imports if "uvChannelDimensions" in h]) and "[2, 2]" in str(WORLD.imports))
room.reso_chunk = 0

room.reso_lightmap_on = False
red.reso_lightmap_on = twin.reso_lightmap_on = False
run()
check("switched off: plain materials again", not comps("PBS_MultiUV_Metallic"))

# a new subset gets its own UVs and map; operators and panel
lightgroups.add_group(scene, [red], size="512", samples=8)
check("the operator bakes a subset", bpy.ops.resobuild.bake_light() == {"FINISHED"} and red.reso_lightmap
      and red.reso_lightmap != room.reso_lightmap and room.reso_lightmap == img2)
check("the UV operator drops a bake that no longer fits", bpy.ops.resobuild.light_uv() == {"FINISHED"}
      and red.reso_lightmap is None)

# a glowing material lights the room by itself
lamp.hide_render = True
g = material("Glow", (1, 1, 1))
g.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (0, 0, 1, 1)
g.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 3
twin.material_slots[0].link = "OBJECT"
twin.material_slots[0].material = g
img3 = lightbake.bake(bpy.context, [room, twin], 256, 32)
c = texel(room, img3, face[-1])
t = texel(twin, img3, top)
check("a glowing material lights others and glows itself", c[2] > 0.01 and c[0] < c[2] * 0.2 and 0.95 < t[2] <= 1.01, (c, t))

# ------------------------------------------------------------------------------------------ larger maps: formats
WORLD.imports.clear()
sync.RAW_MAPS = 1024  # as sync sent maps up to 1024 before
img4 = lightbake.bake(bpy.context, [room, twin], 1024, 4)
check("a 1024 map has occlusion at 512", tuple(img4.size) == (1024, 1024)
      and tuple(room.reso_lightmap_ao.size) == (512, 512), (tuple(img4.size), tuple(room.reso_lightmap_ao.size)))
run()
old = {t for v in maps().values() for t in v}
check("(as sent before: uncompressed)", len(old) == 4 and all(t.endswith("C") for t in old), old)
sync.RAW_MAPS = 256
stats, notes = run()
got = maps()
light, occl = got["EmissiveMap"], got["OcclusionMap"]
check("the format is in the tag, so a world from before gets the maps again", not old & (set(light) | set(occl))
      and stats.get("textures imported") == 4 and not stats.get("textures fixed") and not notes, (stats, notes))
check("light maps: BC7, DirectLoad off", all(
    m["PreferredFormat"]["value"] == "BC7_LZMA" and m["PreferredFormat"]["$type"] == "enum?" and not m["Uncompressed"]["value"]
    and not m["DirectLoad"]["value"] and t.endswith(("PZ7", "B7")) for t, (m, _) in light.items()), light)
check("Closest and Linear materials each get theirs", sorted(t.split(":")[-1] for t in light) == ["B7", "PZ7"], list(light))
check("occlusion: compressed, Resonite picks the format", all(
    "PreferredFormat" not in m and not m["Uncompressed"]["value"] and not m["DirectLoad"]["value"]
    and t.endswith((":PZ", ":B")) for t, (m, _) in occl.items()), occl)
check("every converted map has a Texture2DAssetMetadata pointing at it", all(
    meta is not None and WORLD.comps[meta["members"]["Texture"]["targetId"]]["members"] is m
    for v in got.values() for m, meta in v.values()))
stats, _ = run()
check("a resync changes nothing and keeps DirectLoad off", not {"textures imported", "textures fixed", "textures retried",
                                                                "materials changed"} & set(stats)
      and not any(m["DirectLoad"]["value"] for v in maps().values() for m, _ in v.values()), stats)

# a converted map that doesn't load is imported again, as other bytes, after a while
tag, (members, meta) = next((t, v) for t, v in light.items() if t.endswith("PZ7"))
url, fhash = members["URL"]["value"], tag.split(":")[2]
WORLD.failing.add(url.rsplit("/", 1)[-1])
check("(the fake world's URL is the file's content)", url.endswith(fhash))
sync.RETRY_AFTER = 1000
stats, _ = run()
key = (URL, tag)
check("not loaded yet: noted, not imported again", not stats.get("textures retried") and key in sync._unloaded, stats)
sync._unloaded[key][0] -= 1001
WORLD.imports.clear()
stats, notes = run()
copy = WORLD.imports[-1]["filePath"] if WORLD.imports else ""
check("after a while it is imported again", stats.get("textures retried") == 1 and len(WORLD.imports) == 1
      and any("importing it again" in n for n in notes), (stats, notes))
check("as a file with other bytes", copy and open(copy, "rb").read() != open(lightbake.image_file(room.reso_lightmap), "rb").read())
again = bpy.data.images.load(copy)
check("that shows the same pixels", np.array_equal(lightbake._pixels(again), lightbake._pixels(room.reso_lightmap)))
bpy.data.images.remove(again)
now = maps()["EmissiveMap"]
check("same texture slot and tag, new URL", tag in now and now[tag][0]["URL"]["value"] != url
      and now[tag][0] is members)
stats, _ = run()
check("once it loads, nothing more", not stats.get("textures retried") and key not in sync._unloaded, stats)
tries = 0
for k in range(5):  # it keeps failing
    WORLD.failing.add(members["URL"]["value"].rsplit("/", 1)[-1])
    tries += run()[0].get("textures retried", 0)
    sync._unloaded[key][0] -= 1e6
check("at most twice per session", tries == sync.RETRIES == sync._unloaded[key][1] == 2, (tries, sync._unloaded.get(key)))
WORLD.failing.clear()
sync.RETRY_AFTER = 120.0

# large light maps: BC1, half of BC7 (the test's maps are 1024, so the threshold comes down to them)
sync.BC7_BELOW = 1024
stats, _ = run()
big = maps()["EmissiveMap"]
check("light maps from sync.BC7_BELOW up: no format asked, so BC1; DirectLoad off", big and all(
    "PreferredFormat" not in m and not m["Uncompressed"]["value"] and not m["DirectLoad"]["value"]
    and t.endswith((":PZ", ":B")) for t, (m, _) in big.items()) and stats.get("textures imported") == len(big), (stats, big))
sync.BC7_BELOW = 2048

resobuild.unregister()
resobuild.register()
resobuild.unregister()
print("FAILED: " + ", ".join(failures) if failures else "all ok")
sys.exit(1 if failures else 0)
