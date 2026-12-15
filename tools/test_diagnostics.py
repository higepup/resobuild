"""Diagnostics: the dry run's numbers against what the fake world gets from a real sync.

  blender -b --factory-startup --python tools/test_diagnostics.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fakeworld import URL, WORLD, sync  # noqa: E402
import resobuild  # noqa: E402
from resobuild import convert, diagnostics as diag, lightbake, lightgroups, vertexlight  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def material(name, size, point=True, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree.nodes.new("ShaderNodeTexImage")
    t.image = image or bpy.data.images.new(name, *size, alpha=True)
    if image is None:
        t.image.pixels.foreach_set(np.random.default_rng(len(name)).random(size[0] * size[1] * 4, np.float32))
    t.interpolation = "Closest" if point else "Linear"
    m.node_tree.links.new(t.outputs[0], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def cube(name, mat, x):
    bpy.ops.mesh.primitive_cube_add(location=(x, 0, 0))
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    return o


def comps(short):
    return [c for c in WORLD.comps.values() if c["type"].split(".")[-1] == short]


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene

# ------------------------------------------------------------------------------------------ file headers
folder = tempfile.mkdtemp()
img = bpy.data.images.new("h", 24, 10)
for fmt, mode, want in (("PNG", "RGBA", True), ("PNG", "RGB", False), ("JPEG", "RGB", False)):
    path = os.path.join(folder, f"{fmt}{mode}")
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = fmt, mode
    img.save_render(path, scene=scene)
    check(f"{fmt} {mode} header", diag.image_info(path) == (24, 10, want), diag.image_info(path))

# ------------------------------------------------------------------------------------------ plain scene
sharp, smooth = material("Sharp", (64, 64)), material("Smooth", (128, 64), point=False)
a, b, c = cube("A", sharp, 0), cube("B", sharp, 4), cube("C", smooth, 8)
wall = cube("Wall_col", sharp, 12)
a.reso_collider = "box"
lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", "POINT"))
lamp.data.reso_light_mode, lamp.data.reso_light_shadows, lamp.location = "LIVE", True, (0, 0, 3)
scene.collection.objects.link(lamp)
bpy.context.view_layer.update()
r = diag.analyze(scene.collection)
s = diag.summary(r)
check("a dry run sends nothing", len(WORLD.slots) == 1 and not WORLD.imports)
check("shared textures count once", s["textures"][0] == 2, s)
tex = {t.name: t for t in r.textures.values()}
check("uncompressed: 4 bytes per pixel and mipmaps", tex["Sharp"].vram == int(64 * 64 * 4 * 4 / 3), tex["Sharp"])
check("compressed with alpha: 1 byte", tex["Smooth"].vram == int(128 * 64 * 4 / 3), tex["Smooth"])
check("formats as Resonite picks them", (tex["Sharp"].format, tex["Smooth"].format) == ("RGBA32", "BC3"))
check("triangles, draw calls, lights, colliders", (s["triangles"], s["draws"], s["lights"], s["shadow_lights"],
                                                 s["colliders"]) == (36, 3, 1, 1, 2), s)
only = diag.summary(r, {"C"})
check("limited to some objects", only["textures"] == (1, tex["Smooth"].vram) and only["triangles"] == 12, only)
check("who uses a texture", sorted(r.users(tex["Sharp"])) == ["A", "B"], r.users(tex["Sharp"]))
b.hide_render = True
check("hidden objects keep their memory but draw nothing", diag.summary(diag.analyze(scene.collection))["triangles"] == 24)
b.hide_render = False

# opaque pixels in a file with an alpha channel: BC1 all the same, for PNGs the add-on writes and files on disk
solid = material("Solid", (64, 32), point=False)
solid.node_tree.nodes["Image Texture"].image.pixels.foreach_set(np.ones(64 * 32 * 4, np.float32))
scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGBA"
ondisk = os.path.join(folder, "solid.png")
solid.node_tree.nodes["Image Texture"].image.save_render(ondisk, scene=scene)
disk = material("Disk", None, point=False, image=bpy.data.images.load(ondisk))
see = bpy.data.images.new("see", 8, 8, alpha=True)
see.pixels.foreach_set(np.full(8 * 8 * 4, 0.5, np.float32))
see.save_render(os.path.join(folder, "holes.png"), scene=scene)
holes = material("Holes", None, point=False, image=bpy.data.images.load(os.path.join(folder, "holes.png")))
extra = [cube("Solid", solid, -4), cube("Disk", disk, -8), cube("Holes", holes, -12)]
bpy.context.view_layer.update()
tex = {t.name: t for t in diag.analyze(scene.collection).textures.values()}
check("opaque pixels with an alpha channel: BC1, half a byte", diag.image_info(ondisk)[2] and all(
    tex[n].alpha and tex[n].opaque and tex[n].format == "BC1" and tex[n].vram == int(64 * 32 * 0.5 * 4 / 3)
    for n in ("Solid", "solid.png")), {n: tex.get(n) for n in ("Solid", "solid.png")})
check("transparent pixels in a file: BC3", tex["holes.png"].opaque is False and tex["holes.png"].format == "BC3",
      tex["holes.png"])
for o in extra:
    bpy.data.objects.remove(o)

# ------------------------------------------------------------------------------------------ against a real sync
for o in (a, b):
    o.select_set(o == a)
lightbake.bake(bpy.context, [a], 64, 2, layout="TEXTURE")
bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=16, location=(0, 0, -3))
ground = bpy.context.active_object
ground.name = "Ground"
ground.data.materials.append(smooth)
ground.reso_chunk, ground.reso_lod, ground.reso_collider = 8, 1, "mesh"
bpy.context.view_layer.update()
r = diag.analyze(scene.collection)
s = diag.summary(r)
check("baked maps have their own kinds", s["kinds"]["Baked light"][0] == 1 and s["kinds"]["Baked occlusion"][0] == 1
      and s["kinds"]["Textures"][0] == 2, s["kinds"])
check("nothing is left for the next sync to reuse", not [k for k in sync._CACHE if k[0] == "dry run"])
sync.sync(URL, log=lambda m: None)
imports = [h for h in WORLD.imports if "vertexCount" in h]
check("as many meshes as a sync sends", s["meshes"][0] == len(imports), (s["meshes"], len(imports)))
used = {m["targetId"] for c_ in comps("PBS_Metallic") + comps("PBS_MultiUV_Metallic")
        for k, m in c_["members"].items() if k in ("AlbedoTexture", "EmissiveMap", "OcclusionMap") and m["targetId"]}
check("as many textures", s["textures"][0] == len(used), (s["textures"], len(used)))
check("the same formats", sum(t.uncompressed for t in r.textures.values()) == sum(
    c_["members"]["Uncompressed"]["value"] for c_ in comps("StaticTexture2D")) and sum(
    bool(t.preferred) for t in r.textures.values()) == sum("PreferredFormat" in c_["members"] for c_ in comps("StaticTexture2D")))
check("small baked maps: uncompressed", {t.format for t in r.textures.values() if t.kind.startswith("Baked")} == {"RGBA32"})
full = [c_ for c_ in comps("MeshRenderer") if not (WORLD.slots[c_["slot"]]["tag"] or "").startswith("rb:lod")]
check("as many renderers and draw calls", s["renderers"] == len(full) and s["draws"] == sum(
    len(c_["members"]["Materials"]["elements"]) for c_ in full), (s["renderers"], len(full)))
check("as many colliders", s["colliders"] == len(comps("MeshCollider")) + len(comps("BoxCollider")), s["colliders"])
sync.sync(URL, log=lambda m: None)  # the sync after the first one never reuses
before = len(WORLD.imports)
diag.analyze(scene.collection)
stats = sync.sync(URL, log=lambda m: None)
check("analyzing doesn't disturb change tracking", len(WORLD.imports) == before and stats.get("reused") == len(
    scene.objects), stats)

# ------------------------------------------------------------------------------------------ hints, text, panel
from resobuild import optimize  # noqa: E402


def offers(**kw):
    return {x.key: x for x in optimize.suggestions(diag._reports[scene.name], **kw)}


def press(key):
    """Click a suggestion's button: it applies and analyzes again."""
    return bpy.ops.resobuild.optimize(key=key, title=offers()[key].title) == {"FINISHED"}


bpy.ops.resobuild.analyze()
check("a cheap scene gets no memory suggestions", not {"LINEAR", "SHRINK", "SHARE", "NO_AO"} & set(offers()), offers())
# a big texture on a 2 m cube: 512 pixels on 2 m are fine; the same on a 10 cm cube is far too sharp
huge, tiny = material("Huge", (1024, 1024)), material("Tiny", (2048, 2048), point=False)
opaque = np.array(bpy.data.images["Tiny"].pixels[:], np.float32).reshape(-1, 4)
opaque[:, 3] = 1  # Blender's halved copy has no alpha channel: an opaque texture stays BC1
bpy.data.images["Tiny"].pixels.foreach_set(opaque.ravel())
big, small = cube("Big", huge, 20), cube("Small", tiny, 24)
copy = huge.copy()  # an image with the same contents: sent once, but both have to change
twin = bpy.data.images.new("Huge.001", 1024, 1024)
twin.pixels.foreach_set(np.array(bpy.data.images["Huge"].pixels[:], np.float32))
copy.node_tree.nodes["Image Texture"].image = twin
cube("BigCopy", copy, 22)
small.scale = (.05, .05, .05)
bpy.ops.resobuild.analyze()
r = diag._reports[scene.name]
t = next(t for t in r.textures.values() if t.name == "Huge")
check("pixels per metre", abs(t.density - 1024 * (6 / 16 / 24) ** .5) < 1, t.density)
check("large Closest textures: Linear is suggested", offers()["LINEAR"].items == ["Huge", "Huge.001"]
      and offers()["LINEAR"].saves == t.vram - t.vram_smooth, offers())
check("textures finer than visible: smaller ones", offers()["SHRINK"].items == ["Tiny"], offers())
check("only for the selected objects", "LINEAR" not in offers(names={"Small"}) and "SHRINK" in offers(names={"Small"}))
before = diag.summary(r)["textures"][1]
want = offers()["LINEAR"].saves + offers()["SHRINK"].saves
check("Set to Linear", press("LINEAR") and huge.node_tree.nodes["Image Texture"].interpolation == "Linear"
      and "LINEAR" not in offers())
check("Shrink uses a smaller copy", press("SHRINK") and "SHRINK" not in offers())
node = tiny.node_tree.nodes["Image Texture"]
check("and keeps the original", tuple(node.image.size) == (512, 512) and tuple(bpy.data.images["Tiny"].size) == (2048, 2048)
      and bpy.data.images["Tiny"].use_fake_user, tuple(node.image.size))
now = diag.summary(diag._reports[scene.name])["textures"][1]
check("both save what they promised", abs(before - now - want) < 10, (before - now, want))

bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=64, radius=.2, location=(28, 0, 0))
ball = bpy.context.active_object
bpy.ops.resobuild.analyze()
full = diag.summary(diag._reports[scene.name])["triangles"]
check("Decimate", press("DECIMATE") and "DECIMATE" not in offers()
      and abs(full - diag.summary(diag._reports[scene.name])["triangles"] - 4032) < 200)

lights = []
for k in range(4):
    o = bpy.data.objects.new(f"L{k}", bpy.data.lights.new(f"L{k}", "POINT"))
    o.data.reso_light_mode, o.data.reso_light_shadows = "LIVE", True
    scene.collection.objects.link(o)
    lights.append(o)
bpy.ops.resobuild.analyze()
check("Turn off shadows", press("SHADOWS") and not any(o.data.reso_light_shadows for o in lights))

# a baked object with a map per material
wall2 = cube("Walls", material("W0", (1024, 1024), point=False), 40)
for k in range(1, 4):
    wall2.data.materials.append(material("W" + "x" * k, (1024, 1024), point=False))
for k, p in enumerate(wall2.data.polygons):
    p.material_index = k % 4
for o in scene.objects:
    o.select_set(o == wall2)
bpy.context.view_layer.objects.active = wall2
group = lightgroups.add_group(scene, [wall2], "Walls", layout="TEXTURE", split=True, size="2048", samples=1)
for o, at in zip(lights, ((40, -3, 0), (43, 0, 1), (40, 3, 3), (37, 1, -3))):
    o.data.reso_light_mode, o.data.energy, o.location = "BAKED", 100, at
bpy.ops.resobuild.bake_light()
bpy.ops.resobuild.analyze()
maps = {t.kind: t for t in diag._reports[scene.name].textures.values() if t.kind.startswith("Baked") and t.width >= 512}
check("light maps: BC7, 1 byte per pixel", maps["Baked light"].format == "BC7"
      and maps["Baked light"].vram == int(1024 * 1024 * 4 / 3), maps["Baked light"])
check("occlusion: half the size, BC1", maps["Baked occlusion"].format == "BC1"
      and maps["Baked occlusion"].vram == int(512 * 512 * 0.5 * 4 / 3), maps["Baked occlusion"])
check("the estimate for a baked map is what the report says", optimize._map_vram(1024) == maps["Baked light"].vram
      and optimize._map_vram(512, True) == maps["Baked occlusion"].vram and optimize._map_vram(256) == int(256 * 256 * 16 / 3)
      and optimize._map_vram(2048) == int(2048 * 2048 * 0.5 * 4 / 3))
check("compressed maps: one shared map saves nothing", "SHARE" not in offers(), offers())
sync.RAW_MAPS = 1024  # as maps up to 1024 were sent before: uncompressed
bpy.ops.resobuild.analyze()
aos = {i.ao["rb_light_hash"] for i in wall2.reso_lightmaps}  # identical maps are sent once
now = 4 * optimize._map_vram(1024) + len(aos) * optimize._map_vram(512, True)
check("separate maps: sharing one is suggested", "SHARE" in offers() and offers()["SHARE"].objects == ["Walls"]
      and offers()["SHARE"].saves == now - optimize._map_vram(2048) - optimize._map_vram(1024, True)
      and sum(v for k, (_, v) in diag.summary(diag._reports[scene.name], {"Walls"})["kinds"].items()
              if k.startswith("Baked")) == now, (offers(), now))
check("select its objects", bpy.ops.resobuild.optimize_select(key="SHARE", title=offers()["SHARE"].title) == {"FINISHED"}
      and bpy.context.selected_objects == [wall2])
check("Bake Shared", press("SHARE") and not len(wall2.reso_lightmaps) and wall2.reso_lightmap
      and not group.split and "SHARE" not in offers())
before = diag.summary(diag._reports[scene.name])["textures"][1]
w0 = bpy.data.materials["W0"].node_tree.nodes["Image Texture"]
w0.interpolation = "Closest"
bpy.ops.resobuild.analyze()
check("mixed filters send a shared map twice", "ONE_FILTER" in offers() and diag.summary(
    diag._reports[scene.name])["kinds"]["Baked light"][0] == 3, diag.summary(diag._reports[scene.name])["kinds"])
check("Use Linear sends it once", press("ONE_FILTER") and "ONE_FILTER" not in offers() and diag.summary(
    diag._reports[scene.name])["kinds"]["Baked light"][0] == 2)
bpy.context.view_layer.objects.active = wall2
bpy.ops.resobuild.bake_light()
check("a re-bake keeps the filter", wall2.reso_lightmap.reso_light_filter == "LINEAR")
w0.interpolation = "Linear"
check("Remove occlusion", press("NO_AO") and wall2.reso_lightmap and not wall2.reso_lightmap_ao
      and not a.reso_lightmap_ao and not group.ao and not diag.summary(diag._reports[scene.name])["kinds"]["Baked occlusion"][0])
sync.RAW_MAPS = 256

big.hide_render = True
huge.node_tree.nodes["Image Texture"].image = material("Hide", (2048, 2048), point=False).node_tree.nodes["Image Texture"].image
bpy.ops.resobuild.analyze()
check("hidden objects that take memory", offers()["HIDDEN"].objects == ["Big"], offers())
big.hide_render = False
check("an outdated suggestion is refused", bpy.ops.resobuild.optimize(key="LINEAR", title="gone") == {"CANCELLED"})
bpy.ops.resobuild.analyze()
r = diag._reports[scene.name]
text = diag.as_text(r)
check("the report names everything", all(w in text for w in ("Tiny", "Sharp", "Ground", "Baked light", "Triangles")), text)
check("the operator runs", bpy.ops.resobuild.analyze() == {"FINISHED"})
r = diag._reports[scene.name]
tag = next(t for t, x in r.textures.items() if x.name == "Smooth")
check("selecting a texture's objects", bpy.ops.resobuild.diag_select(tag=tag) == {"FINISHED"}
      and {o.name for o in bpy.context.selected_objects} == {"C", "Ground"})
for limited in (False, True):
    scene.reso_diag_selected = limited
    layout = MagicMock()
    diag.RESOBUILD_PT_diagnostics.draw(SimpleNamespace(layout=layout), bpy.context)
    check(f"the panel draws (selected only: {limited})", len(layout.mock_calls) > 20)

empty = bpy.data.collections.new("Empty")
scene.collection.children.link(empty)
check("an empty collection is fine", diag.summary(diag.analyze(empty))["textures"] == (0, 0))

# light in the vertex colours: no light textures, a larger mesh
lit = cube("Lit", material("LitTex", (64, 64)), 50)
plain = diag.summary(diag.analyze(scene.collection), {"Lit"})
vertexlight.bake(bpy.context, [lit], 1, log=lambda m: None)
now = diag.summary(diag.analyze(scene.collection), {"Lit"})
check("a vertex-lit object reports no baked textures", now["kinds"]["Baked light"] == (0, 0)
      and now["kinds"]["Baked occlusion"] == (0, 0) and now["textures"] == plain["textures"]
      and now["kinds"]["Textures"][0] == 1, now["kinds"])
check("and a larger mesh, with its colours", now["meshes"][1] > plain["meshes"][1], (plain["meshes"], now["meshes"]))

resobuild.unregister()
resobuild.register()
resobuild.unregister()
print("FAILED: " + ", ".join(failures) if failures else "all ok")
sys.exit(1 if failures else 0)
