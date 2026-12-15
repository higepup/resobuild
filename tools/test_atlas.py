"""Texture atlases: the packer, atlas groups, UVs and pixels that line up, what is left out, change tracking, Merge Meshes,
baked light, diagnostics. Against the fake world.

  blender -b --factory-startup --python tools/test_atlas.py
"""
import os
import random
import sys
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakeworld  # noqa: E402
from fakeworld import URL, WORLD, sync  # noqa: E402
import resobuild  # noqa: E402
from resobuild import atlas, atlaspack, convert, diagnostics as diag, lightgroups  # noqa: E402

failures = []
ops = bpy.ops.resobuild


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


# every imported asset by its URL, to read meshes and textures back
ASSETS = {}
_pipeline = fakeworld.FakeLink.pipeline


def _recording(self, items, window=16):
    out = _pipeline(self, items, window)
    for (msg, payload), r in zip(items, out):
        ASSETS[r["assetURL"]] = (msg, payload)
    return out


fakeworld.FakeLink.pipeline = _recording


def run(**kw):
    notes = []
    bpy.context.view_layer.update()
    return sync.sync(URL, log=notes.append, **kw), notes


def tagged(prefix):
    return [s for s in WORLD.slots.values() if (s["tag"] or "").startswith(prefix)]


def slot_of(obj):
    found = tagged(f"rb:obj:{obj.reso_uid}:")
    return found[0] if found else None


def merged_slot(g):
    found = tagged(f"rb:atlas:{g.uid}:")
    return found[0] if found else None


def comp(slot, short):
    return next((WORLD.comps[c] for c in slot["components"] if WORLD.comps[c]["type"].endswith(short)), None)


def comps(short):
    return [c for c in WORLD.comps.values() if c["type"].endswith(short)]


def target(c, member):
    return WORLD.comps.get(((c["members"].get(member) or {}).get("targetId")))


def mats_of(slot):
    r = comp(slot, "MeshRenderer")
    return [WORLD.comps[e["targetId"]] for e in r["members"]["Materials"]["elements"]]


def mesh_of(slot):
    """The renderer's mesh, decoded: positions, uv channels, submesh triangles."""
    sm = target(comp(slot, "MeshRenderer"), "Mesh")
    h, p = ASSETS[sm["members"]["URL"]["value"]]
    n = h["vertexCount"]
    pos = np.frombuffer(p, "<f4", n * 3).reshape(-1, 3)
    at = n * 24 + (n * 16 if h["hasColors"] else 0)
    uvs = []
    for _ in h["uvChannelDimensions"]:
        uvs.append(np.frombuffer(p, "<f4", n * 2, at).reshape(-1, 2))
        at += n * 8
    subs = []
    for s in h["submeshes"]:
        subs.append(np.frombuffer(p, "<i4", s["triangleCount"] * 3, at).reshape(-1, 3))
        at += s["triangleCount"] * 12
    return SimpleNamespace(pos=pos, uvs=uvs, subs=subs, header=h)


_loaded = {}


def pixels_of(tex):
    """A StaticTexture2D's file as (h, w, 4) uint8, row 0 at the bottom."""
    path = ASSETS[tex["members"]["URL"]["value"]][0]["filePath"]
    if path not in _loaded:
        img = bpy.data.images.load(path)
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        _loaded[path] = (px.reshape(h, w, 4) * 255 + 0.5).astype(np.uint8)
        bpy.data.images.remove(img)
    return _loaded[path]


def albedo(mat):
    return target(mat, "Texture" if mat["type"].endswith("UnlitMaterial") else "AlbedoTexture")


def image_px(img):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return (px.reshape(h, w, 4) * 255 + 0.5).astype(np.uint8)


def texel_errors(obj, slot, merged=False):
    """Sample the sent mesh's atlased triangles at a few points each: the atlas texel there must be the original
    texture's texel at the same point of the Blender mesh. Returns (points checked, mismatches)."""
    m = mesh_of(slot)
    mw = np.array(convert.to_reso_matrix(obj.matrix_world)) if merged else np.eye(4)
    me = obj.data
    me.calc_loop_triangles()
    uvl = convert.base_uv_layer(me)
    tris = []
    for t in me.loop_triangles:
        p = convert.to_reso_points(np.array([me.vertices[me.loops[lp].vertex_index].co for lp in t.loops]))
        p = p @ mw[:3, :3].T + mw[:3, 3]
        uv = np.array([uvl.data[lp].uv for lp in t.loops])
        tris.append((p, uv, obj.material_slots[t.material_index].material))
    centres = np.array([p.mean(axis=0) for p, _, _ in tris])
    checked = bad = 0
    for tri_idx, mat in zip(m.subs, mats_of(slot)):
        if " atlas " not in WORLD.slots[mat["slot"]]["name"]:
            continue
        page = pixels_of(albedo(mat))
        H, W = page.shape[:2]
        for t in tri_idx:
            p, uv = m.pos[t], m.uvs[0][t]
            k = int(np.argmin(np.linalg.norm(centres - p.mean(axis=0), axis=1)))
            bp, buv, bmat = tris[k]
            if np.linalg.norm(centres[k] - p.mean(axis=0)) > 1e-4:
                continue  # another object's triangle (merged mesh)
            corner = [int(np.argmin(np.linalg.norm(bp - q, axis=1))) for q in p]
            buv = buv[corner]
            info = convert.material_info(bmat)
            for w in ((1 / 3, 1 / 3, 1 / 3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)):
                w = np.array(w)
                u2 = w @ uv
                got = page[min(int(u2[1] * H), H - 1), min(int(u2[0] * W), W - 1)]
                if info.image is None:
                    want = (np.array(info.color) * 255 + 0.5).astype(np.uint8)
                else:
                    src = image_px(info.image)
                    u1 = w @ buv
                    want = src[min(int(u1[1] * src.shape[0]), src.shape[0] - 1),
                               min(int(u1[0] * src.shape[1]), src.shape[1] - 1)].astype(np.float64)
                    want[3] = want[3] * info.color[3]
                    want = (want + (0.5 if info.color[3] < 1 else 0)).astype(np.uint8)
                if not info.alpha_blend and not info.alpha_clip:
                    want = np.r_[want[:3], 255]
                checked += 1
                bad += int(np.abs(got.astype(int) - want.astype(int)).max() > 0)
    return checked, bad


def noise_image(name, w, h, seed, alpha=False):
    rng = np.random.default_rng(seed)
    px = rng.integers(0, 256, (h, w, 4)).astype(np.float32) / 255
    if not alpha:
        px[..., 3] = 1
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.pixels.foreach_set(px.ravel())
    img.update()
    return img


def material(name, image=None, color=(1, 1, 1), closest=True, unlit=False, alpha=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    if image is not None:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image, t.interpolation = image, "Closest" if closest else "Linear"
        m.node_tree.links.new(t.outputs[0], p.inputs["Base Color"])
    m.reso_unlit = unlit
    if alpha is not None:
        m.reso_alpha = True
        p.inputs["Alpha"].default_value = alpha
    return m


def cube(name, x, *mats, faces=()):
    """A cube with the first material, the second on `faces`."""
    bpy.ops.mesh.primitive_cube_add(location=(x, 0, 0))
    o = bpy.context.active_object
    o.name = name
    for m in mats:
        o.data.materials.append(m)
    for f in faces:
        o.data.polygons[f].material_index = 1
    return o


def select(*objs):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[0] if objs else None


def writes():
    return len(WORLD.writes), len(WORLD.imports)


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
    atlas.RESOBUILD_PT_atlas.draw(SimpleNamespace(layout=lay), bpy.context)
    return lay


# ------------------------------------------------------------------------------------------ the packer (no Blender)
random.seed(3)
items = [atlaspack.Item(i, random.choice([4, 16, 32, 64, 128]), random.choice([8, 16, 64])) for i in range(80)]
pages = atlaspack.pack(items, 512, 4)
ok_overlap = ok_inside = True
for pg in pages:
    occ = np.zeros((pg.h, pg.w), np.int32)
    for it in pg.items:
        lead, cw, ch = atlaspack.cell(it.w, it.h, 4)
        occ[it.y - lead:it.y - lead + ch, it.x - lead:it.x - lead + cw] += 1
        ok_inside &= it.x - lead >= 0 and it.y - lead >= 0 and it.x - lead + cw <= pg.w and it.y - lead + ch <= pg.h
        ok_inside &= it.x - lead + cw <= 512 and it.y - lead + ch <= 512
    ok_overlap &= occ.max() <= 1
check("packed cells don't overlap", ok_overlap)
check("and stay on their page", ok_inside and all(p.w <= 512 and p.h <= 512 and p.w % 4 == 0 and p.h % 4 == 0 for p in pages))
check("sources start on multiples of 4", all(it.x % 4 == 0 and it.y % 4 == 0 for it in items))
check("every source is placed", all(it.page >= 0 for it in items))
again = [atlaspack.Item(it.key, it.w, it.h) for it in items]
atlaspack.pack(again, 512, 4)
check("the same items pack the same way", [(it.x, it.y, it.page) for it in items] == [
    (it.x, it.y, it.page) for it in again])
big = [atlaspack.Item(i, 400, 400) for i in range(5)]
pages = atlaspack.pack(big, 1024, 4)
check("what doesn't fit goes on further pages", len(pages) == 2 and sorted(len(p.items) for p in pages) == [1, 4],
      [len(p.items) for p in pages])
huge = atlaspack.Item("huge", 2048, 16)
check("a source larger than a page is left out", not atlaspack.pack([huge], 1024, 4) and huge.page == -1)

src = np.arange(4 * 4 * 4, dtype=np.uint8).reshape(4, 4, 4)
one = atlaspack.Item("a", 4, 4)
pg, = atlaspack.pack([one], 64, 4)
px = atlaspack.compose(pg, {"a": src}, 4)
lead, cw, ch = atlaspack.cell(4, 4, 4)
x0, y0 = one.x - lead, one.y - lead
check("the source is copied exactly", np.array_equal(px[one.y:one.y + 4, one.x:one.x + 4], src))
check("the gutter holds the edge pixels", np.array_equal(px[y0, x0], src[0, 0]) and np.array_equal(
    px[one.y + 1, x0 + cw - 1], src[1, 3]) and np.array_equal(px[y0 + ch - 1, one.x + 2], src[3, 2]))
check("opaque pages are opaque everywhere", (atlaspack.compose(pg, {"a": src}, 4, opaque=True)[..., 3] == 255).all())
grey = np.full((1, 1, 4), 255, np.uint8)
t = atlaspack.tinted(grey, (0.5, 1.0, 0.0, 0.5))
check("tints multiply in linear light", tuple(t[0, 0]) == (128, 255, 0, 128), tuple(t[0, 0]))
xf = atlaspack.uv_transform(one, pg)
centre = atlaspack.remap(np.array([[0.5, 0.5], [1.2, -0.1]]), xf)
check("UVs go into the rect, clamped", np.allclose(centre[0], ((one.x + 2) / pg.w, (one.y + 2) / pg.h))
      and np.allclose(centre[1], ((one.x + 4) / pg.w, one.y / pg.h)))

# ------------------------------------------------------------------------------------------ a group
bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene
brick_img = noise_image("brick", 16, 16, 1)
brick = material("Brick", brick_img)
brick2 = material("Brick Copy", brick_img)
wood = material("Wood", noise_image("wood", 32, 16, 2))
red = material("Red", color=(0.8, 0.05, 0.05))
smooth = material("Smooth", noise_image("smooth", 8, 8, 3), closest=False)
glow = material("Glow", noise_image("glow", 16, 16, 4), unlit=True)
glass = material("Glass", brick_img, alpha=0.5)
tiled = material("Tiled", noise_image("tiles", 8, 8, 5))
a = cube("A", 0, brick)
b = cube("B", 3, wood, red, faces=(0, 1))
c = cube("C", 6, brick2, smooth, faces=(0, 1, 2))
e = cube("E", 9, glow, glass, faces=(0, 1))
bpy.ops.mesh.primitive_plane_add(location=(12, 0, 0))
tp = bpy.context.active_object
tp.name = "T"
tp.data.materials.append(tiled)
for d in tp.data.uv_layers.active.data:
    d.uv = d.uv * 3
free = cube("Free", 15, brick)
members = [a, b, c, e, tp]

select()
check("without groups the panel offers one", any(o.text == "New Group from Selected" for o in panel().ops))
select(*members)
ops.atlas_group_add()
g = scene.reso_atlas_groups[0]
check("a group of the selected objects", atlas.members(scene, g) == sorted(members, key=lambda o: o.name))
check("Merge Meshes is on by default", g.merge and g.size == "2048" and g.padding == 4)
ops.add_terrain(size=8, preset="NONE")
terrain = bpy.context.active_object
select(terrain)
ops.atlas_group_objects(action="ADD")
check("terrain can't join", not terrain.reso_atlas_group)
bpy.data.objects.remove(terrain)

# ------------------------------------------------------------------------------------------ Merge Meshes (the default)
stats, notes = run()
ms = merged_slot(g)
check("the group is one slot", ms is not None and all(slot_of(o) is None for o in members) and slot_of(free), notes)
mm = mats_of(ms)
names = sorted(WORLD.slots[x["slot"]]["name"] for x in mm)
check("with one renderer, a submesh per material", len(mesh_of(ms).subs) == len(mm) == 5
      and sum(1 for n in names if " atlas " in n) == 4 and "Tiled" in names, names)
n, bad = 0, 0
for o in (a, b, c, e):
    k, x = texel_errors(o, ms, merged=True)
    n, bad = n + k, bad + x
check("the merged mesh shows every texel where it was", n > 100 and bad == 0, (n, bad))
check("in the root's space", WORLD.slots[ms["id"]]["parent"] == tagged("rb:root")[0]["id"]
      and WORLD.slots[ms["id"]].get("position") in (None, {"x": 0, "y": 0, "z": 0}))

run()
before = writes()
stats, _ = run()
check("a merged group without changes sends nothing", writes() == before and stats.get("reused", 0) >= 2, stats)
a.location.z += 1
stats, _ = run()
check("moving a member sends the merged mesh again", stats.get("meshes imported") == 1 and stats.get("rebuilt") == 1,
      stats)
a.location.z -= 1
st = atlas._status[g.uid]
check("the status says what is atlased", st["atlased"] == 7 and len(st["pages"]) == 4 and st["merged"] == 5, st)
check("and what is left out and why", st["left"] == [("Tiled", "its texture repeats on T")], st["left"])
check("and the textures and memory", st["memory"][0] > 0 and st["memory"][1] > 0 and st["textures"] == (4, 4), st)
lay = panel()
check("the panel draws the status", any("Tiled" in t for t in lay.labels) and "merge" in lay.props
      and any(o.idname == "resobuild.atlas_check" for o in lay.ops), lay.labels)

# ------------------------------------------------------------------------------------------ colliders of a merged group
def collider_mesh(slot):
    c = comp(slot, "MeshCollider")
    return target(c, "Mesh") if c else None


run()
ms = merged_slot(g)
check("Merged Collider is off by default: no member collides, no collider", not g.collide and collider_mesh(ms) is None
      and "collide" in lay.props)
a.reso_collider = "mesh"
run()
ms = merged_slot(g)
cm, rm = collider_mesh(ms), target(comp(ms, "MeshRenderer"), "Mesh")
own = ASSETS[cm["members"]["URL"]["value"]][0] if cm else None
check("a member with a Mesh collider: a collider of its own part only", cm is not None and cm is not rm
      and own["vertexCount"] < mesh_of(ms).header["vertexCount"] and len(own["submeshes"]) == 1, own)
g.collide = True
stats, _ = run()
ms = merged_slot(g)
check("Merged Collider: the whole merged mesh collides", collider_mesh(ms) is target(comp(ms, "MeshRenderer"), "Mesh")
      and len(comps("MeshCollider")) == 1 and stats.get("rebuilt") == 1, stats)
check("and the status says so", atlas._status[g.uid]["collide"]
      and any("collides" in t for t in panel().labels))
a.reso_collider = "none"
before = writes()
stats, _ = run()
check("then each object's Mesh collider doesn't matter", writes() == before, stats)
a.reso_collider = "box"
run()
check("a Box collider still keeps its object apart", slot_of(a) is not None and comp(slot_of(a), "BoxCollider")
      and collider_mesh(merged_slot(g)) is not None and dict(atlas._status[g.uid]["separate"]).get("A") == "has a box collider")
a.reso_collider = "none"
g.collide = False
run()
check("Merged Collider off again: no collider", collider_mesh(merged_slot(g)) is None and not comps("MeshCollider"))

# ------------------------------------------------------------------------------------------ one slot per object
g.merge = False
run()
check("Merge off brings the objects back", all(slot_of(o) for o in members) and merged_slot(g) is None)
plan = atlas.build(scene, members, bpy.context.evaluated_depsgraph_get())[0]
kinds = sorted(atlas.kind_text(am.kind) for am in plan.materials)
check("one atlas material per kind", kinds == ["lit, Closest", "lit, Closest, transparent", "lit, Linear",
                                                "unlit, Closest"], kinds)
world_atlas = [x for x in WORLD.comps.values() if " atlas " in WORLD.slots[x["slot"]]["name"]
               and x["type"].endswith(("PBS_Metallic", "UnlitMaterial"))]
check("and in the world", len(world_atlas) == 4 and sum(x["type"].endswith("UnlitMaterial") for x in world_atlas) == 1)
pages = [x for x in WORLD.comps.values() if x["type"].endswith("StaticTexture2D") and " atlas " in WORLD.slots[x["slot"]]["name"]]
linear = [x for x in pages if x["members"]["FilterMode"]["value"] == "Bilinear"]
check("converted atlas pages keep their exact size (no snapping to a power of two)", linear and all(
    x["members"].get("PowerOfTwoAlignThreshold", {}).get("value") == 0 for x in linear)
      and all("PowerOfTwoAlignThreshold" not in x["members"] for x in pages if x["members"]["DirectLoad"]["value"]),
      [(WORLD.slots[x["slot"]]["name"], x["members"].get("PowerOfTwoAlignThreshold")) for x in pages])
check("identical textures share a rect", plan.of[brick][1] == plan.of[brick2][1] and plan.of[glass][1] != plan.of[brick][1])
for o in (a, b, c, e):
    k, x = texel_errors(o, slot_of(o))
    check(f"{o.name}: every sampled texel is the original one", k >= 16 and x == 0, (k, x))
bm = mesh_of(slot_of(b))
sub = [WORLD.slots[x["slot"]]["name"] for x in mats_of(slot_of(b))].index(plan.material_for(red).name)
swatch = plan.items[plan.of[red][1]]
page_of_red = plan.material_for(red).page
centre = ((swatch.x + 2) / page_of_red.w, (swatch.y + 2) / page_of_red.h)
check("a colour's faces all sample the middle of its swatch",
      sum(np.allclose(bm.uvs[0][i], centre) for i in np.unique(bm.subs[sub])) == 8, centre)
glass_page = pixels_of(albedo(next(x for x in world_atlas if "transparent" in WORLD.slots[x["slot"]]["name"])))
check("a transparent page holds the colour's alpha", glass_page[..., 3].max() <= 128 and glass_page[..., 3].max() > 0)
tiled_mats = mats_of(slot_of(tp))
check("a tiling material keeps its own material and texture", len(tiled_mats) == 1 and WORLD.slots[tiled_mats[0][
    "slot"]]["name"] == "Tiled" and pixels_of(albedo(tiled_mats[0])).shape[:2] == (8, 8))
names = {WORLD.slots[x["slot"]]["name"] for x in comps("PBS_Metallic") + comps("UnlitMaterial")}
check("fully atlased materials aren't sent", not names & {"Wood", "Red", "Smooth", "Glow", "Glass", "Brick Copy"}
      and "Brick" in names, names)
check("the free object keeps its material", [WORLD.slots[x["slot"]]["name"] for x in mats_of(slot_of(free))] == ["Brick"])

# ------------------------------------------------------------------------------------------ change tracking
run()
before = writes()
stats, _ = run()
check("a sync without changes sends nothing", writes() == before and stats.get("reused", 0) >= 6, (stats, writes(), before))
px = image_px(wood.node_tree.nodes["Image Texture"].image).astype(np.float32) / 255
px[0, 0, :3] = 1 - px[0, 0, :3]
wood_img = wood.node_tree.nodes["Image Texture"].image
wood_img.pixels.foreach_set(px.ravel())
wood_img.update()
n_imp = len(WORLD.imports)
stats, _ = run()
kinds_sent = [m["$type"] for m in WORLD.imports[n_imp:]]
check("editing a texture sends its atlas page again, nothing else", kinds_sent == ["importTexture2DFile"]
      and stats.get("rebuilt", 0) == 0 and stats.get("materials changed") == 1, (kinds_sent, stats))
k, x = texel_errors(b, slot_of(b))
check("and shows the edit", x == 0, (k, x))
before = writes()
run()
check("then nothing again", writes() == before)

select(b)
ops.atlas_group_objects(action="REMOVE")
run()
check("an object taken out gets its own materials back", sorted(
    WORLD.slots[x["slot"]]["name"] for x in mats_of(slot_of(b))) == ["Red", "Wood"])
check("the others stay atlased", all(" atlas " in WORLD.slots[x["slot"]]["name"] for x in mats_of(slot_of(a))))
select(b)
ops.atlas_group_objects(action="ADD")
run()
check("and back in", all(" atlas " in WORLD.slots[x["slot"]]["name"] for x in mats_of(slot_of(b))))

# ------------------------------------------------------------------------------------------ diagnostics
for merge in (False, True):
    g.merge = merge
    run()
    r = diag.analyze(scene.collection)
    s = diag.summary(r)
    renderers = [x for x in WORLD.comps.values() if x["type"].endswith("MeshRenderer")]
    draws = sum(len(x["members"]["Materials"]["elements"]) for x in renderers)
    check(f"diagnostics count like the world (Merge {'on' if merge else 'off'})",
          s["textures"][0] == len(comps("StaticTexture2D")) and s["draws"] == draws
          and r.materials == len(comps("PBS_Metallic") + comps("UnlitMaterial")),
          (s["textures"][0], len(comps("StaticTexture2D")), s["draws"], draws, r.materials))
with_atlas = diag.summary(diag.analyze(scene.collection))
for o in members:
    o.reso_atlas_group = ""
without = diag.summary(diag.analyze(scene.collection))
for o in members:
    o.reso_atlas_group = g.uid
check("an atlas means fewer draw calls and renderers", with_atlas["draws"] < without["draws"]
      and with_atlas["renderers"] < without["renderers"], (with_atlas, without))
print(f"  numbers: textures {without['textures'][0]} -> {with_atlas['textures'][0]}, draw calls {without['draws']} -> "
      f"{with_atlas['draws']}, renderers {without['renderers']} -> {with_atlas['renderers']}, memory "
      f"{diag.size_text(without['textures'][1])} -> {diag.size_text(with_atlas['textures'][1])}")

# ------------------------------------------------------------------------------------------ baked light
lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", "POINT"))
lamp.location, lamp.data.energy = (4, -3, 3), 500
scene.collection.objects.link(lamp)
g.merge = False
lg = lightgroups.add_group(scene, [a, b], "Light", layout="PACKED", size="512", samples=2, ao=False)
lightgroups.bake(bpy.context, lg, log=lambda *x: None)
run()
lit = [x for x in mats_of(slot_of(a)) if x["type"].endswith("PBS_MultiUV_Metallic")]
page = albedo(next(x for x in world_atlas if x["type"].endswith("PBS_Metallic")
                   and WORLD.slots[x["slot"]]["name"].endswith("atlas (lit, Closest) 1")))
check("a packed bake: the atlas is the albedo, the light map on UV1", len(lit) == 1 and target(lit[0], "AlbedoTexture")
      is not None and pixels_of(target(lit[0], "AlbedoTexture")).shape == pixels_of(page).shape
      and lit[0]["members"]["EmissionMapUV"]["value"] == 1 and len(mesh_of(slot_of(a)).uvs) == 2)
check("objects of one bake share the baked atlas material", any(x is lit[0] for x in mats_of(slot_of(b))))
k, x = texel_errors(a, slot_of(a))
check("baked: texels still line up", k >= 16 and x == 0, (k, x))

g.merge = True
run()
st = atlas._status[g.uid]
check("merging keeps objects of another bake apart", dict(st["separate"]) == {
    "A": "is baked apart from the others", "B": "is baked apart from the others"}, st["separate"])
lg_all = lightgroups.add_group(scene, members, "All", layout="PACKED", size="512", samples=2, ao=False)
lightgroups.bake(bpy.context, lg_all, log=lambda *x: None)
run()
ms = merged_slot(g)
mm = mats_of(ms)
check("one bake for all: one merged mesh with the light map on UV1", ms is not None and len(mesh_of(ms).uvs) == 2
      and sum(x["type"].endswith("PBS_MultiUV_Metallic") for x in mm) == 3 and not atlas._status[g.uid]["separate"],
      [x["type"] for x in mm])
n, bad = 0, 0
for o in (a, b, c, e):
    k, x = texel_errors(o, ms, merged=True)
    n, bad = n + k, bad + x
check("and its texels line up", n > 100 and bad == 0, (n, bad))

g.merge = False
lg_all.layout, lg_all.split, lg_all.size = "TEXTURE", True, "512"
lightgroups.bake(bpy.context, lg_all, log=lambda *x: None)
run()
st = atlas._status[g.uid]
on_page = {id(x): x for o in members for x in mats_of(slot_of(o)) if x["type"].endswith("PBS_MultiUV_Metallic")
           and target(x, "AlbedoTexture") is not None and pixels_of(target(x, "AlbedoTexture")).shape == pixels_of(page).shape}
check("a light map per material: the atlas albedo, but a material each", len(on_page) >= 4 and st["split"], len(on_page))
check("the panel says why", any("light map per material" in t for t in panel().labels))
g.merge = True
run()
check("and such objects aren't merged", dict(atlas._status[g.uid]["separate"]) == {
    o: "has a light map per material" for o in "ABCT"}, atlas._status[g.uid]["separate"])

lg_all.layout = "VERTEX"
g.merge = False
lightgroups.bake(bpy.context, lg_all, log=lambda *x: None)
run()
vl = [x for x in mats_of(slot_of(a)) if x["type"].endswith("PBS_VertexColorMetallic")]
check("vertex light: the atlas page is the emission map", len(vl) == 1 and target(vl[0], "EmissiveMap") is target(
    vl[0], "AlbedoTexture") and pixels_of(target(vl[0], "EmissiveMap")).shape == pixels_of(page).shape)
check("and the objects share it", any(x is vl[0] for x in mats_of(slot_of(c))))

# ------------------------------------------------------------------------------------------ many props, one kind
props = []
for i in range(12):
    img = noise_image(f"prop {i}", 64, 64, 100 + i)
    props.append(cube(f"Prop {i}", 30 + 3 * i, material(f"Prop {i}", img, closest=bool(i % 2))))
shelf = bpy.data.collections.new("Shelf")
scene.collection.children.link(shelf)
for o in props:
    for col in o.users_collection:
        col.objects.unlink(o)
    shelf.objects.link(o)
plain = diag.summary(diag.analyze(shelf))
pg = atlas.add_group(scene, props, "Shelf", merge=True)
merged = diag.summary(diag.analyze(shelf))
pg.merge = False
apart = diag.summary(diag.analyze(shelf))
st = atlas._status[pg.uid]
check("12 props: 2 atlas pages instead of 12 textures", plain["textures"][0] == 12 and apart["textures"][0] == 2
      and merged["draws"] == 2 and apart["draws"] == 12 == plain["draws"] and merged["renderers"] == 1,
      (plain, apart, merged))
print(f"  12 props of 64 px (6 Closest, 6 Linear): textures {plain['textures'][0]} -> {apart['textures'][0]}, "
      f"materials 12 -> {len(st['pages'])}, draw calls {plain['draws']} -> "
      f"{merged['draws']} merged, renderers {plain['renderers']} -> {merged['renderers']} merged, memory "
      f"{diag.size_text(plain['textures'][1])} -> {diag.size_text(apart['textures'][1])}")
for o in props:
    o.reso_atlas_group = ""

# ------------------------------------------------------------------------------------------ deleting
scene.reso_atlas_group_index = 0
ops.atlas_group_remove()
run()
check("deleting the group gives every object its own materials", all(
    " atlas " not in WORLD.slots[x["slot"]]["name"] for o in members for x in mats_of(slot_of(o)))
      and not [x for x in WORLD.slots.values() if " atlas " in x["name"]])

resobuild.unregister()
resobuild.register()
resobuild.unregister()
print("FAILED: " + ", ".join(failures) if failures else "all ok")
print("RESULT " + ("FAIL " + str(failures) if failures else "PASS"))
sys.exit(1 if failures else 0)
