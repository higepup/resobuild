"""LODs of props (proplod) against the fake world: a plain object with generated and own LOD meshes, a scatter layer
in Instances mode (an LODGroup per instance) and in Merged mode (each instance whole in one chunk, chunk LOD levels
from the sources' LOD meshes, also for a collection item).

  blender -b --factory-startup --python tools/test_prop_lods.py
"""
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakeworld  # noqa: E402
from fakeworld import URL, WORLD  # noqa: E402
import resobuild  # noqa: E402
from resobuild import convert, proplod, scatter, sync  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


TRIS = {}  # asset URL -> triangles of the imported mesh
_pipeline = fakeworld.FakeLink.pipeline


def pipeline(self, items, window=16):
    out = _pipeline(self, items, window)
    for (msg, _), r in zip(items, out):
        if msg.get("$type") == "importMeshRawData":
            TRIS[r["assetURL"]] = sum(s["triangleCount"] for s in msg["submeshes"])
    return out


fakeworld.FakeLink.pipeline = pipeline


def run(collection):
    st = sync.sync(URL, collection, log=lambda *a: None)
    return st


def slots(prefix, parent=None):
    return [s for s in WORLD.slots.values() if (s["tag"] or "").startswith(prefix)
            and (parent is None or s["parent"] == parent)]


def comp(slot, short):
    return next((WORLD.comps[c] for c in slot["components"] if WORLD.comps[c]["type"].endswith(short)), None)


def tris(slot):
    """Triangles of the mesh a slot's renderer shows."""
    mr = comp(slot, "MeshRenderer")
    mesh = WORLD.comps[mr["members"]["Mesh"]["targetId"]]
    url = mesh["members"]["URL"]
    return TRIS.get(url.get("value") if isinstance(url, dict) else url)


def lod_children(slot):
    kids = [WORLD.slots[c] for c in slot["children"] if (WORLD.slots[c]["tag"] or "").startswith("rb:lod:")]
    return sorted(kids, key=lambda s: s["tag"])


def object_slot(name):
    return next(s for s in slots("rb:obj:") if s["name"] == name)


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene
world = bpy.data.collections.new("World")
scene.collection.children.link(world)


def move_to(obj, coll):
    for c in obj.users_collection:
        c.objects.unlink(obj)
    coll.objects.link(obj)


# ------------------------------------------------------------------------------------------ a plain prop
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, location=(0, 0, 1))
rock = bpy.context.active_object
rock.name = "Rock"
move_to(rock, world)
stone = bpy.data.materials.new("Stone")
rock.data.materials.append(stone)
rock.reso_lod = 2
rock.reso_lod_ratio = 0.4
rock.reso_lod_cull = 0.01
full = len(rock.data.polygons) and sum(len(p.vertices) - 2 for p in rock.data.polygons)

run(world)
rs = object_slot("Rock")
lg = comp(rs, "LODGroup")
check("a prop with LOD Levels gets an LODGroup", lg is not None)
levels = lg["members"]["LODs"]["elements"] if lg else []
check("with three levels", len(levels) == 3, len(levels))
screens = [e["members"]["ScreenRelativeTransitionHeight"]["value"] for e in levels]
check("handing over at the prop thresholds, the last at Cull Below",
      np.allclose(screens, [*proplod.SCREEN, 0.01]), screens)
kids = lod_children(rs)
counts = [tris(rs)] + [tris(k) for k in kids]
check("two LOD slots below it", len(kids) == 2, [k["name"] for k in kids])
check("each level about Detail per Level of the one before", counts[0] == full and
      0.3 * full < counts[1] < 0.5 * full and 0.1 * full < counts[2] < 0.22 * full, counts)
mats = [WORLD.slots[WORLD.comps[m["targetId"]]["slot"]]["name"]
        for k in kids for m in comp(k, "MeshRenderer")["members"]["Materials"]["elements"]]
check("LOD levels keep the material", mats == ["Stone", "Stone"], mats)

# own mesh for LOD1
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, location=(5, 0, 1))
low = bpy.context.active_object
low.name = "RockLow"
move_to(low, world)
low.data.materials.append(stone)
rock.reso_lod1 = low
run(world)
names = [s["name"] for s in slots("rb:obj:")]
check("an own LOD mesh isn't synced on its own", "RockLow" not in names, names)
rs = object_slot("Rock")
kids = lod_children(rs)
check("LOD1 is the own mesh", tris(kids[0]) == len(low.data.polygons), (tris(kids[0]), len(low.data.polygons)))
check("LOD2 is still generated", tris(kids[1]) == counts[2], tris(kids[1]))
st = run(world)
check("an unchanged prop sends nothing", not st.get("meshes imported") and not st.get("rebuilt"), st)

sync.set_tracking(True)
before = sync._seq
sync._mark(low)
check("editing an own LOD mesh marks the object using it",
      rock.reso_uid in sync.dirty_since(before), sync.dirty_since(before))
sync.set_tracking(False)

rock.reso_lod = 0
run(world)
rs = object_slot("Rock")
check("LOD Levels 0 with Cull Below keeps a cull-only group", len(lod_children(rs)) == 0 and
      len(comp(rs, "LODGroup")["members"]["LODs"]["elements"]) == 1)
rock.reso_lod_cull = 0.0
run(world)
check("and without either, no LODGroup", comp(object_slot("Rock"), "LODGroup") is None)
rock.reso_lod1 = None
rock.reso_lod, rock.reso_lod_cull = 2, 0.01

# ------------------------------------------------------------------------------------------ scatter sources
src = bpy.data.collections.new("Bushes")
scene.collection.children.link(src)
bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.5, location=(0, 0, 0.5))
bush = bpy.context.active_object
bush.name = "Bush"
move_to(bush, src)
leaf = bpy.data.materials.new("Leaf")
bush.data.materials.append(leaf)
bush.reso_lod = 1
bush.reso_lod_ratio = 0.3
bush_tris = sum(len(p.vertices) - 2 for p in bush.data.polygons)
# a collection item: two objects, offset inside the collection
group = bpy.data.collections.new("Stones")
src.children.link(group)
for i, x in enumerate((0.0, 0.8)):
    bpy.ops.mesh.primitive_cube_add(size=0.4, location=(x + 10, 0, 0.2))
    o = bpy.context.active_object
    o.name = f"Stone{i}"
    o.data.materials.append(stone)
    move_to(o, group)
group.instance_offset = (10, 0, 0)
bpy.context.view_layer.layer_collection.children["Bushes"].exclude = True

bpy.ops.resobuild.add_terrain(size=64, height=4, preset="NONE")
terrain = bpy.context.active_object
move_to(terrain, world)
sc = scatter.add_scatter(bpy.context, terrain, src, name="Shrubs", density=0.05, min_distance=2.0, seed=4,
                         mode="INSTANCES")
move_to(sc, world)
run(world)
layer = object_slot("Shrubs")
insts = slots("rb:inst:", layer["id"])
bushes = [s for s in insts if s["name"] == "Bush"]
check("instances placed", len(bushes) > 5, len(insts))
check("every Bush instance has an LODGroup with LOD1", all(comp(s, "LODGroup") and len(lod_children(s)) == 1
                                                          for s in bushes))
check("Bush LOD1 has about 30% of its triangles",
      all(0.2 * bush_tris < tris(lod_children(s)[0]) < 0.4 * bush_tris for s in bushes[:3]),
      [tris(lod_children(s)[0]) for s in bushes[:3]])
stones = [s for s in insts if s["name"].startswith("Stone")]
check("stones without LOD Levels get no LODGroup", stones and all(comp(s, "LODGroup") is None for s in stones))
lod_meshes = {comp(lod_children(s)[0], "MeshRenderer")["members"]["Mesh"]["targetId"] for s in bushes}
check("the Bush LOD1 mesh is shared", len(lod_meshes) == 1, len(lod_meshes))
st = run(world)
check("an unchanged instance layer sends nothing", not st.get("instances sent") and not st.get("meshes imported"),
      st)
bush.reso_lod = 0
st = run(world)
check("dropping the source's LODs rebuilds its instances", st.get("instances sent", 0) >= len(bushes) and all(
    comp(s, "LODGroup") is None for s in slots("rb:inst:", layer["id"]) if s["name"] == "Bush"), st)
bush.reso_lod = 1

# ------------------------------------------------------------------------------------------ merged
sc.reso_scatter.mode = "MERGE"
sc.reso_chunk = 16.0
dg = bpy.context.evaluated_depsgraph_get()
a = convert.mesh_arrays(sc, dg)
check("the merged mesh knows its instances", a is not None and a.instances is not None
      and len(a.instances[0]) == len(bushes) + len(stones) // 2, None if a is None or a.instances is None else len(a.instances[0]))

# rebuilding the full mesh from the instances lands every vertex where Realize Instances put it
items = scatter.source_items(src)
parts = []
for it, m in zip(a.instances[1], a.instances[2]):
    for o, rel in proplod.item_objects(items[it]):
        parts.append((convert.mesh_arrays(o, dg), np.array(convert.to_reso_matrix(Matrix([list(r) for r in m]) @ rel))))
rebuilt = proplod.merge(parts, [])
key = lambda p: np.round(p, 3)[np.lexsort(np.round(p, 3).T)]  # noqa: E731
check("instance transforms rebuild the realized mesh (collection items too)",
      len(rebuilt.pos) == len(a.pos) and np.allclose(key(rebuilt.pos), key(a.pos), atol=2e-3),
      (len(rebuilt.pos), len(a.pos)))

ci, cj = convert.chunk_index(a, 16.0)
anch = a.anchor[a.tris[:, 0]]
check("each instance's triangles share one chunk", all(
    len({(int(i), int(j)) for i, j in zip(ci[np.all(anch == o, axis=1)], cj[np.all(anch == o, axis=1)])}) == 1
    for o in np.unique(anch, axis=0)))

st = run(world)
layer = object_slot("Shrubs")
chunks = slots("rb:chunk:", layer["id"])
check("merged into chunks", len(chunks) > 1, len(chunks))
check("every chunk has one LOD level (the most any source has)",
      all(len(lod_children(c)) == 1 and comp(c, "LODGroup") for c in chunks), [len(lod_children(c)) for c in chunks])
fewer = [(tris(c), tris(lod_children(c)[0])) for c in chunks]
check("LOD1 chunks have fewer triangles", all(l1 < l0 for l0, l1 in fewer), fewer)
screens = [e["members"]["ScreenRelativeTransitionHeight"]["value"]
           for e in comp(chunks[0], "LODGroup")["members"]["LODs"]["elements"]]
check("chunk levels hand over at the chunk thresholds, the last at the layer's Cull Below",
      np.allclose(screens, [sync.LOD_SCREEN[0], sc.reso_lod_cull]), screens)
st = run(world)
check("an unchanged merged layer sends nothing", not st.get("chunks sent") and not st.get("meshes imported"), st)
bush.reso_lod_ratio = 0.6
st = run(world)
check("a source's Detail per Level resends the chunks", st.get("chunks sent", 0) == len(chunks), st)

resobuild.unregister()
print("RESULT " + ("FAIL " + ", ".join(failures) if failures else "PASS"))
sys.exit(1 if failures else 0)
