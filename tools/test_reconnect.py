"""Connecting to a world an earlier sync worked on (no Resonite needed: syncs into an in-memory fake world).

  blender -b --factory-startup --python tools/test_reconnect.py

What was sent before is found again instead of sent twice: after the .blend was closed without saving, after the
build or its collection was renamed or moved, and after a slot was parented elsewhere. Slots moved in Resonite move
their objects in Blender.
"""
import math
import os
import sys
import tempfile

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import resobuild  # noqa: E402
from fakeworld import URL, WORLD  # noqa: E402
from resobuild import convert, reconnect, sync  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def run(label, **kw):
    bpy.context.view_layer.update()
    n = len(WORLD.imports)
    st = sync.sync(URL, bpy.data.collections[COL], log=lambda *a: None, **kw)
    st["imports"] = len(WORLD.imports) - n
    print(f"{label}: {st}")
    return st


def nothing_sent(st):
    return not any(st.get(k) for k in ("created", "rebuilt", "removed", "imports", "materials changed", "chunks sent"))


def slots(prefix="rb:obj:"):
    return [s for s in WORLD.slots.values() if (s["tag"] or "").startswith(prefix)]


def slot(name):
    found = [s for s in slots() if s["name"] == name]
    assert len(found) == 1, (name, len(found))
    return found[0]


def put(s, matrix):
    """Move a slot like someone in Resonite would; matrix is in Blender's axes, relative to its parent slot."""
    pos, rot, sca = convert.transform(matrix)
    s.update(position=dict(zip("xyz", pos)), rotation=dict(zip("xyzw", rot)), scale=dict(zip("xyz", sca)))


def reparent(s, parent_id):
    WORLD.slots[s["parent"]]["children"].remove(s["id"])
    s["parent"] = parent_id
    WORLD.slots[parent_id]["children"].append(s["id"])


def add_slot(name, parent="Root", matrix=None):
    sid = f"hand-{name}"
    WORLD.slots[sid] = {"id": sid, "parent": parent, "name": name, "tag": None, "isActive": True, "children": [],
                        "components": []}
    WORLD.slots[parent]["children"].append(sid)
    put(WORLD.slots[sid], matrix or Matrix.Identity(4))
    return WORLD.slots[sid]


def in_world(s):
    """A slot's place in the world, in Blender's axes."""
    m = Matrix.Identity(4)
    while s is not None:
        m = reconnect.matrix({k: {"value": s.get(k)} for k in ("position", "rotation", "scale")}) @ m
        s = WORLD.slots.get(s["parent"])
    return convert.from_reso_matrix(m)


def near(a, b):
    return all(abs(a[i][j] - b[i][j]) < 1e-3 for i in range(3) for j in range(4))


def obj(name):
    bpy.context.view_layer.update()
    return bpy.data.objects[name]


# ------------------------------------------------------------------------------------------ the scene
COL = "Town"
bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
col = bpy.data.collections.new(COL)
bpy.context.scene.collection.children.link(col)
bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection.children[COL]
for name, loc in (("House", (3, 4, 0)), ("Crate", (-2, 1, 0.5)), ("Big", (20, 0, 0))):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    o = bpy.context.active_object
    o.name = name
    mat = bpy.data.materials.new(f"{name} paint")
    o.data.materials.append(mat)
obj("Big").reso_chunk = 1.0
bpy.ops.mesh.primitive_cone_add(location=(3, 4, 3))
bpy.context.active_object.name = "Roof"
obj("Roof").parent = obj("House")
obj("Roof").matrix_parent_inverse = obj("House").matrix_world.inverted()
obj("House").rotation_euler = (0, 0, 0.5)
blend = os.path.join(tempfile.mkdtemp(), "town.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend)  # before the first sync: without uids

run("1 first sync")
st = run("2 again")
check("a second sync sends nothing", nothing_sent(st) and not st.get("updated"), st)
ids = {s["name"]: s["id"] for s in slots()}
check("four object slots", len(ids) == 4, ids)
saved = os.path.join(os.path.dirname(blend), "town saved.blend")
bpy.ops.wm.save_as_mainfile(filepath=saved, copy=True)

# ------------------------------------------------------------------------------------------ moved in Resonite
put(slot("Crate"), Matrix.Translation((7, 8, 9)) @ Matrix.Rotation(0.7, 4, "Z") @ Matrix.Diagonal((2, 2, 2, 1)))
put(slot("Roof"), convert.from_reso_matrix(reconnect.matrix(
    {k: {"value": slot("Roof")[k]} for k in ("position", "rotation", "scale")})) @ Matrix.Translation((0, 0, 1)))
want = {n: in_world(slot(n)) for n in ("Crate", "Roof")}
st = run("3 moved in Resonite")
check("moves in Resonite come to Blender", st.get("moved in Resonite") == 2
      and all(near(obj(n).matrix_world, want[n]) for n in want), st)
check("and stay where they are in the world", all(near(in_world(slot(n)), want[n]) for n in want))
check("without sending anything again", nothing_sent(st), st)
st = run("4 again")
check("once", not st.get("moved in Resonite") and not st.get("updated"), st)

put(slot("House"), Matrix.Translation((0, 30, 0)))
want = in_world(slot("Roof"))
st = run("5 parent moved in Resonite")
check("children follow a parent moved in Resonite", st.get("moved in Resonite") == 1
      and near(obj("Roof").matrix_world, want) and near(in_world(slot("Roof")), want), st)

obj("Crate").location = (1, 1, 1)
run("6 moved in Blender")
check("a move in Blender is sent", near(in_world(slot("Crate")), obj("Crate").matrix_world))
put(slot("Crate"), Matrix.Translation((50, 0, 0)))
obj("Crate").location = (2, 2, 2)
st = run("7 moved in both")
check("moved in both: Blender's place counts", not st.get("moved in Resonite")
      and (obj("Crate").location - Vector((2, 2, 2))).length < 1e-4
      and near(in_world(slot("Crate")), obj("Crate").matrix_world), st)

# a tag from a version that didn't write the transform
slot("Crate")["tag"] = ":".join(slot("Crate")["tag"].split(":")[:4])
st = run("8 tag without a transform")
check("an older tag isn't a reason to rebuild", nothing_sent(st) and len(slot("Crate")["tag"].split(":")) == 5, st)

# ------------------------------------------------------------------------------------------ parented elsewhere
holder = add_slot("Truck", matrix=Matrix.Translation((100, 0, 0)) @ Matrix.Rotation(math.pi / 2, 4, "Z"))
crate = slot("Crate")
reparent(crate, holder["id"])
want = in_world(crate)
st = run("9 crate parented under a truck")
check("a slot taken out of the build is found", nothing_sent(st) and slot("Crate")["id"] == ids["Crate"], st)
check("put back under the build where it was in the world", crate["parent"] != holder["id"]
      and near(in_world(crate), want) and near(obj("Crate").matrix_world, want))
twin = WORLD.slots["twin"] = {**crate, "id": "twin", "children": [], "components": [], "name": "Crate copy"}
WORLD.slots[crate["parent"]]["children"].insert(0, "twin")
put(twin, Matrix.Translation((5, 5, 5)))
st = run("10 copied in Resonite")
check("a moved copy isn't taken for the original", not st.get("moved in Resonite") and not st.get("updated")
      and "twin" in WORLD.slots, st)
WORLD.remove("twin")

# ------------------------------------------------------------------------------------------ the root
root = slots("rb:root")[0]
reparent(root, holder["id"])
root["name"] = "My town"
for k in (1, 2):
    st = run(f"11.{k} build renamed and parented elsewhere")
    check("a renamed, moved build is found", nothing_sent(st) and len(slots("rb:root")) == 1
          and root["parent"] == holder["id"] and root["name"] == "ResoBuild: Town", st)
check("its objects don't count as moved", not st.get("moved in Resonite") and not st.get("updated"), st)
reparent(root, "Root")
bpy.data.collections[COL].name = COL = "City"
st = run("12 collection renamed")
check("a renamed collection keeps its build", nothing_sent(st) and len(slots("rb:root")) == 1
      and root["name"] == "ResoBuild: City", st)
other = bpy.data.collections.new("Shared")
bpy.context.scene.collection.children.link(other)
other.objects.link(obj("Crate"))
sync.sync(URL, other, log=lambda *a: None)
check("a collection sharing an object gets its own build", len(slots("rb:root")) == 2
      and root["name"] == "ResoBuild: City" and len([s for s in slots() if s["name"] == "Crate"]) == 2)
WORLD.remove(next(s["id"] for s in slots("rb:root") if s is not root))
root["name"] = "ResoBuild: Town"

# ------------------------------------------------------------------------------------------ other sessions
COL = "Town"
want = {s["name"]: in_world(s) for s in slots()}
bpy.ops.wm.open_mainfile(filepath=saved)
check("opening a file forgets what was sent", not sync._CACHE and not sync._edited)
put(slot("Big"), Matrix.Translation((20, 5, 0)))
st = run("13 saved file, new session")
check("a saved file finds everything by its ID", nothing_sent(st) and not st.get("recognized by name")
      and {s["name"]: s["id"] for s in slots()} == ids, st)
check("and takes over what moved meanwhile", abs(obj("Big").location.y - 5) < 1e-4)

put(slot("Crate"), Matrix.Translation((-9, -9, 0)))
want = {s["name"]: in_world(s) for s in slots()}
bpy.ops.wm.open_mainfile(filepath=blend)
check("the unsaved file has no IDs", not any(o.reso_uid for o in bpy.data.objects))
st = run("14 file closed without saving")
check("slots and materials are recognized by name", st.get("recognized by name") == 7, st)
check("nothing is sent again", nothing_sent(st) and {s["name"]: s["id"] for s in slots()} == ids, st)
check("everything stays where it is in the world", all(near(in_world(s), want[s["name"]]) for s in slots()))
check("and Blender has it there too", all(near(obj(n).matrix_world, m) for n, m in want.items()))

# an undo takes the uids away, in a session that synced: Blender's places are then the newer ones
obj("Crate").reso_uid = ""
obj("Crate").location = (0, 0, 0)
st = run("15 uid lost to an undo")
check("an undone move is not taken back", st.get("recognized by name") == 1 and slot("Crate")["id"] == ids["Crate"]
      and obj("Crate").location.length < 1e-4 and in_world(slot("Crate")).translation.length < 1e-4, st)

# an object replaced by a new one of the same name gets the slot with the new mesh
bpy.data.objects.remove(obj("Crate"))
bpy.ops.mesh.primitive_uv_sphere_add(location=(1, 0, 0))
bpy.context.active_object.name = "Crate"
for c in bpy.context.active_object.users_collection:
    c.objects.unlink(bpy.context.active_object)
bpy.data.collections[COL].objects.link(obj("Crate"))
st = run("16 replaced by another object")
check("a new object of that name isn't mixed up with the old mesh", st.get("rebuilt") == 1 and st["imports"] == 1
      and slot("Crate")["id"] == ids["Crate"], st)

resobuild.unregister()
print("RESULT", "PASS" if not failures else f"FAIL {failures}")
sys.exit(1 if failures else 0)
