"""Sync selection and change-tracking test (no Resonite needed: syncs into an in-memory fake world).

  blender -b --factory-startup --python tools/test_sync_bugs.py

- Edit marks are consumed per synced collection: an object in collection B edited while only A is synced is
  still sent on the next sync of B. A failed sync leaves the edit pending.
- Syncing the scene collection skips objects in collections excluded from the view layer or disabled for render,
  while an Instances-mode scatter layer still instances them (with their meshes uploaded as assets).

The fake world implements just the ResoniteLink operations sync uses; it checks sync's choices, not Resonite.
"""
import itertools
import os
import sys

import bmesh
import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import link as rlink, scatter, sync  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


# ------------------------------------------------------------------------------------------ fake world
MEMBERS = {"URL", "FilterMode", "Uncompressed", "WrapModeU", "WrapModeV", "TintColor", "BlendMode", "Texture",
           "AlbedoColor", "Smoothness", "Metallic", "AlbedoTexture", "AlphaCutoff", "Mesh", "Materials", "LODs",
           "Type", "CharacterCollider", "Size", "Offset"}


class FakeWorld:
    def __init__(self):
        self.slots = {"Root": {"id": "Root", "parent": None, "name": "Root", "tag": None, "isActive": True,
                               "children": [], "components": []}}
        self.comps = {}
        self.ids = itertools.count(1)
        self.fail_next_batch = False

    def node(self, sid, depth, comps):
        s = self.slots[sid]
        out = {"id": sid, "name": {"value": s["name"]}, "tag": {"value": s["tag"]},
               "isActive": {"value": s["isActive"]}}
        for k in ("position", "rotation", "scale"):
            if k in s:
                out[k] = {"value": s[k]}
        if comps:
            out["components"] = [{"id": c, "componentType": self.comps[c]["type"],
                                  "members": self.comps[c]["members"]} for c in s["components"]]
        out["children"] = [self.node(c, depth - 1, comps) for c in s["children"]] if depth != 0 else None
        return out

    def remove(self, sid):
        s = self.slots.pop(sid)
        for c in list(s["children"]):
            self.remove(c)
        for c in s["components"]:
            self.comps.pop(c, None)
        if s["parent"] in self.slots:
            self.slots[s["parent"]]["children"].remove(sid)

    def op(self, op):
        t = op["$type"]
        if t == "getSlot":
            if op["slotId"] not in self.slots:
                return {"success": False, "errorInfo": "no slot"}
            return {"success": True, "data": self.node(op["slotId"], op["depth"], op["includeComponentData"])}
        if t == "addSlot":
            d = op["data"]
            sid, parent = d.get("id") or f"S{next(self.ids)}", d["parent"]["targetId"]
            self.slots[sid] = {"id": sid, "parent": parent, "name": d["name"]["value"],
                               "tag": (d.get("tag") or {}).get("value"), "isActive": d["isActive"]["value"],
                               "children": [], "components": []}
            for k in ("position", "rotation", "scale"):
                if k in d:
                    self.slots[sid][k] = d[k]["value"]
            self.slots[parent]["children"].append(sid)
            return {"success": True, "entityId": sid}
        if t == "updateSlot":
            d = op["data"]
            s = self.slots.get(d["id"])
            if s is None:
                return {"success": False, "errorInfo": "no slot"}
            for k, v in d.items():
                if k == "parent":
                    self.slots[s["parent"]]["children"].remove(s["id"])
                    s["parent"] = v["targetId"]
                    self.slots[s["parent"]]["children"].append(s["id"])
                elif k != "id":
                    s[k] = v["value"]
            return {"success": True}
        if t == "removeSlot":
            if op["slotId"] not in self.slots:
                return {"success": False, "errorInfo": "no slot"}
            self.remove(op["slotId"])
            return {"success": True}
        if t == "addComponent":
            d = op["data"]
            cid = d.get("id") or f"C{next(self.ids)}"
            self.comps[cid] = {"type": d["componentType"], "members": dict(d.get("members") or {}),
                               "slot": op["containerSlotId"]}
            self.slots[op["containerSlotId"]]["components"].append(cid)
            return {"success": True, "entityId": cid}
        if t == "updateComponent":
            self.comps[op["data"]["id"]]["members"].update(op["data"]["members"])
            return {"success": True}
        if t == "removeComponent":
            c = self.comps.pop(op["componentId"])
            self.slots[c["slot"]]["components"].remove(op["componentId"])
            return {"success": True}
        if t == "getComponent":
            c = self.comps[op["componentId"]]
            return {"success": True, "data": {"id": op["componentId"], "componentType": c["type"],
                                              "members": c["members"]}}
        raise AssertionError(f"fake world: unexpected op {t}")


WORLD = FakeWorld()


class FakeLink(rlink.Link):
    def __init__(self, url, timeout=60.0):  # noqa: D401 - no socket
        self.url = url
        self._id_prefix = "F_"
        self._id_counter = next(WORLD.ids) * 100000

    def close(self):
        pass

    def request(self, msg, payload=None, check=True):
        if msg["$type"] == "dataModelOperationBatch":
            if WORLD.fail_next_batch:
                WORLD.fail_next_batch = False
                raise rlink.LinkError("simulated connection loss")
            return {"success": True, "responses": [WORLD.op(o) for o in msg["operations"]]}
        resp = WORLD.op(msg)
        if check and not resp.get("success"):
            raise rlink.LinkError(f"{msg['$type']} failed: {resp.get('errorInfo')}")
        return resp

    def pipeline(self, items, window=16):
        return [{"success": True, "assetURL": f"local://fake/{next(WORLD.ids)}"} for _ in items]

    def component_members(self, type_name):
        return MEMBERS


sync.Link = FakeLink
URL = "ws://fake"


def run(label, collection, **kw):
    st = sync.sync(URL, collection, log=lambda *a: None, **kw)
    print(f"{label}: {st}")
    return st


def root_of(collection):
    name = f"ResoBuild: {collection.name}"
    return next(s for s in WORLD.slots.values() if s["name"] == name and s["parent"] == "Root")


def object_slot_names(collection):
    out = []

    def walk(sid):
        s = WORLD.slots[sid]
        if (s["tag"] or "").startswith("rb:obj:"):
            out.append(s["name"])
        if s["tag"] != "rb:assets":
            for c in s["children"]:
                walk(c)

    for c in root_of(collection)["children"]:
        walk(c)
    return sorted(out)


# ------------------------------------------------------------------------------------------ 1: dirty marks
bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
check("tracking is on with the add-on registered", sync._tracking)
scene = bpy.context.scene
cols = {}
for cname, n in (("A", 2), ("B", 2)):
    col = bpy.data.collections.new(cname)
    scene.collection.children.link(col)
    cols[cname] = col
    for i in range(n):
        me = bpy.data.meshes.new(f"{cname}{i}")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(me)
        bm.free()
        o = bpy.data.objects.new(f"{cname}{i}", me)
        o.location = (i * 3, 0 if cname == "A" else 5, 0)
        col.objects.link(o)
A, B = cols["A"], cols["B"]

for label in ("first", "second", "third"):  # root created, then known; new uids mark objects dirty once
    run(f"A {label}", A)
    run(f"B {label}", B)
st = run("A no-op", A)
check("A no-op reuses both objects", st.get("reused") == 2 and not st.get("meshes imported"), st)
st = run("B no-op", B)
check("B no-op reuses both objects", st.get("reused") == 2 and not st.get("meshes imported"), st)

b0 = bpy.data.objects["B0"]
b0.data.vertices[0].co.z += 0.7
b0.data.update()
st = run("A after editing B0", A)
check("syncing A doesn't convert anything (B0 isn't in A)", st.get("reused") == 2, st)
st = run("B after A was synced", B)
check("B0's edit is still sent on the next sync of B", st.get("reused") == 1 and st.get("meshes imported") == 1, st)
st = run("B again", B)
check("and only once", st.get("reused") == 2 and not st.get("meshes imported"), st)
mats_b = [s["name"] for s in WORLD.slots.values() if (s["tag"] or "").startswith("rb:mat:")
          and WORLD.slots[s["parent"]]["parent"] in WORLD.slots
          and WORLD.slots[WORLD.slots[WORLD.slots[s["parent"]]["parent"]]["parent"]]["name"] == "ResoBuild: B"]
check("reused objects keep their (default) material alive", len(mats_b) == 1, mats_b)

# an object in both collections, edited once: each collection converts it once
shared = bpy.data.objects["A1"]
B.objects.link(shared)
run("B with A1 linked in", B)
run("B with A1 linked in, again", B)
st = run("A settle", A)  # linking into B re-evaluates every object, so A converts once too
check("relinking keeps A's edits pending for A (not consumed by B's syncs)", not st.get("reused"), st)
shared.data.vertices[0].co.z += 0.4
shared.data.update()
st = run("B after editing shared A1", B)
check("B converts the shared object", st.get("reused") == 2 and st.get("meshes imported") == 1, st)
st = run("A after editing shared A1", A)
check("A converts it too (its own mark)", st.get("reused") == 1, st)
st = run("A no-op", A)
check("A no-op afterwards", st.get("reused") == 2, st)

# failed sync keeps the edit pending
b1 = bpy.data.objects["B1"]
b1.data.vertices[0].co.z += 0.5
b1.data.update()
WORLD.fail_next_batch = True
try:
    run("B with a link failure", B)
    check("the simulated failure raises", False)
except rlink.LinkError:
    check("the simulated failure raises", True)
st = run("B retry", B)
check("the retry still converts B1", st.get("reused") == 2 and st.get("meshes imported") == 1, st)
st = run("B no-op", B)
check("B no-op after the retry", st.get("reused") == 3, st)

# ------------------------------------------------------------------------------------------ 2: excluded objects
resobuild.unregister()
bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene
bpy.ops.resobuild.add_terrain(size=48, height=12, preset="NONE")
terrain = bpy.context.active_object

src = bpy.data.collections.new("Trees")
scene.collection.children.link(src)
green = bpy.data.materials.new("Leaves")
for i, h in enumerate((3.0, 4.5)):
    bpy.ops.mesh.primitive_cone_add(vertices=6, radius1=1.0, depth=h, location=(0, 0, h / 2))
    o = bpy.context.active_object
    o.name = f"Tree{i}"
    o.data.materials.append(green)
    for c in o.users_collection:
        c.objects.unlink(o)
    src.objects.link(o)
bpy.context.view_layer.layer_collection.children["Trees"].exclude = True

# a render-disabled collection nested in a visible one, and one more visible object beside it
props = bpy.data.collections.new("Props")
scene.collection.children.link(props)
bpy.ops.mesh.primitive_cube_add(location=(5, 5, 1))
crate = bpy.context.active_object
crate.name = "Crate"
for c in crate.users_collection:
    c.objects.unlink(crate)
props.objects.link(crate)
hidden = bpy.data.collections.new("Hidden")
props.children.link(hidden)
hidden.hide_render = True
bpy.ops.mesh.primitive_cube_add(location=(-5, 5, 1))
ghost = bpy.context.active_object
ghost.name = "Ghost"
for c in ghost.users_collection:
    c.objects.unlink(ghost)
hidden.objects.link(ghost)

sc = scatter.add_scatter(bpy.context, terrain, src, name="Forest", density=0.05, min_distance=2.5, seed=3,
                         mode="INSTANCES")

picked = {o.name for o in sync.synced_objects(scene.collection)}
check("scene sync picks the visible objects", {terrain.name, sc.name, "Crate"} <= picked, picked)
check("scene sync skips objects in excluded collections", not picked & {"Tree0", "Tree1"}, picked)
check("scene sync skips objects in render-disabled collections", "Ghost" not in picked, picked)
check("picking the excluded collection itself syncs its objects",
      {o.name for o in sync.synced_objects(src)} == {"Tree0", "Tree1"})
props.objects.link(bpy.data.objects["Tree1"])
picked = {o.name for o in sync.synced_objects(scene.collection)}
check("an object also linked to a visible collection is synced", "Tree1" in picked, picked)
props.objects.unlink(bpy.data.objects["Tree1"])

st = run("scene sync", scene.collection)
names = object_slot_names(scene.collection)
check("no standalone slots for the tree sources or the hidden object",
      not set(names) & {"Tree0", "Tree1", "Ghost"}, names)
check("the visible objects have slots", {terrain.name, sc.name, "Crate"} <= set(names), names)
insts = [s for s in WORLD.slots.values() if (s["tag"] or "").startswith("rb:inst:")
         and s["parent"] in WORLD.slots and WORLD.slots[s["parent"]]["name"] == sc.name]
check("the scatter layer still instances the trees", len(insts) > 0 and st.get("instances sent", 0) == len(insts),
      (len(insts), st))
renderers = [WORLD.comps[c] for s in insts for c in s["components"] if WORLD.comps[c]["type"].endswith("MeshRenderer")]
meshes = {r["members"]["Mesh"]["targetId"] for r in renderers}
check("instances render the tree meshes (2 shared assets)", len(renderers) == len(insts) and len(meshes) == 2,
      (len(renderers), len(meshes)))
check("those meshes exist as assets", all(m in WORLD.comps for m in meshes))
mats = [s["name"] for s in WORLD.slots.values() if (s["tag"] or "").startswith("rb:mat:")]
check("the trees' material is synced", "Leaves" in mats, mats)
run("scene resync", scene.collection)
st = run("scene no-op", scene.collection)
check("scene no-op sends nothing new", not st.get("instances sent") and not st.get("meshes imported")
      and not st.get("created"), st)

print("RESULT " + ("PASS" if not failures else f"FAIL {failures}"))
sys.exit(1 if failures else 0)
