"""The Resonite World collection against the fake world: Fetch World and Send Moves.

  blender -b --factory-startup --python tools/test_worldview.py

- Which root children get a stand-in (ResoBuild builds, users, system slots, inspectors, UI, ProtoFlux nodes,
  inactive, temporary and empty slots don't), and what kind: shapes, images, lights, collider bounds, markers.
- Places round-trip Blender <-> Resonite exactly (rotation and non-uniform scale), shapes sit where their renderers are,
  a quad faces like Resonite's, lights keep type, range, brightness and direction.
- Sync, diagnostics and the bake leave the stand-ins alone.
- Locked stand-ins are never sent; a move goes only for the changed unlocked one; one moved in Resonite since the fetch
  is skipped; a place that doesn't stick locks the item (Moves Itself); fetch conflicts go to Resonite.
- After the slot ids change (a new session) the stand-ins are found again; items gone are marked, hidden ones stay
  hidden, a deleted stand-in comes back; nothing in the world is ever removed or changed apart from the moves.
"""
import hashlib
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fakeworld import URL, WORLD, sync  # noqa: E402
import resobuild  # noqa: E402
from resobuild import convert, diagnostics, lamps, lightbake, link as rlink, reconnect, worldview  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


# ------------------------------------------------------------------------------------------ the world's contents
def v3(x, y, z, t="float3"):
    return {"$type": t, "value": {"x": x, "y": y, "z": z}}


def v2(x, y):
    return {"$type": "float2", "value": {"x": x, "y": y}}


def val(v, t):
    return {"$type": t, "value": v}


def ref(i):
    return {"$type": "reference", "targetId": i}


def colour(r, g, b):
    return {"$type": "colorX", "value": {"r": r, "g": g, "b": b, "a": 1.0, "profile": "sRGB"}}


def renderer(sid, mesh_id, mat_id=None):
    return WORLD.add_foreign_component(sid, "MeshRenderer", {
        "Enabled": val(True, "bool"), "Mesh": ref(mesh_id),
        "Materials": {"$type": "list", "elements": [ref(mat_id)] if mat_id else []}})


def shape(sid, kind, members, tint=None):
    mesh = WORLD.add_foreign_component(sid, kind, members)
    mat = WORLD.add_foreign_component(sid, "PBS_Metallic", {"AlbedoColor": colour(*tint)}) if tint else None
    renderer(sid, mesh, mat)
    return mesh


tmp = tempfile.mkdtemp(prefix="rb_worldview_")
data_dir, cache_dir = os.path.join(tmp, "data"), os.path.join(tmp, "cache")
os.makedirs(os.path.join(data_dir, "Assets"))
os.makedirs(cache_dir)
worldview.default_folders = lambda: (data_dir, cache_dir)
worldview.Images.INDEX = os.path.join(tmp, "index.json")
worldview.READBACK_DELAY = 0
pixels = np.zeros((2, 4, 4), np.uint8)
pixels[..., 0], pixels[..., 3] = 255, 255
png = convert.png_file(pixels)
shutil.copy(png, os.path.join(data_dir, "Assets", "LocalPicture.png"))
pixels[..., 1] = 255
shutil.copy(convert.png_file(pixels), os.path.join(cache_dir, "0123abcd-download.png"))
with open(os.path.join(cache_dir, "0123abcd-download.png"), "rb") as fh:
    cloud = hashlib.sha256(fh.read()).hexdigest()

bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene
scene.reso_url = URL

# a build of the user's own, so the world has a ResoBuild root
mine = bpy.data.objects.new("MyCube", bpy.data.meshes.new("MyCube"))
mine.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
scene.collection.objects.link(mine)
sync.sync(URL, scene.collection, log=lambda *a: None)

# skipped
WORLD.add_foreign("Assets")
WORLD.add_foreign("__TEMP", persistent=False)
WORLD.add_foreign("Undo Manager", components=[("Undo.UndoManager", {})], persistent=False)
user = WORLD.add_foreign("User Someone (ID1)", components=[("UserRoot", {})], persistent=False)
shape(user, "BoxMesh", {"Size": v3(1, 1, 1)})
insp = WORLD.add_foreign("Inspector", tag="Developer", components=[("SceneInspector", {}), ("UIX.Canvas", {})])
shape(insp, "QuadMesh", {"Size": v2(1, 1)})
ui = WORLD.add_foreign("EmptyObject", components=[("UIX.RectTransform", {}), ("UIX.Text", {})])
node = WORLD.add_foreign("ValueInput`1", components=[
    ("[ProtoFluxBindings]FrooxEngine.ProtoFlux.Runtimes.Execution.Nodes.ValueInput<float>", {}), ("Grabbable", {})])
shape(WORLD.add_foreign("Visual", parent=node), "BoxMesh", {"Size": v3(1, 1, 1)})
off = WORLD.add_foreign("Switched Off", active=False)
shape(off, "BoxMesh", {"Size": v3(1, 1, 1)})
temp = WORLD.add_foreign("Not Saved", persistent=False)
shape(temp, "BoxMesh", {"Size": v3(1, 1, 1)})
WORLD.add_foreign("Holder", components=[("InventoryItem", {}), ("GrabbableReparentBlock", {})])
fx = WORLD.add_foreign("Sparkles")
WORLD.add_foreign_component(WORLD.add_foreign("INJECTED LegacyAdapters", parent=fx, tag="AUTO_INJECTED",
                                              components=[("PhotonDust.LegacyLightsModuleAdapter", {})]), "Light", {})

# kept
q = Quaternion(Vector((0.3, 1.0, -0.4)).normalized(), 0.7)
ROT = (q.x, q.y, q.z, q.w)
box = WORLD.add_foreign("Crate <color=red>A</color>", components=[("Grabbable", {})], position=(3.25, 1.5, -7.0),
                        rotation=ROT, scale=(1.5, 0.5, 2.0))
shape(box, "BoxMesh", {"Size": v3(1, 2, 3)}, tint=(1.0, 0.5, 0.0))
ball = WORLD.add_foreign("Ball", parent=box, position=(0, 1, 0))
shape(ball, "SphereMesh", {"Radius": val(0.25, "float")})
pole = WORLD.add_foreign("Pole", parent=box, position=(0, 0, 2), rotation=(0, 0, 0.7071068, 0.7071068))
shape(pole, "CylinderMesh", {"Radius": val(0.1, "float"), "Height": val(2.0, "float")})

picture = WORLD.add_foreign("Photo.png", components=[("Grabbable", {})], position=(-2, 1.2, 4),
                            rotation=(0, 0.3826834, 0, 0.9238795))
tex = WORLD.add_foreign_component(picture, "StaticTexture2D", {"URL": val("local://machine/LocalPicture.png", "Uri")})
mat = WORLD.add_foreign_component(picture, "UnlitMaterial", {"Texture": ref(tex), "TintColor": colour(1, 1, 1)})
quad = WORLD.add_foreign_component(picture, "QuadMesh", {"Size": v2(2.0, 1.0)})
renderer(picture, quad, mat)

poster = WORLD.add_foreign("Poster", position=(5, 2, 5))
tex2 = WORLD.add_foreign_component(poster, "StaticTexture2D", {"URL": val(f"resdb:///{cloud}.png", "Uri")})
mat2 = WORLD.add_foreign_component(poster, "UnlitMaterial", {"Texture": ref(tex2)})
renderer(poster, WORLD.add_foreign_component(poster, "QuadMesh", {"Size": v2(1.0, 1.5)}), mat2)

lost = WORLD.add_foreign("Lost Picture", position=(6, 2, 5))
tex3 = WORLD.add_foreign_component(lost, "StaticTexture2D", {"URL": val("local://machine/Missing.png", "Uri")})
mat3 = WORLD.add_foreign_component(lost, "UnlitMaterial", {"Texture": ref(tex3)})
renderer(lost, WORLD.add_foreign_component(lost, "QuadMesh", {"Size": v2(0.5, 2.0)}), mat3)

lamp = WORLD.add_foreign("Spot Lamp", components=[("Grabbable", {})], position=(0, 3, 0), scale=(2, 2, 2))
head = WORLD.add_foreign("Head", parent=lamp, position=(0, 0.5, 0), rotation=(0.5, 0, 0, 0.8660254))
WORLD.add_foreign_component(head, "Light", {
    "LightType": {"$type": "enum", "value": "Spot", "enumType": "LightType"}, "Intensity": val(1.5, "float"),
    "Color": colour(1.0, 0.8, 0.6), "Range": val(5.0, "float"), "SpotAngle": val(40.0, "float"),
    "ShadowType": {"$type": "enum", "value": "Hard", "enumType": "ShadowType"}})

model = WORLD.add_foreign("Chair.glb", components=[("ObjectRoot", {}), ("Grabbable", {})], position=(1, 0, 1))
body = WORLD.add_foreign("Body", parent=model, position=(2, 0, 0))
renderer(body, WORLD.add_foreign_component(body, "StaticMesh", {"URL": val("resdb:///abc.meshx", "Uri")}))
WORLD.add_foreign_component(body, "BoxCollider", {"Size": v3(1, 1, 1), "Offset": v3(0, 0.5, 0)})

statue = WORLD.add_foreign("Statue.glb", components=[("ObjectRoot", {})], position=(-4, 0, -4))
renderer(statue, WORLD.add_foreign_component(statue, "StaticMesh", {"URL": val("resdb:///def.meshx", "Uri")}))

spinner = WORLD.add_foreign("Spinner", position=(0, 1, 9))
shape(spinner, "BoxMesh", {"Size": v3(0.5, 0.5, 0.5)})
WORLD.driven.add(spinner)
twin_a = WORLD.add_foreign("Cup", position=(10, 0, 0))
shape(twin_a, "SphereMesh", {"Radius": val(0.1, "float")})
twin_b = WORLD.add_foreign("Cup", position=(12, 0, 0))
shape(twin_b, "SphereMesh", {"Radius": val(0.1, "float")})

FOREIGN = {sid for sid in WORLD.slots if sid.startswith("Reso_")}
before = {sid: dict(WORLD.slots[sid]) for sid in FOREIGN}


def fetch():
    notes = []
    r = worldview.fetch(bpy.context, URL, notes.append)
    bpy.context.view_layer.update()
    return r, notes


def send():
    notes = []
    r = worldview.send_moves(bpy.context, URL, notes.append)
    bpy.context.view_layer.update()
    return r, notes


def standin(name):
    return next((o for o in worldview.standins(scene) if o.reso_world.slot_name == name), None)


def world_place(sid):
    return reconnect.matrix(WORLD.node(sid, 0, False))


def reso_local(obj):
    """The stand-in mesh's vertices in Resonite's axes, in the item's space."""
    return np.array([tuple(convert.C @ v.co) for v in obj.data.vertices])


# ------------------------------------------------------------------------------------------ fetch
report, _ = fetch()
print("fetch:", report)
names = {o.reso_world.slot_name for o in worldview.standins(scene)}
check("the kept items get stand-ins", names == {"Crate <color=red>A</color>", "Photo.png", "Poster", "Lost Picture",
                                                "Spot Lamp", "Chair.glb", "Statue.glb", "Spinner", "Cup"}, names)
check("two items with one name get one stand-in each", len([o for o in worldview.standins(scene)
                                                              if o.reso_world.slot_name == "Cup"]) == 2)
sk = report["skipped"]
check("skipped: builds, users, system, inspectors, UI, ProtoFlux, inactive, temporary, empty",
      sk.get("ResoBuild build") == 1 and sk.get("user") == 1 and sk.get("world system") == 3
      and sk.get("inspector") == 1 and sk.get("UI panel") == 1 and sk.get("ProtoFlux node") == 1
      and sk.get("inactive") == 1 and sk.get("not saved with the world") == 1 and sk.get("nothing to show") == 2, sk)
check("the collection is made once and marked", len([c for c in bpy.data.collections if c.get(worldview.MARKER)]) == 1
      and worldview.collection(scene).name == worldview.COLLECTION)
kinds = {o.reso_world.slot_name: o.reso_world.kind for o in worldview.standins(scene)}
check("kinds", kinds["Crate <color=red>A</color>"] == "shape" and kinds["Photo.png"] == "image"
      and kinds["Spot Lamp"] == "light" and kinds["Chair.glb"] == "bounds" and kinds["Statue.glb"] == "marker", kinds)
crate = standin("Crate <color=red>A</color>")
check("names lose their rich-text tags", crate.name == "Crate A", crate.name)
check("nothing is pending after a fetch", not any(worldview.pending(o) for o in worldview.standins(scene)))
check("every stand-in starts locked and out of the bake",
      all(not o.reso_world.allow_moves and o.hide_render and o.lock_location[0] for o in worldview.standins(scene)))
for o in worldview.standins(scene):
    sid = o.reso_world.slot_id
    check(f"{o.name}: its place round-trips", reconnect.same(convert.to_reso_matrix(o.matrix_world), world_place(sid))
          and reconnect.same(reconnect.compose(*convert.transform(o.matrix_world)), world_place(sid)))

# shapes where their renderers are
pts = reso_local(crate)
box_pts = pts[(np.abs(pts[:, 0]) > 0.45) & (np.abs(pts[:, 2]) > 1.45) & (np.abs(pts[:, 2]) < 1.6)]
check("the box has its size", np.allclose(np.abs(box_pts), (0.5, 1.0, 1.5), atol=1e-5), box_pts[:4])
ball_pts = pts[np.linalg.norm(pts - (0, 1, 0), axis=1) < 0.26]
check("the child sphere sits on its slot", len(ball_pts) > 20
      and np.allclose(np.linalg.norm(ball_pts - (0, 1, 0), axis=1), 0.25, atol=1e-4))
pole_pts = pts[pts[:, 2] > 1.75]
check("the turned cylinder lies along X", np.allclose([pole_pts[:, 0].min(), pole_pts[:, 0].max()], [-1, 1], atol=1e-4)
      and np.abs(pole_pts[:, 1]).max() < 0.101, (pole_pts.min(axis=0), pole_pts.max(axis=0)))
check("the box gets its material's colour", any(abs(m.diffuse_color[1] - 0.214) < 0.01 for m in crate.data.materials),
      [tuple(m.diffuse_color) for m in crate.data.materials])

photo = standin("Photo.png")
pts = reso_local(photo)
check("the quad has its size, flat in its XY plane", np.allclose(np.sort(np.abs(pts), axis=0)[-1], (1.0, 0.5, 0.0),
                                                                atol=1e-5) and np.abs(pts[:, 2]).max() < 1e-6)
normal = convert.C.to_3x3() @ photo.data.polygons[0].normal
check("the quad faces -Z, like Resonite's", (normal - Vector((0, 0, -1))).length < 1e-5, normal)
uv = photo.data.uv_layers.active.data
corner = {tuple(np.round(convert.C @ photo.data.vertices[l.vertex_index].co, 4)[:2]): tuple(uv[l.index].uv)
          for l in photo.data.loops}
check("its UVs: (0, 0) bottom left, (1, 1) top right",
      corner[(1.0, 0.5)] == (1.0, 1.0) and corner[(-1.0, -0.5)] == (0.0, 0.0),
      corner)
img = next((n.image for m in photo.data.materials for n in m.node_tree.nodes if n.type == "TEX_IMAGE"), None)
check("a local:// picture is read from the data folder",
      img is not None and os.path.basename(img.filepath) == "LocalPicture.png")
img = next((n.image for m in standin("Poster").data.materials for n in m.node_tree.nodes if n.type == "TEX_IMAGE"),
           None)
check("a resdb:/// picture is found by its content", img is not None and "0123abcd" in img.filepath)
lost_obj = standin("Lost Picture")
check("a picture that isn't there: a plain plane with the quad's shape",
      not any(n.type == "TEX_IMAGE" for m in lost_obj.data.materials for n in m.node_tree.nodes)
      and np.allclose(np.sort(np.abs(reso_local(lost_obj)), axis=0)[-1], (0.25, 1.0, 0.0), atol=1e-5))
check("pictures found and missing are counted", report["images found"] == 2 and report["images missing"] == 1, report)

chair = standin("Chair.glb")
pts = reso_local(chair)
check("a model without shapes: a wire box of its colliders", chair.display_type == "WIRE"
      and np.allclose(pts.min(axis=0), (1.5, 0.0, -0.5), atol=1e-5)
      and np.allclose(pts.max(axis=0), (2.5, 1.0, 0.5), atol=1e-5),
      (pts.min(axis=0), pts.max(axis=0)))
statue_obj = standin("Statue.glb")
check("and without colliders: a small cube", statue_obj.type == "EMPTY" and statue_obj.empty_display_type == "CUBE")

spot_item = standin("Spot Lamp")
kids = [c for c in spot_item.children if c.get(worldview.MARKER) == "part"]
check("a Light becomes a lamp under its item",
      len(kids) == 1 and kids[0].type == "LIGHT" and kids[0].data.type == "SPOT")
spot = kids[0]
spec = lamps.live_light(spot)
check("type, range (scaled), angle, shadows", spec["type"] == "Spot" and abs(spec["range"] - 10.0) < 1e-3
      and abs(spec["angle"] - 40.0) < 1e-3 and spec["shadows"], spec)
check("its brightness comes back the same", abs(spec["intensity"] - 1.5) < 1e-3, spec["intensity"])
check("and its colour", np.allclose(spec["colour"], (1.0, 0.8, 0.6), atol=2e-3), spec["colour"])
head_world = world_place(lamp) @ world_place(head)
shine = (convert.C_INV.to_3x3() @ (head_world.to_3x3() @ Vector((0, 0, 1)))).normalized()
down = (spot.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()
check("it shines the same way", (shine - down).length < 1e-4, (shine, down))
check("its range shows in the viewport", len(lamps.range_lines(spot)) > 0)
check("it is out of the bake and can't be picked on its own", spot.hide_render and spot.hide_select)

# ------------------------------------------------------------------------------------------ left alone by the rest
crate.reso_world.in_bake = True
check("In Bake lets the bake see an item and its lamps", not crate.hide_render)
spot_item.reso_world.in_bake = True
check("a lamp in the bake counts as Live", spot in lightbake.live_lamps(scene) and not spot.hide_render)
spot_item.reso_world.in_bake = False
check("and not when it is out", spot not in lightbake.live_lamps(scene))
check("stand-ins can't be baked", not lightbake.can_bake(crate))
check("sync sends none of them", sync.synced_objects(scene.collection) == [mine],
      [o.name for o in sync.synced_objects(scene.collection)])
check("not even with the collection picked", sync.synced_objects(worldview.collection(scene)) == [])
writes = len(WORLD.writes)
st = sync.sync(URL, scene.collection, log=lambda *a: None)
check("a sync changes nothing for them", not any(i in FOREIGN for _, i in WORLD.writes[writes:]), WORLD.writes[writes:])
r = diagnostics.analyze(scene.collection)
check("diagnostics count none of them", [o.name for o in r.objects] == ["MyCube"], [o.name for o in r.objects])
crate.reso_world.in_bake = False

# ------------------------------------------------------------------------------------------ moves
writes = len(WORLD.writes)
crate.location.x += 5  # a script gets past the locks
r, _ = send()
check("a locked item is never sent", r["sent"] == 0 and len(WORLD.writes) == writes, r)
fetch()
check("and a fetch puts it back where Resonite has it", reconnect.same(convert.to_reso_matrix(crate.matrix_world),
                                                                       world_place(box)))

cup_a, cup_b = standin("Cup"), [o for o in worldview.standins(scene) if o.reso_world.slot_name == "Cup"][1]
crate.reso_world.allow_moves = True
cup_a.reso_world.allow_moves = True
check("unlocking frees the transform", not crate.lock_location[0])
crate.matrix_world = Matrix.Translation((1, 2, 3)) @ crate.matrix_world @ Matrix.Rotation(0.3, 4, "Z")
bpy.context.view_layer.update()
check("one move is pending", worldview.summary(scene)["pending"] == 1, worldview.summary(scene))
want = convert.transform(crate.matrix_world)
writes = len(WORLD.writes)
r, _ = send()
sent = WORLD.writes[writes:]
check("only the moved unlocked item is sent, as one slot update",
      r["sent"] == 1 and sent == [("updateSlot", box)], (r, sent))
check("with its new place", reconnect.same(world_place(box), reconnect.compose(*want)))
check("nothing pending afterwards", not worldview.pending(crate) and worldview.summary(scene)["pending"] == 0)
check("its children were not touched", WORLD.slots[ball]["position"] == before[ball]["position"])
r, _ = fetch()
check("the next fetch sees no move in Resonite", r["moved in Resonite"] == 0 and not worldview.pending(crate), r)

# moved in Resonite after the fetch
crate.location.z += 1
bpy.context.view_layer.update()
WORLD.slots[box]["position"] = {"x": 0.0, "y": 0.0, "z": 0.0}
writes = len(WORLD.writes)
r, notes = send()
check("an item moved in Resonite since the fetch is skipped", r["sent"] == 0 and r["moved in Resonite"] == [crate.name]
      and len(WORLD.writes) == writes, (r, notes))
r, notes = fetch()
check("a fetch then reports the conflict and keeps Resonite's place", r["conflicts"] == ["Crate <color=red>A</color>"]
      and reconnect.same(convert.to_reso_matrix(crate.matrix_world), world_place(box)), r)

# an unsent move survives a fetch when Resonite didn't move it
crate.location.y += 2
bpy.context.view_layer.update()
held = crate.matrix_world.copy()
fetch()
check("an unsent Blender move survives a fetch", worldview.pending(crate)
      and reconnect.same(convert.to_reso_matrix(crate.matrix_world), convert.to_reso_matrix(held)))
r, _ = send()
check("and is sent after it", r["sent"] == 1 and not worldview.pending(crate))

# a place that doesn't stick
spin = standin("Spinner")
spin.reso_world.allow_moves = True
spin.location.x += 3
bpy.context.view_layer.update()
r, notes = send()
check("a driven item: sent, didn't stick, locked as Moves Itself", r["moves itself"] == [spin.name]
      and spin.reso_world.status == "MOVES_ITSELF" and not spin.reso_world.allow_moves and spin.lock_location[0],
      (r, notes))
check("its stand-in goes back to Resonite's place",
      reconnect.same(convert.to_reso_matrix(spin.matrix_world), world_place(spinner)) and not worldview.pending(spin))

# hidden
cup_b.reso_world.hide = True
check("Hide hides the stand-in and its moves", cup_b.hide_viewport and not worldview.pending(cup_b))
cup_b.reso_world.allow_moves = True
cup_b.location.x += 1
bpy.context.view_layer.update()
r, _ = send()
check("a hidden item isn't sent", r["sent"] == 0, r)

# ------------------------------------------------------------------------------------------ a new session: new ids
def renumber():
    """What a new Resonite session does: every slot and component gets another id."""
    new = {i: f"Reso_{next(WORLD.ids):X}" for i in list(WORLD.slots) + list(WORLD.comps) if i.startswith("Reso_")}

    def remap(x):
        if isinstance(x, dict):
            return {k: (new.get(v, v) if k == "targetId" else remap(v)) for k, v in x.items()}
        if isinstance(x, list):
            return [remap(e) for e in x]
        return x

    WORLD.slots = {new.get(k, k): {**s, "id": new.get(k, k), "parent": new.get(s["parent"], s["parent"]),
                                   "children": [new.get(c, c) for c in s["children"]],
                                   "components": [new.get(c, c) for c in s["components"]]}
                   for k, s in WORLD.slots.items()}
    WORLD.comps = {new.get(k, k): {**c, "slot": new.get(c["slot"], c["slot"]), "members": remap(c["members"])}
                   for k, c in WORLD.comps.items()}
    WORLD.driven = {new.get(i, i) for i in WORLD.driven}
    return new


objs_before = {o.name: o.reso_world.slot_id for o in worldview.standins(scene)}
cup_b.reso_world.hide = False
cup_b.location.x -= 1
cup_b.reso_world.allow_moves = False
bpy.context.view_layer.update()
cup_b.reso_world.hide = True
new_ids = renumber()
FOREIGN |= {new_ids.get(i, i) for i in FOREIGN}
box, picture, twin_a, twin_b, ball = (new_ids[x] for x in (box, picture, twin_a, twin_b, ball))
r, _ = fetch()
after = {o.name: o.reso_world.slot_id for o in worldview.standins(scene)}
check("after the ids change every stand-in is found again", r["new"] == 0 and r["gone"] == 0
      and set(after) == set(objs_before) and all(after[n] == new_ids[objs_before[n]] for n in after), (r, after))
check("the twins keep their own stand-ins", after[cup_a.name] == twin_a and after[cup_b.name] == twin_b)
check("settings stay: unlocked, hidden", crate.reso_world.allow_moves and cup_b.reso_world.hide and cup_b.hide_viewport)

# gone, and deleted in Blender
WORLD.remove(picture)
r, _ = fetch()
check("an item no longer in the world is marked Gone", r["gone"] == 1 and photo.reso_world.status == "GONE"
      and photo.lock_location[0] and not worldview.pending(photo), r)
check("and nothing else changes", worldview.summary(scene)["items"] == 10)
bpy.data.objects.remove(statue_obj)
r, _ = fetch()
check("a stand-in deleted in Blender comes back with the next fetch",
      r["new"] == 1 and standin("Statue.glb") is not None
      and standin("Statue.glb").reso_world.status == "OK")
check("Remove Gone removes only gone stand-ins", worldview.clear_gone(scene) == 1 and standin("Photo.png") is None
      and len(worldview.standins(scene)) == 9)

# a stand-in whose item changed what it holds turns into the right kind
WORLD.comps = {k: c for k, c in WORLD.comps.items() if not (c["slot"] == box)}
WORLD.slots[box]["components"] = []
for ch in list(WORLD.slots[box]["children"]):
    WORLD.remove(ch)
renderer(box, WORLD.add_foreign_component(box, "StaticMesh", {}))
fetch()
crate = standin("Crate <color=red>A</color>")
check("a stand-in follows its item's content (mesh to marker) and keeps its settings",
      crate.type == "EMPTY" and crate.reso_world.allow_moves, crate.type)

# ------------------------------------------------------------------------------------------ the world untouched
foreign_writes = [(t, i) for t, i in WORLD.writes if i in FOREIGN]
check("nothing in the world but slot moves was ever written", all(t == "updateSlot" for t, _ in foreign_writes),
      foreign_writes)
check("no tag was written into a world item", all(WORLD.slots[i]["tag"] in (None, "Developer", "AUTO_INJECTED")
                                                  for i in FOREIGN if i in WORLD.slots))

# ------------------------------------------------------------------------------------------ panel and operators
check("Fetch World runs", bpy.ops.resobuild.world_fetch() == {"FINISHED"})
check("Send Moves runs", bpy.ops.resobuild.world_send() == {"FINISHED"})
check("selecting an item", bpy.ops.resobuild.world_select(name=crate.name) == {"FINISHED"}
      and bpy.context.view_layer.objects.active == crate)
layout = MagicMock()
worldview.RESOBUILD_PT_world.draw(SimpleNamespace(layout=layout), bpy.context)
check("the panel draws", len(layout.mock_calls) > 20)
scene.reso_url = "ws://localhost:1"
worldview.Link = rlink.Link
try:
    refused = bpy.ops.resobuild.world_fetch() == {"CANCELLED"}
except RuntimeError:  # an error report raises in background mode
    refused = True
check("no Resonite: the fetch reports it", refused and scene.reso_world_status.startswith("ResoniteLink"))

resobuild.unregister()
resobuild.register()
resobuild.unregister()
shutil.rmtree(tmp, ignore_errors=True)
print("RESULT PASS" if not failures else f"RESULT FAIL {failures}")
