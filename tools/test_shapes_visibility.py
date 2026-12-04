"""Blendshapes and viewport visibility (no Resonite needed: syncs into an in-memory fake world).

  blender -b --factory-startup --python tools/test_shapes_visibility.py

- Shape keys become blendshapes on a SkinnedMeshRenderer: the mesh is sent with every key at 0 (through the
  modifiers), the key values are its BlendShapeWeights. A value change updates the weights and imports nothing;
  weights lost in-world are repaired by the next sync; measuring the keys leaves their values untouched and
  marks nothing as edited. Chunked objects get their shape keys baked into a plain MeshRenderer.
- Slots follow viewport visibility (eye icon, monitor toggle, a hidden collection) and render visibility;
  collision-only objects only follow render visibility.
"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import resobuild  # noqa: E402
from resobuild import sync  # noqa: E402
from fakeworld import URL, WORLD  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def run(label, collection):
    bpy.context.view_layer.update()
    st = sync.sync(URL, collection, log=lambda *a: None)
    print(f"{label}: {st}")
    return st


def slot(name):
    """The object slot (mesh assets in Assets/Meshes share the object's name)."""
    return next(s for s in WORLD.slots.values() if s["name"] == name and (s["tag"] or "").startswith("rb:obj:"))


def comp(name, type_name):
    s = slot(name)
    return next((WORLD.comps[c] for c in s["components"] if WORLD.comps[c]["type"].endswith("." + type_name)), None)


def weights(name):
    c = comp(name, "SkinnedMeshRenderer")
    return [round(e["value"], 4) for e in c["members"]["BlendShapeWeights"]["elements"]] if c else None


def mesh_obj(name, col, loc=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    o = bpy.context.active_object
    o.name = name
    for c in list(o.users_collection):
        c.objects.unlink(o)
    col.objects.link(o)
    return o


resobuild.register()
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
world = bpy.data.collections.new("World")
bpy.context.scene.collection.children.link(world)

# ------------------------------------------------------------------------------------------ blendshapes
print("blendshapes")
face = mesh_obj("Face", world)
face.shape_key_add(name="Basis")
up = face.shape_key_add(name="Up", from_mix=False)
wide = face.shape_key_add(name="Wide", from_mix=False)
for v in up.data:
    v.co.z += 1.0
for v in wide.data:
    v.co.x *= 2.0
up.value, wide.value = 0.25, 0.0
face.modifiers.new("Bevel", "BEVEL")  # deltas are measured through the modifiers

run("first", world)
run("second (root existed)", world)
header = next(m for m in WORLD.imports if m.get("blendshapes"))
check("mesh is imported with one blendshape per key",
      [b["name"] for b in header["blendshapes"]] == ["Up", "Wide"], header.get("blendshapes"))
check("renderer is a SkinnedMeshRenderer", comp("Face", "SkinnedMeshRenderer") is not None
      and comp("Face", "MeshRenderer") is None)
check("weights are the key values", weights("Face") == [0.25, 0.0], weights("Face"))
check("measuring leaves the key values alone", (round(up.value, 4), round(wide.value, 4)) == (0.25, 0.0))
st = run("no change", world)
check("an unchanged object is reused and its weights left alone",
      st.get("reused") == 1 and not st.get("weights updated") and not st.get("meshes imported"), st)

n_imports = len(WORLD.imports)
up.value, wide.value = 1.0, 0.5
st = run("values changed", world)
check("a value change updates the weights", weights("Face") == [1.0, 0.5], weights("Face"))
check("a value change imports no mesh and rebuilds nothing",
      len(WORLD.imports) == n_imports and not st.get("rebuilt"), st)
st = run("after the value change", world)
check("the next sync reuses it (measuring marked nothing)", st.get("reused") == 1 and not st.get("weights updated"), st)

wide.mute = True
run("muted", world)
check("a muted key weighs 0", weights("Face") == [1.0, 0.0], weights("Face"))

c = comp("Face", "SkinnedMeshRenderer")
c["members"]["BlendShapeWeights"] = {"$type": "list", "elements": []}  # Resonite dropped them while loading
st = run("weights lost in-world", world)
check("weights missing in-world are set again", weights("Face") == [1.0, 0.0], weights("Face"))

# the basis has every key at 0 (top at 1 m, not raised by Up at its value 1.0); Up moves it by 1 m
from resobuild import convert  # noqa: E402
a = convert.mesh_arrays(face, bpy.context.evaluated_depsgraph_get(), blendshapes=True)
check("the basis is sent with every key at 0", abs(float(a.pos[:, 1].max()) - 1.0) < 1e-4, a.pos[:, 1].max())
check("Up's blendshape raises by 1 m", abs(float(a.shapes[0][1][:, 1].max()) - 1.0) < 1e-4,
      a.shapes[0][1][:, 1].max())
check("baked conversion (no blendshapes) follows the current values",
      abs(float(convert.mesh_arrays(face, bpy.context.evaluated_depsgraph_get()).pos[:, 1].max()) - 2.0) < 1e-4)
check("the mesh is sent once for all these value changes",
      sum(1 for m in WORLD.imports if m.get("blendshapes")) == 1,
      sum(1 for m in WORLD.imports if m.get("blendshapes")))

terrain = mesh_obj("Chunky", world, loc=(5, 0, 0))
terrain.shape_key_add(name="Basis")
terrain.shape_key_add(name="Lift", from_mix=False).value = 0.5
terrain.reso_chunk = 1.0
run("chunked", world)
chunk_slots = [s for s in WORLD.slots.values() if (s["tag"] or "").startswith("rb:chunk:")
               and WORLD.slots[s["parent"]]["name"] == "Chunky"]
check("a chunked object bakes its shape keys into plain renderers",
      chunk_slots and all(any(WORLD.comps[c]["type"].endswith(".MeshRenderer") for c in s["components"])
                          for s in chunk_slots), len(chunk_slots))

# ------------------------------------------------------------------------------------------ visibility
print("visibility")
prop = mesh_obj("Prop", world, loc=(0, 5, 0))
col = mesh_obj("Wall_col", world, loc=(0, -5, 0))
run("added", world)
check("visible objects are active", slot("Prop")["isActive"] and slot("Wall_col")["isActive"])

sig = sync.visibility_signature(bpy.context.scene)
prop.hide_set(True)
check("the visibility signature changes with the eye icon", sync.visibility_signature(bpy.context.scene) != sig)
run("eye hidden", world)
check("eye icon hides the slot", not slot("Prop")["isActive"])
prop.hide_set(False)
run("eye shown", world)
check("eye icon shows it again", slot("Prop")["isActive"])

prop.hide_viewport = True
run("monitor hidden", world)
check("viewport toggle hides the slot", not slot("Prop")["isActive"])
prop.hide_viewport = False

sub = bpy.data.collections.new("Props")
world.children.link(sub)
world.objects.unlink(prop)
sub.objects.link(prop)
lc = bpy.context.view_layer.layer_collection.children["World"].children["Props"]
lc.hide_viewport = True
run("collection hidden", world)
check("a hidden collection hides its objects", not slot("Prop")["isActive"])
lc.hide_viewport = False
run("collection shown", world)
check("showing the collection shows them again", slot("Prop")["isActive"])

col.hide_set(True)
run("collider hidden", world)
check("a hidden collision-only object stays active", slot("Wall_col")["isActive"])
col.hide_render = True
run("collider render-disabled", world)
check("render visibility still disables a collision-only object", not slot("Wall_col")["isActive"])

prop.hide_render = True
run("render disabled", world)
check("render visibility disables the slot", not slot("Prop")["isActive"])

resobuild.unregister()
print("RESULT", "PASS" if not failures else f"FAIL {failures}")
