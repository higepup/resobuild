"""End-to-end test of incremental sync against a running Resonite (leaves the test scene in the world).

  blender.exe -b --factory-startup --python tools/test_incremental.py -- ws://localhost:PORT

Each step edits the Blender scene, syncs, and checks what the sync reports and what the world holds.
"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resobuild import sync  # noqa: E402
from resobuild.link import Link, s as sval  # noqa: E402
from spike import build_scene  # noqa: E402

URL = sys.argv[-1]
failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(label)


def world_state():
    """Tags and names under the ResoBuild root, plus the components on each object slot."""
    with Link(URL) as link:
        root = next(c for c in link.get_slot("Root", depth=1)["children"]
                    if (c.get("name") or {}).get("value") == "ResoBuild: World")
        tree = link.get_slot(root["id"], depth=-1, components=True)
    slots = []

    def walk(sl, path):
        name = (sl.get("name") or {}).get("value")
        tag = ((sl.get("tag") or {}).get("value")) or ""
        comps = [c["componentType"].split(".")[-1] for c in sl.get("components") or []]
        slots.append({"path": path + "/" + str(name), "tag": tag, "comps": comps, "id": sl["id"], "raw": sl})
        for ch in sl.get("children") or []:
            walk(ch, path + "/" + str(name))

    walk(tree, "")
    return slots


def obj_slot(ws, name):
    return next(x for x in ws if x["tag"].startswith("rb:obj:") and x["path"].endswith("/" + name))


def run(label, **kw):
    stats = sync.sync(URL, bpy.data.collections["World"], **kw)
    print(f"{label}: {stats}")
    return stats


world = build_scene()

st = run("1 first sync")
check("3 objects created", st.get("created") == 3, st)
ws = world_state()
check("3 meshes in Assets/Meshes", sum(x["tag"].startswith("rb:mesh:") for x in ws) == 3)

st = run("2 no-op sync")
check("nothing changed", st.get("unchanged") == 3 and not st.get("updated") and not st.get("meshes imported"), st)

crate = bpy.data.objects["Crate"]
crate.location.x += 1
st = run("3 move crate")
check("one slot updated, nothing rebuilt", st.get("updated") == 1 and not st.get("rebuilt"), st)
cs = obj_slot(world_state(), "Crate")
check("crate x moved to -3 in Resonite", abs(cs["raw"]["position"]["value"]["x"] + 3) < 1e-4, cs["raw"]["position"])

terrain = bpy.data.objects["Terrain"]
terrain.data.vertices[0].co.z += 2
terrain.data.update()
st = run("4 edit terrain geometry")
check("terrain rebuilt with one new mesh", st.get("rebuilt") == 1 and st.get("meshes imported") == 1, st)
check("old terrain mesh collected", sum(x["tag"].startswith("rb:mesh:") for x in world_state()) == 3)

grass = bpy.data.materials["Grass"]
grass.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 0.8, 0.8, 1)  # hidden by texture
grass["reso_cutout"] = True
st = run("5 grass material -> cutout")
check("material updated in place, no object rebuilt", st.get("materials changed") == 1 and not st.get("rebuilt"), st)

glow = bpy.data.materials["Glow"]
glow["reso_unlit"] = False
st = run("6 pillar material unlit -> lit")
check("pillar renderer rebuilt", st.get("materials changed") == 1 and st.get("rebuilt") == 1, st)
ps = obj_slot(world_state(), "Pillar")
check("pillar still has a renderer", "MeshRenderer" in ps["comps"], ps["comps"])
glow["reso_unlit"] = True  # emission node makes it unlit anyway? (Glow uses Principled; flag decides)

# hand-made content: a slot under the root and a component on the crate slot
with Link(URL) as link:
    ws = world_state()
    root_id = next(x["id"] for x in ws if x["tag"] == "rb:root")
    crate_id = obj_slot(ws, "Crate")["id"]
    hand_slot = link.add_slot(root_id, "Hand-made light")
    link.add_component(hand_slot, "Light")
    link.add_component(crate_id, "Grabbable")

bpy.data.objects.remove(bpy.data.objects["Pillar"])
dup = crate.copy()
dup.data = crate.data
dup.location.y += 3
world.objects.link(dup)
st = run("7 delete pillar, duplicate crate, hand-made content present")
check("pillar removed, duplicate created", st.get("removed") == 1 and st.get("created") == 1, st)
ws = world_state()
check("hand-made slot kept", any(x["path"].endswith("/Hand-made light") for x in ws))
cs = obj_slot(ws, "Crate")
check("hand-added Grabbable on crate kept", "Grabbable" in cs["comps"], cs["comps"])
uids = [x["tag"].split(":")[2] for x in ws if x["tag"].startswith("rb:obj:")]
check("object slots have distinct ids", len(uids) == len(set(uids)) == 3, uids)
check("crate and duplicate share one mesh asset", sum(x["tag"].startswith("rb:mesh:") for x in ws) == 2)
check("Glow material collected", not any(x["tag"].startswith("rb:mat:") and x["path"].endswith("/Glow") for x in ws))

st = run("8 rebuild all", force=True)
check("all rebuilt, nothing imported", st.get("rebuilt") == 3 and not st.get("meshes imported"), st)
ws = world_state()
cs = obj_slot(ws, "Crate")
check("hand-added Grabbable survives rebuild", "Grabbable" in cs["comps"], cs["comps"])

# leave the world tidy: remove the hand-made test slot
with Link(URL) as link:
    link.remove_slot(next(x["id"] for x in ws if x["path"].endswith("/Hand-made light")))

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
