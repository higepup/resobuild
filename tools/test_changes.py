"""Change tracking test against a running Resonite: resyncs reuse unchanged objects without converting them.

  blender -b --factory-startup --python tools/test_changes.py -- ws://localhost:PORT

Ends with a full-conversion sync (tracking off) that must find nothing to change, which shows the reuse path
left the world exactly as a full sync would.
"""
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import scatter, sync, water  # noqa: E402
from resobuild.link import Link  # noqa: E402

URL = next(a for a in sys.argv if a.startswith("ws://"))
failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def run(label, **kw):
    t = time.perf_counter()
    st = sync.sync(URL, world, **kw)
    print(f"{label}: {st} ({time.perf_counter() - t:.2f} s)")
    return st


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
check("tracking is on with the add-on registered", sync._tracking)
world = bpy.data.collections.new("World")
bpy.context.scene.collection.children.link(world)
bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection.children["World"]
bpy.ops.resobuild.add_terrain(size=96, preset="ISLAND")
terrain = bpy.context.active_object
wat = water.add_water(bpy.context, terrain, level=-1.0)
layers = scatter.populate(bpy.context, terrain, seed=2, density=0.5)
n = len(world.all_objects)

run("1 first sync (creates the root)")
run("2 second sync (first with a known root; new IDs mark objects dirty once)")
st = run("3 no-op")
check("no-op reuses every object", st.get("reused") == n and not st.get("chunks sent"), st)

wat.location.z += 0.5
st = run("4 move water (transform only)")
check("transform-only change: one slot update, still nothing converted",
      st.get("updated") == 1 and st.get("reused") == n and not st.get("chunks sent"), st)

terrain.data.vertices[len(terrain.data.vertices) // 3].co.z += 3.0
terrain.data.update()
st = run("5 edit terrain geometry")
expected = n - 1 - len(layers)  # terrain and the scatter layers that read it get converted, water is reused
check("geometry edit converts the terrain and its dependents only", st.get("reused") == expected, (st, expected))
check("and sends only a few chunks", 0 < st.get("chunks sent", 0) <= 4 + 4 * len(layers), st)

wat.reso_lod_cull = 0.05
st = run("6 change a sync setting on water")
check("setting change converts that object", st.get("reused") == n - 1 and st.get("chunks sent", 0) > 0, st)

with Link(URL) as link:  # delete one terrain chunk by hand in-world
    root = next(c for c in link.get_slot("Root", depth=1)["children"]
                if (c.get("name") or {}).get("value") == "ResoBuild: World")
    tree = link.get_slot(root["id"], depth=-1)
    tslot = next(c for c in tree["children"] if (c.get("name") or {}).get("value") == terrain.name)
    victim = next(c for c in tslot["children"] if c["tag"]["value"].startswith("rb:chunk:"))
    link.remove_slot(victim["id"])
st = run("7 after deleting a terrain chunk in Resonite")
check("in-world deletion is noticed and repaired", st.get("chunks sent", 0) >= 1 and st.get("reused") == n - 1, st)

st = run("8 rebuild all", force=True)
check("Rebuild all reuses nothing", not st.get("reused"), st)

sync.set_tracking(False)
st = run("9 full conversion with tracking off")
check("a full sync finds nothing to change", not st.get("chunks sent") and not st.get("updated")
      and not st.get("rebuilt") and not st.get("meshes imported") and not st.get("instances sent"), st)
sync.set_tracking(True)

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
