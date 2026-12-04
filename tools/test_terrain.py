"""Terrain test: build terrain with the add-on's operator, render a preview, optionally sync to Resonite.

  blender.exe -b --factory-startup --python tools/test_terrain.py -- --preview out.png
  blender.exe -b --factory-startup --python tools/test_terrain.py -- ws://localhost:PORT [--preview out.png]

Against Resonite it checks: 16 chunks created; a no-op sync sends nothing; raising one corner of the base mesh
re-sends only the chunks it touches; turning chunking off leaves one mesh and no chunk slots.
"""
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import sync  # noqa: E402
from resobuild.link import Link  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
url = next((a for a in args if a.startswith("ws://")), None)
preview = args[args.index("--preview") + 1] if "--preview" in args else None
failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
world = bpy.data.collections.new("World")
bpy.context.scene.collection.children.link(world)
bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection.children["World"]
bpy.ops.resobuild.add_terrain()
terrain = bpy.context.active_object
check("terrain created in World with chunk 16", terrain.name in world.objects and terrain.reso_chunk == 16, terrain.users_collection)

if preview:
    scene = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.location = (46, -46, 40)
    cam.rotation_euler = (math.radians(55), 0, math.radians(45))
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.rotation_euler = (math.radians(40), math.radians(20), math.radians(30))
    scene.collection.objects.link(sun)
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = 960, 640
    scene.world = bpy.data.worlds.new("w")
    scene.world.color = (0.5, 0.65, 0.85)
    scene.render.filepath = os.path.abspath(preview)
    bpy.ops.render.render(write_still=True)
    print("preview written", scene.render.filepath)

if url:
    def run(label, **kw):
        st = sync.sync(url, world, **kw)
        print(f"{label}: {st}")
        return st

    st = run("1 first sync")
    check("16 chunks sent", st.get("chunks sent") == 16, st)
    st = run("2 no-op")
    check("nothing sent", not st.get("chunks sent") and not st.get("meshes imported"), st)

    me = terrain.data  # raise the base grid's corner around (-30, -30): only that chunk area changes
    for v in me.vertices:
        if v.co.x < -26 and v.co.y < -26:
            v.co.z += 3
    me.update()
    st = run("3 raise one corner")
    check("only the touched chunks re-sent (1-4)", 1 <= st.get("chunks sent", 0) <= 4, st)

    with Link(url) as link:
        root = next(c for c in link.get_slot("Root", depth=1)["children"]
                    if (c.get("name") or {}).get("value") == "ResoBuild: World")
        tree = link.get_slot(root["id"], depth=-1, components=True)
    tslot = next(c for c in tree["children"] if ((c.get("tag") or {}).get("value") or "").startswith("rb:obj:"))
    chunks = [c for c in tslot.get("children") or [] if c["tag"]["value"].startswith("rb:chunk:")]
    comps = sorted({x["componentType"].split(".")[-1] for c in chunks for x in c.get("components") or []})
    check("16 chunk slots with renderer, mesh collider and LOD group",
          len(chunks) == 16 and comps == ["LODGroup", "MeshCollider", "MeshRenderer"],
          (len(chunks), comps))
    meshes = next(c for c in tree["children"] if c["tag"]["value"] == "rb:assets")
    nmesh = sum(len(c.get("children") or []) for c in meshes.get("children") or []
                if c["tag"]["value"] == "rb:meshes")
    check("48 mesh assets: 16 chunks x 3 LOD levels (old corner meshes collected)", nmesh == 48, nmesh)

    terrain.reso_chunk = 0
    st = run("4 chunking off")
    with Link(url) as link:
        t = link.get_slot(tslot["id"], depth=1, components=True)
    kids = [c for c in t.get("children") or [] if c["tag"]["value"].startswith("rb:chunk:")]
    tcomps = sorted(x["componentType"].split(".")[-1] for x in t.get("components") or [])
    check("no chunk slots, one renderer on the terrain slot", not kids and "MeshRenderer" in tcomps, (len(kids), tcomps))
    terrain.reso_chunk = 16
    st = run("5 chunking back on")
    check("16 chunks again", st.get("chunks sent") == 16, st)

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
