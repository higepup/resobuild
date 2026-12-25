"""Round terrain (no Resonite needed: syncs into an in-memory fake world).

  blender -b --factory-startup --python tools/test_round.py [-- --preview out.png]

- The base grid is a disc: its rim lies on the circle, every quad is upright and convex, the cell and bounds are
  what the rest of the add-on expects of a grid.
- Resize Terrain keeps the shape and the sculpting (on the rim too), and turns square into round and back.
- Water follows the shape; blended surface layers and a sync work.
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import resobuild  # noqa: E402
from resobuild import splat, stack, sync, terrain, water  # noqa: E402
from fakeworld import URL  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
preview = args[args.index("--preview") + 1] if "--preview" in args else None
failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def base(obj):
    co = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def rim(obj):
    """Indices of the vertices on open edges."""
    keys = np.sort(np.array([p.edge_keys for p in obj.data.polygons]).reshape(-1, 2), axis=1)
    edges, uses = np.unique(keys, axis=0, return_counts=True)
    return np.unique(edges[uses == 1])


print("grid")
for w, d, cell in ((2, 2, 1), (3, 3, 1), (10, 10, 1), (64, 64, 1), (100, 60, 1.5), (300, 300, 2), (7, 7, 0.3)):
    pts, faces = terrain.grid_points(w, d, cell, True)
    q = pts[faces]
    e1, e2 = np.roll(q, -1, axis=1) - q, np.roll(q, -2, axis=1) - np.roll(q, -1, axis=1)
    cross = e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]
    check(f"{w} x {d} m, cell {cell}: upright convex quads", cross.min() > -1e-9, cross.min())
    area = 0.5 * (q[..., 0] * np.roll(q[..., 1], -1, 1) - np.roll(q[..., 0], -1, 1) * q[..., 1]).sum(axis=1)
    check("   no sliver quads", area.min() > 0.15 * cell * cell, area.min() / cell ** 2)
    check("   bounds within a cell of the size", np.abs(np.ptp(pts, axis=0) - (w, d)).max() <= cell + 1e-9,
          np.ptp(pts, axis=0))

resobuild.register()
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
bpy.ops.resobuild.add_terrain(size=64.0, preset="ISLAND", shape="ROUND")
t = bpy.context.active_object
wat = water.add_water(bpy.context, t, level=-3.0)
co = base(t)
r = np.hypot(co[:, 0], co[:, 1])
check("the rim is a circle of radius 32", np.abs(r[rim(t)] - 32).max() < 1e-3, np.abs(r[rim(t)] - 32).max())
check("nothing outside it", r.max() < 32.001, r.max())
check("cell and bounds", stack.grid_cell(t) == 1.0 and stack._bounds(t)[2:] == (64.0, 64.0),
      (stack.grid_cell(t), stack._bounds(t)))
g = splat.grid(t)
check("the blend grid matches", (g.nx, g.ny, g.cell, g.x0) == (64, 64, 1.0, -32.0), g)
wr = np.hypot(*base(wat)[:, :2].T)
check("the water is round too", abs(wr.max() - 32) < 1e-3 and np.abs(wr[rim(wat)] - 32).max() < 1e-3, wr.max())

if preview:
    scene = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.location, cam.rotation_euler = (0, -75, 65), (math.radians(50), 0, 0)
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.rotation_euler = (math.radians(40), math.radians(20), math.radians(30))
    sun.data.energy = 3
    scene.collection.objects.link(sun)
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = 960, 720
    scene.render.filepath = os.path.abspath(preview)
    bpy.ops.render.render(write_still=True)
    for o in (cam, sun):
        bpy.data.objects.remove(o)

print("sync")
t.reso_surface.blend = True
col = t.users_collection[0]
st = sync.sync(URL, col, log=print)
check("chunks sent", st.get("chunks sent", 0) >= 16, st)
st = sync.sync(URL, col, log=print)
check("a second sync sends nothing", not st.get("chunks sent") and not st.get("meshes imported"), st)

print("resize")
for v in t.data.vertices:
    v.co.z = 2.0  # sculpted up everywhere
R = bpy.ops.resobuild.resize_terrain
R(width=64, depth=64, cell=1)  # no shape given: stays round
check("same size: round, all sculpting kept, rim too", t.reso_round and np.abs(base(t)[:, 2] - 2).max() < 1e-4,
      base(t)[:, 2].min())
R(width=64, depth=64, cell=0.5)
check("a finer cell: all sculpting kept, rim too",
      stack.grid_cell(t) == 0.5 and np.abs(base(t)[:, 2] - 2).max() < 1e-4, base(t)[:, 2].min())
R(width=96, depth=96, cell=1)
co = base(t)
r = np.hypot(co[:, 0], co[:, 1])
check("grown: round, sculpted part kept, new ground flat", np.abs(r[rim(t)] - 48).max() < 1e-3
      and np.abs(co[r < 31, 2] - 2).max() < 1e-4 and np.abs(co[r > 33, 2]).max() < 1e-6)
check("the water grew with it", abs(np.hypot(*base(wat)[:, :2].T).max() - 48) < 1e-3)
R(width=96, depth=48, cell=1)
co = base(t)[rim(t)]
check("different width and depth: an oval", np.abs(np.hypot(co[:, 0] / 48, co[:, 1] / 24) - 1).max() < 1e-4)
R(width=64, depth=64, cell=1, shape="SQUARE")
check("round to square", not t.reso_round and len(t.data.polygons) == 64 * 64
      and np.ptp(base(wat)[:, 0]) == 64 and len(base(wat)) == 25, (len(t.data.polygons), len(base(wat))))
R(width=64, depth=64, cell=1, shape="ROUND")
check("square to round", t.reso_round and np.hypot(*base(t)[:, :2].T).max() < 32.001)

resobuild.unregister()
print("RESULT", "PASS" if not failures else f"FAIL {failures}")
