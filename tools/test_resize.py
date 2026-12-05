"""Resize Terrain (no Resonite needed: syncs into an in-memory fake world).

  blender -b --factory-startup --python tools/test_resize.py

- Growing keeps the centre and the grid spacing, keeps sculpting where it was (unstretched) and leaves new ground
  flat before the layers run; the layers regenerate over the new footprint and surface layers keep working.
- The terrain's water is resized with it, at the same level.
- A different cell changes the mesh detail; shrinking crops; a non-regular base grid (an edited one) still keeps
  its sculpting.
- A sync after resizing replaces the old chunks.
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import resobuild  # noqa: E402
from resobuild import stack, sync, water  # noqa: E402
from fakeworld import URL, WORLD  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def base(obj):
    co = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def z_at(obj, x, y):
    co = base(obj)
    k = np.argmin((co[:, 0] - x) ** 2 + (co[:, 1] - y) ** 2)
    return float(co[k, 2]), float(np.hypot(co[k, 0] - x, co[k, 1] - y))


def chunks(name):
    return sum(1 for s in WORLD.slots.values() if (s["tag"] or "").startswith("rb:chunk:")
               and WORLD.slots[s["parent"]]["name"] == name)


resobuild.register()
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
bpy.ops.resobuild.add_terrain(size=64.0, cell=1.0, preset="ROLLING")
t = bpy.context.active_object
t.location = (100.0, -50.0, 0.0)  # object space: moving the object changes nothing
wat = water.add_water(bpy.context, t, level=-1.0)

# sculpt: a 3 m bump around (10, 10) and a lone 1 m peak at (-20, 5)
co = base(t)
d = np.hypot(co[:, 0] - 10, co[:, 1] - 10)
co[:, 2] += np.where(d < 4, 3.0 * (1 - d / 4), 0.0)
co[np.argmin(np.hypot(co[:, 0] + 20, co[:, 1] - 5)), 2] += 1.0
t.data.vertices.foreach_set("co", co.ravel())
t.data.update()
bump_before = z_at(t, 10, 10)[0]

col = t.users_collection[0]
st = sync.sync(URL, col, log=lambda *a: None)
n_before = chunks(t.name)
print("sync before:", st, "chunks", n_before)

print("grow")
st = stack.resize(t, 128.0, 96.0)
print(st)
x0, y0, sx, sy = stack._bounds(t)
check("new footprint", (round(sx), round(sy)) == (128, 96), (sx, sy))
check("same centre", abs(x0 + sx / 2) < 1e-4 and abs(y0 + sy / 2) < 1e-4, (x0, y0))
check("grid spacing kept", abs(stack.grid_cell(t) - 1.0) < 1e-6, stack.grid_cell(t))
check("faces", len(t.data.polygons) == 128 * 96, len(t.data.polygons))
check("the bump keeps its height and place", abs(z_at(t, 10, 10)[0] - bump_before) < 1e-4,
      (z_at(t, 10, 10), bump_before))
check("the lone peak is kept", abs(z_at(t, -20, 5)[0] - 1.0) < 1e-4, z_at(t, -20, 5))
check("new ground is flat before the layers", abs(z_at(t, 55, 40)[0]) < 1e-6, z_at(t, 55, 40))
enabled = [ly.material for ly in t.reso_surface.layers if ly.enabled]
check("materials kept", list(t.data.materials) == enabled and len(enabled) >= 2,
      (len(t.data.materials), len(enabled)))
h = t.data.attributes.get("rb_height")
check("the layers regenerated over the new grid", h is not None and len(h.data) == len(t.data.vertices))
hv = np.empty(len(t.data.vertices), np.float32)
h.data.foreach_get("value", hv)
co = base(t)
far = np.abs(co[:, 0]) > 40
check("...including the new ground", np.ptp(hv[far]) > 0.5, np.ptp(hv[far]))
dg = bpy.context.evaluated_depsgraph_get()
ev = t.evaluated_get(dg)
em = ev.to_mesh()
mi = {p.material_index for p in em.polygons}
ev.to_mesh_clear()
check("surface layers still paint the evaluated terrain", len(mi) >= 2, mi)
wco = base(wat)
check("the water covers the new footprint",
      np.ptp(wco[:, 0]) >= 128 - 1e-3 and np.ptp(wco[:, 1]) >= 96 - 1e-3, (np.ptp(wco[:, 0]), np.ptp(wco[:, 1])))
check("the water keeps its level", abs((t.matrix_world.inverted() @ wat.matrix_world.translation).z + 1.0) < 1e-4)
check("water was counted", st["water"] == 1, st)

st = sync.sync(URL, col, log=lambda *a: None)
n_after = chunks(t.name)
print("sync after:", st, "chunks", n_after)
check("a sync after resizing has more chunks", n_after > n_before, (n_before, n_after))

print("cell and shrink")
stack.resize(t, 64.0, 64.0, cell=2.0)
check("a new cell changes the detail", len(t.data.polygons) == 32 * 32 and abs(stack.grid_cell(t) - 2.0) < 1e-6,
      len(t.data.polygons))
check("the bump survives a coarser cell", abs(z_at(t, 10, 10)[0] - bump_before) < 1e-4, z_at(t, 10, 10))
stack.resize(t, 32.0, 32.0, cell=2.0)
check("shrinking crops", len(t.data.polygons) == 16 * 16)
st = sync.sync(URL, col, log=lambda *a: None)
check("a sync after shrinking has fewer chunks", chunks(t.name) < n_after, (chunks(t.name), n_after))

print("edited grid")
import bmesh  # noqa: E402
bm = bmesh.new()
bm.from_mesh(t.data)
bm.verts.ensure_lookup_table()
bmesh.ops.delete(bm, geom=[bm.verts[0]], context="VERTS")  # a corner gone: no longer a regular grid
bm.to_mesh(t.data)
bm.free()
stack.resize(t, 40.0, 40.0, cell=2.0)
check("a non-regular grid still keeps its sculpting", abs(z_at(t, 10, 10)[0] - bump_before) < 1e-4,
      z_at(t, 10, 10))

print("operator")
bpy.context.view_layer.objects.active = t
r = bpy.ops.resobuild.resize_terrain(width=48.0, depth=48.0, cell=1.0)
check("the operator runs", r == {"FINISHED"} and len(t.data.polygons) == 48 * 48, (r, len(t.data.polygons)))

resobuild.unregister()
print("RESULT", "PASS" if not failures else f"FAIL {failures}")
