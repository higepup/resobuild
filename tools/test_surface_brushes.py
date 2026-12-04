"""Surface brush test (no Resonite needed: syncs into an in-memory fake world).

  blender -b --factory-startup --python tools/test_surface_brushes.py

On a flat grid (all Grass by the default rules):
- A paint brush circle gives its faces the layer; moving the brush moves the area.
- Paint wins over a later layer's rules; paint on the base layer forces the base material.
- An erase brush switches a layer's rules off under it.
- A beveled path curve paints a band of its width.
- An empty brush collection or a deleted brush breaks nothing; a collection holding the terrain is refused.
- Brushes never get slots in a scene sync; the terrain still does.
- Scatter on a painted layer only places points inside the painted area.
- A brush knows its terrain and layer; Select Terrain goes back to them.
"""
import os
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import resobuild  # noqa: E402
from resobuild import scatter, surface, sync  # noqa: E402
from fakeworld import URL, WORLD  # noqa: E402

failures = []
GRASS, DIRT, SAND, SNOW, ROCK = range(5)


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def faces():
    """Material index and XY centre of every evaluated face."""
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = t.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.polygons)
    mi = np.empty(n, np.int32)
    me.polygons.foreach_get("material_index", mi)
    c = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("center", c)
    ev.to_mesh_clear()
    return mi, c.reshape(-1, 3)[:, :2]


def add_brush(layer, kind, shape, at):
    s.active = layer
    bpy.context.view_layer.objects.active = t
    bpy.context.scene.cursor.location = (at[0], at[1], 0)
    bpy.ops.resobuild.surface_brush_add(kind=kind, shape=shape)
    return bpy.context.active_object


def disc(xy, centre, r_in, r_out, mi, layer, label):
    """Faces within r_in of centre have `layer`, faces between r_out and 8 m don't."""
    d = np.hypot(*(xy - centre).T)
    inside, outside = d < r_in, (d > r_out) & (d < 8)
    check(f"{label}: inside has it", (mi[inside] == layer).all(), np.bincount(mi[inside]))
    check(f"{label}: nothing outside", not (mi[outside] == layer).any(), int((mi[outside] == layer).sum()))


resobuild.register()
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
scene = bpy.context.scene
bpy.ops.mesh.primitive_grid_add(size=64, x_subdivisions=64, y_subdivisions=64)  # 1 m faces, flat at z = 0
t = bpy.context.active_object
t.name = "Ground"
surface.add_default_layers(t)
s = t.reso_surface
mi, xy = faces()
check("flat ground is all Grass", (mi == GRASS).all(), np.bincount(mi))

# ------------------------------------------------------------------------------------------ paint
print("paint")
b = add_brush(ROCK, "PAINT", "CIRCLE", (10, 10))
rock = s.layers[ROCK]
root = bpy.data.collections.get("RB Brushes")
check("RB Brushes under the scene, disabled for render", root is not None and root.hide_render
      and root in scene.collection.children[:])
check("the layer's brush collection is made and assigned", rock.brushes is not None
      and rock.brushes.name == "Ground Rock" and rock.brushes in root.children[:], rock.brushes)
check("brush named, wire, render-disabled, active", b.name == "Brush Rock" and b.display_type == "WIRE"
      and b.hide_render and b.select_get() and bpy.context.active_object == b, b.name)
check("brush sits above the terrain", abs(b.location.z - 1.0) < 1e-4 and tuple(b.location.xy) == (10, 10),
      tuple(b.location))
mi, xy = faces()
disc(xy, (10, 10), 3.5, 4.45, mi, ROCK, "circle on Rock")
n = int((mi == ROCK).sum())
check("painted area ~ pi r^2", abs(n - np.pi * 16) < 10, n)
check("the rest stays Grass", ((mi == GRASS) | (mi == ROCK)).all())

b.location.xy = (-10, -10)
mi, xy = faces()
disc(xy, (-10, -10), 3.5, 4.45, mi, ROCK, "moved brush")
check("nothing left where it was", not (np.hypot(*(xy - (10, 10)).T) < 3.5)[mi == ROCK].any())

rock.breakup = 0.0
mi, xy = faces()
disc(xy, (-10, -10), 3.85, 4.05, mi, ROCK, "no breakup: exact edge")
rock.breakup = 0.25

# a second paint brush in the same collection reuses it
b2 = add_brush(ROCK, "PAINT", "CIRCLE", (25, -25))
check("a second brush goes into the assigned collection", b2.name in rock.brushes.objects and
      len([c for c in root.children if c.name.startswith("Ground Rock")]) == 1)
bpy.data.objects.remove(b2)

# ------------------------------------------------------------------------------------------ paint vs rules
print("paint vs rules")
sand = s.layers[SAND]
sand.height_max = 100.0  # Sand by height everywhere
mi, xy = faces()
check("Sand's rule covers the ground", ((mi == SAND) | (mi == ROCK)).all() and (mi == SAND).sum() > 3000,
      np.bincount(mi))
disc(xy, (-10, -10), 3.5, 4.45, mi, ROCK, "Rock paint over Sand's rule")
s.layers[DIRT].breakup = 0.0
add_brush(DIRT, "PAINT", "CIRCLE", (10, -10))
mi, xy = faces()
disc(xy, (10, -10), 3.85, 4.05, mi, DIRT, "Dirt paint wins over the later Sand rule")
bp = add_brush(GRASS, "PAINT", "PLANE", (22, 22))
mi, xy = faces()
d = np.abs(xy - (22, 22)).max(1)
check("base paint forces Grass over Sand", (mi[d < 3.5] == GRASS).all() and not (mi[d > 4.5] == GRASS).any(),
      np.bincount(mi[d < 3.5]))

# ------------------------------------------------------------------------------------------ erase
print("erase")
check("erase on the base layer is refused", add_brush(GRASS, "ERASE", "CIRCLE", (0, 0)) == t
      and s.layers[GRASS].erase_brushes is None)
add_brush(SAND, "ERASE", "CIRCLE", (-10, 10))
check("erase collection named and assigned", sand.erase_brushes is not None
      and sand.erase_brushes.name == "Ground Sand Erase")
mi, xy = faces()
dd = np.hypot(*(xy - (-10, 10)).T)
check("erased circle falls back to Grass", (mi[dd < 3.5] == GRASS).all(), np.bincount(mi[dd < 3.5]))
check("no Grass outside the erase brush and the Grass paint",
      not (mi[(dd > 4.5) & (np.abs(xy - (22, 22)).max(1) > 4.5)] == GRASS).any())
small = add_brush(ROCK, "PAINT", "CIRCLE", (-10, 10))
small.scale = (0.5, 0.5, 1)
mi, xy = faces()
disc(xy, (-10, 10), 1.5, 2.45, mi, ROCK, "paint wins inside another layer's erase")
bpy.data.objects.remove(small)

# ------------------------------------------------------------------------------------------ path
print("path")
snow = s.layers[SNOW]
snow.breakup = 0.0
p = add_brush(SNOW, "PAINT", "PATH", (0, 0.25))  # off the face rows: no centre on the band's edge
check("path brush is a beveled curve", p.type == "CURVE" and abs(p.data.bevel_depth - 1.5) < 1e-6)
mi, xy = faces()
ax, ay = np.abs(xy - (0, 0.25)).T
band = (ay < 1.3) & (ax < 7.5)
check("path paints its band", (mi[band] == SNOW).all(), np.bincount(mi[band]))
check("nothing beyond the band", not (mi[(ay > 1.7) | (ax > 8.6)] == SNOW).any())
n = int((mi == SNOW).sum())
check("band area 16 m x 3 m", n == 48, n)

# ------------------------------------------------------------------------------------------ robustness
print("robustness")
dirt_brush = bpy.data.objects["Brush Dirt"]
bpy.data.objects.remove(dirt_brush)
mi, xy = faces()
check("deleting a brush removes its paint", not (mi == DIRT).any(), np.bincount(mi))
check("the empty collection keeps the group valid", s.layers[DIRT].brushes is not None and (mi == SAND).any())
s.layers[DIRT].brushes = bpy.data.collections.new("Nothing")
mi, xy = faces()
check("an empty brush collection paints nothing", not (mi == DIRT).any())
bpy.data.collections.remove(bpy.data.collections["Nothing"])
mi, xy = faces()
check("a removed brush collection clears the pointer", s.layers[DIRT].brushes is None and len(mi) == 64 * 64)
holder = bpy.data.collections.new("Holder")
holder.objects.link(t)
check("a collection holding the terrain is refused", not surface._brush_poll(s.layers[DIRT], holder)
      and surface._brush_poll(s.layers[DIRT], rock.brushes))
bpy.data.collections.remove(holder)
s.layers[DIRT].enabled = False  # disabled layers drop out with their brushes; indices shift down
mi, xy = faces()
check("disabling a layer keeps painting valid", mi.max() < len(t.data.materials) and (mi == SNOW - 1).sum() > 30)
s.layers[DIRT].enabled = True

# ------------------------------------------------------------------------------------------ scatter
print("scatter")
src = bpy.data.collections.new("Props")
scene.collection.children.link(src)
me = bpy.data.meshes.new("Stone")
me.from_pydata([(0, 0, 0), (0.3, 0, 0), (0, 0.3, 0), (0, 0, 0.3)], [], [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
src.objects.link(bpy.data.objects.new("Stone", me))
bpy.context.view_layer.layer_collection.children["Props"].exclude = True
on = [i == ROCK for i in range(16)]
sc = scatter.add_scatter(bpy.context, t, src, name="Stones", density=1.0, min_distance=0.5, seed=1, on_layers=on,
                         mode="INSTANCES")
dg = bpy.context.evaluated_depsgraph_get()
dg.update()
pts = [i.matrix_world.translation.copy() for i in dg.object_instances
       if i.is_instance and i.parent and i.parent.original == sc]
ev = t.evaluated_get(dg)
em = ev.to_mesh()
bvh = BVHTree.FromPolygons([v.co for v in em.vertices], [q.vertices for q in em.polygons])
mats = [q.material_index for q in em.polygons]
off = sum(mats[bvh.find_nearest(q)[2]] != ROCK for q in pts)
ev.to_mesh_clear()
check("scatter on Rock places points", len(pts) > 10, len(pts))
check("scatter on Rock stays inside the painted area", off == 0, (off, len(pts)))
check("...which is the brush circle", all(np.hypot(q.x + 10, q.y + 10) < 4.6 for q in pts))

# ------------------------------------------------------------------------------------------ sync
print("sync")
brushes = {o.name for o in root.all_objects}
picked = {o.name for o in sync.synced_objects(scene.collection)}
check("synced_objects skips every brush", brushes and not picked & brushes, picked & brushes)
st = sync.sync(URL, None, log=lambda *a: None)
print("scene sync:", st)
slots = {x["name"] for x in WORLD.slots.values() if (x["tag"] or "").startswith("rb:obj:")}
check("no slot for any brush", not slots & brushes, slots & brushes)
check("the terrain is synced", "Ground" in slots, slots)

# ------------------------------------------------------------------------------------------ back to the terrain
print("panel")
b = add_brush(ROCK, "PAINT", "PATH", (20, 20))
from resobuild import surface as _surface  # noqa: E402
s.active = 0
owner = _surface.brush_owner(b)
check("a brush knows its terrain and layer", owner is not None and owner[0] == t and owner[1] == ROCK, owner)
check("a plain object is no brush", _surface.brush_owner(t) is None)
bpy.context.view_layer.objects.active = b
bpy.ops.resobuild.surface_brush_terrain()
check("Select Terrain makes the terrain active on the brush's layer",
      bpy.context.active_object == t and s.active == ROCK, (bpy.context.active_object, s.active))

resobuild.unregister()
print("RESULT", "PASS" if not failures else f"FAIL {failures}")
