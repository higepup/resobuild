"""Per-item scatter settings and spacing test (no Resonite needed).

  blender -b --factory-startup --python tools/test_scatter_spacing.py

Measures the instances Blender really places: each one's horizontal radius comes from its transformed vertices, and
no two instances of a terrain's scatter layers may be closer than the sum of their radii.
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import scatter  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def collection(name, exclude=True):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    if exclude:
        bpy.context.view_layer.layer_collection.children[name].exclude = True
    return c


def cone(coll, name, radius, height, at=(0, 0, 0)):
    """A cone standing on its origin; 12 sides, so its radius barely depends on its yaw."""
    n = 12
    ring = [(radius * math.cos(math.tau * k / n), radius * math.sin(math.tau * k / n), 0.0) for k in range(n)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(ring + [(0, 0, height)], [], [tuple(range(n))[::-1]] + [(k, (k + 1) % n, n) for k in range(n)])
    ob = bpy.data.objects.new(name, me)
    ob.location = at
    coll.objects.link(ob)
    return ob


def placed(*layers):
    """Instances of the layers (all in Instances mode): (source name, matrix, horizontal radius) each."""
    dg = scatter.settled_depsgraph()
    out = []
    for inst in dg.object_instances:
        if inst.is_instance and inst.parent and inst.parent.original in layers:
            me, m = inst.object.data, np.array(inst.matrix_world)
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            d = co.reshape(-1, 3) @ m[:3, :3].T
            out.append((inst.object.original.name, m, float(np.hypot(d[:, 0], d[:, 1]).max())))
    return out


def gaps(insts, other=None):
    """Smallest horizontal gap between the cylinders around two instances (negative: they overlap)."""
    def arrays(v):
        return np.array([m[:2, 3] for _, m, _ in v]), np.array([r for *_, r in v])
    (p, r), (q, t) = arrays(insts), arrays(other if other is not None else insts)
    d = np.hypot(*(p[:, None] - q[None]).transpose(2, 0, 1)) - r[:, None] - t[None]
    if other is None:
        np.fill_diagonal(d, np.inf)
    return float(d.min())


def of(insts, name):
    return [i for i in insts if i[0] == name]


def scales(insts):
    return np.array([np.linalg.norm(m[:3, 0]) for _, m, _ in insts])


def tilts(insts):
    return np.degrees([math.acos(min(1.0, m[2, 2] / np.linalg.norm(m[:3, 2]))) for _, m, _ in insts])


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
bpy.ops.resobuild.add_terrain(size=96, height=24, terrace=0, preset="NONE")  # no terraces: slopes to align to
terrain = bpy.context.active_object

# ------------------------------------------------------------------------------------------ spacing in one layer
print("spacing")
src = collection("Mixed")
rock, flower = cone(src, "Rock", 2.0, 1.5), cone(src, "Flower", 0.15, 0.4)
sc = scatter.add_scatter(bpy.context, terrain, src, name="Mixed Layer", density=1.0, min_distance=0.3, seed=3,
                         cluster=0.0, scale_min=0.5, scale_max=1.5, align=1.0, mode="INSTANCES")
s = sc.reso_scatter
insts = placed(sc)
rocks, flowers = of(insts, "Rock"), of(insts, "Flower")
print("  rocks:", len(rocks), "flowers:", len(flowers))
check("both items placed", len(rocks) > 20 and len(flowers) > 200, (len(rocks), len(flowers)))
check("nothing overlaps", gaps(insts) >= 0, gaps(insts))
pf = np.array([m[:2, 3] for _, m, _ in flowers])
df = np.hypot(*(pf[:, None] - pf[None]).transpose(2, 0, 1)) + np.eye(len(pf)) * 1e9
check("small items still stand close together", df.min() < 0.8, df.min())
check("Min Distance still holds between small items", df.min() >= 0.3, df.min())
check("scales fill the layer's range", scales(insts).min() < 0.6 and scales(insts).max() > 1.4
      and scales(insts).min() >= 0.5 - 1e-4 and scales(insts).max() <= 1.5 + 1e-4,
      (scales(insts).min(), scales(insts).max()))
s.min_distance = 3.0
insts = placed(sc)
p = np.array([m[:2, 3] for _, m, _ in insts])
d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1)) + np.eye(len(p)) * 1e9
check("Min Distance holds between different items", len(of(insts, "Rock")) and len(of(insts, "Flower"))
      and d.min() >= 3.0 - 1e-3, d.min())
check("nothing overlaps with a Min Distance between the sizes", gaps(insts) >= 0, gaps(insts))
s.min_distance = 0.3

# ------------------------------------------------------------------------------------------ per-item settings
print("per-item settings")
scatter.set_item(sc, flower, scale_min=2.0, scale_max=3.0, align=0.0, random_rotation=False, sink=0.5)
insts = placed(sc)
rocks, flowers = of(insts, "Rock"), of(insts, "Flower")
sf, sr = scales(flowers), scales(rocks)
check("an item's own scale range", len(sf) and sf.min() >= 2.0 - 1e-4 and 2.5 < sf.max() <= 3.0 + 1e-4,
      (sf.min(), sf.max()))
check("the other item keeps the layer's range", sr.min() >= 0.5 - 1e-4 and sr.max() <= 1.5 + 1e-4,
      (sr.min(), sr.max()))
check("an item's own Align to Ground", tilts(flowers).max() < 0.1 < 5 < tilts(rocks).max(),
      (tilts(flowers).max(), tilts(rocks).max()))
yaw = np.degrees([math.atan2(m[1, 0], m[0, 0]) for _, m, _ in flowers])
check("an item's own Random Rotation", np.abs(yaw).max() < 0.1, np.abs(yaw).max())
check("nothing overlaps with an item's own scale", gaps(insts) >= 0, gaps(insts))
sunk = {tuple(np.round(m[:2, 3], 3)): m[2, 3] for _, m, _ in flowers}
scatter.set_item(sc, flower, sink=0.0)
flat = {tuple(np.round(m[:2, 3], 3)): m[2, 3] for _, m, _ in of(placed(sc), "Flower")}
diff = [flat[k] - z for k, z in sunk.items() if k in flat]
check("an item's own Sink", len(diff) == len(sunk) and np.allclose(diff, 0.5, atol=1e-3), diff[:3])

e = scatter.item_entry(s, flower)
e.use_scale_min = e.use_align = False
s.scale_max = 2.0
v = scatter.item_settings(s, flower)
check("settings an item doesn't set follow the layer", (v["scale_min"], v["scale_max"], v["align"]) == (0.5, 3.0, 1.0),
      v)
sf = scales(of(placed(sc), "Flower"))
check("partly overridden range is used", sf.min() < 0.8 and sf.max() > 2.5, (sf.min(), sf.max()))
scatter.set_item(sc, flower, scale_min=5.0)
e.use_scale_max = False
v = scatter.item_settings(s, flower)
check("an item's own minimum wins over a smaller layer maximum", (v["scale_min"], v["scale_max"]) == (5.0, 5.0), v)
flower.name = "Daisy"
check("own settings survive renaming the item", abs(scales(of(placed(sc), "Daisy")).min() - 5.0) < 1e-3)
bpy.context.view_layer.objects.active = sc
bpy.ops.resobuild.scatter_item(item="Daisy", is_collection=False)
check("Use Layer's removes the item's settings", scatter.item_entry(s, flower) is None
      and scales(of(placed(sc), "Daisy")).max() <= 2.0 + 1e-4)
bpy.ops.resobuild.scatter_item(item="Daisy", is_collection=False)
check("Own Settings adds an entry that changes nothing yet", scatter.item_entry(s, flower) is not None
      and scatter.item_settings(s, flower) == scatter.item_settings(s, rock))

# ------------------------------------------------------------------------------------------ sources that change
print("sources that change")
before = len(of(placed(sc), "Rock"))
rock.data.transform(__import__("mathutils").Matrix.Scale(2.0, 4))
rock.data.update()
insts = placed(sc)
check("spacing follows a mesh edit", gaps(insts) >= 0 and 0 < len(of(insts, "Rock")) < before, gaps(insts))
mod = flower.modifiers.new("Array", "ARRAY")
mod.use_relative_offset, mod.use_constant_offset = False, True
mod.count, mod.constant_offset_displace = 3, (1.0, 0.0, 0.0)
insts = placed(sc)
check("spacing includes modifiers", max(r for *_, r in of(insts, "Daisy")) > 1.0 and gaps(insts) >= 0, gaps(insts))
flower.modifiers.remove(mod)
bush = cone(src, "Bush", 0.8, 1.0)
insts = placed(sc)
check("an object added to the collection is scattered", len(of(insts, "Bush")) > 10 and gaps(insts) >= 0,
      (len(of(insts, "Bush")), gaps(insts)))
src.objects.unlink(bush)
insts = placed(sc)
check("an object taken out is gone", not of(insts, "Bush") and len(of(insts, "Rock")) > 0)

kids = bpy.data.collections.new("Pair")
cone(kids, "Left", 0.3, 0.5, (-1.0, 0, 0)), cone(kids, "Right", 0.3, 0.5, (1.0, 0, 0))
src.children.link(kids)
scatter.set_item(sc, kids, scale_min=1.0, scale_max=1.0, align=0.0)
insts = placed(sc)
r = scatter.item_radius(kids)
check("a child collection is one item as large as all of it", abs(r - 1.3) < 1e-3, r)
left, right = of(insts, "Left"), of(insts, "Right")
check("child collections are placed whole", len(left) > 5 and len(left) == len(right), (len(left), len(right)))
centre = np.array([(a[1][:2, 3] + b[1][:2, 3]) / 2 for a, b in zip(left, right)])
dc = np.hypot(*(centre[:, None] - centre[None]).transpose(2, 0, 1)) + np.eye(len(centre)) * 1e9
check("child collections keep their size apart", dc.min() >= 2.6 - 1e-3, dc.min())
src.children.unlink(kids)

# ------------------------------------------------------------------------------------------ several layers
print("several layers")
tufts = collection("Tufts")
cone(tufts, "Tuft", 0.25, 0.4)
low = scatter.add_scatter(bpy.context, terrain, tufts, name="Tuft Layer", density=1.5, min_distance=0.2, seed=3,
                          cluster=0.0, align=1.0, mode="INSTANCES")
big, small = placed(sc), placed(low)
check("layers don't overlap each other", len(small) > 200 and gaps(small, big) >= 0, (len(small), gaps(small, big)))
twin = scatter.add_scatter(bpy.context, terrain, tufts, name="Tuft Layer 2", density=1.5, min_distance=0.2, seed=3,
                           cluster=0.0, align=1.0, mode="INSTANCES")
both, second = placed(low, twin), placed(twin)
check("a second layer with the same seed and source still places items", len(second) > 100, len(second))
check("and doesn't overlap the first", gaps(both) >= 0, gaps(both))
n = len(placed(low))
sc.reso_scatter.density = 0.0
check("a layer fills up when the one before it thins out", len(placed(low)) > n, (n, len(placed(low))))
sc.reso_scatter.density = 1.0
sc.name = "Renamed"
copy = low.copy()
copy.data = low.data.copy()
bpy.context.scene.collection.objects.link(copy)
every = placed(sc, low, twin, copy)
check("a renamed and a duplicated layer don't overlap the rest", len(placed(copy)) > 20 and gaps(every) >= 0,
      (len(placed(copy)), gaps(every)))
check("a duplicated layer has its own node groups", len({o.modifiers[scatter.MOD].node_group for o in (low, copy)}) == 2
      and len({scatter._points_group(o.modifiers[scatter.MOD].node_group) for o in (low, copy)}) == 2)
was = placed(low)
low.location.x += 7.0
low.rotation_euler.z = 0.4
now = placed(low)
check("moving a layer object leaves its items on the terrain", len(now) == len(was)
      and all(np.allclose(a[1][:3, 3], b[1][:3, 3], atol=1e-3) for a, b in zip(was, now)))
check("nothing to rebuild once settled", scatter.refresh(bpy.context.evaluated_depsgraph_get()) == 0)

# merged: the same items, realized, without the helper attributes
low.reso_scatter.mode = "MERGE"
dg = scatter.settled_depsgraph()
me = low.evaluated_get(dg).to_mesh()
check("merged layer holds the same items", len(me.vertices) == len(now) * 13, (len(me.vertices), len(now) * 13))
check("no helper attributes on the merged mesh", not [a.name for a in me.attributes if a.name.startswith("rb_s_")])
low.evaluated_get(dg).to_mesh_clear()

# ------------------------------------------------------------------------------------------ Populate
print("populate")
for o in (sc, low, twin, copy):
    bpy.data.objects.remove(o)
layers = scatter.populate(bpy.context, terrain, seed=2)
for o in layers:
    o.reso_scatter.mode = "INSTANCES"
insts = placed(*layers)
counts = {o.name: len(placed(o)) for o in layers}
print("  ", counts)
check("every Populate layer placed something", all(counts.values()), counts)
check("Populate doesn't overlap anything", gaps(insts) >= 0, gaps(insts))

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
