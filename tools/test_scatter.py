"""Scatter layer test (no Resonite needed).

  blender -b --factory-startup --python tools/test_scatter.py -- [--preview out.png]

Scatters two simple "tree" objects over a terrain on the Grass layer only and checks the rules.
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import scatter  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
preview = args[args.index("--preview") + 1] if "--preview" in args else None
failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
bpy.ops.resobuild.add_terrain(size=96, height=24, preset="NONE")  # modifier noise only: tests the rules alone
terrain = bpy.context.active_object

# source collection: two cone trees (excluded from rendering as originals)
src = bpy.data.collections.new("Trees")
bpy.context.scene.collection.children.link(src)
green = bpy.data.materials.new("Leaves")
green.diffuse_color = (0.1, 0.35, 0.12, 1)
for i, (h, r) in enumerate([(3.0, 1.0), (4.5, 1.2)]):
    bpy.ops.mesh.primitive_cone_add(vertices=6, radius1=r, depth=h, location=(0, 0, h / 2))
    o = bpy.context.active_object
    o.name = f"Tree{i}"
    bmesh_origin = o.matrix_world.translation.copy()
    o.data.transform(__import__("mathutils").Matrix.Translation((0, 0, h / 2)))
    o.location = (0, 0, 0)
    o.data.materials.append(green)
    for c in o.users_collection:
        c.objects.unlink(o)
    src.objects.link(o)
bpy.context.view_layer.layer_collection.children["Trees"].exclude = True

layers = [ly.name for ly in terrain.reso_surface.layers]
on = [n == "Grass" for n in layers] + [False] * (16 - len(layers))
sc = scatter.add_scatter(bpy.context, terrain, src, name="Forest", density=0.08, min_distance=2.5, seed=3,
                         on_layers=on, cluster=0.6, mode="INSTANCES")

dg = bpy.context.evaluated_depsgraph_get()


def instance_points():
    dg.update()
    pts = []
    for inst in dg.object_instances:
        if inst.is_instance and inst.parent and inst.parent.original == sc:
            pts.append(inst.matrix_world.translation.copy())
    return pts


pts = instance_points()
print("instances:", len(pts))
check("instances placed", 20 < len(pts) < 0.08 * 96 * 96, len(pts))

# rules: nearest terrain face must be grass and not steep
ev = terrain.evaluated_get(dg)
me = ev.to_mesh()
bvh = BVHTree.FromPolygons([v.co for v in me.vertices], [p.vertices for p in me.polygons])
mats = [p.material_index for p in me.polygons]
normals = [p.normal.copy() for p in me.polygons]
bad_layer = bad_slope = 0
for p in pts:
    loc, nrm, idx, dist = bvh.find_nearest(terrain.matrix_world.inverted() @ p)
    if mats[idx] != 0:
        if bad_layer < 6:
            print("   off-grass point", tuple(round(c, 2) for c in p), "face mat", mats[idx], "dist", round(dist, 4))
        bad_layer += 1
    if math.degrees(math.acos(max(-1, min(1, normals[idx].z)))) > 30 + 0.5:
        bad_slope += 1
ev.to_mesh_clear()
check("all on the Grass layer", bad_layer == 0, bad_layer)
check("none on slopes over 30°", bad_slope == 0, bad_slope)

# determinism and min distance
pts2 = instance_points()
check("deterministic", len(pts2) == len(pts) and all((a - b).length < 1e-5 for a, b in zip(pts, pts2)))
arr = np.array([tuple(p) for p in pts])
d = np.sqrt(((arr[:, None, :] - arr[None, :, :]) ** 2).sum(-1)) + np.eye(len(arr)) * 1e9
check("min distance respected (2.5 m)", d.min() >= 2.5 - 1e-3, float(d.min()))

# merge mode: realized mesh with the trees' triangles
sc.reso_scatter.mode = "MERGE"
dg.update()
mev = sc.evaluated_get(dg).to_mesh()
ntri = sum(len(p.vertices) - 2 for p in mev.polygons)
mats_merged = [m.name for m in mev.materials if m]
sc.evaluated_get(dg).to_mesh_clear()
check("merge realizes all instances", ntri >= len(pts) * 6, (ntri, len(pts)))
check("merged mesh carries the tree material", "Leaves" in mats_merged, mats_merged)

url = next((a for a in args if a.startswith("ws://")), None)
if url:  # live sync against Resonite: merged and instance modes, plus transparent water
    from resobuild import sync, water
    from resobuild.link import Link
    world = bpy.data.collections.new("World")
    bpy.context.scene.collection.children.link(world)
    for o in (terrain, sc):
        for c in o.users_collection:
            c.objects.unlink(o)
        world.objects.link(o)
    water.add_water(bpy.context, terrain, -2.5)

    def tree_of():
        with Link(url) as link:
            root = next(c for c in link.get_slot("Root", depth=1)["children"]
                        if (c.get("name") or {}).get("value") == "ResoBuild: World")
            return link.get_slot(root["id"], depth=-1, components=True)

    def tagged(node, prefix, out=None):
        out = [] if out is None else out
        if (((node.get("tag") or {}).get("value")) or "").startswith(prefix):
            out.append(node)
        for ch in node.get("children") or []:
            tagged(ch, prefix, out)
        return out

    def name(s):
        return (s.get("name") or {}).get("value")

    sc.reso_scatter.mode = "MERGE"
    st = sync.sync(url, world)
    print("merge sync:", st)
    tree = tree_of()
    mats = [name(s) for s in tagged(tree, "rb:mat:")]
    check("merged scatter synced with the Leaves material", "Leaves" in mats, mats)
    check("water material synced", "Water" in mats, mats)
    wmat = next(s for s in tagged(tree, "rb:mat:") if name(s) == "Water")
    bm = next(c for c in wmat["components"] if "PBS" in c["componentType"])["members"]["BlendMode"]["value"]
    check("water is alpha-blended", bm == "Alpha", bm)
    st = sync.sync(url, world)
    check("no-op resync sends nothing", not st.get("chunks sent") and not st.get("meshes imported"), st)

    sc.reso_scatter.mode = "INSTANCES"
    st = sync.sync(url, world)
    print("instances sync:", st)
    insts = tagged(tree_of(), "rb:inst:")
    now = instance_points()  # adding water moved the beach, so fewer grass faces than before
    check("one slot per instance", len(insts) == len(now), (len(insts), len(now)))
    used = {next(c for c in s["components"] if c["componentType"].endswith("MeshRenderer"))["members"]["Mesh"]["targetId"]
            for s in insts}
    check("instances share 2 mesh assets (one per tree)", len(used) == 2, len(used))
    st = sync.sync(url, world)
    check("instance no-op resync sends nothing", not st.get("instances sent") and not st.get("meshes imported"), st)
    sc.reso_scatter.seed = 4
    st = sync.sync(url, world)
    print("reseed:", st)
    check("reseed moves instances without new meshes", st.get("instances sent", 0) > 0 and not st.get("meshes imported"),
          st)

if preview:
    scene = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.location = (70, -70, 60)
    cam.rotation_euler = (math.radians(55), 0, math.radians(45))
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.rotation_euler = (math.radians(40), math.radians(20), math.radians(30))
    sun.data.energy = 3
    scene.collection.objects.link(sun)
    scene.world = bpy.data.worlds.new("w")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.7, 0.9, 1)
    scene.render.resolution_x, scene.render.resolution_y = 960, 640
    scene.render.filepath = os.path.abspath(preview)
    bpy.ops.render.render(write_still=True)

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
