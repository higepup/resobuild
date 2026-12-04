"""Procedural asset test: determinism, triangle budgets, base at z=0, conversion to Resonite mesh data,
collections, and an optional EEVEE lineup preview.

  blender -b --factory-startup --python tools/test_assets.py -- [--preview out.png]

Blender comes from the BLENDER environment variable or PATH. Prints a final "RESULT: PASS" / "RESULT: FAIL ..." line.
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resobuild import assets, convert  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
preview = args[args.index("--preview") + 1] if "--preview" in args else None
failures = []

BUDGET = {"pine": 200, "round_tree": 300, "bush": 160, "rock": 80, "grass_tuft": 24, "stump": 60}


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def tris(obj):
    me = obj.data
    me.calc_loop_triangles()
    return len(me.loop_triangles)


def coords(obj):
    co = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def uv_density(obj):
    """Ratio of UV area (in texture pixels) to surface area (in m^2 * 16^2) over the whole mesh."""
    me = obj.data
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2) * assets.TILE_PX
    ratios = []
    for poly in me.polygons:
        li = list(poly.loop_indices)
        u = uv[li]
        a_uv = 0.5 * abs(np.dot(u[:, 0], np.roll(u[:, 1], -1)) - np.dot(u[:, 1], np.roll(u[:, 0], -1)))
        if poly.area > 1e-6:
            ratios.append(a_uv / (poly.area * assets.PX_PER_M ** 2))
    return float(np.median(ratios)), float(np.min(ratios))


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
test_col = bpy.data.collections.new("Asset Test")
scene.collection.children.link(test_col)

print("generators")
for kind, gen in assets.GENERATORS.items():
    a, b, c = gen(7), gen(7), gen(8)
    for o in (a, b, c):
        test_col.objects.link(o)
    same = len(a.data.vertices) == len(b.data.vertices) and np.allclose(coords(a), coords(b))
    differ = len(a.data.vertices) != len(c.data.vertices) or not np.allclose(coords(a), coords(c))
    check(f"{kind}: same seed -> same mesh", same)
    check(f"{kind}: other seed -> other mesh", differ)
    worst = 0
    for s in range(12):
        o = gen(s)
        worst = max(worst, tris(o))
        z = coords(o)[:, 2]
        if abs(z.min()) > 1e-4:
            check(f"{kind} seed {s}: base at z=0", False, f"min z {z.min():.4f}")
        bpy.data.meshes.remove(o.data)
    check(f"{kind}: triangles <= {BUDGET[kind]} over 12 seeds (worst {worst})", worst <= BUDGET[kind])
    check(f"{kind}: base at z=0", abs(coords(a)[:, 2].min()) < 1e-4, coords(a)[:, 2].min())
    check(f"{kind}: flat shaded", not any(p.use_smooth for p in a.data.polygons))
    med, lo = uv_density(a)
    check(f"{kind}: {assets.PX_PER_M} px/m on faces (median ratio {med:.2f}, min {lo:.2f})",
          0.95 < med < 1.05 and lo > 0.5)
    mats = [m.name for m in a.data.materials]
    closest = all(n.interpolation == "Closest" for m in a.data.materials for n in m.node_tree.nodes
                  if n.type == "TEX_IMAGE")
    check(f"{kind}: pixel materials {mats}", bool(mats) and closest)

print("conversion")
dg = bpy.context.evaluated_depsgraph_get()
for obj in list(test_col.objects):
    arr = convert.mesh_arrays(obj, dg)
    ok = arr is not None and arr.uv is not None and len(arr.tris) == tris(obj)
    data = convert.pack(arr) if arr is not None else None
    check(f"{obj.name}: mesh_arrays + pack with UVs", ok and data is not None and data.header["uvChannelDimensions"] == [2]
          and len(data.payload) > 0, "" if arr is None else f"uv={arr.uv is not None} tris={len(arr.tris)}")

print("collections")
cols = {k: assets.generate_assets(k, variants=4, seed=3) for k in assets.KINDS}
first = {k: [coords(o).copy() for o in sorted(c.objects, key=lambda o: o.name)] for k, c in cols.items()}
for k, col in cols.items():
    check(f"{k}: collection {col.name!r} has 4 variants", len(col.objects) == 4, len(col.objects))
    again = assets.generate_assets(k, variants=4, seed=3)
    objs = sorted(again.objects, key=lambda o: o.name)
    check(f"{k}: regenerate replaces, same result", len(objs) == 4 and all(
        np.allclose(coords(o), c) for o, c in zip(objs, first[k])))
root_lc = bpy.context.view_layer.layer_collection.children.get(assets.ROOT)
check("RB Assets excluded from the view layer", root_lc is not None and root_lc.exclude)
dg = bpy.context.evaluated_depsgraph_get()
src = next(iter(cols["pine"].objects))
arr = convert.mesh_arrays(src, dg)
check("excluded asset still converts", arr is not None and arr.uv is not None)
check("operator registered class", assets.classes == (assets.RESOBUILD_OT_add_assets,))

if preview:
    # Lineup: trees at the back, bushes / rocks / stumps in the middle, a little meadow of tufts in front.
    # Writes <preview> (wide) and <preview stem>_close.png (small assets up close).
    bpy.data.collections.remove(test_col)
    lineup = bpy.data.collections.new("Lineup")
    scene.collection.children.link(lineup)
    rows = [("pine", 9.0, 0.0, 3.4), ("round_tree", 9.0, 14.5, 3.8),
            ("bush", 3.0, -0.5, 1.7), ("rock", 3.0, 7.0, 1.9), ("stump", 3.0, 14.8, 1.1),
            ("grass_tuft", 0.4, 3.0, 0.6)]
    for kind, y, x0, dx in rows:
        objs = sorted(cols[kind].objects, key=lambda o: o.name)
        for i, src in enumerate(objs):
            inst = src.copy()
            inst.location = (x0 + i * dx, y, 0)
            lineup.objects.link(inst)
        if kind == "grass_tuft":
            rng = np.random.default_rng(1)
            for j in range(40):
                inst = objs[j % 4].copy()
                inst.location = (rng.uniform(-1.0, 20.0), rng.uniform(-0.8, 1.6), 0)
                inst.rotation_euler.z = rng.uniform(0, 6.3)
                lineup.objects.link(inst)
    ground_me = bpy.data.meshes.new("ground")
    ground_me.from_pydata([(-60, -40, 0), (80, -40, 0), (80, 80, 0), (-60, 80, 0)], [], [(0, 1, 2, 3)])
    ground = bpy.data.objects.new("ground", ground_me)
    gm = bpy.data.materials.new("ground")
    bsdf = gm.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.20, 0.30, 0.10, 1)
    bsdf.inputs["Roughness"].default_value = 1.0
    ground_me.materials.append(gm)
    lineup.objects.link(ground)

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 4.0
    sun.data.angle = math.radians(2)
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(-30))
    scene.collection.objects.link(sun)
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    scene.render.filter_size = 0.5
    world = bpy.data.worlds.new("sky")
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.42, 0.62, 0.90, 1)
    bg.inputs["Strength"].default_value = 0.9
    scene.world = world
    scene.view_settings.view_transform = "Standard"

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    shots = [(preview, (10.5, -17.5, 7.5), 72, 26),
             (os.path.splitext(preview)[0] + "_close.png", (12.5, -2.6, 3.6), 55, 30)]
    for path, loc, tilt, lens in shots:
        cam.location = loc
        cam.rotation_euler = (math.radians(tilt), 0, 0)
        cam.data.lens = lens
        scene.render.filepath = os.path.abspath(path)
        bpy.ops.render.render(write_still=True)
        print("preview written", scene.render.filepath)

print("RESULT: " + ("PASS" if not failures else f"FAIL ({len(failures)}): " + "; ".join(failures)))
