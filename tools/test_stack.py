"""Terrain layer stack test (no Resonite needed).

  blender -b --factory-startup --python tools/test_stack.py -- [--preview-dir DIR]

Builds a terrain with every preset and checks attributes, sculpt preservation, change detection, a road
along a curve and tiled generation. With --preview-dir it renders one image per preset into DIR.
"""
import math
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import stack  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
preview_dir = args[args.index("--preview-dir") + 1] if "--preview-dir" in args else None
failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def attr(obj, name):
    a = obj.data.attributes[name]
    v = np.empty(len(a.data), np.float32)
    a.data.foreach_get("value", v)
    return v


def evaluated_z(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    z = np.array([v.co.z for v in me.vertices])
    ev.to_mesh_clear()
    return z


def reset():
    """Empty scene with the add-on registered once (classes survive a factory reset)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        resobuild.unregister()
    except Exception:
        pass
    resobuild.register()


def setup_render(scene, size):
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    d = size * 0.75
    cam.location = (d, -d, size * 0.62)
    cam.rotation_euler = (math.radians(57), 0, math.radians(45))
    cam.data.lens = 30
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.rotation_euler = (math.radians(45), math.radians(15), math.radians(35))
    sun.data.energy = 3
    scene.collection.objects.link(sun)
    scene.world = bpy.data.worlds.new("w")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.55, 0.7, 0.9, 1)
    bg.inputs[1].default_value = 0.8
    scene.render.resolution_x, scene.render.resolution_y = 800, 520


reset()
SIZE = 128
for key in stack.PRESETS:
    reset()
    t0 = time.perf_counter()
    bpy.ops.resobuild.add_terrain(size=SIZE, preset=key)
    dt = time.perf_counter() - t0
    t = bpy.context.active_object
    h = attr(t, "rb_height")
    z = evaluated_z(t)
    relief = float(h.max() - h.min())
    print(f"{key}: relief {relief:.1f} m, evaluated z {z.min():.1f}..{z.max():.1f}, add+generate {dt:.2f} s, "
          f"flow>0.5 on {(attr(t, 'rb_flow') > 0.5).mean() * 100:.1f}% of verts")
    check(f"{key}: all rb_* attributes", all(n in t.data.attributes for n in
                                            ("rb_height", "rb_flow", "rb_deposit", "rb_wet", "rb_curv")))
    check(f"{key}: relief between 5 and 120 m", 5 < relief < 120, relief)
    check(f"{key}: generate under 10 s at {SIZE} m", dt < 10, dt)
    if preview_dir:
        from resobuild import water
        if key in ("ISLAND", "ROLLING", "MOUNTAINS"):
            water.add_water(bpy.context, t, level=-1.0 if key != "MOUNTAINS" else -6.0)
        setup_render(bpy.context.scene, SIZE)
        bpy.context.scene.render.filepath = os.path.join(os.path.abspath(preview_dir), f"preset_{key.lower()}.png")
        bpy.ops.render.render(write_still=True)

# ---- sculpt preservation, change detection, curve road, tiling
reset()
bpy.ops.resobuild.add_terrain(size=96, preset="MOUNTAINS")
t = bpy.context.active_object
z0 = evaluated_z(t)
vi = len(t.data.vertices) // 2 + 17
t.data.vertices[vi].co.z += 5.0  # a "sculpt" on the base grid
t.data.update()
st = stack.generate(t)
check("unchanged layers skip regeneration", st.get("skipped") is True, st)
t.reso_stack.layers[0].height += 1.0  # change a layer -> regenerate
st = stack.generate(t)
check("changed layer regenerates", not st.get("skipped"), st)
z1 = evaluated_z(t)
others = np.delete(np.arange(len(z0)), vi)
d_sculpt = z1[vi] - z0[vi]
check("sculpt offset survives regeneration", d_sculpt > 3.0, d_sculpt)
check("regeneration changed the terrain", np.abs(z1[others] - z0[others]).max() > 0.01)

# road: a straight curve across the terrain flattened into the hills
cu = bpy.data.curves.new("Road", "CURVE")
sp = cu.splines.new("POLY")
sp.points.add(1)
sp.points[0].co = (-40, -10, 0, 1)
sp.points[1].co = (40, 10, 0, 1)
road = bpy.data.objects.new("Road", cu)
bpy.context.scene.collection.objects.link(road)
s = t.reso_stack
ly = s.layers.add()
ly.kind, ly.name, ly.curve, ly.width, ly.falloff = "PATH", "Road", road, 6.0, 4.0
stack.generate(t, force=True)
xs = np.linspace(-30, 30, 25)
ys = xs * 0.25
ly.enabled = False
before = stack.evaluate(t).sample(xs, ys)
ly.enabled = True
field = stack.evaluate(t)
along = field.sample(xs, ys)
rough = lambda a: np.abs(np.diff(a, 2)).mean()  # mean second difference: bumpiness along the line
check("road is much smoother than the ground it crosses", rough(along) < 0.5 * rough(before),
      (float(rough(along)), float(rough(before))))
across = field.sample(np.zeros(5) + 0.0, np.linspace(-2, 2, 5))
check("road bed is flat across (< 0.5 m over its width)", np.ptp(across) < 0.5, float(np.ptp(across)))

# Offset X/Y slides a noise layer, with its warp and noise mask, without changing its shape
reset()
bpy.ops.resobuild.add_terrain(size=64, preset="ROLLING")
t = bpy.context.active_object
s = t.reso_stack
for kind in ("FBM", "RIDGED", "BILLOW", "WORLEY"):
    s.layers.clear()
    ly = s.layers.add()
    ly.kind, ly.scale, ly.warp, ly.mask, ly.mask_scale = kind, 30.0, 8.0, "NOISE", 25.0
    a = stack.evaluate(t, cell=1.0).h
    ly.offset_x, ly.offset_y = 10.0, -6.0
    b = stack.evaluate(t, cell=1.0).h
    check(f"offset slides {kind} by +X, +Y", np.abs(a).max() > 0.5 and np.abs(b - a).max() > 0.5
          and np.allclose(b[:-6, 10:], a[6:, :-10], atol=1e-3), float(np.abs(b[:-6, 10:] - a[6:, :-10]).max()))

# tiling: a terrain bigger than the tile size is generated in tiles without seams
reset()
bpy.ops.resobuild.add_terrain(size=160, preset="ROLLING", cell=2.0)
t = bpy.context.active_object
t.reso_stack.tile_size = 64
t.reso_stack.apron = 24
t0 = time.perf_counter()
stack.generate(t, force=True)
tiled_t = time.perf_counter() - t0
h = attr(t, "rb_height")
n = int(round(math.sqrt(len(h))))
g = h.reshape(n, n)
jump = np.abs(np.diff(g, axis=1)).max()
typical = np.percentile(np.abs(np.diff(g, axis=1)), 99)
check("tiled generation has no seams (largest step near the 99th percentile)", jump < typical * 3 + 0.2,
      (float(jump), float(typical)))
print(f"tiled 160 m (tile 64 m): {tiled_t:.2f} s")

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
