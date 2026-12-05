"""Scaling test: a large world end to end (default 1 km), with timings and triangle counts.

  blender -b --factory-startup --python tools/test_scale.py -- [ws://localhost:PORT] [--size 1024]
         [--cell 2] [--sim-cell 1] [--chunk 64] [--populate 0.5]
"""
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import convert, scatter, stack, sync, water  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
url = next((a for a in args if a.startswith("ws://")), None)
opt = lambda k, d: float(args[args.index(k) + 1]) if k in args else d  # noqa: E731
size, cell, sim_cell, chunk, pop = (opt("--size", 1024), opt("--cell", 2.0), opt("--sim-cell", 1.0),
                                    opt("--chunk", 64.0), opt("--populate", 0.5))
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

t = time.perf_counter()
bpy.ops.resobuild.add_terrain(size=size, cell=cell, chunk=chunk, preset="NONE")
terrain = bpy.context.active_object
terrain.reso_stack.cell = sim_cell
terrain.reso_stack.tile_size = 256
terrain.reso_stack.apron = 64
st = stack.apply_preset(terrain, "MOUNTAINS")
print(f"terrain {size:.0f} m, mesh cell {cell} m, sim cell {sim_cell} m: generate {st.get('seconds')} s "
      f"({st.get('cells')} sim cells), total {time.perf_counter() - t:.1f} s")
check("tiled generation of 1 km under 60 s", st.get("seconds", 1e9) < 60, st)

water.add_water(bpy.context, terrain, level=-1.0)
if pop > 0:
    t = time.perf_counter()
    layers = scatter.populate(bpy.context, terrain, seed=1, density=pop)
    print(f"populate x{pop}: {time.perf_counter() - t:.1f} s")

dg = bpy.context.evaluated_depsgraph_get()
t = time.perf_counter()
a = convert.mesh_arrays(terrain, dg)
print(f"terrain evaluate+convert {time.perf_counter() - t:.1f} s: {len(a.tris)} triangles")
t = time.perf_counter()
_, lods = convert.chunk_lods(a, chunk, 2)
for n, lp in enumerate(lods, start=1):
    nt = sum(len(v.tris) for v in lp.values())
    print(f"  LOD{n} grid {convert.lod_grid(chunk, n):.0f} m: {nt} triangles ({nt / len(a.tris) * 100:.0f}%)")
print(f"  chunks and decimation {time.perf_counter() - t:.1f} s")
total_scatter = 0
for obj in world.objects:
    if obj.reso_scatter.terrain is not None:
        me = obj.evaluated_get(dg).to_mesh()
        n = sum(len(p.vertices) - 2 for p in me.polygons)
        obj.evaluated_get(dg).to_mesh_clear()
        total_scatter += n
print(f"scatter triangles (all layers, LOD0): {total_scatter}")

if url:
    t = time.perf_counter()
    st = sync.sync(url, world)
    print(f"first sync: {st} ({time.perf_counter() - t:.1f} s)")
    check("first sync of a 1 km world under 120 s", time.perf_counter() - t < 120)
    t = time.perf_counter()
    st = sync.sync(url, world)
    print(f"no-op sync: {st} ({time.perf_counter() - t:.1f} s)")
    check("no-op resync sends nothing", not st.get("chunks sent") and not st.get("meshes imported"), st)
    t = time.perf_counter()
    st = sync.sync(url, world)
    print(f"no-op sync again: {st} ({time.perf_counter() - t:.1f} s)")
    check("no-op resync of 1 km reuses everything in under 3 s", st.get("reused") == len(world.all_objects)
          and time.perf_counter() - t < 3, st)

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
