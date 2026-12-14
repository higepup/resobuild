"""Visualisation data test (no Resonite, no GPU needed).

  blender -b --factory-startup --python tools/test_viz.py

Checks layer snapshots, thumbnails, Preview Up To Layer and every overlay channel's values. The drawing itself
needs a Blender window: tools/shot_viz.py takes screenshots of it.
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import convert, stack, viz  # noqa: E402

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


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
bpy.ops.resobuild.add_terrain(size=96, preset="MOUNTAINS")
t = bpy.context.active_object
s = t.reso_stack
rec = viz.record(t)
check("a snapshot per layer", rec is not None and sorted(rec["layers"]) == list(range(len(s.layers))),
      None if rec is None else sorted(rec["layers"]))
kinds = {snap["kind"]: snap for snap in rec["layers"].values()}
d = kinds["FBM"]["delta"]
check("noise layer output is the noise itself (non-zero, both signs)", d.min() < 0 < d.max(), (d.min(), d.max()))
e = kinds["HYDRAULIC"]["delta"]
check("erosion output shows removal and deposition", e.min() < -0.05 and e.max() > 0.01, (e.min(), e.max()))
check("masked layer records its mask", kinds["RIDGED"]["mask"] is not None and
      0 <= kinds["RIDGED"]["mask"].min() and kinds["RIDGED"]["mask"].max() <= 1)
img = viz.thumb_image(t, 0, "result")
check("thumbnail images exist", img is not None and tuple(img.size) == (viz.THUMB, viz.THUMB))
px = np.empty(viz.THUMB * viz.THUMB * 4, np.float32)
img.pixels.foreach_get(px)
check("thumbnail is not blank", px.reshape(-1, 4)[:, :3].std() > 0.02)
check("mask thumbnail only for masked layers", viz.thumb_image(t, 1, "mask") is not None
      and viz.thumb_image(t, 0, "mask") is None)

# Preview Up To Layer: the terrain stops after the selected layer
full = attr(t, "rb_height").copy()
s.active = 0
s.preview_upto = True
part = attr(t, "rb_height")
co = np.empty(len(t.data.vertices) * 3, np.float32)
t.data.vertices.foreach_get("co", co)
co = co.reshape(-1, 3)
rec0 = viz.record(t)
after0 = viz.sample(rec0, rec0["layers"][0]["after"], co[:, 0], co[:, 1])
check("preview stops at the selected layer", np.abs(part - after0).max() < 0.05, float(np.abs(part - after0).max()))
check("preview differs from the full stack", np.abs(part - full).max() > 1.0)
check("only the selected layer's snapshot is kept while previewing", sorted(rec0["layers"]) == [0])
s.active = 2
part2 = attr(t, "rb_height")
check("selecting another layer regenerates the preview", np.abs(part2 - part).max() > 0.01)
s.preview_upto = False
check("turning preview off restores the full terrain", np.abs(attr(t, "rb_height") - full).max() < 1e-4)

# live thumbnails: layer edits refresh the images (scheduled from a timer in a window) but not the terrain
def thumb(obj, index, what):
    im = viz.thumb_image(obj, index, what)
    if im is None:
        return None
    p = np.empty(viz.THUMB * viz.THUMB * 4, np.float32)
    im.pixels.foreach_get(p)
    return p


check("nothing to refresh right after a generate", not viz.refresh_live(t))
generated, rec_before, orig = thumb(t, 0, "output"), viz.record(t), {}
for prop, value in (("scale", 40.0), ("octaves", 2), ("seed", 9), ("warp", 60.0), ("offset_x", 25.0), ("offset_y", -25.0)):
    prev = thumb(t, 0, "output")
    orig[prop] = getattr(s.layers[0], prop)
    setattr(s.layers[0], prop, value)
    check(f"changing {prop} changes the noise thumbnail",
          viz.refresh_live(t) and np.abs(thumb(t, 0, "output") - prev).max() > 0.05)
check("live thumbnails leave the terrain and its record alone",
      np.array_equal(attr(t, "rb_height"), full) and viz.record(t) is rec_before)
dup = t.copy()
bpy.context.scene.collection.objects.link(dup)
mine = thumb(t, 0, "output")
dup.reso_stack.layers[0].seed = 77
check("a duplicate's edit leaves the original's thumbnails alone", viz.refresh_live(dup)
      and np.array_equal(thumb(t, 0, "output"), mine) and not np.array_equal(thumb(dup, 0, "output"), mine))
bpy.data.objects.remove(dup)
s.layers[1].mask = "NONE"
viz.refresh_live(t)
check("turning a mask off removes its thumbnail", viz.thumb_image(t, 1, "mask") is None)
s.layers[1].mask = "NOISE"
for prop, value in orig.items():
    setattr(s.layers[0], prop, value)
check("going back to the generated settings restores its thumbnails",
      viz.refresh_live(t) and np.array_equal(thumb(t, 0, "output"), generated))

rec_before["params"] = ""  # as decoded from a file saved before snapshots kept a settings hash
prev, s.seed = thumb(t, 0, "output"), 1280
check("snapshots from an older file still follow a World Seed change",
      viz.refresh_live(t) and np.abs(thumb(t, 0, "output") - prev).max() > 0.05)
s.seed = 0
stack.generate(t, force=True)

# overlay channels
dg = bpy.context.evaluated_depsgraph_get()
before = sorted(a.name for a in t.data.attributes)
ntri = None
for ch, *_ in viz.CHANNELS:
    pos, val, nrm, kind = viz.channel_values(t, dg, ch, layer_index=1)
    ntri = ntri or len(val) // 3
    lo, hi = viz.value_range(val, kind)
    ok = pos.shape == (len(val), 3) and nrm.shape == pos.shape and np.isfinite(val).all() and len(val) == ntri * 3
    check(f"channel {ch}: {len(val) // 3} triangles, range {lo:.3g}..{hi:.3g}", ok)
    if ch == "SLOPE":
        check("slope within 0..90 degrees", val.min() >= 0 and val.max() <= 90)
    if ch == "SURFACE":
        check("surface ids are material slots", val.max() < len(t.data.materials))
    if ch == "CHUNKS":
        arrays = convert.mesh_arrays(t, dg)
        nchunks = len(convert.split(arrays, t.reso_chunk))
        check("chunk channel matches the chunks sync makes", len(np.unique(val)) == nchunks,
              (len(np.unique(val)), nchunks))
    if ch == "LAYER_MASK":
        check("layer mask in 0..1", val.min() >= -1e-6 and val.max() <= 1 + 1e-6)
check("the overlay never changes the mesh", sorted(a.name for a in t.data.attributes) == before)
rgb = viz.ramp(np.linspace(0, 1, 7))
check("colour ramp is finite and within 0..1", np.isfinite(rgb).all() and rgb.min() >= 0 and rgb.max() <= 1)

# tiled terrains get snapshots from a coarse pass
bpy.ops.resobuild.add_terrain(size=160, cell=2.0, preset="ROLLING")
t2 = bpy.context.active_object
t2.reso_stack.tile_size = 64
stack.generate(t2, force=True)
r2 = viz.record(t2)
check("tiled terrain still records snapshots", r2 is not None and len(r2["layers"]) == len(t2.reso_stack.layers))

print("RESULT", "PASS" if not failures else f"FAIL {failures}")
