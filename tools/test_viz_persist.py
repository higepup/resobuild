"""Layer snapshots survive save/reopen and renames; Chunks channel for unchunked objects; Tiling UI.

  blender -b --factory-startup --python tools/test_viz_persist.py [-- --blend PATH]

Saves a temporary .blend (default: in the system temp folder) and reopens it.
"""
import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import convert, stack, viz  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
path = argv[argv.index("--blend") + 1] if "--blend" in argv else os.path.join(tempfile.gettempdir(),
                                                                                "rb_viz_persist.blend")
failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()

# Tiling settings are in the stack panel
class FakeLayout:
    def __init__(self, props):
        self.props = props

    def __getattr__(self, name):
        if name == "prop":
            return lambda data, prop, **kw: self.props.append(prop)
        if name in ("box", "row", "column", "split"):
            return lambda *a, **kw: FakeLayout(self.props)
        return lambda *a, **kw: _Dummy()


class _Dummy:
    def __setattr__(self, k, v):
        pass


bpy.ops.resobuild.add_terrain(size=96, preset="MOUNTAINS")
t = bpy.context.active_object
drawn = []
stack.draw(FakeLayout(drawn), t)
check("stack panel shows Tile Size and Tile Overlap", "tile_size" in drawn and "apron" in drawn, drawn)

# Chunks channel: unchunked object is one chunk, like sync
dg = bpy.context.evaluated_depsgraph_get()
t.reso_chunk = 0.0
dg = bpy.context.evaluated_depsgraph_get()
_, val, _, _ = viz.channel_values(t, dg, "CHUNKS")
check("unchunked object shows one chunk", len(np.unique(val)) == 1, len(np.unique(val)))
t.reso_chunk = 16.0
dg = bpy.context.evaluated_depsgraph_get()
_, val, _, _ = viz.channel_values(t, dg, "CHUNKS")
nchunks = len(convert.split(convert.mesh_arrays(t, dg), 16.0))
check("chunked object still matches sync's chunks", len(np.unique(val)) == nchunks, (len(np.unique(val)), nchunks))

# Persistence
rec = viz.record(t)
nlayers = len(t.reso_stack.layers)
check("snapshots recorded", rec is not None and len(rec["layers"]) == nlayers)
blob = t.get("_rb_viz")
size = sum(len(bytes(l[k])) for l in blob["layers"].values() for k in ("delta", "mask", "after") if k in l)
print(f"  saved snapshot data: {size / 1024:.0f} KiB for {nlayers} layers")
check("saved snapshot data is bounded", size < nlayers * 3 * viz.PERSIST ** 2 * 2, size)
after_mem = rec["layers"][nlayers - 1]["after"].copy()

# rename: record and thumbnails follow the object
t.name = "Renamed Terrain"
check("record survives a rename", viz.record(t) is rec)
check("thumbnail survives a rename", viz.thumb_image(t, 0, "result") is not None)
check("thumbnail preview survives a rename", viz.thumb_image(t, 0, "result").preview is not None)

bpy.ops.wm.save_as_mainfile(filepath=path)
viz._records.clear()  # simulate a fresh session (load_post also clears)
bpy.ops.wm.read_factory_settings(use_empty=True)
check("records gone after loading another file", not viz._records)
stores = []
_store = viz.store
viz.store = lambda *a, **kw: (stores.append(1), _store(*a, **kw))
bpy.ops.wm.open_mainfile(filepath=path)
viz.store = _store
t = bpy.data.objects["Renamed Terrain"]
# (icon ids are always 0 in background mode, so check the image preview instead)
check("thumbnails rebuilt on load", viz.thumb_image(t, 0, "result") is not None
      and viz.thumb_image(t, 0, "result").preview is not None)
img = viz.thumb_image(t, 0, "result")
px = np.empty(viz.THUMB * viz.THUMB * 4, np.float32)
img.pixels.foreach_get(px)
check("restored thumbnail is not blank", px.reshape(-1, 4)[:, :3].std() > 0.02)
check("mask thumbnail only for masked layers after load",
      viz.thumb_image(t, 1, "mask") is not None and viz.thumb_image(t, 0, "mask") is None)
check("no generate ran on load", not stores, len(stores))
r2 = viz.record(t)
check("snapshots restored after reopen", r2 is not None and sorted(r2["layers"]) == list(range(nlayers)))
a2 = r2["layers"][nlayers - 1]["after"]
step = after_mem.shape[0] // a2.shape[0] if a2.shape[0] else 1
check("restored snapshot matches (downsampled, float16)",
      np.abs(after_mem[::step, ::step][:a2.shape[0], :a2.shape[1]] - a2).max() < 0.1)
dg = bpy.context.evaluated_depsgraph_get()
_, val, _, _ = viz.channel_values(t, dg, "LAYER_AFTER", layer_index=nlayers - 1)
check("overlay layer channel works after reopen", np.isfinite(val).all() and val.std() > 0.1)

# rename after reopen, then duplicate + regenerate keeps both
t.name = "Again"
check("record survives a rename after reopen", viz.record(t) is r2)
dup = t.copy()
bpy.context.scene.collection.objects.link(dup)
stack.generate(t, force=True)
check("regenerate gives the object a new token", t["_rb_viz_token"] != dup["_rb_viz_token"])
check("duplicate keeps its own snapshots and thumbnails", viz.record(dup) is not None
      and viz.thumb_image(dup, 0, "result") is not None)
check("regenerated object has thumbnails", viz.thumb_image(t, 0, "result") is not None)

try:
    os.remove(path)
except OSError:
    pass
print("RESULT", "PASS" if not failures else f"FAIL {failures}")
