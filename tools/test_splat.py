"""Blended surface layers (no Resonite needed: syncs into an in-memory fake world).

  blender -b --factory-startup --python tools/test_splat.py

- New terrains have Blend Layers on; the colour map lines up with the grid: sampled at each top face's own UVs
  through ColorMapScale/Offset (bilinear, like the shader) it gives that face's layer, and every texel's weights
  sum to 1 (255).
- Blend Width sets how far a straight border fades.
- A chunk with more than 4 layers keeps the 4 most used; the dropped layer's cells get the nearest kept layer,
  so no texel has zero weight.
- Steep faces keep their per-face materials in their own submeshes; LOD levels keep the same split.
- Sync makes PBS_ColorSplatMetallic materials with the right textures, mapping and transition; chunk and LOD
  renderers use them for submesh 0. A second sync sends nothing; a layer edit re-sends only the colour map; Blend
  off goes back to per-face materials.
- The viewport preview uses object-linked slots and leaves the mesh's materials and face indices alone.
"""
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import resobuild  # noqa: E402
from resobuild import convert, splat, sync  # noqa: E402
from fakeworld import URL, WORLD  # noqa: E402

failures = []
GRASS, DIRT, SAND, SNOW, ROCK = range(5)


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def plan(obj, chunk=16.0):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    a = convert.mesh_arrays(obj, dg)
    own = a.tri_mat.copy()
    return a, own, splat.plan(obj, a, chunk)


def sets_of(blends):
    return list({id(v): v for v in blends.values()}.values())


def add_brush(obj, layer, shape, at, scale=(1, 1, 1), exact=True):
    s = obj.reso_surface
    s.active = layer
    if exact:
        s.layers[layer].breakup = 0.0  # (breakup also jitters the layer's rule borders everywhere)
    bpy.context.view_layer.objects.active = obj
    bpy.context.scene.cursor.location = obj.location + Vector((at[0], at[1], 0))  # (matrix_world may be stale)
    bpy.ops.resobuild.surface_brush_add(kind="PAINT", shape=shape)
    b = bpy.context.active_object
    b.scale = scale
    bpy.context.view_layer.objects.active = obj
    return b


def comps(type_name):
    return {cid: c for cid, c in WORLD.comps.items() if c["type"].endswith("." + type_name)}


def tex_tag(cid):
    return WORLD.slots[WORLD.comps[cid]["slot"]]["tag"]


resobuild.register()
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
scene = bpy.context.scene

# ------------------------------------------------------------------------------------------ mapping (preset)
print("mapping")
bpy.ops.resobuild.add_terrain(size=64.0, cell=1.0, chunk=16.0, preset="PLATEAUS", tile=2.0)
t = bpy.context.active_object
t.name = "Hills"
s = t.reso_surface
check("new default layers blend", s.blend and splat.enabled(t) and abs(s.blend_width - 2.0) < 1e-6
      and abs(s.blend_sharpness - 0.05) < 1e-6)
tile = float(splat.modifier_input(t, "Tile Size"))
check("Tile Size read from the modifier", abs(tile - 2.0) < 1e-6, tile)

for width in (0.0, 2.0):
    s.blend_width = width
    a, own, blends = plan(t)
    top = splat.top_triangles(a, tile)
    check(f"[w={width}] blended chunks found", len(blends) >= 4, len(blends))
    marked = a.tri_mat == splat.SPLAT
    check(f"[w={width}] only top triangles are marked", not (marked & ~top).any())
    keys = np.array([f"{i}_{j}" for i, j in zip(*convert.chunk_index(a, 16.0))])
    in_blended = np.isin(keys, list(blends))
    check(f"[w={width}] every top triangle of a blended chunk is marked", (marked == (top & in_blended)).all())
    check(f"[w={width}] side triangles keep their material", (a.tri_mat[~top] == own[~top]).all()
          and (~top).sum() > 100, int((~top).sum()))
    bad = fair = 0
    for ss in sets_of(blends):
        sums = ss.rgba.astype(int)[..., :len(ss.layers)].sum(axis=2)
        check(f"[w={width}] {ss.layers}: texels sum to 255", (sums == 255).all(), np.unique(sums))
        check(f"[w={width}] {ss.layers}: unused channels empty", (ss.rgba[..., len(ss.layers):] == 0).all())
        sel = np.flatnonzero(marked & np.isin(keys, ss.chunks) & np.isin(own, ss.layers))
        uv = a.uv[a.tris[sel]].mean(axis=1)               # each triangle's own UV centre
        w = splat.sample(ss, uv)
        ch = np.searchsorted(ss.layers, own[sel])
        mine = w[np.arange(len(sel)), ch]
        if width == 0.0:
            bad += int((mine < 0.5).sum())  # unblurred: the face's own texel dominates its triangles
        else:
            fair += int((np.argmax(w, axis=1) == ch).sum())
            bad += len(sel)
        # exact texel centres: the cell centre's UV maps onto the face's own texel
        g = splat.grid(t)
        c = a.pos[a.tris[sel]].mean(axis=1)
        i, j = splat.cell_of(g, -c[:, 0], -c[:, 2])
        cuv = np.stack([g.x0 + (i + 0.5) * g.cell, g.y0 + (j + 0.5) * g.cell], axis=1) / tile
        m = cuv * np.array(ss.scale) + np.array(ss.offset)
        h, wd = ss.rgba.shape[:2]
        ti, tj = m[:, 0] * wd - 0.5, m[:, 1] * h - 0.5
        check(f"[w={width}] {ss.layers}: cell centres land on texel centres",
              np.abs(ti - np.round(ti)).max() < 1e-4 and np.abs(tj - np.round(tj)).max() < 1e-4
              and np.allclose(np.round(ti), i - ss.origin[0]) and np.allclose(np.round(tj), j - ss.origin[1]))
        if width == 0.0:
            texel = ss.rgba[np.round(tj).astype(int), np.round(ti).astype(int)]
            check(f"[w={width}] {ss.layers}: unblurred texel is the face's layer, one-hot",
                  (texel[np.arange(len(sel)), ch] == 255).all())
    if width == 0.0:
        check("[w=0] every face's own layer wins on its triangles", bad == 0, bad)
    else:
        check("[w=2] most faces' own layer still has the most weight", fair > 0.85 * bad, (fair, bad))

# ------------------------------------------------------------------------------------------ submeshes and LODs
print("submeshes and LODs")
s.blend_width = 2.0
a, own, blends = plan(t)
pieces, lods = convert.chunk_lods(a, 16.0, 2)
ok_first = ok_lod = steep = 0
for key, piece in pieces.items():
    d = convert.pack(piece)
    if key in blends:
        ok_first += d.material_indices[0] == splat.SPLAT
        steep += len(d.material_indices) > 1
        for lv in lods:
            if key in lv:
                ld = convert.pack(lv[key])
                ok_lod += (ld.material_indices[0] == splat.SPLAT
                           and set(ld.material_indices) <= set(d.material_indices))
    else:
        check(f"unblended chunk {key} has no splat submesh", splat.SPLAT not in d.material_indices)
check("every blended chunk: submesh 0 is the splat", ok_first == len(blends), (ok_first, len(blends)))
check("some blended chunks have steep-face submeshes", steep > 0, steep)
check("LOD levels keep the splat as submesh 0 and only the chunk's materials",
      ok_lod == sum(1 for lv in lods for k in lv if k in blends), ok_lod)

# ------------------------------------------------------------------------------------------ flat: width
print("blend width")
bpy.ops.resobuild.add_terrain(size=32.0, cell=1.0, chunk=16.0, preset="NONE", height=0.0, terrace=0.0)
f = bpy.context.active_object
f.name = "Flat"
f.location = (100.0, 0.0, 0.0)  # object space: the map doesn't care
check("a renamed terrain keeps its own surface group when a new terrain takes its old name",
      t.modifiers["ResoBuild Surface"].node_group != f.modifiers["ResoBuild Surface"].node_group)
check("adding a terrain keeps the other terrains' modifier inputs (the shared group is rebuilt)",
      abs(float(splat.modifier_input(t, "Tile Size")) - 2.0) < 1e-6, splat.modifier_input(t, "Tile Size"))
fs = f.reso_surface
add_brush(f, DIRT, "PLANE", (8.0, 0.0), (1.0, 4.0, 1.0))   # Dirt on x in 4..12 (an 8 m band), Grass elsewhere


def dirt_profile(width):
    """Distance over which Dirt's weight rises from 0.02 to 0.98 across the band's x = 4 border (along y = 0.5),
    sampled like the shader from the map of the chunk under each x."""
    fs.blend_width = width
    a, own, blends = plan(f)
    xs = np.arange(-16, 16, 0.05)
    uv = np.stack([xs, np.full_like(xs, 0.5)], axis=1) / float(splat.modifier_input(f, "Tile Size"))
    w = np.zeros(len(xs))
    for ss in sets_of(blends):
        if DIRT in ss.layers:
            for c in ss.chunks:
                ci = int(c.split("_")[0])
                sel = (xs >= -(ci + 1) * 16) & (xs < -ci * 16)  # Resonite X = -x
                w[sel] = splat.sample(ss, uv[sel])[:, list(ss.layers).index(DIRT)]
    rise, full = xs[(w > 0.02) & (xs < 8)], xs[(w > 0.98) & (xs < 8)]
    return float(full.min() - rise.min()) if len(rise) and len(full) else -1.0


r2, r6 = dirt_profile(2.0), dirt_profile(6.0)
check("2 m width: the border fades over about 2 m (+1 cell of bilinear)", 1.8 <= r2 <= 3.2, r2)
check("6 m width: the border fades over about 6 m (+1 cell of bilinear)", 5.5 <= r6 <= 7.2, r6)

# ------------------------------------------------------------------------------------------ more than 4 layers
print("more than 4 layers")
fs.blend_width = 2.0
for o in [o for o in bpy.data.objects if o.name.startswith("Brush")]:
    bpy.data.objects.remove(o)
# chunk x, y in 0..16 (key -1_-1), Grass base; squares (8 m plane brushes, scaled): Dirt 6x6 cells, Sand and
# Snow 4x4, Rock 2x2 (the least used)
add_brush(f, DIRT, "PLANE", (4.0, 4.0), (0.75, 0.75, 1))
add_brush(f, SAND, "PLANE", (12.0, 4.0), (0.6, 0.6, 1))
add_brush(f, SNOW, "PLANE", (4.0, 12.0), (0.4, 0.4, 1))
add_brush(f, ROCK, "PLANE", (12.0, 12.0), (0.15, 0.15, 1))
for ly in fs.layers:
    ly.breakup = 0.0
a, own, blends = plan(f)
ss = blends.get("-1_-1")
mask_chunk = np.array([k == "-1_-1" for k in (f"{i}_{j}" for i, j in zip(*convert.chunk_index(a, 16.0)))])
present = np.unique(own[mask_chunk])
check("the chunk holds 5 layers", len(present) == 5, present)
check("its material keeps 4, dropping the least used (Rock)", ss is not None and ss.layers == (GRASS, DIRT, SAND,
                                                                                               SNOW), ss and ss.layers)
sums = ss.rgba.astype(int)[..., :4].sum(axis=2)
check("no zero-weight texels (dropped cells went to a kept layer)", (sums == 255).all(), np.unique(sums))
rock = mask_chunk & (own == ROCK)
check("Rock's faces are still drawn by the splat material", (a.tri_mat[rock] == splat.SPLAT).all())
for o in [o for o in bpy.data.objects if o.name.startswith("Brush")]:
    bpy.data.objects.remove(o)

# ------------------------------------------------------------------------------------------ preview
print("preview")
splat.refresh_preview(t)
check("preview: object-linked slots with preview materials",
      all(sl.link == "OBJECT" and sl.material.get("rb_preview_of") == t.data.materials[k]
          for k, sl in enumerate(t.material_slots)))
check("preview: the mesh keeps the layer materials", [m.name for m in t.data.materials]
      == [ly.material.name for ly in s.layers if ly.enabled])
check("preview: sync sees the layer materials", [convert.slot_material(sl) for sl in t.material_slots]
      == list(t.data.materials))
check("preview: weight images exist", bpy.data.images.get(".RB blend Hills 0") is not None)

# ------------------------------------------------------------------------------------------ sync
print("sync")
bpy.data.objects.remove(f)
st = sync.sync(URL, None, log=lambda *x: None)
print("first sync:", st)
splats = comps("PBS_ColorSplatMetallic")
a, own, blends = plan(t)
check("one splat material per layer set", len(splats) == len(sets_of(blends)) >= 3,
      (len(splats), len(sets_of(blends))))
by_scale = {(round(ss.scale[0], 6), round(ss.offset[0], 6), round(ss.offset[1], 6)): ss for ss in sets_of(blends)}
good = 0
for cid, c in splats.items():
    m = c["members"]
    sc, off = m["ColorMapScale"]["value"], m["ColorMapOffset"]["value"]
    ss = by_scale.get((round(sc["x"], 6), round(off["x"], 6), round(off["y"], 6)))
    ok = (ss is not None and m["ColorMapScale"]["$type"] == "float2"
          and tex_tag(m["ColorMap"]["targetId"]).endswith(":BC")
          and tex_tag(m["PackedHeightMap"]["targetId"]).endswith(":P")
          and abs(m["HeightTransitionRange"]["value"] - 0.05) < 1e-6
          and m["TextureScale"]["value"] == {"x": 1.0, "y": 1.0})
    if ok:
        for k in range(4):
            target = m[f"AlbedoTexture{k}"]["targetId"]
            ok &= target in WORLD.comps  # never null: an empty slot renders white where it leaks
            if k >= len(ss.layers):      # unused slots repeat layer 0
                ok &= (target == m["AlbedoTexture0"]["targetId"]
                       and m[f"AlbedoColor{k}"]["value"] == m["AlbedoColor0"]["value"])
    good += ok
check("splat materials: colour map (bilinear, clamped), heights (point), mapping, transition, albedo textures",
      good == len(splats), good)
check("some sets have fewer than 4 layers (their unused slots are filled)",
      any(len(ss.layers) < 4 for ss in sets_of(blends)), [ss.layers for ss in sets_of(blends)])
grass_img = convert.material_info(t.data.materials[GRASS]).image
dirt_img = convert.material_info(t.data.materials[DIRT]).image
fl = splat.height_floor(0.05)
for n in (1, 2, 3, 4):
    imgs = [grass_img, dirt_img, None, grass_img][:n]
    hp = splat.packed_heights(imgs, fl)
    ok = (hp.min() >= int(fl * 255) and hp.max() <= 255
          and all((hp[..., k] == hp[..., 0]).all() for k in range(n, 4)))
    check(f"packed heights of {n} layer(s): all channels at or above the floor, unused ones repeat layer 0", ok,
          (hp.min(), [int(hp[..., k].min()) for k in range(4)]))
check("height floor covers a 4-way blend at the default Transition (4 * 0.05 <= floor)", 4 * 0.05 <= fl, fl)
cmap_paths = {os.path.basename(m["filePath"]) for m in WORLD.imports if m.get("$type") == "importTexture2DFile"}
check("colour maps are PNG files in the temp folder", len(cmap_paths) >= len(splats) + 1)

renderers = comps("MeshRenderer")
chunk_r = [c for c in renderers.values() if (WORLD.slots[c["slot"]]["tag"] or "").startswith("rb:chunk:")]
lod_r = [c for c in renderers.values() if (WORLD.slots[c["slot"]]["tag"] or "").startswith("rb:lod:")]
first = [c["members"]["Materials"]["elements"][0]["targetId"] for c in chunk_r]
check("blended chunks' renderers use a splat material first", sum(x in splats for x in first) == len(blends),
      (sum(x in splats for x in first), len(blends)))
lfirst = [c["members"]["Materials"]["elements"][0]["targetId"] for c in lod_r]
check("their LOD renderers too", sum(x in splats for x in lfirst) == 2 * len(blends), sum(x in splats for x in lfirst))
side = [e["targetId"] for c in chunk_r for e in c["members"]["Materials"]["elements"][1:]]
check("steep faces use the layer materials", side and all(WORLD.comps[x]["type"].endswith("PBS_Metallic")
                                                          for x in side))

n_imports = len(WORLD.imports)
st = sync.sync(URL, None, log=lambda *x: None)
check("a second sync sends nothing", len(WORLD.imports) == n_imports and "materials changed" not in st
      and "chunks sent" not in st, st)
sync.set_tracking(True)  # forget the cache: a full conversion must find nothing to change either
st = sync.sync(URL, None, log=lambda *x: None)
check("a full re-conversion sends nothing", len(WORLD.imports) == n_imports and "materials changed" not in st
      and "chunks sent" not in st, st)

print("layer edit")
# a Dirt patch on flat top faces (paint wins over every rule, so pick a spot without steep faces)
top = splat.top_triangles(a, tile)
c = a.pos[a.tris].mean(axis=1)
cx, cy = -c[:, 0], -c[:, 2]
spot = None
for k in np.flatnonzero(top & (np.abs(cx) < 28) & (np.abs(cy) < 28)):
    near = np.hypot(cx - cx[k], cy - cy[k]) < 2.5
    if top[near].all() and (own[near] != DIRT).any():
        spot = (float(np.round(cx[k] - 0.5) + 0.5), float(np.round(cy[k] - 0.5) + 0.5))
        break
check("found flat ground to paint", spot is not None)
add_brush(t, DIRT, "CIRCLE", spot, (0.4, 0.4, 1), exact=False)  # 1.6 m radius
a2, own2, blends2 = plan(t)
same_sets = [ss.layers for ss in sets_of(blends2)] == [ss.layers for ss in sets_of(blends)]
moved = [k for k in set(blends) | set(blends2)
         if (k in blends) != (k in blends2) or blends[k].layers != blends2[k].layers]  # chunks changing set
st = sync.sync(URL, None, log=lambda *x: None)
kinds = [m["$type"] for m in WORLD.imports[n_imports:]]
print("after a Dirt patch:", st, kinds, "chunks changing set:", moved)
check("a layer edit imports no mesh", "importMeshRawData" not in kinds and "meshes imported" not in st, kinds)
check("...only textures: the colour map(s)" + ("" if same_sets else " and the new sets' height maps"),
      set(kinds) == {"importTexture2DFile"} and 1 <= len(kinds) <= len(sets_of(blends2)) * (1 if same_sets else 2),
      kinds)
check("...and updates the splat materials in place", len(comps("PBS_ColorSplatMetallic")) == len(sets_of(blends2))
      and st.get("materials changed", 0) >= 1, st)
check("...rebuilding only chunks whose layer set changed (their renderers; meshes are reused)",
      st.get("chunks sent", 0) == len(moved), (st.get("chunks sent", 0), moved))

print("blend off")
s.blend = False
check("blend off: preview slots back to the data materials", all(sl.link == "DATA" for sl in t.material_slots))
st = sync.sync(URL, None, log=lambda *x: None)
print("blend off:", st)
check("no splat materials left", not comps("PBS_ColorSplatMetallic"))
first = [c["members"]["Materials"]["elements"][0]["targetId"] for c in comps("MeshRenderer").values()]
check("renderers use per-face materials only", all(WORLD.comps[x]["type"].endswith("PBS_Metallic") for x in first))
check("colour map textures collected", not any((s2["tag"] or "").endswith(":BC") for s2 in WORLD.slots.values()))

resobuild.unregister()
print("RESULT", "PASS" if not failures else f"FAIL {failures}")
