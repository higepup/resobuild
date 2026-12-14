"""Blended surface layers (no Resonite needed: syncs into an in-memory fake world).

  blender -b --factory-startup --python tools/test_splat.py

- New terrains have Blend Layers on; the colour map lines up with the grid: sampled at each top face's own UVs
  through ColorMapScale/Offset (bilinear, like the shader) it gives that face's layer, and every texel's weights
  sum to 1 (255).
- Blend Width sets how far a straight border fades.
- A chunk with more than 4 layers keeps the 4 most used; the dropped layer's cells get the nearest kept layer,
  so no texel has zero weight.
- Steep faces (side faces) blend too, in their side plane: the ground's layer above a wall fades down it and the
  ground's layer at its foot fades up, over min(Width, wall height / 2), into the wall's own layer (synthetic
  wall, sampled through the side map's mapping like the shader); a wall with the same layer all round gets no
  side map; ground next to a wall keeps its own layer (no cliff layer in any top map). Side submeshes follow
  the top one, only where a side set exists; LOD levels keep the same split.
- Sync makes PBS_ColorSplatMetallic materials with the right textures, mapping and transition; chunk and LOD
  renderers use them for submesh 0. A second sync sends nothing; a layer edit re-sends only the colour map; Blend
  off goes back to per-face materials.
- The viewport preview uses object-linked slots and leaves the mesh's materials and face indices alone; its side
  atlases give the same weights as the synced side maps.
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


def sets_of(blends, side=False):
    """Unique top (or side) splat sets of a plan."""
    return list({id(v): v for d in blends.values() for v in d.values() if (v.facing >= 0) == side}.values())


def top_keys(blends):
    return [k for k, d in blends.items() if splat.SPLAT in d]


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
    check(f"[w={width}] blended chunks found", len(top_keys(blends)) >= 4, len(blends))
    marked = a.tri_mat == splat.SPLAT
    check(f"[w={width}] only top triangles are marked", not (marked & ~top).any())
    keys = np.array([f"{i}_{j}" for i, j in zip(*convert.chunk_index(a, 16.0))])
    in_blended = np.isin(keys, top_keys(blends))
    check(f"[w={width}] every top triangle of a blended chunk is marked", (marked == (top & in_blended)).all())
    sidem = a.tri_mat <= -2
    check(f"[w={width}] steep triangles keep their material or get a side code", (~top).sum() > 100
          and ((a.tri_mat[~top] == own[~top]) | sidem[~top]).all() and not (sidem & top).any(), int((~top).sum()))
    if width == 0.0:
        check("[w=0] no side maps (nothing to fade over)", not sets_of(blends, side=True) and not sidem.any())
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
ok_first = ok_lod = side_ok = lodsides = nsides = 0
for key, piece in pieces.items():
    d = convert.pack(piece)
    mi = d.material_indices
    codes = sorted((c for c in blends.get(key, {}) if c != splat.SPLAT), reverse=True)
    want = ([splat.SPLAT] if splat.SPLAT in blends.get(key, {}) else []) + codes
    side_ok += mi[:len(want)] == want and all(m >= 0 for m in mi[len(want):])  # top, sides (-2, -3, ...), slots
    if splat.SPLAT in blends.get(key, {}):
        ok_first += mi[0] == splat.SPLAT
        for lv in lods:
            if key in lv:
                ld = convert.pack(lv[key])
                ok_lod += (ld.material_indices[0] == splat.SPLAT
                           and set(ld.material_indices) <= set(mi))
    else:
        check(f"unblended chunk {key} has no splat submesh", splat.SPLAT not in mi)
    for lv in lods:
        if key in lv and codes:
            lodsides += sum(c in convert.pack(lv[key]).material_indices for c in codes)
            nsides += len(codes)
nb = len(top_keys(blends))
check("every blended chunk: submesh 0 is the splat", ok_first == nb, (ok_first, nb))
check("submeshes: top splat, then side splats (exactly the chunk's side sets), then per-face materials",
      side_ok == len(pieces), (side_ok, len(pieces)))
check("some chunks have side splat submeshes", any(c <= -2 for d in blends.values() for c in d))
check("LOD levels keep the splat as submesh 0 and only the chunk's materials",
      ok_lod == sum(1 for lv in lods for k in lv if k in top_keys(blends)), ok_lod)
check("LOD levels keep the side submeshes (where their faces survive decimation)", lodsides >= 0.9 * nsides,
      (lodsides, nsides))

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
ss = blends.get("-1_-1", {}).get(splat.SPLAT)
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

# ------------------------------------------------------------------------------------------ side blend: synthetic
print("side blend: synthetic wall")


def wall_mesh(below, wall, above, height=4.0, n=16):
    """Ground at z = 0 for x < 8, a wall rising over x 8..9 to `height` (facing -X), ground at `height` beyond:
    corners (Blender winding), layer, top, side axis per triangle."""
    def h(x):
        return 0.0 if x <= 8 else height
    B, lay, top_, ax = [], [], [], []
    for j in range(n):
        for i in range(n):
            p = [(x, y, h(x)) for x, y in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
            for tri in ((p[0], p[1], p[2]), (p[0], p[2], p[3])):
                B.append(tri)
                lay.append(below if i < 8 else above if i > 8 else wall)
                top_.append(i != 8)
                ax.append(-1 if i != 8 else 0)
    return np.array(B, float), np.array(lay), np.array(top_), np.array(ax, np.int8)


def wall_sets(below, wall, above, height=4.0, width=2.0):
    B, lay, top_, ax = wall_mesh(below, wall, above, height)
    z0 = np.zeros(len(B), np.int64)
    sf = splat.side_field(splat.Grid(0.0, 0.0, 1.0, 16, 16), B, lay, top_, ax, z0, z0, width, 5)
    return sf, splat.side_sets(sf, z0, z0, False, 1.0, 0.05)


def wall_profile(ss, layer, zs, y=5.3):
    """Weight of a layer up the wall at height zs, sampled through the side UVs (y, z) / tile like the shader."""
    uv = np.stack([np.full(len(zs), y), zs], axis=1)
    return splat.sample(ss, uv)[:, list(ss.layers).index(layer)]


sf, got = wall_sets(GRASS, ROCK, SNOW)
check("a grass / rock / snow wall gets one side set, facing -X", len(got) == 1 and got[0][1] == splat.side_code(1)
      and got[0][3].layers == (GRASS, SNOW, ROCK), [(g_[1], g_[3].layers) for g_ in got])
ss = got[0][3]
check("its texels sum to 255, unused channels empty", (ss.rgba[..., :3].astype(int).sum(axis=2) == 255).all()
      and (ss.rgba[..., 3] == 0).all())
zs = np.linspace(0.0, 4.0, 81)
snow, grass, rock = (wall_profile(ss, ly, zs) for ly in (SNOW, GRASS, ROCK))
want_snow = np.clip(1 - (4 - zs) / 2.0, 0, 1)   # Width 2 on a 4 m wall: 2 m fades from the top and the foot
want_grass = np.clip(1 - zs / 2.0, 0, 1)
check("top edge: the ground above's layer (Snow) has weight ~1", snow[-2] > 0.95, snow[-2])
check("foot: the ground below's layer (Grass) has weight ~1", grass[1] > 0.95, grass[1])
check("Snow fades down over Width, Grass up, Rock in between (sampled like the shader)",
      np.abs(snow - want_snow).max() < 0.02 and np.abs(grass - want_grass).max() < 0.02
      and np.abs(rock - (1 - want_snow - want_grass)).max() < 0.02,
      (np.abs(snow - want_snow).max(), np.abs(grass - want_grass).max()))
_, got = wall_sets(GRASS, ROCK, SNOW, width=1.0)
check("Width 1: Rock alone from 1 m below the top to 1 m above the foot",
      (wall_profile(got[0][3], ROCK, np.linspace(1.0, 3.0, 21)) > 0.98).all())
_, got = wall_sets(GRASS, ROCK, GRASS, height=2.0)
mid = wall_profile(got[0][3], ROCK, np.array([1.0]))[0] if got else -1
check("a wall lower than 2 x Width fades over half its height each way: Rock at its middle", mid > 0.98, mid)
for lays in ((ROCK, ROCK, ROCK), (GRASS, GRASS, GRASS)):
    _, got = wall_sets(*lays)
    check(f"same layer below, on and above the wall {lays}: no side map", not got, len(got))
_, got = wall_sets(ROCK, ROCK, SNOW)
check("rock below, snow above: a side map with Snow and Rock only", len(got) == 1 and got[0][3].layers == (SNOW, ROCK),
      got and got[0][3].layers)

# ------------------------------------------------------------------------------------------ side blend: terrain
print("side blend: terrain")
a, own, blends = plan(t)
top = splat.top_triangles(a, tile)
sides = sets_of(blends, side=True)
check("side sets: texels sum to 255, unused channels empty",
      all((ss.rgba[..., :len(ss.layers)].astype(int).sum(axis=2) == 255).all()
          and (ss.rgba[..., len(ss.layers):] == 0).all() for ss in sides), len(sides))
steep_only = set(np.unique(own[~top]).tolist()) - set(np.unique(own[top]).tolist())
check("ground next to a wall keeps its own layer: no steep-only layer in any top map",
      steep_only and not any(set(ss.layers) & steep_only for ss in sets_of(blends)),
      (steep_only, [ss.layers for ss in sets_of(blends)]))
# walls' top edges and feet, through the real UVs: the adjacent ground's layer has (nearly) all the weight
B = splat.blender_corners(a)
code_of = a.tri_mat
keys = np.array([f"{i}_{j}" for i, j in zip(*convert.chunk_index(a, 16.0))])
corner_layer = {}
for k in np.flatnonzero(top):
    for p in B[k]:
        corner_layer.setdefault(tuple(np.round(p, 4)), set()).add(int(own[k]))
edge_w = {1: [], -1: []}
for k in np.flatnonzero(code_of <= -2):  # sample along each wall edge shared with ground, just inside the face
    ss = blends[keys[k]][int(code_of[k])]
    c = B[k].mean(axis=0)
    uvk = a.uv[a.tris[k]][[0, 2, 1]]
    ai = 1 if int(code_of[k]) >= -3 else 0   # along-axis: object y for faces facing X, x for faces facing Y
    P = B[k][:, [ai, 2]]
    d1, d2 = P[1] - P[0], P[2] - P[0]
    area2 = abs(d1[0] * d2[1] - d1[1] * d2[0])
    if area2 < 0.5 * np.linalg.norm(np.cross(B[k][1] - B[k][0], B[k][2] - B[k][0])):
        continue  # squashed by its side projection (flat, or facing the other axis than its quad): a smear anyway
    for e0, e1 in ((0, 1), (1, 2), (2, 0)):
        l0 = corner_layer.get(tuple(np.round(B[k][e0], 4)))
        l1 = corner_layer.get(tuple(np.round(B[k][e1], 4)))
        if not l0 or not l1 or len(l0 | l1) > 1 or abs(B[k][e0][2] - B[k][e1][2]) > 1e-3:
            continue  # a level edge whose ends touch ground of one layer
        ly = next(iter(l0))
        if ly not in ss.layers or abs(B[k][e0][2] - c[2]) < 1e-3:
            continue
        for tt in np.linspace(0.1, 0.9, 9):
            p = B[k][e0] + tt * (B[k][e1] - B[k][e0])
            q = p + 0.05 * (c - p) / np.linalg.norm(c - p)
            uv = (uvk[e0] + tt * (uvk[e1] - uvk[e0])) + (q - p)[[ai, 2]] / tile
            edge_w[1 if p[2] > c[2] else -1].append(splat.sample(ss, uv[None])[0, list(ss.layers).index(ly)])
for kd, nm in ((1, "top edge"), (-1, "foot")):
    w = np.array(edge_w[kd])
    print(f"  {nm}: {len(w)} points, adjacent ground layer weight median {np.median(w):.2f}, "
          f">= 0.8 on {(w >= 0.8).mean():.0%}")
    check(f"walls' {nm}: the adjacent ground's layer has weight >= 0.8 along most of it", len(w) > 100
          and (w >= 0.8).mean() > 0.9, (len(w), (w >= 0.8).mean() if len(w) else None))
print("  side field:", splat.LAST_STATS)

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
# the preview's side atlases hold the same weights as the synced side maps (sampled at each side face's centre)
W_, sfp, g_, chunk_ = splat.preview_fields(t)
atl = [splat.side_atlas(sfp, f) for f in range(4)]
diffs = []
Bc = splat.blender_corners(a).mean(axis=1)
ci_, cj_ = convert.chunk_index(a, 16.0)
for k in np.flatnonzero(a.tri_mat <= -2):
    ss = blends[keys[k]][int(a.tri_mat[k])]
    fc = -2 - int(a.tri_mat[k])
    A_, mp = atl[fc]
    c = Bc[k]
    full = splat.sample_atlas(A_, mp, [c[1] if fc < 2 else c[0]], [c[2]], [ci_[k] if fc < 2 else cj_[k]])[0]
    if full[list(ss.layers)].sum() < 0.99:
        continue  # a layer the synced set dropped (more than 4)
    synced = splat.sample(ss, a.uv[a.tris[k]].mean(axis=0)[None])[0, :len(ss.layers)]
    diffs.append(np.abs(synced - full[list(ss.layers)]).max())
diffs = np.array(diffs)
check("preview side atlases match the synced side maps (max weight difference < 0.02 on 98% of side faces)",
      len(diffs) > 100 and (diffs < 0.02).mean() > 0.98, (len(diffs), (diffs < 0.02).mean() if len(diffs) else 0))
check("preview: side atlas images exist", bpy.data.images.get(".RB side +X Hills 0") is not None
      and bpy.data.images.get(".RB side -Y Hills 0") is not None)

# ------------------------------------------------------------------------------------------ sync
print("sync")
bpy.data.objects.remove(f)
st = sync.sync(URL, None, log=lambda *x: None)
print("first sync:", st)
splats = comps("PBS_ColorSplatMetallic")
a, own, blends = plan(t)
all_sets = sets_of(blends) + sets_of(blends, side=True)
check("one splat material per layer set (top) and per side set", len(splats) == len(all_sets)
      and len(sets_of(blends)) >= 2 and len(sets_of(blends, side=True)) >= 4,
      (len(splats), [ss.layers for ss in sets_of(blends)], len(sets_of(blends, side=True))))
by_scale = {(round(ss.scale[0], 6), round(ss.scale[1], 6), round(ss.offset[0], 6), round(ss.offset[1], 6)): ss
            for ss in all_sets}
good = 0
for cid, c in splats.items():
    m = c["members"]
    sc, off = m["ColorMapScale"]["value"], m["ColorMapOffset"]["value"]
    ss = by_scale.get((round(sc["x"], 6), round(sc["y"], 6), round(off["x"], 6), round(off["y"], 6)))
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


def shader_sees(q):
    """What Resonite's shader reads from a DirectLoad texture: RGB decoded as sRGB, alpha as it is."""
    v = q / 255.0
    v[..., :3] = np.where(v[..., :3] <= 0.04045, v[..., :3] / 12.92, ((v[..., :3] + 0.055) / 1.055) ** 2.4)
    return v


ramp4 = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 4, axis=2)
err = np.abs(shader_sees(splat.srgb_encoded(ramp4)) - ramp4 / 255.0).max()
check("encoded maps reach the shader as the planned values", err < 0.006, err)
sent = {tex_tag(c["members"]["ColorMap"]["targetId"]).split(":")[2] for c in splats.values()}
check("the weight maps sent are the encoded ones", sent == {
    os.path.basename(convert.png_file(splat.srgb_encoded(ss.rgba)))[:-4] for ss in all_sets})

renderers = comps("MeshRenderer")
chunk_r = [c for c in renderers.values() if (WORLD.slots[c["slot"]]["tag"] or "").startswith("rb:chunk:")]
lod_r = [c for c in renderers.values() if (WORLD.slots[c["slot"]]["tag"] or "").startswith("rb:lod:")]
first = [c["members"]["Materials"]["elements"][0]["targetId"] for c in chunk_r]
nb = len(blends)  # chunks with a top or side splat submesh: theirs comes first
check("blended chunks' renderers use a splat material first", sum(x in splats for x in first) == nb,
      (sum(x in splats for x in first), nb))
lfirst = [c["members"]["Materials"]["elements"][0]["targetId"] for c in lod_r]
check("their LOD renderers too", sum(x in splats for x in lfirst) == 2 * nb, sum(x in splats for x in lfirst))
nsub = sum(len(d) for d in blends.values())
mats_r = [[e["targetId"] for e in c["members"]["Materials"]["elements"]] for c in chunk_r]
used = sum(sum(x in splats for x in r) for r in mats_r)
check("chunk renderers use one splat material per top and side submesh", used == nsub, (used, nsub))
check("other steep faces use the layer materials", all(WORLD.comps[x]["type"].endswith("PBS_Metallic")
                                                       for r in mats_r for x in r if x not in splats))

n_imports = len(WORLD.imports)
st = sync.sync(URL, None, log=lambda *x: None)
texs = [c for c in WORLD.comps.values() if c["type"].endswith("StaticTexture2D")]
check("uncompressed textures load directly from their file", len(texs) > 0 and all(
    c["members"]["DirectLoad"]["value"] == c["members"]["Uncompressed"]["value"] for c in texs)
    and any(c["members"]["DirectLoad"]["value"] for c in texs))
check("a second sync sends nothing", len(WORLD.imports) == n_imports and "materials changed" not in st
      and "chunks sent" not in st, st)
sync.set_tracking(True)  # forget the cache: a full conversion must find nothing to change either
st = sync.sync(URL, None, log=lambda *x: None)
check("a full re-conversion sends nothing", len(WORLD.imports) == n_imports and "materials changed" not in st
      and "chunks sent" not in st, st)

old = [c for c in texs if c["members"]["DirectLoad"]["value"]]
for c in old:
    c["members"]["DirectLoad"] = {"$type": "bool", "value": False}  # as sent before sync used DirectLoad
st = sync.sync(URL, None, log=lambda *x: None)
check("textures from an older sync are switched to DirectLoad, without importing them again",
      all(c["members"]["DirectLoad"]["value"] for c in old) and st.get("textures fixed") == len(old)
      and len(WORLD.imports) == n_imports, st)
check("only once", "textures fixed" not in sync.sync(URL, None, log=lambda *x: None))

print("layer edit")
# a Dirt patch on flat top faces (paint wins over every rule, so pick a spot without steep faces)
top = splat.top_triangles(a, tile)
c = a.pos[a.tris].mean(axis=1)
cx, cy = -c[:, 0], -c[:, 2]
spot = None
blended = np.isin(keys, top_keys(blends))  # a chunk already blended: the patch changes its maps, not its mesh
for k in np.flatnonzero(top & blended & (np.abs(cx) < 28) & (np.abs(cy) < 28)):
    near = np.hypot(cx - cx[k], cy - cy[k]) < 2.5
    if top[near].all() and (own[near] != DIRT).any():
        spot = (float(np.round(cx[k] - 0.5) + 0.5), float(np.round(cy[k] - 0.5) + 0.5))
        break
check("found flat ground to paint", spot is not None)
add_brush(t, DIRT, "CIRCLE", spot, (0.4, 0.4, 1), exact=False)  # 1.6 m radius
a2, own2, blends2 = plan(t)
same_sets = [ss.layers for ss in sets_of(blends2)] == [ss.layers for ss in sets_of(blends)]


def chunk_sets(b, k):
    return {c: (v.layers, v.ident) for c, v in b.get(k, {}).items()}


moved = [k for k in set(blends) | set(blends2) if chunk_sets(blends, k) != chunk_sets(blends2, k)]  # changing set
check("the Dirt patch away from walls leaves the side sets alone",
      [(v.ident, v.layers, v.chunks) for v in sets_of(blends, True)]
      == [(v.ident, v.layers, v.chunks) for v in sets_of(blends2, True)])
st = sync.sync(URL, None, log=lambda *x: None)
kinds = [m["$type"] for m in WORLD.imports[n_imports:]]
print("after a Dirt patch:", st, kinds, "chunks changing set:", moved)
check("a layer edit imports no mesh", "importMeshRawData" not in kinds and "meshes imported" not in st, kinds)
check("...only textures: the colour map(s)" + ("" if same_sets else " and the new sets' height maps"),
      set(kinds) == {"importTexture2DFile"} and 1 <= len(kinds) <= len(sets_of(blends2)) * (1 if same_sets else 2),
      kinds)
check("...and updates the splat materials in place", len(comps("PBS_ColorSplatMetallic"))
      == len(sets_of(blends2)) + len(sets_of(blends2, True))
      and st.get("materials changed", 0) >= 1, st)
check("...rebuilding only chunks whose layer set changed (their renderers; meshes are reused)",
      st.get("chunks sent", 0) == len(moved), (st.get("chunks sent", 0), moved))

print("layer edit at a wall's top")
# a Dirt patch on the ground right above a side-blended wall, in a top-blended chunk away from chunk borders: the
# wall's side map changes (Dirt fades down it), the meshes don't
B2 = splat.blender_corners(a2)
keys2 = np.array([f"{i}_{j}" for i, j in zip(*convert.chunk_index(a2, 16.0))])
top2 = splat.top_triangles(a2, tile)
c2 = B2.mean(axis=1)
inner = (np.abs(np.mod(c2[:, 0], 16.0) - 8.0) < 5.0) & (np.abs(np.mod(c2[:, 1], 16.0) - 8.0) < 5.0)
corner_top = {}
for k in np.flatnonzero(top2):
    for p in B2[k]:
        corner_top.setdefault(tuple(np.round(p, 4)), []).append(k)
wall = None
for k in np.flatnonzero((a2.tri_mat <= -2) & inner & np.isin(keys2, top_keys(blends2))):
    p = B2[k][np.argmax(B2[k][:, 2])]
    for tk in corner_top.get(tuple(np.round(p, 4)), []):
        if abs(c2[tk, 2] - p[2]) < 0.05 and own2[tk] != DIRT and keys2[tk] == keys2[k]:
            wall = (k, tk)
            break
    if wall:
        break
check("found a side-blended wall with ground above it", wall is not None)
k, tk = wall
code, wkey = int(a2.tri_mat[k]), keys2[k]
add_brush(t, DIRT, "CIRCLE", (float(c2[tk, 0]), float(c2[tk, 1])), (0.3, 0.3, 1), exact=False)  # 1.2 m radius
a3, own3, blends3 = plan(t)
check("...Dirt joins that wall's side set", DIRT in blends3[wkey][code].layers
      and DIRT not in blends2[wkey][code].layers, (blends2[wkey][code].layers, blends3[wkey][code].layers))
n_imp = len(WORLD.imports)
st = sync.sync(URL, None, log=lambda *x: None)
kinds = [m["$type"] for m in WORLD.imports[n_imp:]]
print("after a Dirt patch at a wall:", st, kinds)
check("...the sync imports no mesh, only maps", kinds and set(kinds) == {"importTexture2DFile"}
      and "meshes imported" not in st, kinds)
n_imp = len(WORLD.imports)
st = sync.sync(URL, None, log=lambda *x: None)
check("...and a second sync sends nothing", len(WORLD.imports) == n_imp and "materials changed" not in st
      and "chunks sent" not in st, st)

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
