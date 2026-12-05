"""Blended surface layers: soft, height-blended borders between a terrain's surface layers in Resonite.

Without blending each terrain face shows exactly one surface layer's material, so borders are 1-cell staircases.
With Blend Layers on (`obj.reso_surface.blend`), sync draws the top faces of each chunk with Resonite's
`PBS_ColorSplatMetallic`:

- **Colour map**: one texel per cell of the terrain's base grid, RGBA = weights of the material's 4 layers. Each
  face's surface layer (its material index) goes to the cell under its centre (one-hot), then the map is box
  blurred over Blend Width (a straight border fades over that many metres) and sampled bilinearly.
- **Height map**: per layer, its texture's luminance normalised and mapped to floor..1 (`height_floor`), packed
  RGBA, tiled like the albedo textures. The shader blends by weight * height, so with a small Transition
  (`HeightTransitionRange`) the brighter pixels of a layer win near a border, which gives ragged, pixel-art
  borders instead of a smooth fade; the floor keeps a layer's darkest pixels from letting zero-weight slots in.
- **All four slots are always filled**: a set of fewer than 4 layers repeats layer 0 in the remaining slots
  (texture, colour, height channel) with weight 0, so nothing ever shows an empty (white) slot.
- **Sets of 4**: the shader blends 4 textures, so each chunk keeps the (at most) 4 layers with the most weight on
  its top faces. Cells of any other layer are given to the nearest kept layer before blurring, so weights never
  sum to 0. Chunks with the same layer set share one material and one colour map (cropped to their extent).
  A chunk whose top faces only see one layer keeps that layer's plain material.
- **Mapping**: the terrain modifier gives top faces uv0 = object XY / Tile Size, so the colour map is placed with
  ColorMapScale = Tile Size / (texels * cell) and ColorMapOffset = -(map origin) / (texels * cell), which puts
  each texel centre on its cell centre. Steep faces (side-projected UVs) keep their per-face materials in
  their own submeshes.

The face material indices on the mesh never change (scatter reads them); sync marks the blended top triangles
with SPLAT instead. In Blender, a preview (object-linked material slots, viewport only) shows roughly the same
blend in Material Preview.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import bpy
import numpy as np

from . import convert

TERRAIN_MOD = "ResoBuild Terrain"
SPLAT = -1          # tri_mat of triangles drawn with their chunk's splat material
PRESENT = 0.01      # a layer counts in a chunk when its weight somewhere on the chunk is above this
MAX_LAYERS = 4      # textures per PBS_ColorSplatMetallic
TOP_TOLERANCE = 1e-3  # metres: a top face's corners satisfy uv * tile == (x, y)


@dataclass(eq=False)
class SplatSet:
    """One splat material: its layers (material slot indices, channels R, G, B, A) and colour map."""
    layers: tuple
    rgba: np.ndarray            # (h, w, 4) uint8, row 0 at the bottom (low V, low Y)
    scale: tuple                # ColorMapScale
    offset: tuple               # ColorMapOffset
    transition: float           # HeightTransitionRange
    origin: tuple = (0, 0)      # (i, j) of texel (0, 0) in the terrain's grid
    chunks: list = field(default_factory=list)  # chunk keys using it
    mats: list = field(default_factory=list)    # Blender material per layer (filled in by sync)
    name: str = ""


@dataclass
class Grid:
    """The terrain's base grid in object space: cell (i, j) spans x0 + i*cell .. x0 + (i+1)*cell, same for y."""
    x0: float
    y0: float
    cell: float
    nx: int
    ny: int


# ------------------------------------------------------------------------------------------- settings
def modifier_input(obj, name):
    """Value of an input of the object's ResoBuild Terrain modifier, or None without one."""
    mod = obj.modifiers.get(TERRAIN_MOD) if obj is not None and obj.type == "MESH" else None
    if mod is None or mod.node_group is None:
        return None
    for item in mod.node_group.interface.items_tree:
        if getattr(item, "in_out", "") == "INPUT" and item.name == name:
            try:
                return mod[item.identifier]
            except KeyError:
                return getattr(item, "default_value", None)
    return None


def enabled(obj) -> bool:
    """Blend Layers is on and can work: two or more enabled layers and the terrain modifier's UVs."""
    s = getattr(obj, "reso_surface", None) if obj is not None else None
    return (s is not None and obj.type == "MESH" and s.blend and sum(1 for ly in s.layers if ly.enabled) >= 2
            and modifier_input(obj, "Tile Size") is not None)


def settings_key(obj):
    """What sync must re-convert for when it changes (part of the object's settings fingerprint)."""
    s = getattr(obj, "reso_surface", None)
    if s is None or not s.blend:
        return None
    return [round(float(s.blend_width), 6), round(float(s.blend_sharpness), 6), enabled(obj)]


def grid(obj) -> Grid:
    me = obj.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    xs = np.unique(np.round(co[:, 0], 4))
    gaps = np.diff(xs)
    gaps = gaps[gaps > 1e-4]
    cell = float(np.median(gaps)) if len(gaps) else 1.0  # like stack.grid_cell
    x0, y0 = float(co[:, 0].min()), float(co[:, 1].min())
    nx = max(1, int(round((float(co[:, 0].max()) - x0) / cell)))
    ny = max(1, int(round((float(co[:, 1].max()) - y0) / cell)))
    return Grid(x0, y0, cell, nx, ny)


def cell_of(g: Grid, x, y):
    """Grid cell (i, j) of object-space points."""
    i = np.clip(np.floor((np.asarray(x) - g.x0) / g.cell), 0, g.nx - 1).astype(np.int64)
    j = np.clip(np.floor((np.asarray(y) - g.y0) / g.cell), 0, g.ny - 1).astype(np.int64)
    return i, j


def map_transform(g: Grid, tile: float, i0: int, j0: int, w: int, h: int):
    """ColorMapScale and ColorMapOffset for a map whose texel (0, 0) is grid cell (i0, j0), w x h texels.
    A top face has uv0 = (x, y) / tile, so map_u = uv0.u * scale + offset = (x - (x0 + i0*cell)) / (w*cell):
    texel k's centre sits on cell i0 + k's centre."""
    sx, sy = w * g.cell, h * g.cell
    return ((tile / sx, tile / sy), (-(g.x0 + i0 * g.cell) / sx, -(g.y0 + j0 * g.cell) / sy))


# ------------------------------------------------------------------------------------------- raster helpers
def _shift(a, axis, d, fill):
    """out[k] = a[k - d] along an axis (2-D or 3-D arrays: the last two axes are rows, columns)."""
    out = np.full_like(a, fill)
    n = a.shape[axis]
    if abs(d) >= n:
        return out
    src = [slice(None)] * a.ndim
    dst = [slice(None)] * a.ndim
    if d > 0:
        src[axis], dst[axis] = slice(0, n - d), slice(d, n)
    elif d < 0:
        src[axis], dst[axis] = slice(-d, n), slice(0, n + d)
    else:
        return a.copy()
    out[tuple(dst)] = a[tuple(src)]
    return out


def fill_nearest(L, ok):
    """Cells where ok is False take the value of the nearest ok cell (grown one ring per step)."""
    L, ok = L.copy(), ok.copy()
    if not ok.any():
        return L
    while not ok.all():
        nl, nok = L.copy(), ok.copy()
        for axis, d in ((-1, 1), (-1, -1), (-2, 1), (-2, -1)):
            take = ~nok & _shift(ok, axis, d, False)
            nl[take] = _shift(L, axis, d, 0)[take]
            nok |= take
        L, ok = nl, nok
    return L


def _kernel(r: float) -> np.ndarray:
    """Box of half-width r cells sampled at integer offsets (a straight edge ramps over 2r cells)."""
    n = int(math.ceil(r + 0.5))
    d = np.arange(-n, n + 1, dtype=np.float64)
    k = np.clip(np.minimum(d + 0.5, r) - np.maximum(d - 0.5, -r), 0.0, 1.0)
    return k if k.sum() > 0 else np.array([1.0])


def blur(w: np.ndarray, r: float) -> np.ndarray:
    """Separable box blur of (k, h, w) weights by half-width r cells, renormalised at the edges so weights that
    summed to 1 still do."""
    if r <= 0.5:
        return w.astype(np.float32)
    k = _kernel(r)
    n = len(k) // 2
    out = w.astype(np.float64)
    norm = np.ones(w.shape[1:], np.float64)
    for axis in (-1, -2):
        acc, nacc = np.zeros_like(out), np.zeros_like(norm)
        for t, wt in enumerate(k):
            if wt > 0:
                acc += wt * _shift(out, axis, t - n, 0.0)
                nacc += wt * _shift(norm, axis, t - n, 0.0)
        out, norm = acc, nacc
    return (out / np.maximum(norm, 1e-12)).astype(np.float32)


def one_hot(L, layers) -> np.ndarray:
    return np.stack([(L == ly) for ly in layers]).astype(np.float32)


def quantise(w: np.ndarray) -> np.ndarray:
    """(k <= 4, h, w) weights -> (h, w, 4) uint8 whose used channels sum to exactly 255."""
    q = np.floor(np.clip(w, 0, 1) * 255.0 + 0.5).astype(np.int32)
    diff = np.where(w.sum(axis=0) > 0.5, 255 - q.sum(axis=0), 0)  # rounding only; never invent a weight
    top = np.argmax(w, axis=0)
    np.put_along_axis(q, top[None], np.take_along_axis(q, top[None], 0) + diff[None], 0)
    out = np.zeros(w.shape[1:] + (4,), np.uint8)
    out[..., :len(w)] = np.clip(q, 0, 255).transpose(1, 2, 0)
    return out


def _dilate(m):
    out = m.copy()
    for axis in (-1, -2):
        out = out | _shift(out, axis, 1, False) | _shift(out, axis, -1, False)
    return out


# ------------------------------------------------------------------------------------------- planning (sync)
def top_triangles(a: convert.MeshArrays, tile: float) -> np.ndarray:
    """Per triangle: its UVs are the terrain modifier's top projection (uv * tile == object XY at every corner).
    Side faces are projected along X or Y and fail this."""
    if a.uv is None:
        return np.zeros(len(a.tris), bool)
    p = a.pos[a.tris].astype(np.float64)
    uv = a.uv[a.tris].astype(np.float64) * tile
    return ((np.abs(uv[..., 0] + p[..., 0]) < TOP_TOLERANCE)       # Resonite X = -x
            & (np.abs(uv[..., 1] + p[..., 2]) < TOP_TOLERANCE)).all(axis=1)  # Resonite Z = -y


def layer_grid(g: Grid, x, y, layer, top=None) -> np.ndarray:
    """(ny, nx) surface layer per cell from face (or triangle) centres; top faces win over side faces in a cell,
    cells without a face take the nearest cell's layer."""
    L = np.full((g.ny, g.nx), -1, np.int32)
    i, j = cell_of(g, x, y)
    layer = np.asarray(layer, np.int32)
    order = np.argsort(top, kind="stable") if top is not None else slice(None)  # side first, top last (wins)
    L[j[order], i[order]] = layer[order]
    return fill_nearest(L, L >= 0)


def plan(obj, a: convert.MeshArrays | None, chunk: float) -> dict:
    """Decide the splat materials of a terrain about to be sent: {chunk key ("" unchunked): SplatSet}. Marks the
    top triangles of blended chunks with SPLAT in a.tri_mat (their own material index stays on the mesh). Empty
    when Blend Layers is off or can't work."""
    if a is None or not len(a.tris) or not enabled(obj) or a.uv is None:
        return {}
    s = obj.reso_surface
    tile = float(modifier_input(obj, "Tile Size"))
    g = grid(obj)
    r = float(s.blend_width) / 2.0 / g.cell
    margin = int(math.ceil(r + 0.5)) + 1
    top = top_triangles(a, tile)
    if not top.any():
        return {}
    centre = a.pos[a.tris].mean(axis=1)
    cx, cy = -centre[:, 0], -centre[:, 2]
    L = layer_grid(g, cx, cy, a.tri_mat, top)
    ti, tj = cell_of(g, cx, cy)

    if chunk > 0:
        ci, cj = convert.chunk_index(a, chunk)
    else:
        ci = cj = np.zeros(len(a.tris), np.int64)
    idx = np.flatnonzero(top)
    order = idx[np.lexsort((cj[idx], ci[idx]))]
    ci_s, cj_s = ci[order], cj[order]
    starts = np.flatnonzero(np.r_[True, (ci_s[1:] != ci_s[:-1]) | (cj_s[1:] != cj_s[:-1])])
    ends = np.r_[starts[1:], len(order)]

    chunk_sets = {}   # key -> (layers, triangles, bbox)
    for s0, s1 in zip(starts, ends):
        tris = order[s0:s1]
        key = f"{int(ci_s[s0])}_{int(cj_s[s0])}" if chunk > 0 else ""
        i, j = ti[tris], tj[tris]
        bbox = (int(i.min()), int(j.min()), int(i.max()), int(j.max()))
        ri0, rj0 = max(0, bbox[0] - margin), max(0, bbox[1] - margin)
        ri1, rj1 = min(g.nx - 1, bbox[2] + margin), min(g.ny - 1, bbox[3] + margin)
        Lr = L[rj0:rj1 + 1, ri0:ri1 + 1]
        present = np.unique(Lr)
        W = blur(one_hot(Lr, present), r)
        C = np.zeros(Lr.shape, bool)
        C[j - rj0, i - ri0] = True
        peak = W[:, _dilate(C)].max(axis=1)   # bilinear sampling reaches one texel beyond the faces
        total = W[:, C].sum(axis=1)
        cand = [k for k in np.argsort(-total, kind="stable") if peak[k] > PRESENT][:MAX_LAYERS]
        if len(cand) < 2:
            continue  # one layer: its plain material looks the same
        chunk_sets[key] = (tuple(sorted(int(present[k]) for k in cand)), tris, bbox)

    sets: dict[tuple, SplatSet] = {}
    extent: dict[tuple, tuple] = {}  # layers -> cell bbox of all its chunks
    out = {}
    tri_mat = a.tri_mat.copy()
    for key, (layers, tris, bbox) in chunk_sets.items():
        tri_mat[tris] = SPLAT
        if layers not in sets:
            sets[layers] = SplatSet(layers, None, (1, 1), (0, 0), float(s.blend_sharpness))
            extent[layers] = bbox
        else:
            o = extent[layers]
            extent[layers] = (min(o[0], bbox[0]), min(o[1], bbox[1]), max(o[2], bbox[2]), max(o[3], bbox[3]))
        sets[layers].chunks.append(key)  # sync fills slots past len(layers) with layer 0 (weight 0)
        out[key] = sets[layers]
    a.tri_mat = tri_mat

    for layers, ss in sets.items():
        b0 = extent[layers]
        ci0, cj0 = max(0, b0[0] - 1), max(0, b0[1] - 1)          # crop: the chunks' cells and one texel round
        ci1, cj1 = min(g.nx - 1, b0[2] + 1), min(g.ny - 1, b0[3] + 1)
        ri0, rj0 = max(0, ci0 - margin), max(0, cj0 - margin)    # region: the crop plus the blur's reach
        ri1, rj1 = min(g.nx - 1, ci1 + margin), min(g.ny - 1, cj1 + margin)
        Lr = L[rj0:rj1 + 1, ri0:ri1 + 1]
        Lr = fill_nearest(Lr, np.isin(Lr, layers))  # other layers' cells go to the nearest kept layer
        W = blur(one_hot(Lr, layers), r)[:, cj0 - rj0:cj1 - rj0 + 1, ci0 - ri0:ci1 - ri0 + 1]
        ss.rgba = quantise(W)
        w, h = ci1 - ci0 + 1, cj1 - cj0 + 1
        ss.scale, ss.offset = map_transform(g, tile, ci0, cj0, w, h)
        ss.origin = (ci0, cj0)
    return out


def sample(ss: SplatSet, uv) -> np.ndarray:
    """Bilinear sample of a set's colour map at uv0 (n, 2) like the shader: (n, 4) weights 0..1 (clamped)."""
    uv = np.asarray(uv, np.float64)
    h, w = ss.rgba.shape[:2]
    m = uv * np.array(ss.scale) + np.array(ss.offset)
    fx, fy = m[:, 0] * w - 0.5, m[:, 1] * h - 0.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = (fx - x0)[:, None], (fy - y0)[:, None]
    img = ss.rgba.astype(np.float64) / 255.0

    def px(x, y):
        return img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    return (px(x0, y0) * (1 - tx) * (1 - ty) + px(x0 + 1, y0) * tx * (1 - ty)
            + px(x0, y0 + 1) * (1 - tx) * ty + px(x0 + 1, y0 + 1) * tx * ty)


# ------------------------------------------------------------------------------------------- height maps
def image_pixels(img) -> np.ndarray:
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


def layer_height(img) -> np.ndarray | None:
    """A texture's luminance (mean of its stored RGB) normalised to 0..1, row 0 at the bottom; None: no image."""
    if img is None or img.size[0] == 0 or img.size[1] == 0:
        return None
    lum = image_pixels(img)[..., :3].mean(axis=2)
    lo, hi = float(lum.min()), float(lum.max())
    return (lum - lo) / (hi - lo) if hi - lo > 1e-6 else np.full(lum.shape, 0.5, np.float32)


def height_floor(transition: float) -> float:
    """Lowest height a layer texel gets in the packed height map. Resonite's height blend works on weight *
    height: where every layer's product is below HeightTransitionRange, every slot (zero-weight ones too) shows
    in about equal parts, so a layer's darkest texels (normalised height 0) would show the other slots even where
    its weight is 1. Above 4 * transition no texel of a blend of up to 4 layers falls below it."""
    return min(0.8, max(0.25, 4.0 * float(transition)))


def packed_heights(images, floor: float = 0.25) -> np.ndarray:
    """(h, w, 4) uint8 height map: channel k = layer k's height mapped to floor..1, resampled (nearest) to the
    largest texture. Layers without a texture get the middle of that range. Channels past the last layer repeat
    layer 0 (sync fills unused slots with layer 0), so no channel is empty and alpha is never 0."""
    hs = [layer_height(img) for img in images]
    sizes = [x.shape for x in hs if x is not None]
    H = max((sh[0] for sh in sizes), default=1)
    W = max((sh[1] for sh in sizes), default=1)
    out = np.zeros((H, W, 4), np.float32)
    for k, hk in enumerate(hs[:4]):
        if hk is None:
            out[..., k] = 0.5
        else:
            rows = (np.arange(H) * hk.shape[0]) // H
            cols = (np.arange(W) * hk.shape[1]) // W
            out[..., k] = hk[rows][:, cols]
    for k in range(len(hs[:4]), 4):
        out[..., k] = out[..., 0]
    out = floor + (1.0 - floor) * out
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------------------------------- viewport preview
# Blender can't show PBS_ColorSplatMetallic, so a blend-enabled terrain gets object-linked material slots (the mesh
# keeps the layer materials, so face indices, scatter and sync are unaffected; sync maps each preview material back
# through its "rb_preview_of" property). Each preview material shows its own layer on steep faces and, on top
# faces, every layer blended by weight maps (the same blurred cell map, all layers, no limit of 4) and height maps
# (the same normalised luminance and floor) with the weight * height blend. It is refreshed after surface edits and, through
# the depsgraph handler, shortly after the terrain changes.
_pending: set = set()
_timer = {"on": False}


def schedule(obj):
    """Refresh obj's preview soon (from a timer: never inside a property update or depsgraph handler)."""
    if bpy.app.background:
        return  # no event loop: scripts call refresh_preview themselves
    _pending.add(obj.name)
    if not _timer["on"]:
        _timer["on"] = True
        bpy.app.timers.register(_tick, first_interval=0.3)


def _tick():
    ctx = bpy.context
    if getattr(ctx, "mode", "OBJECT") != "OBJECT":
        return 0.5  # sculpting / editing: wait until back in Object mode
    names = list(_pending)
    _pending.clear()
    _timer["on"] = False
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            try:
                refresh_preview(obj)
            except Exception as e:  # never let a preview break editing
                print("ResoBuild blend preview:", e)
    return None


def note_updates(depsgraph):
    """Depsgraph handler body: blend-enabled terrains whose geometry changed get their preview refreshed."""
    for u in depsgraph.updates:
        if isinstance(u.id, bpy.types.Object) and u.is_updated_geometry:
            o = u.id.original
            s = getattr(o, "reso_surface", None)
            if s is not None and s.blend and o.type == "MESH":
                schedule(o)


def _preview_name(obj, what):
    return f"RB Blend: {obj.name}" + (f" {what}" if what != "" else "")


def clear_preview(obj):
    """Back to the plain layer materials in every slot."""
    for slot in getattr(obj, "material_slots", []):
        m = slot.material if slot.link == "OBJECT" else None
        if m is not None and m.get("rb_preview_of") is not None:
            slot.material = None
            slot.link = "DATA"
    obj.pop("_rb_blend_key", None)


def _layer_source(mat):
    """(image, interpolation, linear rgba) the layer material shows (its first Base Color image, else colour)."""
    info = convert.material_info(mat)
    rgba = tuple(mat.diffuse_color) if mat is not None else (0.8, 0.8, 0.8, 1.0)
    if mat is not None and mat.use_nodes and mat.node_tree:
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None and not bsdf.inputs["Base Color"].is_linked:
            rgba = tuple(bsdf.inputs["Base Color"].default_value)
    interp = "Closest" if info.point_filter else "Linear"
    return info.image, interp, rgba


def _height_image(img):
    """A Non-Color image of a layer texture's normalised height (cached by name; rewritten when it changes)."""
    hk = layer_height(img)
    name = f".RB height {img.name}"
    h, w = hk.shape
    him = bpy.data.images.get(name)
    if him is not None and tuple(him.size) != (w, h):
        bpy.data.images.remove(him)
        him = None
    if him is None:
        him = bpy.data.images.new(name, w, h, alpha=False)
        him.colorspace_settings.name = "Non-Color"
    px = np.ones((h, w, 4), np.float32)
    px[..., 0] = px[..., 1] = px[..., 2] = hk
    digest = hashlib.sha256(px.tobytes()).hexdigest()[:16]
    if him.get("_rb_digest") != digest:
        him.pixels.foreach_set(px.ravel())
        him.pack()
        him["_rb_digest"] = digest
    return him


def _weight_images(obj, W):
    """ceil(K/4) RGBA Non-Color images holding the K layer weights (channel-packed)."""
    imgs = []
    K, h, w = W.shape
    for b in range((K + 3) // 4):
        name = f".RB blend {obj.name} {b}"
        img = bpy.data.images.get(name)
        if img is not None and tuple(img.size) != (w, h):
            bpy.data.images.remove(img)
            img = None
        if img is None:
            img = bpy.data.images.new(name, w, h, alpha=True)
            img.colorspace_settings.name = "Non-Color"
            img.alpha_mode = "CHANNEL_PACKED"
        px = np.zeros((h, w, 4), np.float32)
        part = W[4 * b:4 * b + 4]
        px[..., :len(part)] = part.transpose(1, 2, 0)
        digest = hashlib.sha256(px.tobytes()).hexdigest()[:16]
        if img.get("_rb_digest") != digest:
            img.pixels.foreach_set(px.ravel())
            img.pack()
            img["_rb_digest"] = digest
        imgs.append(img)
    return imgs


def preview_weights(obj):
    """(K, ny, nx) blurred weights of every enabled layer from the evaluated terrain, and its grid."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        n = len(me.polygons)
        mi = np.empty(n, np.int32)
        me.polygons.foreach_get("material_index", mi)
        c = np.empty(n * 3, np.float32)
        me.polygons.foreach_get("center", c)
    finally:
        ev.to_mesh_clear()
    g = grid(obj)
    K = max(1, len(obj.data.materials))
    c = c.reshape(-1, 3)
    L = layer_grid(g, c[:, 0], c[:, 1], np.clip(mi, 0, K - 1))
    return blur(one_hot(L, range(K)), float(obj.reso_surface.blend_width) / 2.0 / g.cell), g


def refresh_preview(obj):
    """Build or update the viewport preview of a blend-enabled terrain (or remove it when blending is off)."""
    if obj is None or obj.type != "MESH":
        return
    if not enabled(obj):
        clear_preview(obj)
        return
    W, g = preview_weights(obj)
    weights = _weight_images(obj, W)
    mats = list(obj.data.materials)
    sources = [_layer_source(m) for m in mats]
    heights = [_height_image(img) if img is not None else None for img, _, _ in sources]
    cliff = modifier_input(obj, "Cliff Angle")
    cliff = float(cliff) if cliff is not None else math.radians(50)
    s = obj.reso_surface
    key = repr([g.x0, g.y0, g.cell, g.nx, g.ny, [im.name for im in weights],
                [(img.name if img else None, it, tuple(round(v, 5) for v in c)) for img, it, c in sources],
                [m.name if m else None for m in mats], round(cliff, 5), round(float(s.blend_sharpness), 5)])
    if obj.get("_rb_blend_key") != key:
        group = _build_group(obj, g, weights, sources, heights, float(s.blend_sharpness))
        for k, m in enumerate(mats):
            _build_material(obj, k, m, sources[k], group, cliff)
        obj["_rb_blend_key"] = key
    for k, slot in enumerate(obj.material_slots):
        pm = bpy.data.materials.get(_preview_name(obj, k))
        if pm is None:
            continue
        if slot.link != "OBJECT":
            slot.link = "OBJECT"
        if slot.material != pm:
            slot.material = pm


def _build_group(obj, g, weights, sources, heights, transition):
    name = _preview_name(obj, "")
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "ShaderNodeTree")
    ng.nodes.clear()
    ng.interface.clear()
    ng.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    N, L = ng.nodes, ng.links
    out = N.new("NodeGroupOutput")
    out.location = (1400, 0)

    def math(op, a, b=None, x=0, y=0):
        n = N.new("ShaderNodeMath")
        n.operation, n.location = op, (x, y)
        for i, v in ((0, a), (1, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            elif v is not None:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    tc = N.new("ShaderNodeTexCoord")
    tc.location = (-1400, 300)
    mad = N.new("ShaderNodeVectorMath")
    mad.operation, mad.location = "MULTIPLY_ADD", (-1200, 300)
    sx, sy = g.nx * g.cell, g.ny * g.cell
    L.new(tc.outputs["Object"], mad.inputs[0])
    mad.inputs[1].default_value = (1 / sx, 1 / sy, 0.0)
    mad.inputs[2].default_value = (-g.x0 / sx, -g.y0 / sy, 0.0)
    chans = []
    for b, img in enumerate(weights):
        t = N.new("ShaderNodeTexImage")
        t.image, t.interpolation, t.extension, t.location = img, "Linear", "EXTEND", (-1000, 300 - 300 * b)
        L.new(mad.outputs[0], t.inputs["Vector"])
        sep = N.new("ShaderNodeSeparateColor")
        sep.location = (-750, 300 - 300 * b)
        L.new(t.outputs["Color"], sep.inputs[0])
        chans += [sep.outputs[0], sep.outputs[1], sep.outputs[2], t.outputs["Alpha"]]

    v, cols = [], []
    for k, ((img, interp, rgba), him) in enumerate(zip(sources, heights)):
        y = -200 * k
        if img is not None:
            t = N.new("ShaderNodeTexImage")
            t.image, t.interpolation, t.location = img, interp, (-1000, y - 1200)
            cols.append(t.outputs["Color"])
            th = N.new("ShaderNodeTexImage")
            th.image, th.interpolation, th.location = him, "Closest", (-750, y - 1200)
            h = th.outputs["Color"]
        else:
            c = N.new("ShaderNodeRGB")
            c.outputs[0].default_value = rgba
            c.location = (-1000, y - 1200)
            cols.append(c.outputs[0])
            h = 0.5
        fl = height_floor(transition)  # like packed_heights: floor..1, times the weight (Resonite's blend)
        if isinstance(h, float):
            h = fl + (1.0 - fl) * h
        else:
            h = math("ADD", math("MULTIPLY", h, 1.0 - fl, -700, y), fl, -600, y)
        v.append(math("MULTIPLY", h, chans[k], -500, y))
    m = v[0]
    for k in range(1, len(v)):
        m = math("MAXIMUM", m, v[k], -300, -200 * k)
    floor = math("SUBTRACT", m, transition, -100, 0)
    total = col = None
    for k in range(len(v)):
        y = -200 * k
        bk = math("MULTIPLY", math("MAXIMUM", math("SUBTRACT", v[k], floor, 100, y), 0.0, 250, y),
                  math("GREATER_THAN", chans[k], 0.001, 250, y - 80), 400, y)  # zero weight never shows
        sc = N.new("ShaderNodeVectorMath")
        sc.operation, sc.location = "SCALE", (550, y)
        L.new(cols[k], sc.inputs[0])
        L.new(bk, sc.inputs["Scale"])
        if total is None:
            total, col = bk, sc.outputs[0]
        else:
            total = math("ADD", total, bk, 700, y)
            add = N.new("ShaderNodeVectorMath")
            add.operation, add.location = "ADD", (850, y)
            L.new(col, add.inputs[0])
            L.new(sc.outputs[0], add.inputs[1])
            col = add.outputs[0]
    div = N.new("ShaderNodeVectorMath")
    div.operation, div.location = "SCALE", (1100, 0)
    L.new(col, div.inputs[0])
    L.new(math("DIVIDE", 1.0, math("MAXIMUM", total, 1e-6, 900, -100), 1000, -100), div.inputs["Scale"])
    L.new(div.outputs[0], out.inputs[0])
    return ng


def _build_material(obj, k, layer_mat, source, group, cliff):
    name = _preview_name(obj, k)
    pm = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    pm["rb_preview_of"] = layer_mat
    if layer_mat is not None:
        pm.diffuse_color = layer_mat.diffuse_color
    pm.use_nodes = True
    nt = pm.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    outn = N.new("ShaderNodeOutputMaterial")
    outn.location = (600, 0)
    bsdf = N.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 0)
    bsdf.inputs["Roughness"].default_value = 1.0
    L.new(bsdf.outputs[0], outn.inputs["Surface"])
    img, interp, rgba = source
    if img is not None:
        own = N.new("ShaderNodeTexImage")
        own.image, own.interpolation = img, interp
        own_out = own.outputs["Color"]
    else:
        own = N.new("ShaderNodeRGB")
        own.outputs[0].default_value = rgba
        own_out = own.outputs[0]
    own.location = (-300, 200)
    gn = N.new("ShaderNodeGroup")
    gn.node_tree, gn.location = group, (-300, -100)
    # top faces (normal within Cliff Angle of up, like the terrain modifier's UV projection) show the blend
    geo = N.new("ShaderNodeNewGeometry")
    geo.location = (-700, 0)
    vt = N.new("ShaderNodeVectorTransform")
    vt.vector_type, vt.convert_from, vt.convert_to = "NORMAL", "WORLD", "OBJECT"
    vt.location = (-550, 0)
    L.new(geo.outputs["Normal"], vt.inputs[0])
    sep = N.new("ShaderNodeSeparateXYZ")
    sep.location = (-400, 0)
    L.new(vt.outputs[0], sep.inputs[0])
    cmp = N.new("ShaderNodeMath")
    cmp.operation, cmp.location = "GREATER_THAN", (-250, 0)
    L.new(sep.outputs["Z"], cmp.inputs[0])
    cmp.inputs[1].default_value = math.cos(cliff) - 1e-4
    mix = N.new("ShaderNodeMix")
    mix.data_type, mix.location = "RGBA", (50, 0)

    def sock(coll, ident):  # the Mix node has a socket of each name per data type
        return next(x for x in coll if x.identifier == ident)
    L.new(cmp.outputs[0], sock(mix.inputs, "Factor_Float"))
    L.new(own_out, sock(mix.inputs, "A_Color"))
    L.new(gn.outputs[0], sock(mix.inputs, "B_Color"))
    L.new(sock(mix.outputs, "Result_Color"), bsdf.inputs["Base Color"])
    return pm
