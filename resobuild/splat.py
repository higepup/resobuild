"""Blended surface layers: soft, height-blended borders between a terrain's surface layers in Resonite.

Without blending each terrain face shows exactly one surface layer's material, so borders are 1-cell staircases.
With Blend Layers on (`obj.reso_surface.blend`), sync draws the top faces of each chunk, and the steep faces of
its cliffs, with Resonite's `PBS_ColorSplatMetallic`:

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
  each texel centre on its cell centre. Only top faces fill the cell map (cells under a cliff take their
  neighbours' layer and don't count in the blur), so ground keeps its own layer up to a cliff's edge.
- **Side maps**: steep faces have side-projected UVs ((y, z) or (x, z) / Tile Size), so they blend in their own
  plane: per facing (+X, -X, +Y, -Y) and chunk, a texel grid of along-axis cells by half-cell heights. On a wall
  the layer of the ground above it fades down from the top edge and the layer of the ground at its foot fades up,
  each over min(Width, wall height / 2), into the wall's own layer. Chunks of one strip (same facing and chunk
  index along its axis: they don't overlap in that plane) share a map while their layers fit in 4. A wall with
  the same layer all round keeps its plain material.

The face material indices on the mesh never change (scatter reads them); sync marks the blended triangles with
SPLAT (top) or side_code(facing) instead. In Blender, a preview (object-linked material slots, viewport only) shows
the same blend in Material Preview.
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
FACINGS = ("+X", "-X", "+Y", "-Y")  # steep faces by the side projection of their UVs and their normal's sign
PRESENT = 0.01      # a layer counts in a chunk when its weight somewhere on the chunk is above this
MAX_LAYERS = 4      # textures per PBS_ColorSplatMetallic
TOP_TOLERANCE = 1e-3  # metres: a top face's corners satisfy uv * tile == (x, y)


def side_code(f: int) -> int:
    """tri_mat of steep triangles facing FACINGS[f] drawn with their chunk's side splat material (-2 .. -5)."""
    return -2 - f


@dataclass(eq=False)
class SplatSet:
    """One splat material: its layers (material slot indices, channels R, G, B, A) and colour map."""
    layers: tuple
    rgba: np.ndarray            # (h, w, 4) uint8, row 0 at the bottom (low V: low Y, or low Z for a side map)
    scale: tuple                # ColorMapScale
    offset: tuple               # ColorMapOffset
    transition: float           # HeightTransitionRange
    origin: tuple = (0, 0)      # top map: (i, j) of texel (0, 0) in the terrain's grid; side map: (column, row)
    chunks: list = field(default_factory=list)  # chunk keys using it
    mats: list = field(default_factory=list)    # Blender material per layer (filled in by sync)
    name: str = ""
    facing: int = -1            # side maps: index into FACINGS (-1: a top map)
    strip: int = 0              # side maps: chunk index along the facing's axis (its chunks share the map)

    @property
    def ident(self) -> str:
        """Tells side sets with the same layers apart (top sets are keyed by their layers alone)."""
        return "" if self.facing < 0 else f"{FACINGS[self.facing]} {self.strip}"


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


def fill_nearest(L, ok, rings=None):
    """Cells where ok is False take the value of the nearest ok cell (grown one ring per step; at most `rings`
    rings when given, so cells further out keep their value)."""
    L, ok = L.copy(), ok.copy()
    if not ok.any():
        return L
    while not ok.all() and (rings is None or rings > 0):
        rings = None if rings is None else rings - 1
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


def masked_blur(w: np.ndarray, mask: np.ndarray, r: float) -> np.ndarray:
    """blur() over the cells where mask is True only (cells holding only steep faces don't count), so ground next
    to a cliff keeps its own layer up to the edge instead of fading into the cliff's. Cells with no masked cell in
    reach keep their own weights."""
    m = mask.astype(np.float32)
    num = blur(w * m[None], r)
    den = blur(m[None], r)[0]
    return np.where(den[None] > 1e-6, num / np.maximum(den[None], 1e-12), w).astype(np.float32)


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


def layer_grid(g: Grid, x, y, layer) -> tuple:
    """(ny, nx) surface layer per cell from top face (or triangle) centres, and which cells hold a top face. Cells
    without one (under a cliff's steep faces, or empty) take the nearest cell's layer; masked_blur leaves them
    out, so a cliff's own layer never fades onto the ground next to it."""
    L = np.full((g.ny, g.nx), -1, np.int32)
    i, j = cell_of(g, x, y)
    L[j, i] = np.asarray(layer, np.int32)
    has = L >= 0
    return fill_nearest(L, has), has


def side_axis(a: convert.MeshArrays, tile: float, top) -> np.ndarray:
    """Per triangle: 0 = a steep face projected along X (uv * tile == object (y, z) at every corner), 1 = along Y
    (uv * tile == (x, z)), -1 = neither (top faces and anything else)."""
    if a.uv is None:
        return np.full(len(a.tris), -1, np.int8)
    p = a.pos[a.tris].astype(np.float64)
    uv = a.uv[a.tris].astype(np.float64) * tile
    x, y, z = -p[..., 0], -p[..., 2], p[..., 1]
    zok = (np.abs(uv[..., 1] - z) < TOP_TOLERANCE).all(axis=1)
    ax = zok & (np.abs(uv[..., 0] - y) < TOP_TOLERANCE).all(axis=1) & ~top
    ay = zok & (np.abs(uv[..., 0] - x) < TOP_TOLERANCE).all(axis=1) & ~top & ~ax
    return np.where(ax, 0, np.where(ay, 1, -1)).astype(np.int8)


def blender_corners(a: convert.MeshArrays) -> np.ndarray:
    """(n, 3, 3) triangle corners in object space (Blender axes and winding)."""
    p = a.pos[a.tris][:, [0, 2, 1]].astype(np.float64)
    return np.stack([-p[..., 0], -p[..., 2], p[..., 1]], axis=-1)


@dataclass
class SideBlock:
    """One strip's part of a facing's side field. Texel (row, col) is centred at along-axis a0 + (c0 + col + 0.5) *
    cell and height (r0 + row) * dz (rows of every block share one grid, so edges at whole heights sit on texel
    centres)."""
    r0: int
    c0: int
    W: np.ndarray       # (rows, cols, K) float32, every texel sums to 1
    cover: np.ndarray   # (rows, cols) bool: the texel centre lies on a steep face of this facing and strip


@dataclass
class SideField:
    """Blend weights on a terrain's steep faces in the plane their UVs are projected onto: along-axis a (object Y
    for faces facing +-X, X for faces facing +-Y) by height z. One field per facing (FACINGS), split into strips
    of chunks along the facing's axis (chunks in a strip don't overlap in that plane)."""
    facing: np.ndarray   # (n,) int8 per triangle: index into FACINGS, -1 not a side face
    strip: np.ndarray    # (n,) chunk index along the facing's axis (0 unchunked)
    blocks: list         # per facing: {strip: SideBlock}
    a0: tuple            # along-axis origin per axis: (grid y0 for X-facing, grid x0 for Y-facing)
    cell: float
    dz: float
    ent_tri: np.ndarray  # texel centres lying on side faces: triangle, global row and column
    ent_r: np.ndarray
    ent_c: np.ndarray
    ent_depth: np.ndarray = None  # the texel's depth on its face (object X for faces facing X, else Y)
    ent_edge: np.ndarray = None   # the texel is on its wall's top edge or foot
    collisions: int = 0  # texels on two or more separate walls of one facing and strip (their weights averaged)
    conflicts: int = 0   # ...of which the walls' weights differ (by more than 0.1)
    texels: int = 0      # texels on side faces


def _components(n, u, v) -> np.ndarray:
    """Connected component label (its smallest member) per node of a graph given by edges (u, v)."""
    parent = np.arange(n)
    if not len(u):
        return parent
    while True:
        pu, pv = parent[u], parent[v]
        lo, hi = np.minimum(pu, pv), np.maximum(pu, pv)
        diff = lo != hi
        if not diff.any():
            return parent
        np.minimum.at(parent, hi[diff], lo[diff])  # hook roots onto the smaller root
        while True:
            nxt = parent[parent]
            if (nxt == parent).all():
                break
            parent = nxt


def _expand(lo, hi):
    """Integer ranges lo..hi (inclusive) -> (owner index, value) per member."""
    cnt = np.maximum(hi - lo + 1, 0).astype(np.int64)
    own = np.repeat(np.arange(len(lo)), cnt)
    start = np.repeat(np.cumsum(cnt) - cnt, cnt)
    return own, (np.arange(int(cnt.sum())) - start + lo[own]).astype(np.int64)


def _columns(amin, amax, a0, cell):
    """First and last grid column whose centre lies in [amin, amax]."""
    lo = np.ceil((amin - a0) / cell - 0.5 - 1e-6).astype(np.int64)
    hi = np.floor((amax - a0) / cell - 0.5 + 1e-6).astype(np.int64)
    return lo, hi


def side_field(g: Grid, B, layer, top, axis, ci, cj, width: float, K: int,
               cliff: float = math.radians(50)) -> SideField:
    """Weights of the steep faces' texels. B: (n, 3, 3) corners (object space, Blender winding); layer: (n,) surface
    layer; top: (n,) top faces; axis: side_axis(); ci, cj: each triangle's chunk index (zeros unchunked).

    A steep face's texel at height z takes the layer of the ground above its wall (the top faces sharing the
    wall's top edge, found straight above in its column) fading over min(Width, wall height / 2) down from the
    edge, the layer of the ground at its foot fading up the same way, and the face's own layer in between.
    Distances are vertical (the side plane's v axis); a wall is a connected patch of side faces of one facing.
    A steep quad's flat half (its own normal within `cliff` of up) has side UVs too but covers no area in the side
    plane: it counts as ground (with the layer of the top face next to it) and samples the edge row it lies on."""
    n = len(B)
    B = np.asarray(B, np.float64)
    axis = np.asarray(axis)
    layer = np.asarray(layer, np.int64)
    nrm = np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0])
    side = axis >= 0
    flat = side & (nrm[:, 2] >= math.cos(cliff) * np.linalg.norm(nrm, axis=1) - 1e-9)
    steep = side & ~flat
    neg = np.where(axis == 0, nrm[:, 0] < 0, nrm[:, 1] < 0)
    facing = np.where(side, 2 * axis + neg, -1).astype(np.int8)
    strip = np.where(axis == 0, ci, cj).astype(np.int64)
    cell, dz = g.cell, g.cell / 2.0
    a0s = (g.y0, g.x0)
    acoord = lambda p, ax: np.where(ax == 0, p[..., 1], p[..., 0])  # noqa: E731
    empty = np.zeros(0, np.int64)
    sf = SideField(facing, strip, [{} for _ in FACINGS], a0s, cell, dz, empty, empty, empty)
    if not side.any():
        return sf

    # welded edges: pairs of triangles sharing one
    _, pid = convert.unique_rows(B.reshape(-1, 3))
    pid = pid.reshape(n, 3).astype(np.int64)
    e = np.sort(np.stack([pid[:, [0, 1]], pid[:, [1, 2]], pid[:, [2, 0]]], axis=1), axis=2).reshape(-1, 2)
    key = e[:, 0] * (int(pid.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[order][1:] == key[order][:-1])
    t1, t2 = order[same] // 3, order[same + 1] // 3
    w1, w2 = order[same] % 3, order[same + 1] % 3

    # walls: connected steep side faces of one facing
    link = steep[t1] & steep[t2] & (facing[t1] == facing[t2])
    comp = _components(n, t1[link], t2[link])

    # ground: top faces, and flat side faces with the layer of a top face next to them
    S, T, ew = np.r_[t1, t2], np.r_[t2, t1], np.r_[w1, w2]
    ground_layer = layer.copy()
    m = flat[S] & top[T]
    ground_layer[S[m]] = layer[T[m]]
    ground = top | flat

    # seeds: wall edges shared with ground, above (the wall's top edge) or below (its foot)
    m = steep[S] & ground[T]
    S, T, ew = S[m], T[m], ew[m]
    p0, p1 = B[S, ew], B[S, (ew + 1) % 3]
    mz = (p0[:, 2] + p1[:, 2]) / 2.0
    cz = B[S, :, 2].mean(axis=1)
    kind = np.where(mz > cz + 1e-4, 1, np.where(mz < cz - 1e-4, -1, 0))
    ax = axis[S]
    ea0, ea1 = acoord(p0, ax), acoord(p1, ax)
    a0e = np.where(ax == 0, a0s[0], a0s[1])
    lo, hi = _columns(np.minimum(ea0, ea1), np.maximum(ea0, ea1), a0e, cell)
    hi = np.where((kind != 0) & (np.abs(ea1 - ea0) > 1e-6), hi, lo - 1)  # lateral edges seed nothing
    own_s, col_s = _expand(lo, hi)
    ac = a0e[own_s] + (col_s + 0.5) * cell
    tt = np.clip((ac - ea0[own_s]) / (ea1 - ea0)[own_s], 0.0, 1.0)
    z_s = p0[own_s, 2] + tt * (p1[own_s, 2] - p0[own_s, 2])
    ncol = max(g.nx, g.ny) + 2
    zmin = float(B[..., 2].min()) - 1.0
    zspan = float(B[..., 2].max()) - zmin + 4.0
    g_s = comp[S[own_s]] * ncol + col_s
    k_s = g_s * zspan + (z_s - zmin)
    lay_s = ground_layer[T[own_s]]
    seeds = {}
    for kd in (1, -1):
        sel = kind[own_s] == kd
        o = np.argsort(k_s[sel], kind="stable")
        seeds[kd] = (k_s[sel][o], g_s[sel][o], z_s[sel][o], lay_s[sel][o])

    # texels: centres lying on a wall (per triangle, per column centre inside it, rows within its z range)
    st = np.flatnonzero(steep)
    A = acoord(B[st], axis[st][:, None])
    Z = B[st, :, 2]
    a0t = np.where(axis[st] == 0, a0s[0], a0s[1])
    lo, hi = _columns(A.min(axis=1), A.max(axis=1), a0t, cell)
    own_t, col_t = _expand(lo, hi)
    ac = a0t[own_t] + (col_t + 0.5) * cell
    At, Zt = A[own_t], Z[own_t]
    zs = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        da = At[:, j] - At[:, i]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (ac - At[:, i]) / da
        ok = (np.abs(da) > 1e-9) & (t >= -1e-9) & (t <= 1 + 1e-9)
        zs.append(np.where(ok, Zt[:, i] + np.clip(t, 0, 1) * (Zt[:, j] - Zt[:, i]), np.nan))
        flat = (np.abs(da) <= 1e-9) & (np.abs(At[:, i] - ac) <= 1e-6)
        zs += [np.where(flat, Zt[:, i], np.nan), np.where(flat, Zt[:, j], np.nan)]
    zs = np.stack(zs, axis=1)
    good = ~np.isnan(zs).all(axis=1)
    zs = np.where(np.isnan(zs), np.inf, zs)
    zlo = np.where(good, zs.min(axis=1), 1.0)
    zs = np.where(np.isinf(zs), -np.inf, zs)
    zhi = np.where(good, zs.max(axis=1), 0.0)
    rlo = np.ceil(zlo / dz - 1e-4).astype(np.int64)
    rhi = np.floor(zhi / dz + 1e-4).astype(np.int64)
    rhi = np.where(good, rhi, rlo - 1)
    own_r, row = _expand(rlo, rhi)
    tri = st[own_t[own_r]]
    col = col_t[own_r]
    z = row * dz
    # each texel's depth on its face (along the projection axis), to tell separate walls apart
    Ae, Ze = At[own_r], Zt[own_r]
    D = np.where(axis[tri][:, None] == 0, B[tri, :, 0], B[tri, :, 1])
    ux, uy = Ae[:, 1] - Ae[:, 0], Ze[:, 1] - Ze[:, 0]
    vx, vy = Ae[:, 2] - Ae[:, 0], Ze[:, 2] - Ze[:, 0]
    px, py = ac[own_r] - Ae[:, 0], z - Ze[:, 0]
    den = ux * vy - vx * uy
    den = np.where(np.abs(den) > 1e-12, den, 1e-12)
    l1, l2 = (px * vy - vx * py) / den, (ux * py - px * uy) / den
    depth = (1 - l1 - l2) * D[:, 0] + l1 * D[:, 1] + l2 * D[:, 2]
    sf.ent_tri, sf.ent_r, sf.ent_c = tri, row, col
    if not len(tri):
        return sf

    # the ground above and below each texel: the nearest top edge above / foot below in its wall and column
    gk = comp[tri] * ncol + col
    ek = gk * zspan + (z - zmin)
    tk, tg, tz, tl = seeds[1]
    i = np.searchsorted(tk, ek - 1e-4, side="left")
    ic = np.minimum(i, max(len(tk) - 1, 0))
    vt = (i < len(tk)) & (tg[ic] == gk) if len(tk) else np.zeros(len(tri), bool)
    d_top = np.where(vt, np.maximum(tz[ic] - z, 0.0), 0.0) if len(tk) else np.zeros(len(tri))
    fk, fg, fz, fl = seeds[-1]
    i = np.searchsorted(fk, ek + 1e-4, side="right") - 1
    ic = np.clip(i, 0, max(len(fk) - 1, 0))
    vf = (i >= 0) & (fg[ic] == gk) if len(fk) else np.zeros(len(tri), bool)
    d_foot = np.where(vf, np.maximum(z - fz[ic], 0.0), 0.0) if len(fk) else np.zeros(len(tri))
    reach = np.where(vt & vf, np.minimum(width, (d_top + d_foot) / 2.0), width)
    reach = np.maximum(reach, 1e-6)
    wt = np.where(vt, np.clip(1.0 - d_top / reach, 0.0, 1.0), 0.0)
    wf = np.where(vf, np.clip(1.0 - d_foot / reach, 0.0, 1.0), 0.0)
    wo = np.maximum(1.0 - wt - wf, 0.0)
    edge = (vt & (d_top < 1e-3)) | (vf & (d_foot < 1e-3))  # texel on the wall's top edge or foot
    tot = wt + wf + wo
    Went = np.zeros((len(tri), K), np.float64)
    ar = np.arange(len(tri))
    Went[ar, np.clip(layer[tri], 0, K - 1)] += wo / tot
    if len(tk):
        Went[ar, np.clip(tl[np.minimum(np.searchsorted(tk, ek - 1e-4), len(tk) - 1)], 0, K - 1)] += wt / tot
    if len(fk):
        Went[ar, np.clip(fl[np.clip(np.searchsorted(fk, ek + 1e-4, side="right") - 1, 0, len(fk) - 1)],
                         0, K - 1)] += wf / tot

    sf.ent_depth, sf.ent_edge = depth, edge

    # per facing and strip: one block, texels averaged over the faces on them, the rest filled from neighbours
    ef, es = facing[tri].astype(np.int64), strip[tri]
    for f in range(len(FACINGS)):
        mf = ef == f
        if not mf.any():
            continue
        for s in np.unique(es[mf]):
            sel = np.flatnonzero(mf & (es == s))
            r, c = row[sel], col[sel]
            r0, c0 = int(r.min()) - 1, int(c.min()) - 1
            R, C = int(r.max()) - r0 + 2, int(c.max()) - c0 + 2
            flat = (r - r0) * C + (c - c0)
            cnt = np.bincount(flat, minlength=R * C)
            acc = np.stack([np.bincount(flat, weights=Went[sel, k], minlength=R * C) for k in range(K)], axis=1)
            dmax = np.full(R * C, -np.inf)
            dmin = np.full(R * C, np.inf)
            inner = sel[~edge[sel]]  # a wall's top and foot rows only touch the next wall's (same ground)
            fi = flat[~edge[sel]]
            np.maximum.at(dmax, fi, depth[inner])
            np.minimum.at(dmin, fi, depth[inner])
            hit = dmax - dmin > cell / 2  # walls apart in depth overlap on one texel
            sf.collisions += int(hit.sum())
            if hit.any():  # ...and want different weights there (averaged)
                wmax = np.full((R * C, K), -np.inf)
                wmin = np.full((R * C, K), np.inf)
                np.maximum.at(wmax, fi, Went[inner])
                np.minimum.at(wmin, fi, Went[inner])
                sf.conflicts += int((hit & ((wmax - wmin).max(axis=1) > 0.1)).sum())
            sf.texels += int((cnt > 0).sum())
            ok = (cnt > 0).reshape(R, C)
            W = (acc / np.maximum(cnt, 1)[:, None]).reshape(R, C, K)
            sf.blocks[f][int(s)] = SideBlock(r0, c0, _fill_side(W, ok, int(np.argmax(acc.sum(axis=0)))), ok)
    return sf


def _fill_side(W, ok, default: int):
    """Texels off the walls, which bilinear sampling reaches from a wall's border: first the mean of their covered
    left and right neighbours (the wall continued sideways, e.g. the next tooth of a diagonal wall), then the
    covered texel above or below (the edge row's weights continued past the edge), then the nearest one; texels
    out of reach get the default layer."""
    W, ok = W.copy(), ok.copy()
    for axis in (-2, -3):  # columns, then rows of the (rows, cols, K) array
        acc = np.zeros_like(W)
        n = np.zeros(ok.shape, np.float32)
        for d in (1, -1):
            nb = _shift(ok, axis + 1, d, False)
            acc += np.where(nb[..., None], _shift(W, axis, d, 0.0), 0.0)
            n += nb
        take = ~ok & (n > 0)
        W[take] = acc[take] / n[take, None]
        ok |= take
    idx = np.where(ok, np.arange(ok.size).reshape(ok.shape), -1)
    idx = fill_nearest(idx, ok, rings=2).reshape(-1)
    flat = W.reshape(-1, W.shape[-1])
    out = np.zeros_like(flat)
    got = idx >= 0
    out[got] = flat[idx[got]]
    out[~got, default] = 1.0
    return out.reshape(W.shape).astype(np.float32)


def side_map(sf: SideField, f: int, s: int, layers, rows, cols, tile: float):
    """Colour map (rgba, ColorMapScale, ColorMapOffset, (col, row) origin) of a block's texels rows x cols (global
    ranges, inclusive) for these layers. Weight of other layers goes to the texel's strongest kept layer."""
    b = sf.blocks[f][s]
    R, C = b.W.shape[:2]
    r0, r1 = max(rows[0] - b.r0, 0), min(rows[1] - b.r0, R - 1)
    c0, c1 = max(cols[0] - b.c0, 0), min(cols[1] - b.c0, C - 1)
    W = b.W[r0:r1 + 1, c0:c1 + 1].astype(np.float64)
    keep = W[..., list(layers)]
    rest = W.sum(axis=2) - keep.sum(axis=2)
    np.put_along_axis(keep, np.argmax(keep, axis=2)[..., None],
                      np.take_along_axis(keep, np.argmax(keep, axis=2)[..., None], 2) + rest[..., None], 2)
    rgba = quantise(keep.transpose(2, 0, 1))
    h, w = rgba.shape[:2]
    gr0, gc0 = b.r0 + r0, b.c0 + c0
    a_start = sf.a0[f // 2] + gc0 * sf.cell
    scale = (tile / (w * sf.cell), tile / (h * sf.dz))
    offset = (-a_start / (w * sf.cell), -(gr0 - 0.5) / h)
    return rgba, scale, offset, (gc0, gr0)


LAST_STATS: dict = {}  # the last plan()'s side field numbers (texels, collisions, side maps), for reports and tests


def plan(obj, a: convert.MeshArrays | None, chunk: float) -> dict:
    """Decide the splat materials of a terrain about to be sent: {chunk key ("" unchunked): {tri_mat code:
    SplatSet}}, SPLAT for the chunk's top faces and side_code(f) for its steep faces facing FACINGS[f]. Marks
    those triangles with the code in a.tri_mat (their own material index stays on the mesh). Empty when Blend
    Layers is off or can't work."""
    LAST_STATS.clear()
    if a is None or not len(a.tris) or not enabled(obj) or a.uv is None:
        return {}
    s = obj.reso_surface
    tile = float(modifier_input(obj, "Tile Size"))
    g = grid(obj)
    width = float(s.blend_width)
    r = width / 2.0 / g.cell
    margin = int(math.ceil(r + 0.5)) + 1
    top = top_triangles(a, tile)
    if not top.any():
        return {}
    own = a.tri_mat.copy()
    centre = a.pos[a.tris].mean(axis=1)
    cx, cy = -centre[:, 0], -centre[:, 2]
    L, has = layer_grid(g, cx[top], cy[top], own[top])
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
        W = masked_blur(one_hot(Lr, present), has[rj0:rj1 + 1, ri0:ri1 + 1], r)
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
        out.setdefault(key, {})[SPLAT] = sets[layers]

    for layers, ss in sets.items():
        b0 = extent[layers]
        ci0, cj0 = max(0, b0[0] - 1), max(0, b0[1] - 1)          # crop: the chunks' cells and one texel round
        ci1, cj1 = min(g.nx - 1, b0[2] + 1), min(g.ny - 1, b0[3] + 1)
        ri0, rj0 = max(0, ci0 - margin), max(0, cj0 - margin)    # region: the crop plus the blur's reach
        ri1, rj1 = min(g.nx - 1, ci1 + margin), min(g.ny - 1, cj1 + margin)
        Lr = L[rj0:rj1 + 1, ri0:ri1 + 1]
        Lr = fill_nearest(Lr, np.isin(Lr, layers))  # other layers' cells go to the nearest kept layer
        W = masked_blur(one_hot(Lr, layers), has[rj0:rj1 + 1, ri0:ri1 + 1], r)
        W = W[:, cj0 - rj0:cj1 - rj0 + 1, ci0 - ri0:ci1 - ri0 + 1]
        ss.rgba = quantise(W)
        w, h = ci1 - ci0 + 1, cj1 - cj0 + 1
        ss.scale, ss.offset = map_transform(g, tile, ci0, cj0, w, h)
        ss.origin = (ci0, cj0)

    # steep faces: per chunk and facing, a side map where the ground above or below has another layer
    axis = side_axis(a, tile, top)
    if width > 0 and (axis >= 0).any():
        cliff = modifier_input(obj, "Cliff Angle")
        cliff = float(cliff) if cliff is not None else math.radians(50)
        sf = side_field(g, blender_corners(a), own, top, axis, ci, cj, width, int(own.max()) + 1, cliff)
        for key, code, tris, ss in side_sets(sf, ci, cj, chunk > 0, tile, float(s.blend_sharpness)):
            tri_mat[tris] = code
            out.setdefault(key, {})[code] = ss
    a.tri_mat = tri_mat
    return out


def side_sets(sf: SideField, ci, cj, chunked: bool, tile: float, transition: float):
    """The side splat sets of a terrain: [(chunk key, tri_mat code, its triangles, SplatSet)] for each chunk and
    facing whose steep faces see another layer than their own (the ground above or below them), at most 4
    layers each (the most used). Chunks of one strip (same facing and chunk index along its axis: they don't
    overlap in its side plane) share a set and map while their layers together fit in 4. Fills LAST_STATS."""
    out = []
    et = sf.ent_tri
    groups = {(f, gi, gj): e for f, gi, gj, e in _group_entries(sf.facing[et], ci[et], cj[et])}
    found = []   # (chunk key, facing, strip, layers, triangles, texel box) of chunks and facings needing a map
    walls = 0
    sidx = np.flatnonzero(sf.facing >= 0)
    for f, gi, gj, o in _group_entries(sf.facing[sidx], ci[sidx], cj[sidx]):
        walls += 1
        tris = sidx[o]
        e = groups.get((f, gi, gj))
        if e is None:
            continue  # no texel centre on these faces (slivers): plain materials
        stp = gi if f < 2 else gj
        b = sf.blocks[f][stp]
        mask = np.zeros(b.cover.shape, bool)
        mask[sf.ent_r[e] - b.r0, sf.ent_c[e] - b.c0] = True
        peak = b.W[_dilate(mask)].max(axis=0)   # bilinear sampling reaches one texel beyond the faces
        total = b.W[mask].sum(axis=0)
        cand = [k for k in np.argsort(-total, kind="stable") if peak[k] > PRESENT][:MAX_LAYERS]
        if len(cand) < 2:
            continue  # the same layer above, below and on the wall: its plain material looks the same
        box = (int(sf.ent_r[e].min()) - 1, int(sf.ent_r[e].max()) + 1,
               int(sf.ent_c[e].min()) - 1, int(sf.ent_c[e].max()) + 1)
        found.append((f"{gi}_{gj}" if chunked else "", f, stp, {int(k) for k in cand}, tris, box))
    # chunks of a strip share a set while their layers together fit in one material (unused slots cost nothing)
    groups_of: dict[tuple, list] = {}   # (facing, strip) -> [[layers, members]]
    for item in sorted(found, key=lambda x: -len(x[3])):
        gl = groups_of.setdefault((item[1], item[2]), [])
        g_ = next((g_ for g_ in gl if len(g_[0] | item[3]) <= MAX_LAYERS), None)
        if g_ is None:
            gl.append([set(item[3]), [item]])
        else:
            g_[0] |= item[3]
            g_[1].append(item)
    n_sets = 0
    for (f, stp), gl in groups_of.items():
        for layers, members in gl:
            ss = SplatSet(tuple(sorted(layers)), None, (1, 1), (0, 0), transition, facing=f, strip=stp)
            rows = (min(m[5][0] for m in members), max(m[5][1] for m in members))
            cols = (min(m[5][2] for m in members), max(m[5][3] for m in members))
            ss.rgba, ss.scale, ss.offset, ss.origin = side_map(sf, f, stp, ss.layers, rows, cols, tile)
            n_sets += 1
            for key, _, _, _, tris, _ in sorted(members, key=lambda m: m[0]):
                ss.chunks.append(key)
                out.append((key, side_code(f), tris, ss))
    LAST_STATS.update(texels=sf.texels, collisions=sf.collisions, conflicts=sf.conflicts, side_maps=n_sets,
                      walls=walls, walls_blended=len(out))
    return out


def _group_entries(f, gi, gj):
    """Yield (facing, ci, cj, entry indices) for texel entries grouped by facing and chunk."""
    if not len(f):
        return
    o = np.lexsort((gj, gi, f))
    kf, ki, kj = f[o], gi[o], gj[o]
    st = np.flatnonzero(np.r_[True, (kf[1:] != kf[:-1]) | (ki[1:] != ki[:-1]) | (kj[1:] != kj[:-1])])
    for a_, b_ in zip(st, np.r_[st[1:], len(o)]):
        yield int(kf[a_]), int(ki[a_]), int(kj[a_]), o[a_:b_]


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


def srgb_encoded(rgba: np.ndarray) -> np.ndarray:
    """A (h, w, 4) uint8 data map (weights or heights) as the file to send. Sync loads these with DirectLoad, and
    Resonite then always decodes RGB as sRGB (PreferredProfile is ignored; alpha stays linear), so RGB is stored
    sRGB encoded and the shader gets the linear values back."""
    v = np.arange(256) / 255.0
    lut = np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055)
    out = rgba.copy()
    out[..., :3] = np.floor(lut * 255.0 + 0.5).astype(np.uint8)[rgba[..., :3]]
    return out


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
# through its "rb_preview_of" property). Every preview material shows every layer blended by weight maps (the same
# masked, blurred cell map on top faces; on steep faces the same side field, one atlas per facing with its strips
# stacked; all layers, no limit of 4) and height maps (the same normalised luminance and floor) with the weight *
# height blend. It is refreshed after surface edits and, through the depsgraph handler, shortly after the terrain
# changes.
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


def _weight_images(obj, W, prefix=".RB blend"):
    """ceil(K/4) RGBA Non-Color images holding the K layer weights (channel-packed)."""
    imgs = []
    K, h, w = W.shape
    for b in range((K + 3) // 4):
        name = f"{prefix} {obj.name} {b}"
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


def _eval_tris(obj):
    """The evaluated terrain's triangles: (n, 3, 3) corners (object space), material index, and their face's
    normal (n, 3) (the terrain modifier classifies faces by it)."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        tv = np.empty(n * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        mi = np.empty(n, np.int32)
        me.loop_triangles.foreach_get("material_index", mi)
        pi = np.empty(n, np.int32)
        me.loop_triangles.foreach_get("polygon_index", pi)
        pn = np.empty(len(me.polygons) * 3, np.float32)
        me.polygons.foreach_get("normal", pn)
    finally:
        ev.to_mesh_clear()
    B = co.reshape(-1, 3)[tv.reshape(-1, 3)].astype(np.float64)
    return B, mi, pn.reshape(-1, 3)[pi]


def preview_fields(obj):
    """What plan() computes for sync, from the evaluated terrain and for every layer (no limit of 4): top weights
    (K, ny, nx), the steep faces' SideField (None with Width 0), the grid and the chunk size."""
    B, mi, nrm = _eval_tris(obj)
    K = max(1, len(obj.data.materials))
    mi = np.clip(mi, 0, K - 1)
    cliff = modifier_input(obj, "Cliff Angle")
    cliff = float(cliff) if cliff is not None else math.radians(50)
    top = nrm[:, 2] >= math.cos(cliff)  # the terrain modifier's test (top projection, ground material)
    axis = np.where(top, -1, np.where(np.abs(nrm[:, 0]) > np.abs(nrm[:, 1]), 0, 1)).astype(np.int8)
    g = grid(obj)
    width = float(obj.reso_surface.blend_width)
    c = B.mean(axis=1)
    L, has = layer_grid(g, c[top, 0], c[top, 1], mi[top])
    W = masked_blur(one_hot(L, range(K)), has, width / 2.0 / g.cell)
    chunk = float(convert.setting(obj, "reso_chunk", 0.0) or 0.0)
    if chunk > 0:  # like convert.chunk_index: Resonite X = -x, Z = -y
        ci, cj = np.floor(-c[:, 0] / chunk).astype(np.int64), np.floor(-c[:, 1] / chunk).astype(np.int64)
    else:
        ci = cj = np.zeros(len(B), np.int64)
    sf = side_field(g, B, mi, top, axis, ci, cj, width, K, cliff) if width > 0 else None
    return W, sf, g, chunk


def preview_weights(obj):
    """(K, ny, nx) blurred top-face weights of every enabled layer from the evaluated terrain, and its grid."""
    W, _, g, _ = preview_fields(obj)
    return W, g


def side_atlas(sf: SideField, f: int):
    """A facing's side blocks stacked into one image (all strips share the columns): (K, rows, cols) weights and
    the mapping {"us", "uo": u = a * us + uo, "dz", "rows", "shift": {strip: s}: v = (z / dz + s) / rows}."""
    blocks = sf.blocks[f]
    if not blocks:
        return None, None
    c0 = min(b.c0 for b in blocks.values())
    c1 = max(b.c0 + b.W.shape[1] for b in blocks.values())
    C, T = c1 - c0, sum(b.W.shape[0] for b in blocks.values())
    K = next(iter(blocks.values())).W.shape[2]
    A = np.zeros((T, C, K), np.float32)
    shift, off = {}, 0
    for s in sorted(blocks):
        b = blocks[s]
        R, Cb = b.W.shape[:2]
        left = b.c0 - c0
        A[off:off + R] = np.pad(b.W, ((0, 0), (left, C - left - Cb), (0, 0)), mode="edge")
        shift[s] = off - b.r0 + 0.5  # block row i (height (r0 + i) * dz) is atlas row off + i
        off += R
    a0 = sf.a0[f // 2]
    return A.transpose(2, 0, 1), {"us": 1.0 / (C * sf.cell), "uo": -(a0 + c0 * sf.cell) / (C * sf.cell),
                                  "dz": sf.dz, "rows": T, "shift": shift}


def sample_atlas(A, mp, a, z, s) -> np.ndarray:
    """Bilinear sample (like the preview's Linear, Extend image nodes) of side_atlas() output at along-axis a,
    height z in strip s (arrays): (n, K)."""
    K, h, w = A.shape
    u = np.asarray(a) * mp["us"] + mp["uo"]
    v = (np.asarray(z) / mp["dz"] + np.array([mp["shift"].get(int(x), 0.0) for x in np.atleast_1d(s)])) / h
    fx, fy = u * w - 0.5, v * h - 0.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = (fx - x0)[:, None], (fy - y0)[:, None]
    img = A.transpose(1, 2, 0)

    def px(x, y):
        return img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    return (px(x0, y0) * (1 - tx) * (1 - ty) + px(x0 + 1, y0) * tx * (1 - ty)
            + px(x0, y0 + 1) * (1 - tx) * ty + px(x0 + 1, y0 + 1) * tx * ty)


def refresh_preview(obj):
    """Build or update the viewport preview of a blend-enabled terrain (or remove it when blending is off)."""
    if obj is None or obj.type != "MESH":
        return
    if not enabled(obj):
        clear_preview(obj)
        return
    W, sf, g, chunk = preview_fields(obj)
    weights = _weight_images(obj, W)
    sides = []
    for f in range(len(FACINGS)):
        A, mp = side_atlas(sf, f) if sf is not None else (None, None)
        if A is None:
            sides.append(None)
            continue
        sides.append((_weight_images(obj, A, f".RB side {FACINGS[f]}"), mp))
    mats = list(obj.data.materials)
    sources = [_layer_source(m) for m in mats]
    heights = [_height_image(img) if img is not None else None for img, _, _ in sources]
    cliff = modifier_input(obj, "Cliff Angle")
    cliff = float(cliff) if cliff is not None else math.radians(50)
    s = obj.reso_surface
    key = repr([g.x0, g.y0, g.cell, g.nx, g.ny, [im.name for im in weights],
                [None if sd is None else ([im.name for im in sd[0]], sd[1]) for sd in sides], round(chunk, 6),
                [(img.name if img else None, it, tuple(round(v, 5) for v in c)) for img, it, c in sources],
                [m.name if m else None for m in mats], round(cliff, 5), round(float(s.blend_sharpness), 5)])
    if obj.get("_rb_blend_key") != key:
        group = _build_group(obj, g, weights, sides, sources, heights, float(s.blend_sharpness), cliff, chunk)
        for k, m in enumerate(mats):
            _build_material(obj, k, m, sources[k], group)
        obj["_rb_blend_key"] = key
    for k, slot in enumerate(obj.material_slots):
        pm = bpy.data.materials.get(_preview_name(obj, k))
        if pm is None:
            continue
        if slot.link != "OBJECT":
            slot.link = "OBJECT"
        if slot.material != pm:
            slot.material = pm


def _build_group(obj, g, weights, sides, sources, heights, transition, cliff, chunk):
    """Node group: every layer's weight from the top map (top faces) or the side atlas of the face's facing (steep
    faces, like the terrain modifier's projection: |nx| > |ny| faces X), then the height blend. Outputs the colour
    and Covered (the weights reach 1: off it, materials show their own layer)."""
    name = _preview_name(obj, "")
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "ShaderNodeTree")
    ng.nodes.clear()
    ng.interface.clear()
    ng.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket("Covered", in_out="OUTPUT", socket_type="NodeSocketFloat")
    N, L = ng.nodes, ng.links
    out = N.new("NodeGroupOutput")
    out.location = (1400, 0)

    def math_(op, a, b=None, x=0, y=0, c=None):
        n = N.new("ShaderNodeMath")
        n.operation, n.location = op, (x, y)
        for i, v in ((0, a), (1, b), (2, c)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            elif v is not None:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    def channels(imgs, vec, x, y):
        chans = []
        for b, img in enumerate(imgs):
            t = N.new("ShaderNodeTexImage")
            t.image, t.interpolation, t.extension, t.location = img, "Linear", "EXTEND", (x, y - 300 * b)
            L.new(vec, t.inputs["Vector"])
            sep = N.new("ShaderNodeSeparateColor")
            sep.location = (x + 250, y - 300 * b)
            L.new(t.outputs["Color"], sep.inputs[0])
            chans += [sep.outputs[0], sep.outputs[1], sep.outputs[2], t.outputs["Alpha"]]
        return chans

    tc = N.new("ShaderNodeTexCoord")
    tc.location = (-2600, 300)
    pos = N.new("ShaderNodeSeparateXYZ")
    pos.location = (-2400, 300)
    L.new(tc.outputs["Object"], pos.inputs[0])
    mad = N.new("ShaderNodeVectorMath")
    mad.operation, mad.location = "MULTIPLY_ADD", (-1200, 300)
    sx, sy = g.nx * g.cell, g.ny * g.cell
    L.new(tc.outputs["Object"], mad.inputs[0])
    mad.inputs[1].default_value = (1 / sx, 1 / sy, 0.0)
    mad.inputs[2].default_value = (-g.x0 / sx, -g.y0 / sy, 0.0)
    top_ch = channels(weights, mad.outputs[0], -1000, 300)

    # which map: top faces (normal within Cliff Angle of up), else the facing's side atlas
    geo = N.new("ShaderNodeNewGeometry")
    geo.location = (-2600, -300)
    vt = N.new("ShaderNodeVectorTransform")
    vt.vector_type, vt.convert_from, vt.convert_to = "NORMAL", "WORLD", "OBJECT"
    vt.location = (-2450, -300)
    L.new(geo.outputs["Normal"], vt.inputs[0])
    nrm = N.new("ShaderNodeSeparateXYZ")
    nrm.location = (-2300, -300)
    L.new(vt.outputs[0], nrm.inputs[0])
    is_top = math_("GREATER_THAN", nrm.outputs["Z"], math.cos(cliff) - 1e-4, -2100, -200)
    steep = math_("SUBTRACT", 1.0, is_top, -1950, -200)
    is_x = math_("GREATER_THAN", math_("ABSOLUTE", nrm.outputs["X"], None, -2100, -300),
                 math_("ABSOLUTE", nrm.outputs["Y"], None, -2100, -350), -1950, -300)
    sx_ = math_("MULTIPLY", steep, is_x, -1800, -250)
    sy_ = math_("SUBTRACT", steep, sx_, -1800, -300)
    negx = math_("LESS_THAN", nrm.outputs["X"], 0.0, -1950, -400)
    negy = math_("LESS_THAN", nrm.outputs["Y"], 0.0, -1950, -450)
    masks = [math_("MULTIPLY", sx_, math_("SUBTRACT", 1.0, negx, -1800, -400), -1650, -400),
             math_("MULTIPLY", sx_, negx, -1650, -450),
             math_("MULTIPLY", sy_, math_("SUBTRACT", 1.0, negy, -1800, -500), -1650, -500),
             math_("MULTIPLY", sy_, negy, -1650, -550)]
    side_ch = []
    for f, sd in enumerate(sides):
        if sd is None:
            side_ch.append(None)
            continue
        imgs, mp = sd
        y0 = -900 - 700 * f
        along, depth = (pos.outputs["Y"], pos.outputs["X"]) if f < 2 else (pos.outputs["X"], pos.outputs["Y"])
        u = math_("MULTIPLY_ADD", along, mp["us"], -1500, y0, c=mp["uo"])
        if chunk > 0 and len(mp["shift"]) > 1:
            strip = math_("FLOOR", math_("DIVIDE", math_("MULTIPLY", depth, -1.0, -1800, y0 - 100), chunk,
                                         -1650, y0 - 100), None, -1500, y0 - 100)
            shift = 0.0
            for n_, (s_, v_) in enumerate(sorted(mp["shift"].items())):
                eq = math_("COMPARE", strip, float(s_), -1350, y0 - 100 - 40 * n_, c=0.5)
                shift = math_("MULTIPLY_ADD", eq, v_, -1200, y0 - 100 - 40 * n_, c=shift)
        else:
            shift = float(next(iter(mp["shift"].values())))
        v = math_("DIVIDE", math_("ADD", math_("DIVIDE", pos.outputs["Z"], mp["dz"], -1350, y0 - 200), shift,
                                  -1200, y0 - 200), float(mp["rows"]), -1100, y0 - 200)
        vec = N.new("ShaderNodeCombineXYZ")
        vec.location = (-1100, y0)
        L.new(u, vec.inputs["X"])
        L.new(v, vec.inputs["Y"])
        side_ch.append(channels(imgs, vec.outputs[0], -1000, y0))

    chans = []
    for k in range(len(sources)):
        y = -200 * k
        w = math_("MULTIPLY", is_top, top_ch[k], -650, y)
        for f, ch in enumerate(side_ch):
            if ch is not None:
                w = math_("MULTIPLY_ADD", masks[f], ch[k], -600 + 20 * f, y - 20 * f, c=w)
        chans.append(w)
    cover = chans[0]
    for k in range(1, len(chans)):
        cover = math_("ADD", cover, chans[k], -550, -200 * k)
    L.new(math_("GREATER_THAN", cover, 0.5, -500, 200), out.inputs["Covered"])

    v, cols = [], []
    for k, ((img, interp, rgba), him) in enumerate(zip(sources, heights)):
        y = -200 * k
        if img is not None:
            t = N.new("ShaderNodeTexImage")
            t.image, t.interpolation, t.location = img, interp, (-1000, y - 4200)
            cols.append(t.outputs["Color"])
            th = N.new("ShaderNodeTexImage")
            th.image, th.interpolation, th.location = him, "Closest", (-750, y - 4200)
            h = th.outputs["Color"]
        else:
            c = N.new("ShaderNodeRGB")
            c.outputs[0].default_value = rgba
            c.location = (-1000, y - 4200)
            cols.append(c.outputs[0])
            h = 0.5
        fl = height_floor(transition)  # like packed_heights: floor..1, times the weight (Resonite's blend)
        if isinstance(h, float):
            h = fl + (1.0 - fl) * h
        else:
            h = math_("ADD", math_("MULTIPLY", h, 1.0 - fl, -700, y), fl, -600, y)
        v.append(math_("MULTIPLY", h, chans[k], -500, y))
    m = v[0]
    for k in range(1, len(v)):
        m = math_("MAXIMUM", m, v[k], -300, -200 * k)
    floor = math_("SUBTRACT", m, transition, -100, 0)
    total = col = None
    for k in range(len(v)):
        y = -200 * k
        bk = math_("MULTIPLY", math_("MAXIMUM", math_("SUBTRACT", v[k], floor, 100, y), 0.0, 250, y),
                   math_("GREATER_THAN", chans[k], 0.001, 250, y - 80), 400, y)  # zero weight never shows
        sc = N.new("ShaderNodeVectorMath")
        sc.operation, sc.location = "SCALE", (550, y)
        L.new(cols[k], sc.inputs[0])
        L.new(bk, sc.inputs["Scale"])
        if total is None:
            total, col = bk, sc.outputs[0]
        else:
            total = math_("ADD", total, bk, 700, y)
            add = N.new("ShaderNodeVectorMath")
            add.operation, add.location = "ADD", (850, y)
            L.new(col, add.inputs[0])
            L.new(sc.outputs[0], add.inputs[1])
            col = add.outputs[0]
    div = N.new("ShaderNodeVectorMath")
    div.operation, div.location = "SCALE", (1100, 0)
    L.new(col, div.inputs[0])
    L.new(math_("DIVIDE", 1.0, math_("MAXIMUM", total, 1e-6, 900, -100), 1000, -100), div.inputs["Scale"])
    L.new(div.outputs[0], out.inputs["Color"])
    return ng


def _build_material(obj, k, layer_mat, source, group):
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
    mix = N.new("ShaderNodeMix")
    mix.data_type, mix.location = "RGBA", (50, 0)

    def sock(coll, ident):  # the Mix node has a socket of each name per data type
        return next(x for x in coll if x.identifier == ident)
    # every face shows the blend (top map or its facing's side map); a face no map covers shows its own layer
    L.new(gn.outputs["Covered"], sock(mix.inputs, "Factor_Float"))
    L.new(own_out, sock(mix.inputs, "A_Color"))
    L.new(gn.outputs["Color"], sock(mix.inputs, "B_Color"))
    L.new(sock(mix.outputs, "Result_Color"), bsdf.inputs["Base Color"])
    return pm
