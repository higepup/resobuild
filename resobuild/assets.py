"""Seeded procedural low-poly assets in the ResoBuild pixel style: pines, round trees, bushes, rocks, grass tufts
and stumps, ready to be scatter sources.

Every generator takes a seed plus size parameters in metres and returns a new mesh object (not linked to any
collection). The origin is at the base, Z is up, faces are flat shaded, and UVs are projected per face in the
face's own plane, so a texture pixel is always 1/16 m on every face (PX_PER_M). Materials use tiny generated
palette tiles with Closest filtering and backface culling, like Resonite's default materials.

    generate_assets("pine", variants=4, seed=0)   # -> collection "RB Assets/Pine" (excluded from the view layer)
"""
from __future__ import annotations

import math
import zlib

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from .terrain import _material

PX_PER_M = 16          # texture pixels per metre on every face
TILE_PX = 32           # generated tiles are 32 x 32 px, so they repeat every 2 m
TILE_M = TILE_PX / PX_PER_M

ROOT = "RB Assets"
KINDS = {  # id: (label, collection-friendly name)
    "pine": "Pine",
    "round_tree": "Round Tree",
    "bush": "Bush",
    "rock": "Rock",
    "grass_tuft": "Grass Tuft",
    "stump": "Stump",
}

# UV projection modes
_PLANE, _BLADE, _CENTRED = 0, 1, 2


# ------------------------------------------------------------------------------------------- textures
def _pixel_tile(name, palette, pattern):
    """Palette pixel tile, seeded from its name so it is the same in every session."""
    img = bpy.data.images.get(name)
    if img is not None:
        return img
    img = bpy.data.images.new(name, TILE_PX, TILE_PX, alpha=True)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    yy, xx = np.mgrid[0:TILE_PX, 0:TILE_PX]  # row 0 is the bottom (v = 0)
    idx = pattern(xx, yy, rng)
    pal = np.array(palette, np.float32)
    px = np.ones((TILE_PX, TILE_PX, 4), np.float32)
    px[..., :3] = pal[np.clip(idx, 0, len(pal) - 1)]
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def _blocks(rng, shape, cell, choices):
    """Random palette indices in cell x cell blocks (tileable when cell divides the tile)."""
    h, w = shape
    small = rng.choice(choices, size=(h // cell, w // cell))
    return np.kron(small, np.ones((cell, cell), int))


def _pat_bark(xx, yy, rng):
    col = rng.choice([1, 1, 2, 2, 3], size=TILE_PX)           # vertical streaks
    idx = col[xx] + (rng.random(xx.shape) < 0.15) * rng.choice([-1, 1], size=xx.shape)
    cracks = rng.choice(TILE_PX, size=5, replace=False)
    for c in cracks:  # dark vertical cracks of random length
        y0, ln = rng.integers(0, TILE_PX), rng.integers(4, 12)
        rows = (np.arange(ln) + y0) % TILE_PX
        idx[rows, c] = 0
    return np.clip(idx, 0, 3)


def _pat_leaves(xx, yy, rng):
    idx = _blocks(rng, xx.shape, 2, [1, 1, 2, 2, 2, 3])
    noise = rng.random(xx.shape)
    idx = np.where(noise < 0.12, 0, idx)                       # dark gaps
    idx = np.where(noise > 0.95, 4, idx)                       # sunlit specks
    return idx


def _pat_needles(xx, yy, rng):
    idx = rng.choice([1, 1, 2], size=xx.shape)
    for _ in range(40):  # short diagonal strokes, alternating direction
        x, y, d = rng.integers(0, TILE_PX), rng.integers(0, TILE_PX), rng.choice([-1, 1])
        c = rng.choice([0, 3, 3])
        for k in range(3):
            idx[(y - k) % TILE_PX, (x + d * k) % TILE_PX] = c
    return idx


def _pat_rock(xx, yy, rng):
    idx = _blocks(rng, xx.shape, 2, [2, 2, 2, 3, 3, 1])
    noise = rng.random(xx.shape)
    idx = np.where(noise < 0.05, 1, idx)
    idx = np.where(noise > 0.97, 4, idx)
    for _ in range(2):  # wandering cracks
        x, y = rng.integers(0, TILE_PX, size=2)
        for _ in range(rng.integers(6, 14)):
            idx[y % TILE_PX, x % TILE_PX] = 0
            x += rng.choice([-1, 0, 1])
            y += 1
    return idx


def _pat_grass(xx, yy, rng):
    # blades map v = height above ground: dark roots, mid body, light tips
    base = np.select([yy < 1, yy < 3, yy < 5], [0, 1, 2], 3)
    jitter = (rng.random(xx.shape) < 0.2) * rng.choice([-1, 1], size=xx.shape)
    return np.clip(base + jitter, 0, 4)


def _pat_wood(xx, yy, rng):
    # end grain: rings around the tile centre, bark-dark rim beyond ~7 px
    c = (TILE_PX - 1) / 2
    r = np.hypot(xx - c, yy - c) + rng.random(xx.shape) * 0.6
    ring = (np.floor(r / 1.5) % 2).astype(int)
    idx = np.where(r < 1.2, 1, 2 + ring)
    return np.where(r > 7.0, 0, idx)


_TILES = {
    "RB Bark": ([(0.13, 0.08, 0.05), (0.24, 0.15, 0.09), (0.31, 0.20, 0.12), (0.40, 0.27, 0.16)], _pat_bark),
    "RB Leaves": ([(0.06, 0.18, 0.05), (0.12, 0.33, 0.09), (0.19, 0.44, 0.12), (0.30, 0.55, 0.16),
                   (0.52, 0.70, 0.25)], _pat_leaves),
    "RB Needles": ([(0.03, 0.12, 0.08), (0.06, 0.22, 0.13), (0.09, 0.29, 0.17), (0.16, 0.40, 0.22)], _pat_needles),
    "RB Rock": ([(0.20, 0.20, 0.21), (0.31, 0.31, 0.32), (0.39, 0.38, 0.38), (0.45, 0.44, 0.42),
                 (0.55, 0.54, 0.51)], _pat_rock),
    "RB Grass": ([(0.08, 0.20, 0.05), (0.15, 0.36, 0.09), (0.24, 0.50, 0.13), (0.36, 0.62, 0.18),
                  (0.50, 0.72, 0.26)], _pat_grass),
    "RB Wood": ([(0.24, 0.15, 0.09), (0.40, 0.27, 0.14), (0.66, 0.50, 0.30), (0.46, 0.32, 0.17)], _pat_wood),
}


def material(name):
    """One of the asset materials (RB Bark, RB Leaves, RB Needles, RB Rock, RB Grass, RB Wood)."""
    palette, pattern = _TILES[name]
    mat = _material(name, _pixel_tile(name, palette, pattern))
    mat.use_backface_culling = True
    return mat


# ------------------------------------------------------------------------------------------- mesh building
class _Parts:
    """Vertex/face soup with a material slot and a UV mode per face, turned into one mesh object."""

    def __init__(self):
        self.verts, self.faces, self.mats, self.modes = [], [], [], []

    def add(self, verts, faces, mat=0, mode=_PLANE):
        base = len(self.verts)
        self.verts.extend(tuple(float(c) for c in v) for v in np.asarray(verts, float).reshape(-1, 3))
        for f in faces:
            self.faces.append(tuple(base + int(i) for i in f))
            self.mats.append(mat)
            self.modes.append(mode)

    def build(self, name, mat_names, uv_offset=(0.0, 0.0)):
        bm = bmesh.new()
        bv = [bm.verts.new(v) for v in self.verts]
        uvl = bm.loops.layers.uv.new("UVMap")
        z_axis = Vector((0, 0, 1))
        ou, ov = uv_offset
        for f, m, mode in zip(self.faces, self.mats, self.modes):
            face = bm.faces.new([bv[i] for i in f])
            face.material_index, face.smooth = m, False
            face.normal_update()
            n = face.normal
            u_ax = z_axis.cross(n)
            u_ax = Vector((1, 0, 0)) if u_ax.length < 0.15 else u_ax.normalized()
            v_ax = n.cross(u_ax).normalized()
            v_min = min(lp.vert.co.dot(v_ax) for lp in face.loops)
            for loop in face.loops:
                p = loop.vert.co
                if mode == _BLADE:      # v = distance from the (horizontal) root edge: tile rows run root -> tip
                    uv = (p.dot(u_ax) / TILE_M + ou, (p.dot(v_ax) - v_min) / TILE_M)
                elif mode == _CENTRED:  # top view centred on the origin (stump end grain)
                    uv = (p.x / TILE_M + 0.5, p.y / TILE_M + 0.5)
                else:
                    uv = (p.dot(u_ax) / TILE_M + ou, p.dot(v_ax) / TILE_M + ov)
                loop[uvl].uv = uv
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for mn in mat_names:
            me.materials.append(material(mn))
        return bpy.data.objects.new(name, me)


def _rng(kind, seed):
    return np.random.default_rng([zlib.crc32(kind.encode()), int(seed) & 0xFFFFFFFF])


def _ring(n, r, z, phase=0.0, rng=None, jr=0.0, jz=0.0, cx=0.0, cy=0.0):
    a = phase + np.arange(n) * (2 * math.pi / n)
    rr = np.full(n, float(r)) if np.isscalar(r) else np.asarray(r, float)
    zz = np.full(n, float(z)) if np.isscalar(z) else np.asarray(z, float)
    if rng is not None:
        rr = rr * (1 + rng.uniform(-jr, jr, n))
        zz = zz + rng.uniform(-jz, jz, n)
    return np.stack([cx + rr * np.cos(a), cy + rr * np.sin(a), zz], axis=1)


def _band(n, a0, b0):
    """Quads joining ring a (vertex offset a0) to the ring above it (b0), facing outwards."""
    return [(a0 + i, a0 + (i + 1) % n, b0 + (i + 1) % n, b0 + i) for i in range(n)]


def _fan(n, a0, apex):
    return [(a0 + i, a0 + (i + 1) % n, apex) for i in range(n)]


def _cap(n, a0, up):
    idx = [a0 + i for i in range(n)]
    return [tuple(idx if up else idx[::-1])]


def _blob(points):
    """Convex hull of points -> (verts, faces) with outward faces."""
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in np.asarray(points, float)]
    bmesh.ops.convex_hull(bm, input=vs)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _extract(bm)


def _ico(radius, scale, centre, rng, jitter):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    for v in bm.verts:
        d = Vector(rng.uniform(-jitter, jitter, 3))
        v.co = Vector(c * radius * s for c, s in zip(v.co + d, scale)) + Vector(centre)
    return _extract(bm)


def _extract(bm):
    bm.verts.index_update()
    verts = np.array([tuple(v.co) for v in bm.verts])
    faces = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    return verts, faces


def _sphere_points(n, rng, jitter=0.15):
    """n roughly even points on a unit sphere (Fibonacci) with random jitter."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i + rng.uniform(0, 2 * math.pi)
    p = np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], axis=1)
    return p + rng.uniform(-jitter, jitter, p.shape)


def _finish(parts, name, mats, rng):
    obj = parts.build(name, mats, uv_offset=tuple(rng.integers(0, TILE_PX, 2) / TILE_PX))
    obj["rb_asset"] = True
    return obj


def _trunk(parts, rng, n, r0, r1, h, mat=0, bend=0.0):
    """Tapered prism from z=0 to h in two segments with an optional bend; returns the top centre."""
    phase = rng.uniform(0, 2 * math.pi)
    lean = rng.uniform(-bend, bend, 2)
    rings = [_ring(n, r0, 0.0, phase),
             _ring(n, (r0 + r1) / 2, h * 0.5, phase, rng, 0.08, 0.0, *(lean * 0.5)),
             _ring(n, r1, h, phase, rng, 0.08, 0.0, *lean)]
    base = len(parts.verts)
    parts.add(np.concatenate(rings), _band(n, 0, n) + _band(n, n, 2 * n), mat)
    return np.array([lean[0], lean[1], h]), base


# ------------------------------------------------------------------------------------------- generators
def make_pine(seed=0, height=6.0, radius=None, tiers=4, name="Pine"):
    """Conifer: thin trunk and stacked tiers of needles with a drooping zigzag hem (~130 tris)."""
    rng = _rng("pine", seed)
    radius = radius or height * 0.3
    tiers = max(2, min(int(tiers), 5))
    p = _Parts()
    top, _ = _trunk(p, rng, 5, height * 0.045, height * 0.03, height * 0.32, 0, bend=height * 0.01)
    n = 8
    z0, span = height * 0.16, height * 0.84
    for k in range(tiers):
        t = k / tiers
        zb = z0 + span * t * 0.78
        h = span * (0.42 - 0.18 * t)
        if k == tiers - 1:
            h = height - zb
        r = radius * (1 - 0.72 * t) * rng.uniform(0.92, 1.08)
        phase = rng.uniform(0, 2 * math.pi)
        drop = h * 0.16
        hem = _ring(n, r * np.tile([1.0, 0.8], n // 2), zb - np.tile([drop, 0.0], n // 2), phase, rng, 0.08, drop * 0.3,
                    top[0] * 0.5, top[1] * 0.5)
        mid = _ring(n, r * 0.45, zb + h * 0.42, phase, rng, 0.1, h * 0.03, top[0] * 0.7, top[1] * 0.7)
        apex = [[top[0] + rng.uniform(-r, r) * 0.08, top[1] + rng.uniform(-r, r) * 0.08, zb + h]]
        under = [[top[0] * 0.5, top[1] * 0.5, zb + drop * 0.3]]
        # hem 0..7, mid 8..15, apex 16, underside centre 17
        faces = _band(n, 0, n) + _fan(n, n, 2 * n) + [(i_next, i, 2 * n + 1) for i, i_next in
                                                          ((i, (i + 1) % n) for i in range(n))]
        p.add(np.concatenate([hem, mid, apex, under]), faces, 1)
    return _finish(p, name, ["RB Bark", "RB Needles"], rng)


def make_round_tree(seed=0, height=4.5, radius=None, name="Round Tree"):
    """Broadleaf tree: bent trunk and two or three lumpy icosphere crowns (~250 tris)."""
    rng = _rng("round_tree", seed)
    radius = radius or height * 0.32
    p = _Parts()
    top, _ = _trunk(p, rng, 6, height * 0.06, height * 0.035, height * 0.6, 0, bend=height * 0.05)
    cz = height - radius * 0.95
    p.add(*_ico(radius, (1, 1, 0.85), (top[0], top[1], cz), rng, 0.12), 1)
    for k in range(int(rng.integers(1, 3))):
        a = rng.uniform(0, 2 * math.pi)
        rs = radius * rng.uniform(0.5, 0.65)
        off = radius * 0.7
        c = (top[0] + off * math.cos(a), top[1] + off * math.sin(a), cz - radius * rng.uniform(0.1, 0.35))
        p.add(*_ico(rs, (1, 1, 0.85), c, rng, 0.14), 1)
    return _finish(p, name, ["RB Bark", "RB Leaves"], rng)


def make_bush(seed=0, size=1.2, height=None, name="Bush"):
    """Low shrub: two or three faceted hull blobs sitting on the ground (~90 tris)."""
    rng = _rng("bush", seed)
    height = height or size * 0.65
    p = _Parts()
    nb = int(rng.integers(2, 4))
    for k in range(nb):
        a = rng.uniform(0, 2 * math.pi)
        d = 0.0 if k == 0 else size * rng.uniform(0.22, 0.32)
        r = size * (0.5 if k == 0 else rng.uniform(0.3, 0.4))
        hz = height * (1.0 if k == 0 else rng.uniform(0.6, 0.8))
        pts = _sphere_points(16, rng, 0.12) * [r, r, hz * 0.55]
        pts += [d * math.cos(a), d * math.sin(a), hz * 0.45]
        pts[:, 2] = np.maximum(pts[:, 2], 0.0)
        p.add(*_blob(pts), 0)
    return _finish(p, name, ["RB Leaves"], rng)


def make_rock(seed=0, size=1.0, height=None, name="Rock"):
    """Boulder: jittered convex hull with a flat base (~30 tris)."""
    rng = _rng("rock", seed)
    height = height or size * rng.uniform(0.45, 0.7)
    pts = _sphere_points(18, rng, 0.25)
    pts[:, 2] = np.abs(pts[:, 2])                                # upper hemisphere...
    pts *= [size * 0.5 * rng.uniform(0.8, 1.0), size * 0.5 * rng.uniform(0.6, 0.9), height]
    base = _ring(7, size * 0.42, 0.0, rng.uniform(0, 6.3), rng, 0.2, 0.0)  # ...on a flat footprint
    base[:, 1] *= 0.8
    pts = np.concatenate([pts, base])
    p = _Parts()
    p.add(*_blob(pts), 0)
    return _finish(p, name, ["RB Rock"], rng)


def make_grass_tuft(seed=0, height=0.4, spread=0.15, blades=7, name="Grass Tuft"):
    """Clump of double-sided blades leaning outwards (2 tris per blade, <= 24 tris)."""
    rng = _rng("grass_tuft", seed)
    blades = max(3, min(int(blades), 12))
    p = _Parts()
    for k in range(blades):
        a = (k + rng.uniform(-0.3, 0.3)) * 2 * math.pi / blades
        d = spread * rng.uniform(0.0, 0.6)
        bx, by = d * math.cos(a), d * math.sin(a)
        h = height * rng.uniform(0.6, 1.0)
        lean = spread * rng.uniform(0.5, 1.3)
        w = height * 0.13
        side = a + math.pi / 2
        sx, sy = w * math.cos(side), w * math.sin(side)
        tip = (bx + lean * math.cos(a), by + lean * math.sin(a), h)
        tri = [(bx - sx, by - sy, 0.0), (bx + sx, by + sy, 0.0), tip]
        p.add(tri + tri, [(0, 1, 2), (4, 3, 5)], 0, _BLADE)  # front and back faces, separate verts
    return _finish(p, name, ["RB Grass"], rng)


def make_stump(seed=0, radius=0.3, height=0.45, name="Stump"):
    """Cut tree stump: flared roots, bark sides, jagged ringed top (~40 tris)."""
    rng = _rng("stump", seed)
    n = 8
    phase = rng.uniform(0, 2 * math.pi)
    flare = _ring(n, radius * np.tile([1.45, 1.15], n // 2), 0.0, phase, rng, 0.1)
    low = _ring(n, radius, height * 0.22, phase, rng, 0.06, height * 0.04)
    top = _ring(n, radius * 0.95, height, phase, rng, 0.04, height * 0.08)
    p = _Parts()
    p.add(np.concatenate([flare, low, top]), _band(n, 0, n) + _band(n, n, 2 * n), 0)
    p.add(top, _cap(n, 0, up=True), 1, _CENTRED)
    return _finish(p, name, ["RB Bark", "RB Wood"], rng)


GENERATORS = {
    "pine": make_pine,
    "round_tree": make_round_tree,
    "bush": make_bush,
    "rock": make_rock,
    "grass_tuft": make_grass_tuft,
    "stump": make_stump,
}

# size parameters drawn per variant: name -> (low, high)
_SIZES = {
    "pine": {"height": (4.5, 8.0)},
    "round_tree": {"height": (3.5, 5.5)},
    "bush": {"size": (0.8, 1.6)},
    "rock": {"size": (0.6, 1.8)},
    "grass_tuft": {"height": (0.3, 0.5)},
    "stump": {"radius": (0.22, 0.38), "height": (0.3, 0.6)},
}


# ------------------------------------------------------------------------------------------- collections
def asset_collection(kind):
    """The (possibly empty) collection "RB Assets/<Kind>" under "RB Assets", excluded from every view layer."""
    scene = bpy.context.scene
    root = bpy.data.collections.get(ROOT)
    if root is None:
        root = bpy.data.collections.new(ROOT)
    if root.name not in scene.collection.children:
        scene.collection.children.link(root)
    name = f"{ROOT}/{KINDS[kind]}"
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if col.name not in root.children:
        root.children.link(col)
    for vl in scene.view_layers:
        lc = vl.layer_collection.children.get(root.name)
        if lc is not None:
            lc.exclude = True
    root.hide_render = True
    return col


def generate_assets(kind, variants=4, seed=0):
    """(Re)build `variants` seeded variants of `kind` into "RB Assets/<Kind>" and return that collection.
    Old objects in that collection are removed first. Same kind, variants and seed -> same meshes."""
    if kind not in GENERATORS:
        raise ValueError(f"unknown asset kind {kind!r}; one of {', '.join(GENERATORS)}")
    col = asset_collection(kind)
    for obj in list(col.objects):
        me = obj.data
        bpy.data.objects.remove(obj)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
    rng = _rng("sizes/" + kind, seed)
    for i in range(int(variants)):
        sizes = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in _SIZES[kind].items()}
        vseed = int(rng.integers(0, 2**31))
        obj = GENERATORS[kind](vseed, name=f"{KINDS[kind]} {i + 1}", **sizes)
        col.objects.link(obj)
    return col


# ------------------------------------------------------------------------------------------- operator
class RESOBUILD_OT_add_assets(bpy.types.Operator):
    """Generate seeded low-poly pixel assets into "RB Assets/<Kind>" collections, ready as scatter sources"""
    bl_idname = "resobuild.add_assets"
    bl_label = "Add Procedural Assets"
    bl_options = {"REGISTER", "UNDO"}

    kind: bpy.props.EnumProperty(
        name="Kind",
        items=[("all", "All", "Every asset kind")] + [(k, v, "") for k, v in KINDS.items()],
        default="all")
    variants: bpy.props.IntProperty(name="Variants", default=4, min=1, max=32)
    seed: bpy.props.IntProperty(name="Seed", default=0)

    def execute(self, context):
        kinds = list(KINDS) if self.kind == "all" else [self.kind]
        for k in kinds:
            generate_assets(k, self.variants, self.seed)
        self.report({"INFO"}, f"Generated {self.variants} variant(s) of {', '.join(KINDS[k] for k in kinds)}")
        return {"FINISHED"}


classes = (RESOBUILD_OT_add_assets,)
