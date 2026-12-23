"""Blender data -> Resonite data: meshes as importMeshRawData buffers, transforms, materials, textures.

Axes: Blender is right-handed Z-up (the model faces -Y). Resonite is left-handed Y-up like Unity (+Z forward).
A point (x, y, z) becomes (-x, z, -y). That's a mirror, so every triangle's winding is reversed to keep
front faces in front. Blender UVs already have V=0 at the bottom, like Unity/Resonite, so they pass through
unchanged. (Checked in-world with an asymmetric test texture and single-sided faces.)
"""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field

import bpy
import numpy as np
from mathutils import Matrix

# basis change Blender -> Resonite
C = Matrix(((-1, 0, 0), (0, 0, 1), (0, -1, 0))).to_4x4()
C_INV = C.transposed()

LIGHTMAP_UV = "RB Lightmap"  # UV map of baked light (lightbake.py), sent as the second UV channel
LIGHT_COLORS = "RB Light"    # colour attribute of baked vertex light (vertexlight.py), never sent as the user's colours
_INST, _ITEM, _XFORM = "rb_lod_inst", "rb_lod_item", "rb_lod_xform"  # merged scatter's instances (proplod)


def setting(idblock, name: str, default):
    """Add-on property when the add-on is registered, else a plain custom property (headless scripts)."""
    if idblock is None:
        return default
    if name in type(idblock).bl_rna.properties:
        return getattr(idblock, name)
    return idblock.get(name, default)


def to_reso_points(a: np.ndarray) -> np.ndarray:
    """(n,3) Blender vectors -> Resonite vectors."""
    return np.stack((-a[:, 0], a[:, 2], -a[:, 1]), axis=1)


def transform(matrix: Matrix):
    """Blender 4x4 (object space -> parent space) -> Resonite position, rotation (x,y,z,w), scale."""
    m = C @ matrix @ C_INV
    loc, rot, sca = m.decompose()
    return (loc.x, loc.y, loc.z), (rot.x, rot.y, rot.z, rot.w), (sca.x, sca.y, sca.z)


def to_reso_matrix(matrix: Matrix) -> Matrix:
    return C @ matrix @ C_INV


def from_reso_matrix(matrix: Matrix) -> Matrix:
    return C_INV @ matrix @ C


# ------------------------------------------------------------------------------------------- meshes
@dataclass
class MeshData:
    header: dict
    payload: bytes
    material_indices: list[int]  # Blender material slot index of each submesh
    digest: str
    vertex_count: int = 0
    triangle_count: int = 0
    materials: list = field(default_factory=list)  # the evaluated mesh's materials (by slot index)


@dataclass
class MeshArrays:
    """Mesh in Resonite space: per-vertex arrays plus triangles (Resonite winding) and their material slots."""
    pos: np.ndarray
    nor: np.ndarray
    uv: np.ndarray | None
    col: np.ndarray | None
    tris: np.ndarray      # (n,3) int32
    tri_mat: np.ndarray   # (n,) int32
    materials: list = field(default_factory=list)  # evaluated mesh materials by slot index (realized instances
    #                                                bring their own, e.g. merged scatter)
    shapes: list = field(default_factory=list)     # blendshapes: (name, (n,3) position deltas), one frame each
    uv2: np.ndarray | None = None                  # second UV channel: the lightmap (only with uv)
    # merged scatter (proplod): per vertex, the Resonite-space origin of the instance it belongs to (split() keeps
    # each instance whole in its origin's chunk); and (ids, items, (k,4,4) Blender matrices) of the instances
    anchor: np.ndarray | None = None
    instances: tuple | None = None


# ------------------------------------------------------------------------------------------- shape keys
# While shape keys are being measured, ResoBuild itself changes their values; change tracking and auto-sync
# ignore the depsgraph updates that causes. Light baking (lightbake.py) sets it too, for its temporary objects.
measuring_shapes = False


def shape_keys(obj):
    """The object's shape keys that become Resonite blendshapes (all but the reference key), or [] when it has
    none. Absolute (non-relative) shape keys can't be expressed as blendshapes and are baked instead."""
    if obj.type != "MESH" or obj.data.shape_keys is None:
        return []
    key = obj.data.shape_keys
    if not key.use_relative or len(key.key_blocks) < 2:
        return []
    return [kb for kb in key.key_blocks if kb != key.reference_key]


def shape_weights(obj) -> list[float] | None:
    """Current blendshape weights (a muted key weighs 0), or None when the object has no blendshapes."""
    keys = shape_keys(obj)
    if not keys:
        return None
    return [0.0 if kb.mute else float(kb.value) for kb in keys]


def _corner_positions(obj, depsgraph):
    """Per-corner positions and corner -> vertex indices of the evaluated mesh (a topology fingerprint)."""
    eval_obj = obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    try:
        nv, nl = len(me.vertices), len(me.loops)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get("co", co)
        loop_vert = np.empty(nl, np.int32)
        me.loops.foreach_get("vertex_index", loop_vert)
        return co.reshape(-1, 3)[loop_vert], loop_vert
    finally:
        eval_obj.to_mesh_clear()


@contextmanager
def _keys_at_zero(obj, keys):
    """Every shape key at 0 (unmuted, so each can be measured), restored afterwards. ResoBuild's own depsgraph
    updates meanwhile are ignored by change tracking and auto-sync."""
    global measuring_shapes
    saved = [(kb, kb.value, kb.mute) for kb in keys]
    show_only = obj.show_only_shape_key
    measuring_shapes = True
    try:
        obj.show_only_shape_key = False
        for kb in keys:
            kb.value, kb.mute = 0.0, False
        yield
    finally:
        for kb, value, mute in saved:
            kb.value, kb.mute = value, mute
        obj.show_only_shape_key = show_only
        bpy.context.evaluated_depsgraph_get()  # consume the restore while updates are still ignored
        measuring_shapes = False


def _shape_deltas(obj, keys):
    """Per-corner position deltas of each key at value 1 (the others at 0), measured on the evaluated mesh, so
    through the modifiers. None when a modifier changes the topology with a shape: then they can't be
    blendshapes. Call with every key at 0; leaves them at 0."""
    base, topo = _corner_positions(obj, bpy.context.evaluated_depsgraph_get())
    deltas = []
    for kb in keys:
        kb.value = 1.0
        pos, t = _corner_positions(obj, bpy.context.evaluated_depsgraph_get())
        kb.value = 0.0
        if len(t) != len(topo) or not np.array_equal(t, topo):
            return None
        deltas.append(pos - base)
    return deltas


def base_uv_layer(me):
    """The UV map textures use: the active one, but never the lightmap. Geometry Nodes UVs (a stored FLOAT2 corner
    attribute) show up as a UV map without being active."""
    active = me.uv_layers.active
    if active is not None and active.name != LIGHTMAP_UV:
        return active
    return next((u for u in me.uv_layers if u.name != LIGHTMAP_UV), None)


def mesh_arrays(obj, depsgraph, blendshapes: bool = False, lightmap: bool = False,
                light_slots=None) -> MeshArrays | None:
    """Evaluated mesh (modifiers applied) in object space. Vertices are split wherever the corner normal,
    UV or colour differs, so flat shading and UV seams come out as in Blender.

    With ``blendshapes``, an object with shape keys comes out as its mesh with every key at 0 (positions,
    normals and all) plus one blendshape per key: its offset at value 1. Resonite then applies the weights.
    Otherwise, or when a modifier changes the topology with a shape, shape keys are baked in at their current
    values.

    With ``lightmap``, the lightmap UV map comes along as the second UV channel.

    With ``light_slots`` (material slot indices), faces of those slots get the baked vertex light (LIGHT_COLORS,
    linear) as their colours; the others keep the user's colours (white without them)."""
    keys = shape_keys(obj) if blendshapes else []
    if keys:
        with _keys_at_zero(obj, keys):
            deltas = _shape_deltas(obj, keys)
            if deltas is not None:
                return _mesh_arrays(obj, bpy.context.evaluated_depsgraph_get(), [kb.name for kb in keys], deltas,
                                    lightmap, light_slots)
        depsgraph = bpy.context.evaluated_depsgraph_get()
    return _mesh_arrays(obj, depsgraph, [], [], lightmap, light_slots)


def _colours(me, ca, nl, loop_vert, prop):
    """(corners, 4) colours of a colour attribute."""
    c = np.empty((nl if ca.domain == "CORNER" else len(me.vertices)) * 4, np.float32)
    ca.data.foreach_get(prop, c)
    c = c.reshape(-1, 4)
    return c if ca.domain == "CORNER" else c[loop_vert]


def _mesh_arrays(obj, depsgraph, names, deltas, lightmap=False, light_slots=None):
    eval_obj = obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    try:
        me.calc_loop_triangles()
        ntri = len(me.loop_triangles)
        if ntri == 0:
            return None
        nv, nl = len(me.vertices), len(me.loops)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get("co", co)
        loop_vert = np.empty(nl, np.int32)
        me.loops.foreach_get("vertex_index", loop_vert)
        cols = [co.reshape(-1, 3)[loop_vert]]

        nrm = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get("vector", nrm)
        cols.append(nrm.reshape(-1, 3))

        light_layer = me.uv_layers.get(LIGHTMAP_UV) if lightmap else None
        uv_layer = base_uv_layer(me)
        has_uv2 = light_layer is not None
        has_uv = uv_layer is not None or has_uv2  # the lightmap is always the second channel
        for layer in [uv_layer] * has_uv + [light_layer] * has_uv2:
            uv = np.zeros(nl * 2, np.float32)
            if layer is not None:
                layer.data.foreach_get("uv", uv)
            cols.append(uv.reshape(-1, 2))

        ca = me.color_attributes.active_color
        if ca is not None and ca.name == LIGHT_COLORS:
            ca = None
        light = me.color_attributes.get(LIGHT_COLORS) if light_slots is not None else None
        has_col = ca is not None or light is not None
        if has_col:
            c = _colours(me, ca, nl, loop_vert, "color_srgb") if ca is not None else np.ones((nl, 4), np.float32)
            if light is not None:  # the light wins on faces that show it
                mi = np.empty(len(me.polygons), np.int32)
                me.polygons.foreach_get("material_index", mi)
                start = np.empty(len(me.polygons), np.int32)
                me.polygons.foreach_get("loop_start", start)
                corner_mat = np.repeat(mi, np.diff(np.r_[start, nl]))
                # past the slots: no material, which shows it too
                on = np.isin(corner_mat, list(light_slots)) | (corner_mat >= len(me.materials))
                c[on, :3] = _colours(me, light, nl, loop_vert, "color")[on, :3]
                c[on, 3] = 1.0
            cols.append(c)

        inst_ids = instances = None
        attrs = me.attributes
        if all(n in attrs and attrs[n].domain == "POINT" for n in (_INST, _ITEM, _XFORM)):  # merged scatter
            ids = np.empty(nv, np.int32)
            attrs[_INST].data.foreach_get("value", ids)
            items = np.empty(nv, np.int32)
            attrs[_ITEM].data.foreach_get("value", items)
            xf = np.empty(nv * 16, np.float32)
            attrs[_XFORM].data.foreach_get("value", xf)
            uniq_ids, first = np.unique(ids, return_index=True)
            instances = (uniq_ids, items[first], xf.reshape(-1, 4, 4)[first].transpose(0, 2, 1))  # column-major
            inst_ids = ids[loop_vert]
            cols.append(inst_ids[:, None].astype(np.float32))  # no vertex shared between instances

        shapes = names if deltas and len(deltas[0]) == nl else []
        if shapes:
            cols.extend(deltas)  # in the vertex key: corners equal in the basis but apart in a shape stay apart
        corners = np.concatenate(cols, axis=1)
        if shapes:
            # measuring re-evaluates the modifiers, which isn't bit-exact (e.g. Bevel's UVs vary in the last
            # bit): snap to a 2^-20 grid so the same mesh always gets the same digest and isn't re-imported
            corners = (np.round(corners.astype(np.float64) * 1048576.0) / 1048576.0).astype(np.float32)
        tri_loops = np.empty(ntri * 3, np.int32)
        me.loop_triangles.foreach_get("loops", tri_loops)
        tri_mat = np.empty(ntri, np.int32)
        me.loop_triangles.foreach_get("material_index", tri_mat)
        # evaluated meshes list evaluated (copy-on-write) materials; the originals are what IDs and settings live on
        materials = [m.original if m is not None else None for m in me.materials]
    finally:
        eval_obj.to_mesh_clear()

    used = np.unique(tri_loops)
    uniq, inverse = unique_rows(corners[used])
    loop_to_vtx = np.full(nl, -1, np.int32)
    loop_to_vtx[used] = inverse.reshape(-1)
    tris = loop_to_vtx[tri_loops].reshape(-1, 3)[:, [0, 2, 1]]  # reversed winding (mirror)

    k = 6
    uvs = uv2 = None
    if has_uv:
        uvs, k = uniq[:, 6:8], 8
    if has_uv2:
        uv2, k = uniq[:, 8:10], 10
    col = uniq[:, k:k + 4] if has_col else None
    k += 4 if has_col else 0
    anchor = None
    if instances is not None:
        origins = to_reso_points(instances[2][:, :3, 3])
        anchor = origins[np.searchsorted(instances[0], uniq[:, k].astype(np.int32))].astype(np.float32)
        k += 1
    deltas = [(name, to_reso_points(uniq[:, k + 3 * i:k + 3 * i + 3])) for i, name in enumerate(shapes)]
    return MeshArrays(pos=to_reso_points(uniq[:, 0:3]), nor=to_reso_points(uniq[:, 3:6]), uv=uvs,
                      col=col, tris=tris, tri_mat=tri_mat, materials=materials, shapes=deltas, uv2=uv2,
                      anchor=anchor, instances=instances)


def pack(a: MeshArrays) -> MeshData:
    """importMeshRawData header + payload. Payload order (ImportMeshRawData.ComputeBufferOffsets): positions,
    normals, [tangents], [colours as 4 floats], UV channels, [bone weights], submesh indices, [blendshape frame
    position deltas]."""
    parts = [a.pos.astype("<f4").tobytes(), a.nor.astype("<f4").tobytes()]
    if a.col is not None:
        parts.append(a.col.astype("<f4").tobytes())
    if a.uv is not None:
        parts.append(a.uv.astype("<f4").tobytes())
    if a.uv2 is not None:
        parts.append(a.uv2.astype("<f4").tobytes())
    submeshes, mat_idx = [], []
    # submesh order: material slots ascending, after any negative codes (blended terrains' splat submeshes,
    # -1 first, then -2, -3, ...)
    for m in sorted(np.unique(a.tri_mat).tolist(), key=lambda m: (m >= 0, abs(m))):
        t = a.tris[a.tri_mat == m]
        parts.append(t.astype("<i4").tobytes())
        submeshes.append({"$type": "triangles", "triangleCount": int(len(t))})
        mat_idx.append(int(m))
    for _, d in a.shapes:
        parts.append(d.astype("<f4").tobytes())
    payload = b"".join(parts)
    header = {"vertexCount": int(len(a.pos)), "hasNormals": True, "hasTangents": False,
              "hasColors": a.col is not None, "boneWeightCount": 0,
              "uvChannelDimensions": [2] * ((a.uv is not None) + (a.uv2 is not None)),
              "submeshes": submeshes,
              "blendshapes": [{"name": name, "hasNormalDeltas": False, "hasTangentDeltas": False,
                               "frames": [{"position": 1.0}]} for name, _ in a.shapes],
              "bones": []}  # key order is part of the digest: keep it
    digest = hashlib.sha256(repr(header).encode() + payload).hexdigest()
    return MeshData(header, payload, mat_idx, digest, len(a.pos), int(len(a.tris)), a.materials)


def unique_rows(a: np.ndarray, counts: bool = False):
    """np.unique(a, axis=0, return_inverse=True) but much faster: rows are compared as raw bytes in one 1-D
    sort. (Row order differs from axis=0, which nothing here relies on.)"""
    a = np.ascontiguousarray(a)
    if a.dtype.kind == "f":
        a = a + a.dtype.type(0)  # -0.0 -> +0.0, so equal values have equal bytes
    v = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).reshape(-1)
    res = np.unique(v, return_inverse=True, return_counts=counts)
    uniq = res[0].view(a.dtype).reshape(-1, a.shape[1])
    return (uniq, res[1].reshape(-1)) + ((res[2],) if counts else ())


def chunk_index(a: MeshArrays, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Per triangle: the (i, j) of the chunk split() puts it in: by its centre, or for merged scatter by its
    instance's origin (an instance stays whole, so its LOD levels can swap it out in one piece)."""
    centre = a.anchor[a.tris[:, 0]] if a.anchor is not None else a.pos[a.tris].mean(axis=1)
    return np.floor(centre[:, 0] / size).astype(np.int64), np.floor(centre[:, 2] / size).astype(np.int64)


def split(a: MeshArrays, size: float) -> dict[str, MeshArrays]:
    """Chunks of size x size metres on Resonite's ground plane (X/Z), by triangle centre. Keys "i_j"."""
    ci, cj = chunk_index(a, size)
    out = {}
    order = np.lexsort((cj, ci))  # group triangles by chunk with one sort (not one full scan per chunk)
    ci_s, cj_s = ci[order], cj[order]
    starts = np.flatnonzero(np.r_[True, (ci_s[1:] != ci_s[:-1]) | (cj_s[1:] != cj_s[:-1])])
    ends = np.r_[starts[1:], len(order)]
    for s0, s1 in zip(starts, ends):
        i, j = int(ci_s[s0]), int(cj_s[s0])
        sel = np.sort(order[s0:s1])  # keep the original triangle order inside the chunk
        tris = a.tris[sel]
        verts, remap = np.unique(tris.reshape(-1), return_inverse=True)
        out[f"{i}_{j}"] = MeshArrays(
            pos=a.pos[verts], nor=a.nor[verts], uv=None if a.uv is None else a.uv[verts],
            col=None if a.col is None else a.col[verts], tris=remap.reshape(-1, 3).astype(np.int32),
            tri_mat=a.tri_mat[sel], materials=a.materials, uv2=None if a.uv2 is None else a.uv2[verts])
    return out


def open_border(a: MeshArrays) -> np.ndarray:
    """Per vertex: True if it lies on an open edge (an edge of one triangle only). Positions are welded first,
    so corners split by normal/UV/colour (flat shading) count as one vertex."""
    _, pid = unique_rows(a.pos)
    e = pid[a.tris]
    e = np.concatenate([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]])
    e = np.sort(e[e[:, 0] != e[:, 1]], axis=1)
    if not len(e):
        return np.zeros(len(a.pos), bool)
    edges, _, counts = unique_rows(e, counts=True)
    return np.isin(pid, edges[counts == 1].reshape(-1))


def faces_up(a: MeshArrays) -> bool:
    """True if every non-degenerate triangle faces up (Resonite Y): the mesh is a heightfield seen from above."""
    p = a.pos[a.tris].astype(np.float64)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return bool(len(n)) and bool(np.all(n[:, 1] > -1e-12))


def decimate(a: MeshArrays, q: float, keep_border: bool = False, plan: bool = False) -> MeshArrays:
    """Coarser version for distant LODs: vertex clustering on a q-metre world-aligned grid, flat shaded.

    With keep_border, vertices on the mesh's open border keep their exact positions (each its own cluster).
    chunk_lods runs it on each chunk: a coarse chunk then has exactly the border of its full-resolution chunk,
    so neighbouring chunks meet without cracks whatever LOD level each one shows. With plan, cells are columns
    (X/Z only): on a heightfield, 3-D cells split a column at height-band edges (terrace steps, slopes) into
    clusters whose averaged points fold triangles over, upside down and so invisible from above.
    Triangles that collapse are dropped; surviving ones keep their material and their corners' UVs/colours."""
    cid = np.floor(a.pos / q).astype(np.int64)
    if plan:
        cid[:, 1] = 0
    if keep_border:
        fixed = open_border(a)
        if fixed.any():
            _, pid = unique_rows(a.pos[fixed])
            cid = np.concatenate([np.zeros((len(cid), 1), np.int64), cid], axis=1)
            cid[fixed] = 0
            cid[fixed, 0], cid[fixed, 1] = 1, pid  # a cluster per border position
    _, cluster, counts = unique_rows(cid, counts=True)
    cluster = cluster.reshape(-1)
    rep = np.zeros((len(counts), 3), np.float64)
    np.add.at(rep, cluster, a.pos)
    rep /= counts[:, None]
    ct = cluster[a.tris]
    keep = (ct[:, 0] != ct[:, 1]) & (ct[:, 1] != ct[:, 2]) & (ct[:, 0] != ct[:, 2])
    tris_old, ct = a.tris[keep], ct[keep]
    p = rep[ct]                                           # (n, 3 corners, 3)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])    # front face normal (Resonite winding, like Unity)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9
    p, n, tris_old = p[ok], n[ok] / ln[ok, None], tris_old[ok]
    tri_mat = a.tri_mat[keep][ok]
    corners = [p.reshape(-1, 3), np.repeat(n, 3, axis=0)]
    if a.uv is not None:
        corners.append(a.uv[tris_old].reshape(-1, 2))
    if a.uv2 is not None:
        corners.append(a.uv2[tris_old].reshape(-1, 2))
    if a.col is not None:
        corners.append(a.col[tris_old].reshape(-1, 4))
    flat = np.concatenate(corners, axis=1).astype(np.float32)
    if len(flat) == 0:
        return MeshArrays(pos=np.zeros((0, 3), np.float32), nor=np.zeros((0, 3), np.float32), uv=None, col=None,
                          tris=np.zeros((0, 3), np.int32), tri_mat=np.zeros(0, np.int32), materials=a.materials)
    uniq, inv = unique_rows(flat)
    k = 6
    uv = uv2 = col = None
    if a.uv is not None:
        uv, k = uniq[:, 6:8], 8
    if a.uv2 is not None:
        uv2, k = uniq[:, 8:10], 10
    if a.col is not None:
        col = uniq[:, k:k + 4]
    return MeshArrays(pos=uniq[:, 0:3], nor=uniq[:, 3:6], uv=uv, col=col,
                      tris=inv.reshape(-1, 3).astype(np.int32), tri_mat=tri_mat, materials=a.materials, uv2=uv2)


def lod_grid(chunk: float, level: int) -> float:
    """Cluster size of LOD level 1, 2: chunk/8, then chunk/4."""
    return chunk / (8 / (2 ** (level - 1)))


def chunk_lods(a: MeshArrays, chunk: float, levels: int) -> tuple[dict, list[dict]]:
    """The chunks of a mesh and their coarser LOD levels: ({key: piece}, [{key: LOD n piece}, ...]).

    Each LOD chunk is decimated from its own full-resolution chunk with that chunk's border kept vertex for
    vertex, so any mix of levels between neighbours is watertight (Resonite picks each chunk's level on its own
    screen size). Clustering per chunk also keeps clusters from spanning two chunks. Heightfield chunks
    (terrain) cluster in columns, so the coarse surface doesn't fold over."""
    pieces = split(a, chunk)
    lods = []
    up = {k: faces_up(v) for k, v in pieces.items()} if levels else {}
    for n in range(1, levels + 1):
        q = lod_grid(chunk, n)
        level = {k: decimate(v, q, keep_border=True, plan=up[k]) for k, v in pieces.items()}
        lods.append({k: v for k, v in level.items() if len(v.tris)})
    return pieces, lods


def mesh_from_object(obj, depsgraph) -> MeshData | None:
    a = mesh_arrays(obj, depsgraph)
    return pack(a) if a is not None else None


# ------------------------------------------------------------------------------------------- materials
@dataclass
class MaterialInfo:
    name: str
    color: tuple = (1.0, 1.0, 1.0, 1.0)  # sRGB
    image: object | None = None          # bpy Image or None
    point_filter: bool = True
    unlit: bool = False
    alpha_clip: bool = False
    alpha_blend: bool = False             # transparent (BlendMode Alpha); color[3] is the opacity
    key: str = ""


def _linear_to_srgb(c: float) -> float:
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _upstream_image(socket):
    """First Image Texture node feeding a socket (looks through simple mixing nodes)."""
    seen = set()
    stack = [lnk.from_node for lnk in socket.links]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.type == "TEX_IMAGE" and node.image:
            return node
        for inp in node.inputs:
            stack.extend(lnk.from_node for lnk in inp.links)
    return None


def slot_material(slot):
    """A material slot's material as sync sees it: a ResoBuild blend preview material (object-linked, viewport
    only) stands for the layer material it previews."""
    m = slot.material
    src = m.get("rb_preview_of") if m is not None else None
    return src if isinstance(src, bpy.types.Material) else m


def _color_socket(mat):
    """(input socket the material's colour comes from, whether its shader is unlit); (None, False) without one."""
    if mat is None or not mat.use_nodes or not mat.node_tree:
        return None, False
    out = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    surf = out.inputs["Surface"].links[0].from_node if out and out.inputs["Surface"].links else None
    if surf is not None and surf.type == "BSDF_PRINCIPLED":
        return surf.inputs["Base Color"], False
    if surf is not None and surf.type in ("EMISSION", "BACKGROUND"):
        return surf.inputs["Color"], True
    return None, False


def texture_node(mat):
    """The Image Texture node whose image sync sends for this material, or None."""
    socket, _ = _color_socket(mat)
    return _upstream_image(socket) if socket is not None else None


def material_info(mat) -> MaterialInfo:
    info = MaterialInfo(name=mat.name if mat else "Default")
    if mat is None:
        info.key = "default"
        return info
    rgba = tuple(mat.diffuse_color)
    color_socket, info.unlit = _color_socket(mat)
    if color_socket is not None:
        if not color_socket.is_linked:
            rgba = tuple(color_socket.default_value)
        tex = _upstream_image(color_socket)
        if tex:
            info.image = tex.image
            info.point_filter = tex.interpolation == "Closest"
            rgba = (1.0, 1.0, 1.0, 1.0)
        surf = color_socket.node
        alpha_in = surf.inputs.get("Alpha") if surf.type == "BSDF_PRINCIPLED" else None
        if alpha_in is not None and not alpha_in.is_linked:
            rgba = rgba[:3] + (float(alpha_in.default_value),)
    info.unlit = info.unlit or bool(setting(mat, "reso_unlit", False))
    info.alpha_clip = bool(setting(mat, "reso_cutout", False))
    info.alpha_blend = bool(setting(mat, "reso_alpha", False))
    info.color = tuple(_linear_to_srgb(c) for c in rgba[:3]) + (rgba[3],)
    info.key = mat.name
    return info


# ------------------------------------------------------------------------------------------- textures
def _png_bytes(width: int, height: int, rgba8: np.ndarray) -> bytes:
    """Minimal PNG writer (RGBA8, no filtering), rows top to bottom."""
    raw = b"".join(b"\x00" + rgba8[y].tobytes() for y in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def image_file(img) -> str:
    """A PNG/JPG path Resonite can import for this image: the source file if it is on disk and unchanged,
    otherwise the pixels written to a temp PNG (stored values, no colour management)."""
    path = bpy.path.abspath(img.filepath) if img.filepath else ""
    if (img.source == "FILE" and path and os.path.isfile(path) and not img.is_dirty and not img.packed_file
            and os.path.splitext(path)[1].lower() in (".png", ".jpg", ".jpeg")):
        return os.path.normpath(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return png_file((np.clip(px, 0, 1) * 255 + 0.5).astype(np.uint8).reshape(h, w, 4))


def png_file(rgba8: np.ndarray) -> str:
    """(h, w, 4) uint8 pixels, row 0 at the bottom (V = 0, like Blender images), written to a temp PNG named by
    its content hash; returns the path."""
    h, w = rgba8.shape[:2]
    data = _png_bytes(w, h, np.ascontiguousarray(rgba8[::-1]))
    folder = os.path.join(tempfile.gettempdir(), "resobuild")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, hashlib.sha256(data).hexdigest()[:16] + ".png")
    if not os.path.exists(out):
        with open(out, "wb") as fh:
            fh.write(data)
    opaque_files[out] = bool(rgba8[..., 3].min(initial=255) == 255)
    return out


# PNGs written by png_file: whether every pixel is opaque. Resonite compresses those as BC1 (half a byte per pixel)
# whether or not the file has an alpha channel, so diagnostics need the pixels, not the header
opaque_files: dict[str, bool] = {}


def changed_copy(path: str, note: str) -> str:
    """A copy of a PNG or JPEG file that shows the same pixels but has other bytes: `note` in a private ancillary chunk
    (PNG) or a comment (JPEG). Resonite then sees a new asset, not one it failed to convert before."""
    with open(path, "rb") as fh:
        data = fh.read()
    text = note.encode()
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        body = b"rbRt" + text  # ancillary, private, safe to copy
        extra = struct.pack(">I", len(text)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        data, ext = data[:33] + extra + data[33:], ".png"  # right after IHDR (8 + 25 bytes)
    elif data[:2] == b"\xff\xd8":
        data, ext = data[:2] + b"\xff\xfe" + struct.pack(">H", len(text) + 2) + text + data[2:], ".jpg"
    else:
        raise ValueError(f"not a PNG or JPEG file: {path}")
    folder = os.path.join(tempfile.gettempdir(), "resobuild")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, hashlib.sha256(data).hexdigest()[:16] + ext)
    with open(out, "wb") as fh:
        fh.write(data)
    return out
