"""LODs of props: coarser meshes of a whole object, for objects that aren't chunked (props, scatter sources).

Terrain and other chunked objects get their LODs per chunk in convert.chunk_lods. A prop instead gets them from
its own settings:
  LOD Levels (`reso_lod`, 0-2) levels below the full mesh,
  Detail per Level (`reso_lod_ratio`): LOD1 keeps this share of the triangles, LOD2 its square,
  LOD1 Mesh / LOD2 Mesh (`reso_lod1`, `reso_lod2`): the user's own mesh for that level instead of a generated one,
  Cull Below (`reso_lod_cull`): hidden below this fraction of the screen height.
Generated levels are Blender's Decimate (Collapse) on a temporary copy of the evaluated mesh: unlike the terrain's
vertex clustering it keeps the silhouette, UVs and materials. The user's meshes are never changed. An object used as
someone's LOD mesh is neither synced on its own nor scattered.

Scatter layers use their sources' LODs: in Instances mode every instance has an LODGroup with its source's levels;
in Merged mode the layer's Geometry Nodes group stores every instance's item and transform (INST, ITEM, XFORM) on
the realized mesh, so sync can keep each instance whole in one chunk and build each chunk's LOD levels from the
sources' LOD meshes (merged_lods).
"""
from __future__ import annotations

import bpy
import numpy as np
from mathutils import Matrix

from . import convert

INST, ITEM, XFORM = "rb_lod_inst", "rb_lod_item", "rb_lod_xform"  # point attributes of merged scatter
MAX_LEVELS = 2
SCREEN = (0.15, 0.05)  # screen-height fractions where a prop's LOD0 -> LOD1 and LOD1 -> LOD2 switch

_cache: dict = {}  # (object name, full mesh digest, share kept) -> generated MeshArrays


# ------------------------------------------------------------------------------------------- settings
def levels(obj) -> int:
    """LOD levels of a prop (0 for chunked objects, whose LODs are per chunk, and for non-meshes)."""
    if obj is None or obj.type != "MESH" or float(convert.setting(obj, "reso_chunk", 0.0) or 0.0) > 0:
        return 0
    return max(0, min(MAX_LEVELS, int(convert.setting(obj, "reso_lod", 0) or 0)))


def ratio(obj) -> float:
    return float(convert.setting(obj, "reso_lod_ratio", 0.4) or 0.4)


def cull(obj) -> float:
    return float(convert.setting(obj, "reso_lod_cull", 0.0) or 0.0)


def own(obj, n: int):
    """The user's own mesh object for level n, or None."""
    o = getattr(obj, f"reso_lod{n}", None)
    return o if o is not None and o.type == "MESH" and o != obj else None


def settings_key(obj) -> list:
    """What a prop's LODs depend on besides geometry (the own meshes' geometry is tracked by change tracking)."""
    n = levels(obj)
    if not n:
        return [0, round(cull(obj), 6)]
    return [n, round(ratio(obj), 6), round(cull(obj), 6), [o.name if (o := own(obj, k)) else "" for k in (1, 2)]]


def lod_meshes() -> set:
    """Objects used as someone's LOD mesh: never synced or scattered on their own."""
    out = set()
    for o in bpy.data.objects:
        for k in (1, 2):
            m = getattr(o, f"reso_lod{k}", None)
            if m is not None and m != o:
                out.add(m)
    return out


def owners(lod_obj) -> list:
    """Objects that use `lod_obj` as one of their LOD meshes."""
    return [o for o in bpy.data.objects if any(getattr(o, f"reso_lod{k}", None) == lod_obj for k in (1, 2))]


# ------------------------------------------------------------------------------------------- meshes
def lod_arrays(obj, depsgraph, full: convert.MeshArrays | None) -> list:
    """[(MeshArrays, object whose material slots it uses)] for levels 1..levels(obj). `full`: the object's own
    mesh arrays (its digest keys the cache of generated levels)."""
    n = levels(obj)
    if not n or full is None:
        return []
    out = []
    key = convert.pack(full).digest if any(own(obj, k) is None for k in range(1, n + 1)) else None
    for k in range(1, n + 1):
        mine = own(obj, k)
        if mine is not None:
            a = convert.mesh_arrays(mine, depsgraph)
            out.append((a, mine) if a is not None else (full, obj))
            continue
        keep = ratio(obj) ** k
        ck = (obj.name, key, round(keep, 6))
        if ck not in _cache:
            _cache[ck] = _decimated(obj, depsgraph, keep) or full
        out.append((_cache[ck], obj))
    return out


def forget():
    _cache.clear()


def _decimated(obj, depsgraph, keep: float):
    """Collapse-decimated copy of the evaluated mesh, keeping `keep` of its faces. Its materials are the object's
    slots (also those linked to the object), so material indices mean the same as on the original."""
    me = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                         depsgraph=depsgraph)
    me.materials.clear()
    for s in obj.material_slots:
        me.materials.append(convert.slot_material(s))
    t = bpy.data.objects.new("RB LOD", me)
    was = convert.measuring_shapes
    convert.measuring_shapes = True  # change tracking, auto-sync and previews ignore the temporary object
    try:
        bpy.context.scene.collection.objects.link(t)
        mod = t.modifiers.new("RB Decimate", "DECIMATE")
        mod.decimate_type, mod.ratio = "COLLAPSE", max(0.0, min(1.0, keep))
        return convert.mesh_arrays(t, bpy.context.evaluated_depsgraph_get())
    finally:
        bpy.data.objects.remove(t)
        bpy.data.meshes.remove(me)
        bpy.context.view_layer.update()  # consume our changes while they are still ignored
        convert.measuring_shapes = was


def transformed(a: convert.MeshArrays, m: np.ndarray) -> tuple:
    """(pos, nor, tris) of `a` moved by the 4x4 Resonite-space matrix `m`. A mirroring matrix flips the winding."""
    pos = a.pos @ m[:3, :3].T + m[:3, 3]
    nor = a.nor @ np.linalg.inv(m[:3, :3])  # inverse transpose
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-12)
    tris = a.tris if np.linalg.det(m[:3, :3]) >= 0 else a.tris[:, [0, 2, 1]]
    return pos.astype(np.float32), nor.astype(np.float32), tris


def merge(parts: list, materials: list) -> convert.MeshArrays | None:
    """One MeshArrays from [(MeshArrays, 4x4 Resonite matrix)], with material indices into `materials` (extended
    with materials it doesn't hold yet)."""
    if not parts:
        return None
    has_uv = any(a.uv is not None for a, _ in parts)
    has_col = any(a.col is not None for a, _ in parts)
    pos, nor, uv, col, tris, tmat = [], [], [], [], [], []
    base = 0
    for a, m in parts:
        p, n, t = transformed(a, m)
        pos.append(p)
        nor.append(n)
        if has_uv:
            uv.append(a.uv if a.uv is not None else np.zeros((len(p), 2), np.float32))
        if has_col:
            col.append(a.col if a.col is not None else np.ones((len(p), 4), np.float32))
        remap = []
        for mat in a.materials or [None]:
            if mat not in materials:
                materials.append(mat)
            remap.append(materials.index(mat))
        remap = np.array(remap, np.int32)
        tris.append(t + base)
        tmat.append(remap[np.clip(a.tri_mat, 0, len(remap) - 1)])
        base += len(p)
    return convert.MeshArrays(pos=np.concatenate(pos), nor=np.concatenate(nor),
                              uv=np.concatenate(uv) if has_uv else None, col=np.concatenate(col) if has_col else None,
                              tris=np.concatenate(tris).astype(np.int32), tri_mat=np.concatenate(tmat).astype(np.int32),
                              materials=materials)


# ------------------------------------------------------------------------------------------- merged scatter
def item_objects(item) -> list:
    """[(mesh object, matrix in the item's space)] of a scatter item: an object itself, or a collection's mesh
    objects where Collection Info puts them (their world transforms less the collection's instance offset)."""
    if isinstance(item, bpy.types.Object):
        return [(item, Matrix.Identity(4))] if item.type == "MESH" else []
    off = Matrix.Translation(-item.instance_offset)
    return [(o, off @ o.matrix_world) for o in item.all_objects if o.type == "MESH"]


def max_levels(layer) -> int:
    """LOD levels of a scatter layer: the most any of its sources has."""
    from . import scatter
    s = layer.reso_scatter
    if s.collection is None:
        return 0
    return max((levels(o) for it in scatter.source_items(s.collection) for o, _ in item_objects(it)), default=0)


def merged_lods(a: convert.MeshArrays, chunk: float, layer, depsgraph) -> list:
    """LOD chunks of a merged scatter layer: [{chunk key: MeshArrays}] for levels 1..max_levels, each instance
    in the chunk of its origin (as split() puts it with `a.anchor`), with its objects' meshes for that level (their
    coarsest when they have fewer levels, the full mesh with none)."""
    from . import scatter
    n = max_levels(layer)
    if not n or a.instances is None or not len(a.instances):
        return []
    items = scatter.source_items(layer.reso_scatter.collection)
    meshes: dict = {}  # object name -> [full, LOD1, ...] (MeshArrays)

    def level(o, k):
        if o.name not in meshes:
            full = convert.mesh_arrays(o, depsgraph)
            meshes[o.name] = [full] + [x for x, _ in lod_arrays(o, depsgraph, full)]  # each with its materials
        lv = meshes[o.name]
        return lv[min(k, len(lv) - 1)]

    ids, item_no, mats = a.instances
    by_chunk: dict = {}
    for inst, it, m in zip(ids, item_no, mats):
        if not 0 <= it < len(items):
            continue
        origin = convert.to_reso_points(m[:3, 3][None, :])[0]
        key = f"{int(np.floor(origin[0] / chunk))}_{int(np.floor(origin[2] / chunk))}"
        by_chunk.setdefault(key, []).append((it, Matrix([list(r) for r in m])))
    out = []
    for k in range(1, n + 1):
        lvl = {}
        for key, insts in by_chunk.items():
            parts = []
            for it, m in insts:
                for o, rel in item_objects(items[it]):
                    arr = level(o, k)
                    if arr is not None and len(arr.tris):
                        parts.append((arr, np.array(convert.to_reso_matrix(m @ rel))))
            merged = merge(parts, list(a.materials))
            if merged is not None and len(merged.tris):
                lvl[key] = merged
        out.append(lvl)
    return out
