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
from dataclasses import dataclass, field

import bpy
import numpy as np
from mathutils import Matrix

# basis change Blender -> Resonite
C = Matrix(((-1, 0, 0), (0, 0, 1), (0, -1, 0))).to_4x4()
C_INV = C.transposed()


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


def mesh_arrays(obj, depsgraph) -> MeshArrays | None:
    """Evaluated mesh (modifiers applied) in object space. Vertices are split wherever the corner normal,
    UV or colour differs, so flat shading and UV seams come out as in Blender."""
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

        # Geometry Nodes UVs (a stored FLOAT2 corner attribute) show up as a UV map without being active
        uv_layer = me.uv_layers.active or (me.uv_layers[0] if len(me.uv_layers) else None)
        has_uv = uv_layer is not None
        if has_uv:
            uv = np.empty(nl * 2, np.float32)
            uv_layer.data.foreach_get("uv", uv)
            cols.append(uv.reshape(-1, 2))

        ca = me.color_attributes.active_color
        has_col = ca is not None
        if has_col:
            n = nl if ca.domain == "CORNER" else nv
            c = np.empty(n * 4, np.float32)
            ca.data.foreach_get("color_srgb", c)
            c = c.reshape(-1, 4)
            cols.append(c if ca.domain == "CORNER" else c[loop_vert])

        corners = np.concatenate(cols, axis=1)
        tri_loops = np.empty(ntri * 3, np.int32)
        me.loop_triangles.foreach_get("loops", tri_loops)
        tri_mat = np.empty(ntri, np.int32)
        me.loop_triangles.foreach_get("material_index", tri_mat)
        materials = list(me.materials)
    finally:
        eval_obj.to_mesh_clear()

    used = np.unique(tri_loops)
    uniq, inverse = np.unique(corners[used], axis=0, return_inverse=True)
    loop_to_vtx = np.full(nl, -1, np.int32)
    loop_to_vtx[used] = inverse.reshape(-1)
    tris = loop_to_vtx[tri_loops].reshape(-1, 3)[:, [0, 2, 1]]  # reversed winding (mirror)

    k = 6
    uvs = None
    if has_uv:
        uvs, k = uniq[:, 6:8], 8
    return MeshArrays(pos=to_reso_points(uniq[:, 0:3]), nor=to_reso_points(uniq[:, 3:6]), uv=uvs,
                      col=uniq[:, k:k + 4] if has_col else None, tris=tris, tri_mat=tri_mat,
                      materials=materials)


def pack(a: MeshArrays) -> MeshData:
    """importMeshRawData header + payload. Payload order (ImportMeshRawData.ComputeBufferOffsets): positions,
    normals, [tangents], [colours as 4 floats], UV channels, [bone weights], submesh indices, [blendshapes]."""
    parts = [a.pos.astype("<f4").tobytes(), a.nor.astype("<f4").tobytes()]
    if a.col is not None:
        parts.append(a.col.astype("<f4").tobytes())
    if a.uv is not None:
        parts.append(a.uv.astype("<f4").tobytes())
    submeshes, mat_idx = [], []
    for m in np.unique(a.tri_mat):
        t = a.tris[a.tri_mat == m]
        parts.append(t.astype("<i4").tobytes())
        submeshes.append({"$type": "triangles", "triangleCount": int(len(t))})
        mat_idx.append(int(m))
    payload = b"".join(parts)
    header = {"vertexCount": int(len(a.pos)), "hasNormals": True, "hasTangents": False,
              "hasColors": a.col is not None, "boneWeightCount": 0,
              "uvChannelDimensions": [2] if a.uv is not None else [],
              "submeshes": submeshes, "blendshapes": [], "bones": []}
    digest = hashlib.sha256(repr(header).encode() + payload).hexdigest()
    return MeshData(header, payload, mat_idx, digest, len(a.pos), int(len(a.tris)), a.materials)


def split(a: MeshArrays, size: float) -> dict[str, MeshArrays]:
    """Chunks of size x size metres on Resonite's ground plane (X/Z), by triangle centre. Keys "i_j"."""
    centre = a.pos[a.tris].mean(axis=1)
    ci = np.floor(centre[:, 0] / size).astype(np.int64)
    cj = np.floor(centre[:, 2] / size).astype(np.int64)
    out = {}
    for i, j in sorted(set(zip(ci.tolist(), cj.tolist()))):
        sel = (ci == i) & (cj == j)
        tris = a.tris[sel]
        verts, remap = np.unique(tris.reshape(-1), return_inverse=True)
        out[f"{i}_{j}"] = MeshArrays(
            pos=a.pos[verts], nor=a.nor[verts], uv=None if a.uv is None else a.uv[verts],
            col=None if a.col is None else a.col[verts], tris=remap.reshape(-1, 3).astype(np.int32),
            tri_mat=a.tri_mat[sel], materials=a.materials)
    return out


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


def material_info(mat) -> MaterialInfo:
    info = MaterialInfo(name=mat.name if mat else "Default")
    if mat is None:
        info.key = "default"
        return info
    rgba = tuple(mat.diffuse_color)
    color_socket = None
    if mat.use_nodes and mat.node_tree:
        out = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        surf = out.inputs["Surface"].links[0].from_node if out and out.inputs["Surface"].links else None
        if surf is not None:
            if surf.type == "BSDF_PRINCIPLED":
                color_socket = surf.inputs["Base Color"]
            elif surf.type in ("EMISSION", "BACKGROUND"):
                color_socket = surf.inputs["Color"]
                info.unlit = True
            if color_socket is not None and not color_socket.is_linked:
                rgba = tuple(color_socket.default_value)
            if color_socket is not None:
                tex = _upstream_image(color_socket)
                if tex:
                    info.image = tex.image
                    info.point_filter = tex.interpolation == "Closest"
                    if color_socket.is_linked:
                        rgba = (1.0, 1.0, 1.0, 1.0)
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
    rgba8 = (np.clip(px, 0, 1) * 255 + 0.5).astype(np.uint8).reshape(h, w, 4)[::-1]
    data = _png_bytes(w, h, np.ascontiguousarray(rgba8))
    folder = os.path.join(tempfile.gettempdir(), "resobuild")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, hashlib.sha256(data).hexdigest()[:16] + ".png")
    if not os.path.exists(out):
        with open(out, "wb") as fh:
            fh.write(data)
    return out
