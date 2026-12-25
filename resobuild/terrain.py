"""Pixel-style low-poly terrain: a sculptable grid plus a Geometry Nodes modifier ("ResoBuild Terrain").

Modifier stack, all parameters live in the modifier panel:
  sculpted base grid -> + noise height -> terrace snap -> flat shading
  -> UVs projected per face (top faces from above, steep faces from the side) at Tile Size metres per texture,
     so pixels stay the same size on slopes and cliffs
  -> material index 0 (ground) / 1 (cliff) by slope
The object gets a chunk size, so ResoBuild splits it into chunks when it syncs.
"""
from __future__ import annotations

import math
import zlib

import bpy
import numpy as np

GROUP = "ResoBuild Terrain"


def _sock(ng, name, kind, default=None, lo=None, hi=None, subtype=None, out=False):
    s = ng.interface.new_socket(name, in_out="OUTPUT" if out else "INPUT", socket_type=kind)
    if subtype:
        s.subtype = subtype
    if default is not None:
        s.default_value = default
    if lo is not None:
        s.min_value = lo
    if hi is not None:
        s.max_value = hi
    return s


def node_group():
    """The terrain node group (rebuilt if it exists, so add-on updates reach old files). Rebuilding gives the
    inputs new identifiers, so every modifier using the group gets its input values back by socket name."""
    ng = bpy.data.node_groups.get(GROUP)
    saved = []
    if ng is None:
        ng = bpy.data.node_groups.new(GROUP, "GeometryNodeTree")
    else:
        names = {it.identifier: it.name for it in ng.interface.items_tree
                 if getattr(it, "in_out", "") == "INPUT" and it.socket_type != "NodeSocketGeometry"}
        for o in bpy.data.objects:
            for m in o.modifiers:
                if m.type == "NODES" and m.node_group == ng:
                    saved.append((m, {names[k]: m[k] for k in names if k in m.keys()}))
        ng.nodes.clear()
        ng.interface.clear()
    _sock(ng, "Geometry", "NodeSocketGeometry")
    _sock(ng, "Geometry", "NodeSocketGeometry", out=True)
    _sock(ng, "Height", "NodeSocketFloat", 20.0, 0.0, 1000.0)
    _sock(ng, "Noise Scale", "NodeSocketFloat", 0.02, 0.0, 10.0)
    _sock(ng, "Detail", "NodeSocketFloat", 2.0, 0.0, 15.0)
    _sock(ng, "Seed", "NodeSocketFloat", 0.0)
    _sock(ng, "Terrace Step", "NodeSocketFloat", 2.0, 0.0, 100.0)
    _sock(ng, "Tile Size", "NodeSocketFloat", 1.0, 0.01, 100.0)
    _sock(ng, "Cliff Angle", "NodeSocketFloat", math.radians(50), 0.0, math.pi / 2, subtype="ANGLE")

    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    gi.location, go.location = (-1400, 0), (1400, 0)

    def math_node(op, a=None, b=None, x=0, y=0):
        n = N.new("ShaderNodeMath")
        n.operation, n.location = op, (x, y)
        for idx, v in ((0, a), (1, b)):
            if isinstance(v, (int, float)):
                n.inputs[idx].default_value = v
            elif v is not None:
                L.new(v, n.inputs[idx])
        return n.outputs[0]

    # ---- noise height
    pos = N.new("GeometryNodeInputPosition")
    pos.location = (-1200, 300)
    scaled = N.new("ShaderNodeVectorMath")
    scaled.operation, scaled.location = "SCALE", (-1000, 300)
    L.new(pos.outputs[0], scaled.inputs[0])
    L.new(gi.outputs["Noise Scale"], scaled.inputs["Scale"])
    noise = N.new("ShaderNodeTexNoise")
    noise.noise_dimensions, noise.location = "4D", (-800, 300)
    L.new(scaled.outputs[0], noise.inputs["Vector"])
    L.new(gi.outputs["Seed"], noise.inputs["W"])
    L.new(gi.outputs["Detail"], noise.inputs["Detail"])
    noise.inputs["Scale"].default_value = 1.0
    h = math_node("MULTIPLY", math_node("SUBTRACT", noise.outputs["Fac"], 0.5, -600, 300), gi.outputs["Height"],
                  -450, 300)
    h = math_node("MULTIPLY", h, 2.0, -300, 300)  # noise Fac spans roughly 0.25..0.75
    # heights from the terrain layer stack (resobuild.stack), stored on the base grid; 0 when absent
    stack_h = N.new("GeometryNodeInputNamedAttribute")
    stack_h.data_type, stack_h.location = "FLOAT", (-450, 450)
    stack_h.inputs["Name"].default_value = "rb_height"
    h = math_node("ADD", h, stack_h.outputs["Attribute"], -225, 400)
    offset = N.new("ShaderNodeCombineXYZ")
    offset.location = (-150, 300)
    L.new(h, offset.inputs["Z"])
    setpos1 = N.new("GeometryNodeSetPosition")
    setpos1.location = (0, 0)
    L.new(gi.outputs["Geometry"], setpos1.inputs["Geometry"])
    L.new(offset.outputs[0], setpos1.inputs["Offset"])

    # ---- terrace: z -> round(z / step) * step, only when step > 0
    pos2 = N.new("GeometryNodeInputPosition")
    pos2.location = (0, -300)
    sep = N.new("ShaderNodeSeparateXYZ")
    sep.location = (150, -300)
    L.new(pos2.outputs[0], sep.inputs[0])
    step = gi.outputs["Terrace Step"]
    snapped = math_node("SNAP", math_node("ADD", sep.outputs["Z"], math_node("MULTIPLY", step, 0.5, 300, -450),
                                          450, -350), step, 600, -350)
    use = N.new("FunctionNodeCompare")
    use.data_type, use.operation, use.location = "FLOAT", "GREATER_THAN", (450, -550)
    L.new(step, use.inputs[0])
    use.inputs[1].default_value = 1e-4
    zsw = N.new("GeometryNodeSwitch")
    zsw.input_type, zsw.location = "FLOAT", (750, -400)
    L.new(use.outputs[0], zsw.inputs["Switch"])
    L.new(sep.outputs["Z"], zsw.inputs["False"])
    L.new(snapped, zsw.inputs["True"])
    comb = N.new("ShaderNodeCombineXYZ")
    comb.location = (900, -350)
    L.new(sep.outputs["X"], comb.inputs["X"])
    L.new(sep.outputs["Y"], comb.inputs["Y"])
    L.new(zsw.outputs[0], comb.inputs["Z"])
    setpos2 = N.new("GeometryNodeSetPosition")
    setpos2.location = (300, 0)
    L.new(setpos1.outputs[0], setpos2.inputs["Geometry"])
    L.new(comb.outputs[0], setpos2.inputs["Position"])

    # ---- flat shading
    flat = N.new("GeometryNodeSetShadeSmooth")
    flat.location = (500, 0)
    L.new(setpos2.outputs[0], flat.inputs["Geometry"])
    flat.inputs["Shade Smooth"].default_value = False

    # ---- face normal, slope test
    nrm = N.new("GeometryNodeInputNormal")
    nrm.location = (300, 500)
    face_n = N.new("GeometryNodeFieldOnDomain")
    face_n.domain, face_n.data_type, face_n.location = "FACE", "FLOAT_VECTOR", (450, 500)
    L.new(nrm.outputs[0], face_n.inputs[0])
    nsep = N.new("ShaderNodeSeparateXYZ")
    nsep.location = (600, 500)
    L.new(face_n.outputs[0], nsep.inputs[0])
    top = N.new("FunctionNodeCompare")
    top.data_type, top.operation, top.location = "FLOAT", "GREATER_EQUAL", (800, 600)
    L.new(nsep.outputs["Z"], top.inputs[0])
    L.new(math_node("COSINE", gi.outputs["Cliff Angle"], None, 650, 700), top.inputs[1])
    xside = N.new("FunctionNodeCompare")
    xside.data_type, xside.operation, xside.location = "FLOAT", "GREATER_THAN", (800, 400)
    L.new(math_node("ABSOLUTE", nsep.outputs["X"], None, 700, 420), xside.inputs[0])
    L.new(math_node("ABSOLUTE", nsep.outputs["Y"], None, 700, 380), xside.inputs[1])

    # ---- UV per face: top (x, y), side facing X (y, z), side facing Y (x, z); / tile size
    pos3 = N.new("GeometryNodeInputPosition")
    pos3.location = (600, 900)
    psep = N.new("ShaderNodeSeparateXYZ")
    psep.location = (750, 900)
    L.new(pos3.outputs[0], psep.inputs[0])

    def vec(a, b, x, y):
        c = N.new("ShaderNodeCombineXYZ")
        c.location = (x, y)
        L.new(psep.outputs[a], c.inputs["X"])
        L.new(psep.outputs[b], c.inputs["Y"])
        return c.outputs[0]

    def vswitch(cond, false, true, x, y):
        sw = N.new("GeometryNodeSwitch")
        sw.input_type, sw.location = "VECTOR", (x, y)
        L.new(cond, sw.inputs["Switch"])
        L.new(false, sw.inputs["False"])
        L.new(true, sw.inputs["True"])
        return sw.outputs[0]

    side = vswitch(xside.outputs[0], vec("X", "Z", 900, 1000), vec("Y", "Z", 900, 1100), 1050, 1000)
    uvw = vswitch(top.outputs[0], side, vec("X", "Y", 900, 900), 1200, 900)
    uvs = N.new("ShaderNodeVectorMath")
    uvs.operation, uvs.location = "SCALE", (1350, 900)
    L.new(uvw, uvs.inputs[0])
    L.new(math_node("DIVIDE", 1.0, gi.outputs["Tile Size"], 1200, 800), uvs.inputs["Scale"])
    store = N.new("GeometryNodeStoreNamedAttribute")
    store.data_type, store.domain, store.location = "FLOAT2", "CORNER", (750, 0)
    store.inputs["Name"].default_value = "UVMap"
    L.new(flat.outputs[0], store.inputs["Geometry"])
    L.new(uvs.outputs[0], store.inputs["Value"])

    # ---- material: 0 ground, 1 cliff
    mat = N.new("GeometryNodeSetMaterialIndex")
    mat.location = (1000, 0)
    L.new(store.outputs[0], mat.inputs["Geometry"])
    L.new(math_node("SUBTRACT", 1.0, top.outputs[0], 950, 200), mat.inputs["Material Index"])
    L.new(mat.outputs[0], go.inputs[0])
    for m, values in saved:
        for it in ng.interface.items_tree:
            if getattr(it, "in_out", "") == "INPUT" and it.name in values:
                m[it.identifier] = values[it.name]
    return ng


def object_group(obj, mod_name):
    """The node group for an object's per-object modifier (`<mod_name>: <object>`), never one another object
    uses: the modifier's own group if nobody else has it (renamed to follow the object), else an unused group of
    that name, else a new one. (Looking it up by name alone let a renamed terrain's group be taken over by the
    next object given its old name, and duplicates share their original's.)"""
    name = f"{mod_name}: {obj.name}"
    mod = obj.modifiers.get(mod_name)
    ng = mod.node_group if mod is not None else None
    if ng is not None and ng.users - int(ng.use_fake_user) <= 1:
        if ng.name != name and bpy.data.node_groups.get(name) is None:
            ng.name = name
        return ng
    ng = bpy.data.node_groups.get(name)
    if ng is not None and ng.users - int(ng.use_fake_user) > 0:
        ng = None
    return ng or bpy.data.node_groups.new(name, "GeometryNodeTree")


# ------------------------------------------------------------------------------------------- textures
def _tile_image(name, size, palette, pattern):
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.new(name, size, size, alpha=True)
    rng = np.random.default_rng(zlib.crc32(name.encode()))  # stable across sessions (hash() is salted)
    yy, xx = np.mgrid[0:size, 0:size]
    idx = pattern(xx, yy, rng)
    pal = np.array(palette, np.float32)
    px = np.ones((size, size, 4), np.float32)
    px[..., :3] = pal[np.clip(idx, 0, len(pal) - 1)]
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def _grass(xx, yy, rng):
    return rng.choice([0, 0, 0, 1, 1, 2], size=xx.shape)


def _cliff(xx, yy, rng):
    row = yy // 4
    brick = ((xx + (row % 2) * 4) % 8 == 0) | (yy % 4 == 0)
    return np.where(brick, 0, rng.choice([1, 1, 2], size=xx.shape))


def _material(name, img):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 1.0
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image, tex.interpolation, tex.location = img, "Closest", (-300, 300)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def placeholder_materials(px: int):
    """Ground and cliff materials with tiny generated pixel tiles (replace them with painted ones)."""
    grass = _tile_image(f"terrain_grass_{px}", px,
                        [(0.13, 0.32, 0.09), (0.18, 0.42, 0.12), (0.26, 0.52, 0.16)], _grass)
    cliff = _tile_image(f"terrain_cliff_{px}", px,
                        [(0.16, 0.14, 0.13), (0.38, 0.34, 0.30), (0.46, 0.42, 0.37)], _cliff)
    return _material("Terrain Ground", grass), _material("Terrain Cliff", cliff)


# ------------------------------------------------------------------------------------------- object
SHAPES = [("SQUARE", "Square", "A rectangular grid"),
          ("ROUND", "Round", "A disc with a smooth rim (an oval when width and depth differ)")]


def grid_points(width, depth, cell, round_=False):
    """The base grid around (0, 0): (n, 2) points and (m, 4) quads, one per cell.

    round_: a disc (an ellipse when width and depth differ). It keeps the cells whose centre is inside and moves the
    vertices on their outline onto the curve; everything inside stays on the regular grid. Its cell counts are even,
    so the rim touches all four sides of its bounds and the bounds stay a whole number of cells."""
    if round_:
        nx, ny = (2 * max(1, round(s / cell / 2)) for s in (width, depth))
    else:
        nx, ny = (max(1, round(s / cell)) for s in (width, depth))
    gx, gy = np.meshgrid((np.arange(nx + 1) - nx / 2) * cell, (np.arange(ny + 1) - ny / 2) * cell)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny))
    a = (j * (nx + 1) + i).ravel()
    faces = np.stack([a, a + 1, a + nx + 2, a + nx + 1], axis=1)
    if not round_:
        return pts, faces
    radii = np.array([nx, ny]) * cell / 2
    centres = pts[faces].mean(axis=1) / radii
    faces = faces[(centres ** 2).sum(axis=1) < 1.0]
    uses = np.bincount(faces.ravel(), minlength=len(pts))
    rim = (uses > 0) & (uses < 4)  # inside the disc every vertex has 4 cells
    unit = pts[rim] / radii
    pts[rim] = unit / np.linalg.norm(unit, axis=1, keepdims=True) * radii
    index = np.cumsum(uses > 0) - 1
    return pts[uses > 0], index[faces]


def quad_mesh(name, co, faces):
    """A mesh from (n, 3) points and (m, 4) quads."""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co))
    me.vertices.foreach_set("co", np.asarray(co, np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", (np.arange(len(faces)) * 4).astype(np.int32))
    me.update()
    me.validate()
    return me


def grid_mesh(name, size, cell, round_=False, depth=None):
    """A flat grid of size x depth metres (depth: default size) around the origin."""
    pts, faces = grid_points(size, depth or size, cell, round_)
    return quad_mesh(name, np.column_stack([pts, np.zeros(len(pts))]), faces)


def add_terrain(context, size=64.0, cell=1.0, chunk=16.0, px=16, height=20.0, terrace=2.0, seed=0.0, tile=1.0,
                round_=False):
    me = grid_mesh("Terrain", size, cell, round_)
    obj = bpy.data.objects.new("Terrain", me)
    (context.collection or context.scene.collection).objects.link(obj)
    ground, cliff = placeholder_materials(px)
    me.materials.append(ground)
    me.materials.append(cliff)
    mod = obj.modifiers.new(GROUP, "NODES")
    mod.node_group = node_group()
    for item in mod.node_group.interface.items_tree:
        if getattr(item, "in_out", "") == "INPUT" and item.socket_type != "NodeSocketGeometry":
            val = {"Height": height, "Terrace Step": terrace, "Seed": seed, "Tile Size": tile}.get(item.name)
            if val is not None:
                mod[item.identifier] = val
    _set(obj, "reso_round", round_)  # Resize Terrain and the water keep the shape
    _set(obj, "reso_chunk", chunk)
    _set(obj, "reso_lod", 2)  # coarser copies of each chunk for distance
    _set(obj, "reso_collider", "mesh")
    return obj


def _set(blk, name, value):
    if name in type(blk).bl_rna.properties:
        setattr(blk, name, value)
    else:
        blk[name] = value
