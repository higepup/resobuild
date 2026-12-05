"""Surface layers: rule-based materials for terrain faces, compiled into a Geometry Nodes modifier.

Each terrain object has an ordered list of layers. Layer 1 is the base material; every later layer paints over
the ones before it on faces that match all of its enabled rules:
  height range (metres, object space, face centre)
  slope range (face angle from horizontal)
  mask range (a point attribute such as rb_flow / rb_deposit / rb_wet / rb_curv written by the terrain
              generator, or any attribute name you like; missing attributes read as 0)
  breakup: noise that jitters the borders (height ±2 m, slope ±10°, mask ±0.2 at breakup 1)
Brushes are objects seen from straight above (in the terrain's object space): a layer's erase brushes switch its
rules off under them, and its paint brushes force it on under them, over every layer's rules (among overlapping
paint brushes the later layer wins). Paint on the base layer forces the base material. Beveled curves paint a band.
The rules run in Geometry Nodes, so materials follow sculpting live. Changing a layer rebuilds the node group.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)
from mathutils import Vector

from . import splat, terrain

MOD = "ResoBuild Surface"
MASKS = [("NONE", "None", "No mask rule"), ("rb_flow", "Flow", "Where water collects and runs"),
         ("rb_deposit", "Deposit", "Where erosion leaves sediment"), ("rb_wet", "Wetness", "Low, wet ground"),
         ("rb_curv", "Curvature", "Convex (+) / concave (-)"), ("CUSTOM", "Custom", "Any attribute name")]


def _changed(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object):
        rebuild(obj)


def _brush_poll(self, coll):
    """Refuse collections holding the terrain itself (Collection Info would make a dependency cycle)."""
    return not any(o == self.id_data for o in coll.all_objects)


class SurfaceLayer(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="Layer", update=_changed)
    enabled: BoolProperty(name="Enabled", default=True, update=_changed)
    material: PointerProperty(name="Material", type=bpy.types.Material, update=_changed)
    use_height: BoolProperty(name="Height", default=False, update=_changed)
    height_min: FloatProperty(name="Min", default=-1000.0, unit="LENGTH", update=_changed)
    height_max: FloatProperty(name="Max", default=1000.0, unit="LENGTH", update=_changed)
    use_slope: BoolProperty(name="Slope", default=False, update=_changed)
    slope_min: FloatProperty(name="Min", default=0.0, min=0.0, max=math.pi / 2, subtype="ANGLE", update=_changed)
    slope_max: FloatProperty(name="Max", default=math.pi / 2, min=0.0, max=math.pi / 2, subtype="ANGLE",
                             update=_changed)
    mask: EnumProperty(name="Mask", items=MASKS, default="NONE", update=_changed)
    mask_name: StringProperty(name="Attribute", default="", update=_changed)
    mask_min: FloatProperty(name="Min", default=0.5, update=_changed)
    mask_max: FloatProperty(name="Max", default=1e9, update=_changed)
    breakup: FloatProperty(name="Breakup", default=0.3, min=0.0, max=1.0, update=_changed,
                           description="Noise on the borders so they don't follow the grid")
    breakup_scale: FloatProperty(name="Breakup Scale", default=0.15, min=0.001, update=_changed,
                                 description="Noise frequency per metre")
    brushes: PointerProperty(name="Paint brushes", type=bpy.types.Collection, poll=_brush_poll, update=_changed,
                             description="Faces under any of these objects (seen from above) get this layer, "
                                         "whatever the rules of any layer say")
    erase_brushes: PointerProperty(name="Erase brushes", type=bpy.types.Collection, poll=_brush_poll,
                                   update=_changed, description="This layer's rules are off under these objects")


def _blend_changed(self, context):
    obj = self.id_data
    if not isinstance(obj, bpy.types.Object) or obj.name in _building:
        return
    obj.update_tag()  # change tracking and auto-sync see it; sync re-converts (the settings are in its fingerprint)
    if self.blend:
        splat.schedule(obj)
    else:
        splat.clear_preview(obj)


class SurfaceSettings(bpy.types.PropertyGroup):
    layers: CollectionProperty(type=SurfaceLayer)
    active: IntProperty(default=0)
    blend: BoolProperty(name="Blend Layers", default=False, update=_blend_changed,
                        description="Soft, height-blended borders between layers in Resonite (PBS_ColorSplatMetallic "
                                    "on top faces, up to 4 layers per chunk); steep faces keep their own material")
    blend_width: FloatProperty(name="Width", default=2.0, min=0.0, soft_max=16.0, unit="LENGTH",
                               update=_blend_changed, description="How far a border fades from one layer to the next")
    blend_sharpness: FloatProperty(name="Transition", default=0.05, min=0.001, max=1.0, update=_blend_changed,
                                   description="Height blend range: small gives ragged, pixel-crisp borders "
                                               "(texture brightness decides), large a smooth fade")


# ------------------------------------------------------------------------------------------- node group
def _attr_name(layer) -> str | None:
    if layer.mask == "NONE":
        return None
    return layer.mask_name if layer.mask == "CUSTOM" else layer.mask


def build_group(obj):
    """(Re)build this object's surface node group from its layer list."""
    ng = terrain.object_group(obj, MOD)
    ng.nodes.clear()
    ng.interface.clear()
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    gi.location, go.location = (-1600, 0), (1600, 0)

    def face(socket, data_type="FLOAT", x=0, y=0):
        n = N.new("GeometryNodeFieldOnDomain")
        n.domain, n.data_type, n.location = "FACE", data_type, (x, y)
        L.new(socket, n.inputs[0])
        return n.outputs[0]

    def math(op, a, b=None, x=0, y=0):
        n = N.new("ShaderNodeMath")
        n.operation, n.location = op, (x, y)
        for idx, v in ((0, a), (1, b)):
            if isinstance(v, (int, float)):
                n.inputs[idx].default_value = v
            elif v is not None:
                L.new(v, n.inputs[idx])
        return n.outputs[0]

    def compare(op, a, b, x, y):
        n = N.new("FunctionNodeCompare")
        n.data_type, n.operation, n.location = "FLOAT", op, (x, y)
        for idx, v in ((0, a), (1, b)):
            if isinstance(v, (int, float)):
                n.inputs[idx].default_value = v
            else:
                L.new(v, n.inputs[idx])
        return n.outputs[0]

    def both(a, b, x, y):
        if a is None:
            return b
        n = N.new("FunctionNodeBooleanMath")
        n.operation, n.location = "AND", (x, y)
        L.new(a, n.inputs[0])
        L.new(b, n.inputs[1])
        return n.outputs[0]

    def in_range(v, lo, hi, x, y):
        return both(compare("GREATER_EQUAL", v, lo, x, y), compare("LESS_EQUAL", v, hi, x, y - 40), x + 150, y)

    # shared face fields: centre height, slope
    pos = N.new("GeometryNodeInputPosition")
    pos.location = (-1400, 400)
    sep = N.new("ShaderNodeSeparateXYZ")
    sep.location = (-1100, 400)
    L.new(face(pos.outputs[0], "FLOAT_VECTOR", -1250, 400), sep.inputs[0])
    height = sep.outputs["Z"]
    nrm = N.new("GeometryNodeInputNormal")
    nrm.location = (-1400, 200)
    nsep = N.new("ShaderNodeSeparateXYZ")
    nsep.location = (-1100, 200)
    L.new(face(nrm.outputs[0], "FLOAT_VECTOR", -1250, 200), nsep.inputs[0])
    slope = math("ARCCOSINE", math("MINIMUM", nsep.outputs["Z"], 1.0, -950, 200), None, -800, 200)

    def brush_hit(coll, nz, breakup, x, y):
        """Face field: a ray straight down through the face centre hits an object of `coll` (terrain space).
        With breakup the ray's XY origin is jittered by up to breakup * 1.5 m so edges don't follow the grid."""
        ci = N.new("GeometryNodeCollectionInfo")
        ci.transform_space, ci.location = "RELATIVE", (x, y)
        ci.inputs["Collection"].default_value = coll
        ci.inputs["Separate Children"].default_value = False
        ci.inputs["Reset Children"].default_value = False
        ri = N.new("GeometryNodeRealizeInstances")
        ri.location = (x + 150, y)
        L.new(ci.outputs[0], ri.inputs[0])
        top = N.new("ShaderNodeCombineXYZ")
        top.location = (x + 150, y - 120)
        L.new(sep.outputs["X"], top.inputs["X"])
        L.new(sep.outputs["Y"], top.inputs["Y"])
        top.inputs["Z"].default_value = 1e5
        origin = top.outputs[0]
        if nz is not None:
            k = 2.0 * breakup * 1.5
            off = N.new("ShaderNodeVectorMath")
            off.operation, off.location = "MULTIPLY_ADD", (x + 300, y - 120)  # (colour - 0.5) * k, Z untouched
            L.new(face(nz.outputs["Color"], "FLOAT_VECTOR", x + 150, y - 240), off.inputs[0])
            off.inputs[1].default_value = (k, k, 0.0)
            off.inputs[2].default_value = (-0.5 * k, -0.5 * k, 0.0)
            add = N.new("ShaderNodeVectorMath")
            add.operation, add.location = "ADD", (x + 450, y - 120)
            L.new(origin, add.inputs[0])
            L.new(off.outputs[0], add.inputs[1])
            origin = add.outputs[0]
        rc = N.new("GeometryNodeRaycast")
        rc.location = (x + 600, y)
        L.new(ri.outputs[0], rc.inputs["Target Geometry"])
        L.new(origin, rc.inputs["Source Position"])
        rc.inputs["Ray Direction"].default_value = (0.0, 0.0, -1.0)
        rc.inputs["Ray Length"].default_value = 2e5
        return face(rc.outputs["Is Hit"], "BOOLEAN", x + 750, y)

    def pick(cond, index, i, x, y):
        sw = N.new("GeometryNodeSwitch")
        sw.input_type, sw.location = "INT", (x, y)
        L.new(cond, sw.inputs["Switch"])
        if index is None:
            sw.inputs["False"].default_value = 0
        else:
            L.new(index, sw.inputs["False"])
        sw.inputs["True"].default_value = i
        return sw.outputs[0]

    index = None  # int field; None = constant 0
    paints = []  # (layer index, brush hit field), applied after every layer's rules
    layers = [ly for ly in obj.reso_surface.layers if ly.enabled]
    for i, ly in enumerate(layers):
        y = -300 * i
        x = -600
        nz = noise_out = None
        if ly.breakup > 0 and (i > 0 or ly.brushes):
            sc = N.new("ShaderNodeVectorMath")
            sc.operation, sc.location = "SCALE", (x - 200, y)
            L.new(pos.outputs[0], sc.inputs[0])
            sc.inputs["Scale"].default_value = ly.breakup_scale
            nz = N.new("ShaderNodeTexNoise")
            nz.location = (x - 50, y)
            nz.noise_dimensions = "4D"  # before touching W: the socket only exists in 4D
            nz.inputs["W"].default_value = i * 7.31
            L.new(sc.outputs[0], nz.inputs["Vector"])
            noise_out = math("MULTIPLY", math("SUBTRACT", face(nz.outputs["Fac"], "FLOAT", x + 50, y), 0.5,
                                              x + 150, y), 2.0 * ly.breakup, x + 250, y)

        def jitter(v, amount, yy):
            """v + noise * amount (noise in -breakup..breakup)."""
            if noise_out is None:
                return v
            return math("ADD", v, math("MULTIPLY", noise_out, amount, x + 350, yy), x + 450, yy)

        if ly.brushes:
            paints.append((i, brush_hit(ly.brushes, nz, ly.breakup, x - 400, y - 240)))
        if i == 0:
            continue  # base layer: no rules
        cond = None
        if ly.use_height:
            cond = both(cond, in_range(jitter(height, 2.0, y), ly.height_min, ly.height_max, x + 600, y),
                        x + 900, y)
        if ly.use_slope:
            cond = both(cond, in_range(jitter(slope, math_radians(10), y - 80), ly.slope_min, ly.slope_max,
                                       x + 600, y - 80), x + 900, y - 80)
        attr = _attr_name(ly)
        if attr:
            na = N.new("GeometryNodeInputNamedAttribute")
            na.data_type, na.location = "FLOAT", (x, y - 160)
            na.inputs["Name"].default_value = attr
            mv = jitter(face(na.outputs["Attribute"], "FLOAT", x + 150, y - 160), 0.2, y - 160)
            cond = both(cond, in_range(mv, ly.mask_min, ly.mask_max, x + 600, y - 160), x + 900, y - 160)
        if cond is not None and ly.erase_brushes:
            n = N.new("FunctionNodeBooleanMath")
            n.operation, n.location = "NIMPLY", (x + 1000, y)  # rules and not erased
            L.new(cond, n.inputs[0])
            L.new(brush_hit(ly.erase_brushes, nz, ly.breakup, x + 100, y - 240), n.inputs[1])
            cond = n.outputs[0]
        if cond is None:
            continue  # no rules: only its paint brushes give it faces (layer 1 is the only unconditional one)
        index = pick(cond, index, i, x + 1100, y)
    for i, hit in paints:
        index = pick(hit, index, i, 1100, -300 * i)

    smi = N.new("GeometryNodeSetMaterialIndex")
    smi.location = (1300, 0)
    L.new(gi.outputs[0], smi.inputs["Geometry"])
    if index is None:
        smi.inputs["Material Index"].default_value = 0
    else:
        L.new(index, smi.inputs["Material Index"])
    L.new(smi.outputs[0], go.inputs[0])
    return ng


def math_radians(deg):
    return deg * math.pi / 180


_building = set()


def rebuild(obj):
    """Sync the mesh's material slots and the surface modifier with the layer list."""
    if obj.name in _building or obj.type != "MESH":
        return
    _building.add(obj.name)
    try:
        layers = [ly for ly in obj.reso_surface.layers if ly.enabled]
        mats = obj.data.materials
        want = [ly.material for ly in layers]
        if list(mats) != want:
            mats.clear()
            for m in want:
                mats.append(m)
        mod = obj.modifiers.get(MOD) or obj.modifiers.new(MOD, "NODES")
        mod.node_group = build_group(obj)
        # keep the surface modifier last, after the terrain shape
        idx = list(obj.modifiers).index(mod)
        if idx != len(obj.modifiers) - 1:
            with bpy.context.temp_override(object=obj):
                bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=len(obj.modifiers) - 1)
        obj.data.update()
        if obj.reso_surface.blend:
            splat.schedule(obj)  # material slots may have been reset; weights follow the new rules
    finally:
        _building.discard(obj.name)


# ------------------------------------------------------------------------------------------- defaults
def _speckle(weights):
    def pattern(xx, yy, rng):
        return rng.choice(weights, size=xx.shape)
    return pattern


def _rock(xx, yy, rng):
    blocks = rng.integers(0, 3, size=(xx.shape[0] // 4 + 1, xx.shape[1] // 4 + 1))
    base = blocks[yy // 4, xx // 4]
    edge = (yy % 4 == 3) & (rng.random(xx.shape) < 0.7)
    return np.where(edge, 0, np.clip(base + rng.choice([0, 0, 1], size=xx.shape), 1, 3))


PALETTES = {
    "Grass": ([(0.13, 0.32, 0.09), (0.18, 0.42, 0.12), (0.26, 0.52, 0.16)], _speckle([0, 0, 0, 1, 1, 2])),
    "Dirt": ([(0.24, 0.16, 0.09), (0.33, 0.23, 0.13), (0.42, 0.31, 0.18)], _speckle([0, 1, 1, 1, 2])),
    "Sand": ([(0.62, 0.53, 0.33), (0.72, 0.63, 0.41), (0.80, 0.72, 0.50)], _speckle([0, 1, 1, 2, 2, 2])),
    "Snow": ([(0.70, 0.76, 0.86), (0.85, 0.89, 0.95), (0.96, 0.97, 1.00)], _speckle([0, 1, 2, 2, 2, 2])),
    "Rock": ([(0.14, 0.13, 0.13), (0.30, 0.28, 0.27), (0.40, 0.38, 0.36), (0.50, 0.48, 0.45)], _rock),
}


def default_material(kind: str, px: int = 16):
    palette, pattern = PALETTES[kind]
    img = terrain._tile_image(f"terrain_{kind.lower()}_{px}", px, palette, pattern)
    return terrain._material(f"Terrain {kind}", img)


def add_default_layers(obj, px: int = 16, sea_level: float = -3.0, snow_line: float = 12.0):
    s = obj.reso_surface
    s.layers.clear()
    _building.add(obj.name)  # one rebuild at the end, not one per property
    try:
        def layer(kind, **kw):
            ly = s.layers.add()
            ly.name, ly.material = kind, default_material(kind, px)
            for k, v in kw.items():
                setattr(ly, k, v)
        layer("Grass")
        layer("Dirt", mask="rb_flow", mask_min=0.35, breakup=0.5)
        layer("Sand", use_height=True, height_max=sea_level + 0.6, breakup=0.3)
        layer("Snow", use_height=True, height_min=snow_line, use_slope=True, slope_max=math.radians(40),
              breakup=0.5)
        layer("Rock", use_slope=True, slope_min=math.radians(48), breakup=0.25)
        s.blend = True
    finally:
        _building.discard(obj.name)
    rebuild(obj)


# ------------------------------------------------------------------------------------------- UI
class RESOBUILD_UL_surface(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        row.label(text=("Base: " if index == 0 else "") + item.name, icon="MATERIAL")


class RESOBUILD_OT_surface_add(bpy.types.Operator):
    bl_idname = "resobuild.surface_add"
    bl_label = "Add Surface Layer"
    bl_options = {"REGISTER", "UNDO"}
    kind: EnumProperty(name="Kind", items=[(k, k, "") for k in PALETTES] + [("EMPTY", "Empty", "")])

    def execute(self, context):
        obj = context.active_object
        s = obj.reso_surface
        if not s.layers:
            add_default_layers(obj)
            return {"FINISHED"}
        ly = s.layers.add()
        ly.name = self.kind.title()
        if self.kind != "EMPTY":
            ly.material = default_material(self.kind)
        ly.use_height = True
        s.active = len(s.layers) - 1
        rebuild(obj)
        return {"FINISHED"}


class RESOBUILD_OT_surface_remove(bpy.types.Operator):
    bl_idname = "resobuild.surface_remove"
    bl_label = "Remove Surface Layer"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        s = obj.reso_surface
        if s.layers:
            s.layers.remove(s.active)
            s.active = max(0, min(s.active, len(s.layers) - 1))
            rebuild(obj)
        return {"FINISHED"}


class RESOBUILD_OT_surface_move(bpy.types.Operator):
    bl_idname = "resobuild.surface_move"
    bl_label = "Move Surface Layer"
    bl_options = {"REGISTER", "UNDO"}
    direction: EnumProperty(items=[("UP", "Up", ""), ("DOWN", "Down", "")])

    def execute(self, context):
        obj = context.active_object
        s = obj.reso_surface
        j = s.active + (-1 if self.direction == "UP" else 1)
        if 0 <= j < len(s.layers):
            s.layers.move(s.active, j)
            s.active = j
            rebuild(obj)
        return {"FINISHED"}


BRUSHES = "RB Brushes"


def brush_collection(obj, ly, erase=False):
    """The layer's paint (or erase) brush collection; on first use a new one in `RB Brushes`, which is linked
    under the scene collection and disabled for render, so sync skips it and it never renders."""
    prop = "erase_brushes" if erase else "brushes"
    coll = getattr(ly, prop)
    if coll is not None:
        return coll
    scene = bpy.context.scene
    root = bpy.data.collections.get(BRUSHES) or bpy.data.collections.new(BRUSHES)
    root.hide_render = True
    if root not in scene.collection.children_recursive:
        scene.collection.children.link(root)
    coll = bpy.data.collections.new(f"{obj.name} {ly.name}" + (" Erase" if erase else ""))
    coll.hide_render = True
    root.children.link(coll)
    setattr(ly, prop, coll)
    return coll


def _brush_data(shape, name):
    """Brush geometry centred on the origin: a filled 4 m circle, an 8 m plane or a 16 m path 3 m wide."""
    if shape == "PATH":
        cu = bpy.data.curves.new(name, "CURVE")
        cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", 1.5, 2
        sp = cu.splines.new("BEZIER")
        sp.bezier_points.add(2)
        for p, x in zip(sp.bezier_points, (-8.0, 0.0, 8.0)):
            p.co = (x, 0.0, 0.0)
            p.handle_left_type = p.handle_right_type = "AUTO"
        return cu
    me = bpy.data.meshes.new(name)
    if shape == "PLANE":
        verts = [(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)]
    else:
        verts = [(4 * math.cos(a), 4 * math.sin(a), 0) for a in np.linspace(0, 2 * math.pi, 32, endpoint=False)]
    me.from_pydata(verts, [], [list(range(len(verts)))])
    return me


class RESOBUILD_OT_surface_brush_add(bpy.types.Operator):
    """Add a brush object above the terrain at the 3D cursor: faces under it get (or lose) the active layer"""
    bl_idname = "resobuild.surface_brush_add"
    bl_label = "Add Surface Brush"
    bl_options = {"REGISTER", "UNDO"}
    kind: EnumProperty(name="Kind", items=[("PAINT", "Paint", "Faces under it get this layer"),
                                           ("ERASE", "Erase", "This layer's rules are off under it")])
    shape: EnumProperty(name="Shape", items=[("CIRCLE", "Circle", "Filled circle, 4 m radius"),
                                             ("PLANE", "Plane", "8 m square"),
                                             ("PATH", "Path", "Beveled curve: a band 3 m wide")])

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and len(obj.reso_surface.layers) > 0

    def execute(self, context):
        obj = context.active_object
        s = obj.reso_surface
        ly = s.layers[min(s.active, len(s.layers) - 1)]
        erase = self.kind == "ERASE"
        if erase and s.active == 0:
            self.report({"WARNING"}, "The base layer has no rules to erase")
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        coll = brush_collection(obj, ly, erase)
        ev = obj.evaluated_get(context.evaluated_depsgraph_get())
        top = max((ev.matrix_world @ Vector(c)).z for c in ev.bound_box)
        name = ("Erase " if erase else "Brush ") + ly.name
        brush = bpy.data.objects.new(name, _brush_data(self.shape, name))
        cur = context.scene.cursor.location
        brush.location = (cur.x, cur.y, top + 1.0)
        brush.display_type, brush.hide_render = "WIRE", True
        coll.objects.link(brush)
        for o in context.view_layer.objects:
            o.select_set(False)
        brush.select_set(True)
        context.view_layer.objects.active = brush
        rebuild(obj)
        return {"FINISHED"}


def draw(layout, obj):
    s = obj.reso_surface
    box = layout.box()
    box.label(text="Surface layers (later layers paint over earlier)", icon="MATERIAL")
    row = box.row()
    row.template_list("RESOBUILD_UL_surface", "", s, "layers", s, "active", rows=4)
    col = row.column(align=True)
    col.operator_menu_enum("resobuild.surface_add", "kind", text="", icon="ADD")
    col.operator("resobuild.surface_remove", text="", icon="REMOVE")
    col.operator("resobuild.surface_move", text="", icon="TRIA_UP").direction = "UP"
    col.operator("resobuild.surface_move", text="", icon="TRIA_DOWN").direction = "DOWN"
    col = box.column(align=True)
    col.prop(s, "blend")
    sub = col.row(align=True)
    sub.active = s.blend
    sub.prop(s, "blend_width")
    sub.prop(s, "blend_sharpness")
    if s.blend and splat.modifier_input(obj, "Tile Size") is None:
        col.label(text="Blending needs the ResoBuild Terrain modifier", icon="ERROR")
    if not s.layers or s.active >= len(s.layers):
        return
    ly = s.layers[s.active]
    col = box.column()
    col.prop(ly, "name")
    col.prop(ly, "material")
    if s.active == 0:
        col.label(text="Base layer: covers everything else")
    else:
        _draw_rules(col, ly)
    sub = col.box()
    sub.label(text="Brushes", icon="BRUSH_DATA")
    for prop, kind in (("brushes", "PAINT"), ("erase_brushes", "ERASE"))[:1 if s.active == 0 else 2]:
        sub.prop(ly, prop, text="Paint" if kind == "PAINT" else "Erase")
        r = sub.row(align=True)
        for shape, text in (("CIRCLE", "Circle"), ("PLANE", "Plane"), ("PATH", "Path")):
            op = r.operator("resobuild.surface_brush_add", text=text)
            op.kind, op.shape = kind, shape


def brush_owner(brush):
    """(terrain, layer index, erase) for an object in some layer's brush collection, else None."""
    for t in bpy.data.objects:
        if t.type != "MESH" or not t.reso_surface.layers:
            continue
        for i, ly in enumerate(t.reso_surface.layers):
            for prop, erase in (("brushes", False), ("erase_brushes", True)):
                coll = getattr(ly, prop)
                if coll is not None and brush.name in coll.all_objects:
                    return t, i, erase
    return None


class RESOBUILD_OT_surface_brush_terrain(bpy.types.Operator):
    """Select the terrain this brush paints, with its layer active"""
    bl_idname = "resobuild.surface_brush_terrain"
    bl_label = "Select Terrain"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        owner = brush_owner(context.active_object) if context.active_object else None
        if owner is None:
            return {"CANCELLED"}
        terrain, i, _ = owner
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for o in context.selected_objects:
            o.select_set(False)
        terrain.select_set(True)
        context.view_layer.objects.active = terrain
        terrain.reso_surface.active = i
        return {"FINISHED"}


def draw_brush(layout, obj):
    """The panel for an active brush object; False if it isn't one."""
    owner = brush_owner(obj)
    if owner is None:
        return False
    terrain, i, erase = owner
    box = layout.box()
    box.label(text=f"{'Erase' if erase else 'Paint'} brush: {terrain.name} › {terrain.reso_surface.layers[i].name}",
              icon="BRUSH_DATA")
    box.operator("resobuild.surface_brush_terrain", icon="BACK")
    return True


def _draw_rules(col, ly):
    for use, lo, hi in (("use_height", "height_min", "height_max"), ("use_slope", "slope_min", "slope_max")):
        r = col.row(align=True)
        r.prop(ly, use)
        sub = r.row(align=True)
        sub.active = getattr(ly, use)
        sub.prop(ly, lo)
        sub.prop(ly, hi)
    col.prop(ly, "mask")
    if ly.mask != "NONE":
        if ly.mask == "CUSTOM":
            col.prop(ly, "mask_name")
        r = col.row(align=True)
        r.prop(ly, "mask_min")
        r.prop(ly, "mask_max")
    r = col.row(align=True)
    r.prop(ly, "breakup")
    r.prop(ly, "breakup_scale")


classes = (SurfaceLayer, SurfaceSettings, RESOBUILD_UL_surface, RESOBUILD_OT_surface_add,
           RESOBUILD_OT_surface_remove, RESOBUILD_OT_surface_move, RESOBUILD_OT_surface_brush_add,
           RESOBUILD_OT_surface_brush_terrain)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.reso_surface = PointerProperty(type=SurfaceSettings)


def unregister():
    del bpy.types.Object.reso_surface
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
