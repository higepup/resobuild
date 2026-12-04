"""Surface layers: rule-based materials for terrain faces, compiled into a Geometry Nodes modifier.

Each terrain object has an ordered list of layers. Layer 1 is the base material; every later layer paints over
the ones before it on faces that match all of its enabled rules:
  height range (metres, object space, face centre)
  slope range (face angle from horizontal)
  mask range (a point attribute such as rb_flow / rb_deposit / rb_wet / rb_curv written by the terrain
              generator, or any attribute name you like; missing attributes read as 0)
  breakup: noise that jitters the borders (height ±2 m, slope ±10°, mask ±0.2 at breakup 1)
The rules run in Geometry Nodes, so materials follow sculpting live. Changing a layer rebuilds the node group.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)

from . import terrain

MOD = "ResoBuild Surface"
MASKS = [("NONE", "None", "No mask rule"), ("rb_flow", "Flow", "Where water collects and runs"),
         ("rb_deposit", "Deposit", "Where erosion leaves sediment"), ("rb_wet", "Wetness", "Low, wet ground"),
         ("rb_curv", "Curvature", "Convex (+) / concave (-)"), ("CUSTOM", "Custom", "Any attribute name")]


def _changed(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object):
        rebuild(obj)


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


class SurfaceSettings(bpy.types.PropertyGroup):
    layers: CollectionProperty(type=SurfaceLayer)
    active: IntProperty(default=0)


# ------------------------------------------------------------------------------------------- node group
def _attr_name(layer) -> str | None:
    if layer.mask == "NONE":
        return None
    return layer.mask_name if layer.mask == "CUSTOM" else layer.mask


def build_group(obj):
    """(Re)build this object's surface node group from its layer list."""
    name = f"{MOD}: {obj.name}"
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "GeometryNodeTree")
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

    index = None  # int field; None = constant 0
    layers = [ly for ly in obj.reso_surface.layers if ly.enabled]
    for i, ly in enumerate(layers[1:], start=1):
        y = -300 * i
        x = -600
        noise_out = None
        if ly.breakup > 0:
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
        if cond is None:
            continue  # no rules: never paints (layer 1 is the only unconditional one)
        sw = N.new("GeometryNodeSwitch")
        sw.input_type, sw.location = "INT", (x + 1100, y)
        L.new(cond, sw.inputs["Switch"])
        if index is None:
            sw.inputs["False"].default_value = 0
        else:
            L.new(index, sw.inputs["False"])
        sw.inputs["True"].default_value = i
        index = sw.outputs[0]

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
    if not s.layers or s.active >= len(s.layers):
        return
    ly = s.layers[s.active]
    col = box.column()
    col.prop(ly, "name")
    col.prop(ly, "material")
    if s.active == 0:
        col.label(text="Base layer: covers everything else")
        return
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
           RESOBUILD_OT_surface_remove, RESOBUILD_OT_surface_move)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.reso_surface = PointerProperty(type=SurfaceSettings)


def unregister():
    del bpy.types.Object.reso_surface
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
