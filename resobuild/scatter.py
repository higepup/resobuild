"""Scatter layers: place objects from a collection over a terrain with rules, in Geometry Nodes.

A scatter layer is its own object (so it has its own sync settings) whose modifier reads the terrain through
Object Info. It places instances of the collection's objects:
  Poisson-disc points (density per m², minimum distance)
  on the surface layers you tick, within a height and slope range and an optional attribute mask
  clustered by noise, randomly rotated and scaled, optionally tilted to the ground normal
"Merge" realizes the instances into one mesh, so ResoBuild syncs them as chunked merged meshes (few draw
calls). "Instances" keeps them as instances (one slot each in Resonite, sharing one mesh).
"""
from __future__ import annotations

import math

import bpy
from bpy.props import (BoolProperty, BoolVectorProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)

MOD = "ResoBuild Scatter"


def _changed(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object):
        rebuild(obj)


def _is_terrain(self, obj):
    return obj.type == "MESH"


def safe_source(coll, *objs):
    """True if `coll` can be a scatter source for a layer involving `objs` (scatter object, terrain).
    A collection holding the scatter object itself (directly or through child collections) is refused by
    Collection Info ("Collection contains current object") and makes a depsgraph cycle; one holding the
    terrain would scatter the terrain over itself."""
    if coll is None:
        return False
    objs = [o for o in objs if o is not None]
    return not any(o in objs for o in coll.all_objects)


def _is_source(self, coll):
    return safe_source(coll, self.id_data, self.terrain)


class ScatterSettings(bpy.types.PropertyGroup):
    terrain: PointerProperty(name="Terrain", type=bpy.types.Object, poll=_is_terrain, update=_changed)
    collection: PointerProperty(name="Collection", type=bpy.types.Collection, poll=_is_source, update=_changed,
                                description="Objects to scatter (one is picked at random per point). Collections "
                                            "holding this layer or its terrain can't be used")
    density: FloatProperty(name="Density", default=0.05, min=0.0, soft_max=10.0, update=_changed,
                           description="Instances per square metre (before rules and clustering)")
    min_distance: FloatProperty(name="Min Distance", default=2.0, min=0.0, unit="LENGTH", update=_changed)
    seed: IntProperty(name="Seed", default=0, update=_changed)
    on_layers: BoolVectorProperty(name="On Layers", size=16, default=[True] * 16, update=_changed,
                                  description="Surface layers (by position in the terrain's list) to scatter on")
    use_height: BoolProperty(name="Height", default=False, update=_changed)
    height_min: FloatProperty(name="Min", default=-1000.0, unit="LENGTH", update=_changed)
    height_max: FloatProperty(name="Max", default=1000.0, unit="LENGTH", update=_changed)
    slope_max: FloatProperty(name="Max Slope", default=math.radians(30), min=0.0, max=math.pi / 2,
                             subtype="ANGLE", update=_changed)
    mask_name: StringProperty(name="Mask", default="", update=_changed,
                              description="Optional attribute (e.g. rb_wet); points need it between Min and Max")
    mask_min: FloatProperty(name="Min", default=0.5, update=_changed)
    mask_max: FloatProperty(name="Max", default=1e9, update=_changed)
    cluster: FloatProperty(name="Clustering", default=0.5, min=0.0, max=1.0, update=_changed,
                           description="0: even spread, 1: tight groups with empty gaps")
    cluster_scale: FloatProperty(name="Cluster Size", default=20.0, min=0.1, unit="LENGTH", update=_changed)
    scale_min: FloatProperty(name="Scale Min", default=0.8, min=0.001, update=_changed)
    scale_max: FloatProperty(name="Scale Max", default=1.25, min=0.001, update=_changed)
    align: FloatProperty(name="Align to Ground", default=0.0, min=0.0, max=1.0, update=_changed,
                         description="0: upright (trees), 1: follow the ground normal (rocks, grass)")
    random_rotation: BoolProperty(name="Random Rotation", default=True, update=_changed)
    sink: FloatProperty(name="Sink", default=0.0, unit="LENGTH", update=_changed,
                        description="Push instances into the ground by this much (hides floating bases)")
    mode: EnumProperty(name="Sync As", default="MERGE", update=_changed, items=[
        ("MERGE", "Merged", "Realize into one mesh, synced in chunks: fastest in Resonite"),
        ("INSTANCES", "Instances", "One Resonite slot per instance sharing one mesh (for interactive props)"),
    ])


# ------------------------------------------------------------------------------------------- node group
def build_group(obj):
    s = obj.reso_scatter
    name = f"{MOD}: {obj.name}"
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.nodes.clear()
    ng.interface.clear()
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    go = N.new("NodeGroupOutput")
    go.location = (1800, 0)
    if s.terrain is None or not safe_source(s.collection, obj, s.terrain):
        return ng  # empty output until both are set (and the collection doesn't hold this layer or the terrain)

    def mth(op, a, b=None, x=0, y=0):
        n = N.new("ShaderNodeMath")
        n.operation, n.location = op, (x, y)
        for idx, v in ((0, a), (1, b)):
            if isinstance(v, (int, float)):
                n.inputs[idx].default_value = v
            elif v is not None:
                L.new(v, n.inputs[idx])
        return n.outputs[0]

    def cmp(op, a, b, x, y, dtype="FLOAT"):
        n = N.new("FunctionNodeCompare")
        n.data_type, n.operation, n.location = dtype, op, (x, y)
        for idx, v in ((0, a), (1, b)):
            if isinstance(v, (int, float)):
                n.inputs[idx].default_value = v
            else:
                L.new(v, n.inputs[idx])
        return n.outputs[0]

    def boolop(op, a, b, x, y):
        if a is None:
            return b
        n = N.new("FunctionNodeBooleanMath")
        n.operation, n.location = op, (x, y)
        L.new(a, n.inputs[0])
        L.new(b, n.inputs[1])
        return n.outputs[0]

    def face(socket, dtype, x, y):
        n = N.new("GeometryNodeFieldOnDomain")
        n.domain, n.data_type, n.location = "FACE", dtype, (x, y)
        L.new(socket, n.inputs[0])
        return n.outputs[0]

    info = N.new("GeometryNodeObjectInfo")
    info.transform_space, info.location = "RELATIVE", (-1600, 0)
    info.inputs["Object"].default_value = s.terrain

    # ---- face selection: surface layers, height, slope, mask
    sel = None
    surf = getattr(s.terrain, "reso_surface", None)
    nlayers = max(1, len(surf.layers)) if surf is not None else 1
    allowed = [i for i in range(min(16, nlayers)) if s.on_layers[i]]
    if len(allowed) < nlayers:
        mi = N.new("GeometryNodeInputMaterialIndex")
        mi.location = (-1400, 400)
        any_ok = None
        for k, i in enumerate(allowed):
            # FLOAT compare on purpose: the INT mode uses other input sockets (2/3) than cmp() wires
            any_ok = boolop("OR", any_ok, cmp("EQUAL", mi.outputs[0], i, -1200, 400 - 60 * k), -1000,
                            400 - 60 * k)
        if any_ok is None:  # nothing ticked
            f = N.new("FunctionNodeInputBool")
            f.boolean, f.location = False, (-1000, 400)
            any_ok = f.outputs[0]
        sel = any_ok
    pos = N.new("GeometryNodeInputPosition")
    pos.location = (-1400, 0)
    psep = N.new("ShaderNodeSeparateXYZ")
    psep.location = (-1100, 0)
    L.new(face(pos.outputs[0], "FLOAT_VECTOR", -1250, 0), psep.inputs[0])
    if s.use_height:
        z = psep.outputs["Z"]
        sel = boolop("AND", sel, boolop("AND", cmp("GREATER_EQUAL", z, s.height_min, -950, -50),
                                        cmp("LESS_EQUAL", z, s.height_max, -950, -100), -800, -50), -650, -50)
    nrm = N.new("GeometryNodeInputNormal")
    nrm.location = (-1400, -250)
    nsep = N.new("ShaderNodeSeparateXYZ")
    nsep.location = (-1100, -250)
    L.new(face(nrm.outputs[0], "FLOAT_VECTOR", -1250, -250), nsep.inputs[0])
    sel = boolop("AND", sel, cmp("GREATER_EQUAL", nsep.outputs["Z"], math.cos(s.slope_max), -950, -250), -650, -250)
    if s.mask_name:
        na = N.new("GeometryNodeInputNamedAttribute")
        na.data_type, na.location = "FLOAT", (-1400, -450)
        na.inputs["Name"].default_value = s.mask_name
        mv = face(na.outputs["Attribute"], "FLOAT", -1250, -450)
        sel = boolop("AND", sel, boolop("AND", cmp("GREATER_EQUAL", mv, s.mask_min, -950, -450),
                                        cmp("LESS_EQUAL", mv, s.mask_max, -950, -500), -800, -450), -650, -450)

    # ---- density factor: clustering noise
    sc = N.new("ShaderNodeVectorMath")
    sc.operation, sc.location = "SCALE", (-1100, -700)
    L.new(pos.outputs[0], sc.inputs[0])
    sc.inputs["Scale"].default_value = 1.0 / s.cluster_scale
    noise = N.new("ShaderNodeTexNoise")
    noise.noise_dimensions, noise.location = "4D", (-950, -700)
    noise.inputs["W"].default_value = s.seed * 1.618
    L.new(sc.outputs[0], noise.inputs["Vector"])
    # contrast-boosted noise in 0..1, blended with 1 by the clustering amount
    boosted = mth("ADD", mth("MULTIPLY", mth("SUBTRACT", noise.outputs["Fac"], 0.5, -800, -700), 5.0, -700, -700),
                  0.5, -600, -700)
    clamped = N.new("ShaderNodeClamp")
    clamped.location = (-500, -700)
    L.new(boosted, clamped.inputs["Value"])
    factor = mth("ADD", mth("MULTIPLY", clamped.outputs[0], s.cluster, -400, -700), 1.0 - s.cluster, -300, -700)

    dist = N.new("GeometryNodeDistributePointsOnFaces")
    dist.distribute_method, dist.location = "POISSON", (-200, 0)
    L.new(info.outputs["Geometry"], dist.inputs["Mesh"])
    if sel is not None:
        L.new(sel, dist.inputs["Selection"])
    dist.inputs["Distance Min"].default_value = s.min_distance
    dist.inputs["Density Max"].default_value = s.density
    L.new(factor, dist.inputs["Density Factor"])
    dist.inputs["Seed"].default_value = s.seed

    # ---- per-point transforms
    def rand(lo, hi, seed, x, y, dtype="FLOAT"):
        r = N.new("FunctionNodeRandomValue")
        r.data_type, r.location = dtype, (x, y)
        # sockets share names across data types: float Min/Max are inputs 2/3, int Min/Max 4/5
        lo_i, hi_i, out_i = (2, 3, 1) if dtype == "FLOAT" else (4, 5, 2)
        r.inputs[lo_i].default_value, r.inputs[hi_i].default_value = lo, hi
        r.inputs["Seed"].default_value = seed
        return r.outputs[out_i]

    yaw = N.new("ShaderNodeCombineXYZ")
    yaw.location = (100, -300)
    if s.random_rotation:
        L.new(rand(0.0, math.tau, s.seed + 11, -50, -300), yaw.inputs["Z"])
    e2r = N.new("FunctionNodeEulerToRotation")
    e2r.location = (250, -300)
    L.new(yaw.outputs[0], e2r.inputs[0])
    align = N.new("FunctionNodeAlignRotationToVector")
    align.axis, align.location = "Z", (450, -300)
    L.new(e2r.outputs[0], align.inputs["Rotation"])
    align.inputs["Factor"].default_value = s.align
    L.new(dist.outputs["Normal"], align.inputs["Vector"])

    coll = N.new("GeometryNodeCollectionInfo")
    coll.transform_space, coll.location = "ORIGINAL", (300, 300)
    coll.inputs["Collection"].default_value = s.collection
    coll.inputs["Separate Children"].default_value = True
    coll.inputs["Reset Children"].default_value = True

    points = dist.outputs["Points"]
    if s.sink:
        sp = N.new("GeometryNodeSetPosition")
        sp.location = (300, 0)
        L.new(points, sp.inputs["Geometry"])
        sp.inputs["Offset"].default_value = (0.0, 0.0, -s.sink)
        points = sp.outputs[0]
    inst = N.new("GeometryNodeInstanceOnPoints")
    inst.location = (700, 0)
    L.new(points, inst.inputs["Points"])
    L.new(coll.outputs[0], inst.inputs["Instance"])
    inst.inputs["Pick Instance"].default_value = True
    L.new(rand(0, 10000, s.seed + 23, 500, 150, "INT"), inst.inputs["Instance Index"])
    L.new(align.outputs[0], inst.inputs["Rotation"])
    L.new(rand(s.scale_min, s.scale_max, s.seed + 37, 500, -500), inst.inputs["Scale"])

    out = inst.outputs[0]
    if s.mode == "MERGE":
        real = N.new("GeometryNodeRealizeInstances")
        real.location = (1000, 0)
        L.new(out, real.inputs[0])
        out = real.outputs[0]
    L.new(out, go.inputs[0])
    return ng


_building = set()


def rebuild(obj):
    if obj.name in _building:
        return
    _building.add(obj.name)
    try:
        mod = obj.modifiers.get(MOD) or obj.modifiers.new(MOD, "NODES")
        mod.node_group = build_group(obj)
        obj.data.update()
    finally:
        _building.discard(obj.name)


def add_scatter(context, terrain, collection, name=None, **settings):
    """New scatter layer object for a terrain (same transform, so instances land on it)."""
    cull = settings.pop("cull", 0.02)
    name = name or f"Scatter {collection.name if collection else ''}".strip()
    me = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, me)
    for c in terrain.users_collection:
        c.objects.link(obj)
    if collection is not None and not safe_source(collection, obj, terrain):
        collection = None  # would contain the layer itself (cycle) or the terrain: leave it for the user to set
    obj.matrix_world = terrain.matrix_world.copy()
    # merged scatter syncs in chunks that Resonite hides once they're tiny on screen
    chunk = max(32.0, float(getattr(terrain, "reso_chunk", 0.0) or 0.0))  # match the terrain's chunks
    for prop, value in (("reso_chunk", chunk), ("reso_lod_cull", cull)):
        if prop in type(obj).bl_rna.properties:
            setattr(obj, prop, value)
        else:
            obj[prop] = value
    s = obj.reso_scatter
    _building.add(obj.name)
    try:
        s.terrain, s.collection = terrain, collection
        for k, v in settings.items():
            setattr(s, k, v)
    finally:
        _building.discard(obj.name)
    rebuild(obj)
    return obj


# ------------------------------------------------------------------------------------------- populate
# A starter ecosystem: (layer name, asset kind, on surface layers, settings). Everything is merged per chunk,
# which is what keeps thousands of plants cheap in Resonite.
ECOSYSTEM = [
    ("Forest", "pine", ("Grass",), dict(density=0.03, min_distance=4.0, slope_max=math.radians(28), cluster=0.75,
                                        cluster_scale=40.0, scale_min=0.8, scale_max=1.3, sink=0.15)),
    ("Groves", "round_tree", ("Grass",), dict(density=0.012, min_distance=5.0, slope_max=math.radians(22),
                                              cluster=0.6, cluster_scale=30.0, scale_min=0.85, scale_max=1.2,
                                              sink=0.1)),
    ("Bushes", "bush", ("Grass", "Dirt"), dict(density=0.04, min_distance=1.8, slope_max=math.radians(32),
                                               cluster=0.5, cluster_scale=15.0, align=0.3, sink=0.1)),
    ("Rocks", "rock", ("Grass", "Dirt", "Rock", "Sand"), dict(density=0.015, min_distance=2.5,
                                                               slope_max=math.radians(55), cluster=0.4,
                                                               scale_min=0.5, scale_max=1.6, align=1.0, sink=0.25)),
    ("Grass Tufts", "grass_tuft", ("Grass",), dict(density=0.25, min_distance=0.7, slope_max=math.radians(30),
                                                   cluster=0.5, cluster_scale=8.0, scale_min=0.8, scale_max=1.4,
                                                   align=1.0, cull=0.06)),
]


def populate(context, terrain, seed=0, density=1.0):
    """Generate the built-in assets and add one scatter layer per ECOSYSTEM entry to `terrain`."""
    from . import assets
    names = [ly.name for ly in terrain.reso_surface.layers] if hasattr(terrain, "reso_surface") else []
    made = []
    for k, (label, kind, on, settings) in enumerate(ECOSYSTEM):
        col = assets.generate_assets(kind, variants=4, seed=seed)
        mask = [n in on for n in names] + [False] * (16 - len(names)) if names else [True] * 16
        params = dict(settings, seed=seed * 101 + k * 7, on_layers=mask)
        params["density"] = settings["density"] * density
        water_level = terrain.get("reso_water_level")
        if water_level is not None:  # nothing grows underwater
            params.update(use_height=True, height_min=float(water_level) + 0.2)
        name = f"{terrain.name} {label}"
        old = bpy.data.objects.get(name)
        if old is not None:
            bpy.data.objects.remove(old)
        made.append(add_scatter(context, terrain, col, name=name, **params))
    return made


class RESOBUILD_OT_populate(bpy.types.Operator):
    bl_idname = "resobuild.populate"
    bl_label = "Populate"
    bl_description = ("Generate low-poly trees, bushes, rocks and grass and scatter them over the active terrain "
                      "(replaces an earlier Populate)")
    bl_options = {"REGISTER", "UNDO"}
    seed: IntProperty(name="Seed", default=0)
    density: FloatProperty(name="Density", default=1.0, min=0.0, max=10.0)

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "MESH"

    def execute(self, context):
        made = populate(context, context.active_object, self.seed, self.density)
        self.report({"INFO"}, f"Added {len(made)} scatter layers")
        return {"FINISHED"}


# ------------------------------------------------------------------------------------------- UI
def default_source(context, terrain):
    """Source collection for a new layer: the active collection if it has objects and doesn't hold the terrain
    (the new layer is linked next to the terrain, so that also keeps the layer out of it), else the first
    non-empty generated asset collection ("RB Assets/<Kind>"), else None."""
    active = context.collection
    if active is not None and active.objects and safe_source(active, terrain):
        return active
    from . import assets
    root = bpy.data.collections.get(assets.ROOT)
    for c in (root.children if root is not None else ()):
        if c.all_objects and safe_source(c, terrain):
            return c
    return None


class RESOBUILD_OT_add_scatter(bpy.types.Operator):
    bl_idname = "resobuild.add_scatter"
    bl_label = "Add Scatter Layer"
    bl_description = "Scatter a collection over the active terrain"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "MESH"

    def execute(self, context):
        terrain = context.active_object
        coll = default_source(context, terrain)
        active = context.collection
        if active is not None and active.objects and coll is not active:
            used = f"using '{coll.name}'" if coll is not None else "set the layer's Collection by hand"
            self.report({"WARNING"}, f"'{active.name}' holds the terrain, so it can't be the scatter source; {used}")
        obj = add_scatter(context, terrain, coll)
        for o in context.view_layer.objects.selected:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {"FINISHED"}


def draw(layout, obj):
    s = obj.reso_scatter
    box = layout.box()
    box.label(text="Scatter layer", icon="PARTICLES")
    col = box.column()
    col.prop(s, "terrain")
    col.prop(s, "collection")
    col.prop(s, "mode")
    r = col.row(align=True)
    r.prop(s, "density")
    r.prop(s, "min_distance")
    col.prop(s, "seed")
    layers = s.terrain.reso_surface.layers if s.terrain and hasattr(s.terrain, "reso_surface") else []
    if layers:
        col.label(text="On surface layers:")
        grid = col.grid_flow(columns=3, align=True)
        for i, ly in enumerate(layers[:16]):
            grid.prop(s, "on_layers", index=i, text=ly.name, toggle=True)
    r = col.row(align=True)
    r.prop(s, "use_height")
    sub = r.row(align=True)
    sub.active = s.use_height
    sub.prop(s, "height_min")
    sub.prop(s, "height_max")
    col.prop(s, "slope_max")
    r = col.row(align=True)
    r.prop(s, "mask_name")
    if s.mask_name:
        r.prop(s, "mask_min")
        r.prop(s, "mask_max")
    r = col.row(align=True)
    r.prop(s, "cluster")
    r.prop(s, "cluster_scale")
    r = col.row(align=True)
    r.prop(s, "scale_min")
    r.prop(s, "scale_max")
    r = col.row(align=True)
    r.prop(s, "align")
    r.prop(s, "random_rotation")
    col.prop(s, "sink")


classes = (ScatterSettings, RESOBUILD_OT_add_scatter, RESOBUILD_OT_populate)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.reso_scatter = PointerProperty(type=ScatterSettings)


def unregister():
    del bpy.types.Object.reso_scatter
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
