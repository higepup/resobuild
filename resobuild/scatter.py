"""Scatter layers: place objects from a collection over a terrain with rules, in Geometry Nodes.

A scatter layer is its own object (so it has its own sync settings) whose modifier reads the terrain through
Object Info. It places instances of the collection's objects:
  Poisson-disc points (density per m² of ground plan, minimum distance)
  on the surface layers you tick, within a height and slope range and an optional attribute mask
  clustered by noise, randomly rotated and scaled, optionally tilted to the ground normal
Each item of the collection can have its own per-instance settings (ScatterItem). Items never overlap, also not
those of the terrain's other scatter layers: each keeps a vertical cylinder around it free (see item_radius).
"Merge" realizes the instances into one mesh, so ResoBuild syncs them as chunked merged meshes (few draw
calls). "Instances" keeps them as instances (one slot each in Resonite, sharing one mesh).
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from bpy.props import (BoolProperty, BoolVectorProperty, CollectionProperty, EnumProperty, FloatProperty,
                       IntProperty, PointerProperty, StringProperty)

from . import proplod, terrain

MOD = "ResoBuild Scatter"
GROUP_VERSION = 2  # bumped when build_group changes what it makes: older groups are rebuilt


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


class _PerInstance:
    """Per-instance settings: a layer has them, and each of its source items can have its own."""
    scale_min: FloatProperty(name="Scale Min", default=0.8, min=0.001, update=_changed)
    scale_max: FloatProperty(name="Scale Max", default=1.25, min=0.001, update=_changed)
    align: FloatProperty(name="Align to Ground", default=0.0, min=0.0, max=1.0, update=_changed,
                         description="0: upright (trees), 1: follow the ground normal (rocks, grass)")
    random_rotation: BoolProperty(name="Random Rotation", default=True, update=_changed)
    sink: FloatProperty(name="Sink", default=0.0, unit="LENGTH", update=_changed,
                        description="Push instances into the ground by this much (hides floating bases)")


ITEM_SETTINGS = ("scale_min", "scale_max", "align", "random_rotation", "sink")


def _use():
    return BoolProperty(name="Own Value", default=False, update=_changed,
                        description="Use this item's own value instead of the layer's")


class ScatterItem(_PerInstance, bpy.types.PropertyGroup):
    """One source item's own settings in one layer. A setting counts only if its use_ flag is on. `name` finds
    the item again after its object was regenerated."""
    object: PointerProperty(type=bpy.types.Object)
    collection: PointerProperty(type=bpy.types.Collection)
    use_scale_min: _use()
    use_scale_max: _use()
    use_align: _use()
    use_random_rotation: _use()
    use_sink: _use()


class ScatterSettings(_PerInstance, bpy.types.PropertyGroup):
    terrain: PointerProperty(name="Terrain", type=bpy.types.Object, poll=_is_terrain, update=_changed)
    collection: PointerProperty(name="Collection", type=bpy.types.Collection, poll=_is_source, update=_changed,
                                description="Objects to scatter, in equal shares. Collections "
                                            "holding this layer or its terrain can't be used")
    density: FloatProperty(name="Density", default=0.05, min=0.0, soft_max=10.0, update=_changed,
                           description="Instances per square metre (before rules and clustering)")
    min_distance: FloatProperty(name="Min Distance", default=2.0, min=0.0, unit="LENGTH", update=_changed,
                                description="Least distance between this layer's instances. Items too large for it "
                                            "keep more, so that nothing overlaps")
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
    items: CollectionProperty(type=ScatterItem)
    mode: EnumProperty(name="Sync As", default="MERGE", update=_changed, items=[
        ("MERGE", "Merged", "Realize into one mesh, synced in chunks: fastest in Resonite"),
        ("INSTANCES", "Instances", "One Resonite slot per instance sharing one mesh (for interactive props)"),
    ])


# ------------------------------------------------------------------------------------------- items and sizes
def source_items(coll):
    """What a layer picks from: the collection's own objects and its child collections (each one item). Objects
    used as another object's LOD mesh are no items of their own."""
    lods = proplod.lod_meshes()
    return sorted((o for o in coll.objects if o not in lods), key=lambda o: o.name) + \
        sorted(coll.children, key=lambda c: c.name)


def item_entry(s, item):
    """The layer's ScatterItem for a source item, or None if the item has no settings of its own."""
    kind = "collection" if isinstance(item, bpy.types.Collection) else "object"
    for e in s.items:
        if getattr(e, kind) == item:
            return e
    for e in s.items:  # regenerated assets: new objects under the old names
        if e.object is None and e.collection is None and e.name == item.name:
            return e
    return None


def item_settings(s, item):
    """The item's per-instance settings: its own where set, else the layer's."""
    e = item_entry(s, item)
    own = {k for k in ITEM_SETTINGS if e is not None and getattr(e, f"use_{k}")}
    v = {k: getattr(e if k in own else s, k) for k in ITEM_SETTINGS}
    if v["scale_min"] > v["scale_max"]:
        if ("scale_min" in own) == ("scale_max" in own):
            v["scale_min"], v["scale_max"] = v["scale_max"], v["scale_min"]
        elif "scale_min" in own:  # an item's own limit wins over the layer's other one
            v["scale_max"] = v["scale_min"]
        else:
            v["scale_min"] = v["scale_max"]
    return v


_points: dict = {}  # object session_uid -> (measured on the evaluated object, N x 3 local points)
_radii: dict = {}   # (item session_uid, its objects, max tilt) -> radius


def _object_points(ob, dg):
    """Local points bounding an object's geometry. Without a depsgraph that has the object, modifiers are left
    out; refresh() measures again once there is one."""
    known = _points.get(ob.session_uid)
    if known is not None and (known[0] or dg is None):
        return known[1]
    ev = ob.evaluated_get(dg) if dg is not None else ob
    if known is not None and not ev.is_evaluated:
        return known[1]

    def coords(me):
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        return co.reshape(-1, 3)

    co = None
    if ob.type in {"EMPTY", "LIGHT", "CAMERA", "SPEAKER", "LIGHT_PROBE"}:
        co = np.empty((0, 3), np.float32)
    elif ev.is_evaluated:
        try:
            me = ev.to_mesh()
            co = coords(me) if me is not None else None
            ev.to_mesh_clear()
        except RuntimeError:  # a type without a mesh form
            pass
    elif ob.type == "MESH":
        co = coords(ob.data)
    if co is None:
        co = np.array([tuple(c) for c in ev.bound_box], np.float32)
    _points[ob.session_uid] = (ev.is_evaluated, co)
    _radii.clear()
    return co


def _item_points(item, dg, depth=0):
    """Points bounding a source item, around its origin (where it gets placed)."""
    if isinstance(item, bpy.types.Object):
        if item.type == "EMPTY" and item.instance_type == "COLLECTION" and item.instance_collection and depth < 8:
            return _item_points(item.instance_collection, dg, depth + 1)
        return _object_points(item, dg)
    out = [np.empty((0, 3), np.float32)]
    for ob in item.all_objects:
        m = np.array(ob.matrix_world, np.float32)
        out.append(_item_points(ob, dg, depth + 1) @ m[:3, :3].T + m[:3, 3] - np.array(item.instance_offset))
    return np.concatenate(out)


def item_radius(item, tilt=0.0, dg=None):
    """Radius of the vertical cylinder around the origin that holds the unscaled item, whatever its yaw and
    however it leans, up to `tilt` radians."""
    coll = item.instance_collection if isinstance(item, bpy.types.Object) else item
    obs = list(coll.all_objects) if coll is not None else [item]
    if dg is not None:
        for ob in obs:
            _object_points(ob, dg)  # drops the radius if the object had only been measured without modifiers
    key = (item.session_uid, tuple(o.session_uid for o in obs), round(tilt, 4))
    if key not in _radii:
        co = _item_points(item, dg)
        r = 0.0
        if len(co):
            # a point leans outwards until it's level with the origin: then its whole distance is horizontal
            level = np.arctan2(np.abs(co[:, 2]), np.hypot(co[:, 0], co[:, 1]))
            r = float((np.linalg.norm(co, axis=1) * np.cos(np.maximum(level - tilt, 0.0))).max())
        _radii[key] = round(r, 5)
    return _radii[key]


MAX_CLASSES = 48    # per layer; each is one Distribute Points node
CLASS_RATIO = 1.25  # largest to smallest scale in a size class


def _classes(s, dg=None):
    """The layer's size classes, largest first: (radius, item index, item radius, scale from, scale to, share of
    the density). A Poisson pass knows one distance only, so each item's scale range is split into narrow classes
    that get a pass each; within a class everything keeps the distance its largest instance needs."""
    items = source_items(s.collection)
    out = []
    for i, item in enumerate(items):
        v = item_settings(s, item)
        lo, hi = v["scale_min"], v["scale_max"]
        r = item_radius(item, v["align"] * s.slope_max, dg)
        n = 1
        if r > 0.0 and hi > lo:
            n = max(1, min(math.ceil(math.log(hi / lo) / math.log(CLASS_RATIO) - 1e-6), MAX_CLASSES // len(items)))
        edges = [lo * (hi / lo) ** (k / n) for k in range(n)] + [hi]
        for a, b in zip(edges, edges[1:]):
            share = (b - a) / (hi - lo) if hi > lo else 1.0
            out.append((r * b, i, r, a, b, share / len(items)))
    out.sort(key=lambda c: (-c[0], c[1], -c[4]))
    return out


# ------------------------------------------------------------------------------------------- node groups
POINTS = "ResoBuild Scatter Points"
# attributes carried from the terrain to the points, and from the points to the instances
A_POS, A_NRM, A_FAC = "rb_s_pos", "rb_s_nrm", "rb_s_fac"
A_ITEM, A_SCALE, A_RADIUS = "rb_s_item", "rb_s_scale", "rb_s_radius"
SLACK = 1.0001  # keeps float error from turning "touching" into "overlapping"


def _seed(n):
    return n % 0x7FFFFFFF


class _Nodes:
    """Small helpers for building a node tree (cleared first)."""

    def __init__(self, ng):
        ng.nodes.clear()
        self.N, self.L = ng.nodes, ng.links

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.L.new(value, socket)
        elif value is not None:
            socket.default_value = value

    def mth(self, op, a, b=None, x=0, y=0):
        n = self.N.new("ShaderNodeMath")
        n.operation, n.location = op, (x, y)
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        return n.outputs[0]

    def cmp(self, op, a, b, x, y):
        # FLOAT also for ints on purpose: the INT mode uses other input sockets (2/3)
        n = self.N.new("FunctionNodeCompare")
        n.data_type, n.operation, n.location = "FLOAT", op, (x, y)
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        return n.outputs[0]

    def boolop(self, op, a, b, x, y):
        if a is None:
            return b
        n = self.N.new("FunctionNodeBooleanMath")
        n.operation, n.location = op, (x, y)
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        return n.outputs[0]

    def face(self, socket, dtype, x, y):
        n = self.N.new("GeometryNodeFieldOnDomain")
        n.domain, n.data_type, n.location = "FACE", dtype, (x, y)
        self.L.new(socket, n.inputs[0])
        return n.outputs[0]

    def attr(self, name, dtype, x, y):
        n = self.N.new("GeometryNodeInputNamedAttribute")
        n.data_type, n.location = dtype, (x, y)
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def store(self, geo, name, dtype, domain, value, x, y):
        n = self.N.new("GeometryNodeStoreNamedAttribute")
        n.data_type, n.domain, n.location = dtype, domain, (x, y)
        self.L.new(geo, n.inputs["Geometry"])
        n.inputs["Name"].default_value = name
        self.put(n.inputs["Value"], value)
        return n.outputs[0]

    def move(self, geo, x, y, position=None, offset=None):
        n = self.N.new("GeometryNodeSetPosition")
        n.location = (x, y)
        self.L.new(geo, n.inputs["Geometry"])
        self.put(n.inputs["Position"], position)
        self.put(n.inputs["Offset"], offset)
        return n.outputs[0]

    def xyz(self, x, y, **parts):
        n = self.N.new("ShaderNodeCombineXYZ")
        n.location = (x, y)
        for axis, v in parts.items():
            self.put(n.inputs[axis], v)
        return n.outputs[0]

    def split(self, vector, x, y):
        n = self.N.new("ShaderNodeSeparateXYZ")
        n.location = (x, y)
        self.L.new(vector, n.inputs[0])
        return n.outputs

    def join(self, geos, x, y):
        geos = [g for g in geos if g is not None]
        if len(geos) < 2:
            return geos[0] if geos else None
        n = self.N.new("GeometryNodeJoinGeometry")
        n.location = (x, y)
        for g in geos:
            self.L.new(g, n.inputs[0])
        return n.outputs[0]

    def rand(self, lo, hi, seed, x, y):
        r = self.N.new("FunctionNodeRandomValue")
        r.data_type, r.location = "FLOAT", (x, y)
        # sockets share names across data types: float Min/Max are inputs 2/3
        r.inputs[2].default_value, r.inputs[3].default_value = lo, hi
        r.inputs["Seed"].default_value = _seed(seed)
        return r.outputs[1]


def _surface_layers(s):
    """(number of surface layers of the terrain, indices of the ticked ones)"""
    surf = getattr(s.terrain, "reso_surface", None)
    n = max(1, len(surf.layers)) if surf is not None else 1
    return n, [i for i in range(min(16, n)) if s.on_layers[i]]


CLASS = "ResoBuild Scatter Class"
CLASS_VERSION = 1  # raise when _class_group changes, so that files with the old group get the new one


def _class_group():
    """The node group that places one size class, shared by all layers: Poisson points on the ground, minus those
    too close to what is already placed, joined to the layer's earlier points."""
    for ng in bpy.data.node_groups:
        if ng.get("rb_scatter_class") == CLASS_VERSION and ng.library is None:
            return ng
    ng = bpy.data.node_groups.new(CLASS, "GeometryNodeTree")
    ng["rb_scatter_class"] = CLASS_VERSION
    for kind, names in (("Geometry", ("Ground", "Own", "Theirs")),
                        ("Float", ("Radius", "Distance", "Min Distance", "Reach", "Density", "Scale Min", "Scale Max",
                                   "Item Radius")),
                        ("Int", ("Seed", "Scale Seed", "Item"))):
        for name in names:
            ng.interface.new_socket(name, in_out="INPUT", socket_type=f"NodeSocket{kind}")
    ng.interface.new_socket("Points", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    g = _Nodes(ng)
    N, L = g.N, g.L
    gi = N.new("NodeGroupInput")
    gi.location = (-900, 0)
    v = gi.outputs
    dist = N.new("GeometryNodeDistributePointsOnFaces")
    dist.distribute_method, dist.location = "POISSON", (-400, 200)
    L.new(v["Ground"], dist.inputs["Mesh"])
    L.new(v["Distance"], dist.inputs["Distance Min"])
    L.new(v["Density"], dist.inputs["Density Max"])
    L.new(g.attr(A_FAC, "FLOAT", -600, 100), dist.inputs["Density Factor"])
    L.new(v["Seed"], dist.inputs["Seed"])

    # Drop the points too close to something already placed. The distance needed differs per obstacle (its radius +
    # this class's), but Geometry Proximity only finds the nearest one. So each obstacle is lifted to the height
    # where "horizontally too close" is the same 3D distance, Reach (the largest one needed), for all.
    reach = v["Reach"]
    lifted = []
    for geo, least, y in ((v["Own"], v["Min Distance"], -200), (v["Theirs"], 0.0, -500)):
        q = g.mth("ADD", g.attr(A_RADIUS, "FLOAT", -700, y), v["Radius"], -550, y)
        q = g.mth("MULTIPLY", g.mth("MAXIMUM", q, least, -400, y), SLACK, -250, y)
        h2 = g.mth("SUBTRACT", g.mth("MULTIPLY", reach, reach, -100, y - 150), g.mth("MULTIPLY", q, q, -100, y),
                   50, y)
        h = g.mth("SQRT", g.mth("MAXIMUM", h2, 0.0, 200, y), None, 350, y)
        lifted.append(g.move(geo, 650, y, offset=g.xyz(500, y, Z=h)))
    obstacles = g.join(lifted, 800, -300)
    prox = N.new("GeometryNodeProximity")
    prox.target_element, prox.location = "POINTS", (950, -200)
    L.new(obstacles, prox.inputs[0])
    size = N.new("GeometryNodeAttributeDomainSize")  # without any obstacle the distance reads 0
    size.component, size.location = "POINTCLOUD", (950, -450)
    L.new(obstacles, size.inputs[0])
    hit = g.boolop("AND", g.cmp("LESS_THAN", prox.outputs["Distance"], reach, 1100, -200),
                   g.cmp("GREATER_THAN", size.outputs["Point Count"], 0.5, 1100, -450), 1250, -200)
    drop = N.new("GeometryNodeDeleteGeometry")
    drop.domain, drop.location = "POINT", (1400, 200)
    L.new(dist.outputs["Points"], drop.inputs["Geometry"])
    L.new(hit, drop.inputs["Selection"])

    rand = N.new("FunctionNodeRandomValue")
    rand.data_type, rand.location = "FLOAT", (1400, -100)
    L.new(v["Scale Min"], rand.inputs[2])  # float Min/Max; sockets share names across data types
    L.new(v["Scale Max"], rand.inputs[3])
    L.new(v["Scale Seed"], rand.inputs["Seed"])
    pts = g.store(drop.outputs[0], A_ITEM, "INT", "POINT", v["Item"], 1550, 200)
    pts = g.store(pts, A_SCALE, "FLOAT", "POINT", rand.outputs[1], 1700, 200)
    radius = g.mth("MULTIPLY", g.attr(A_SCALE, "FLOAT", 1550, -100), v["Item Radius"], 1700, -100)
    pts = g.store(pts, A_RADIUS, "FLOAT", "POINT", radius, 1850, 200)
    go = N.new("NodeGroupOutput")
    go.location = (2200, 0)
    L.new(g.join([v["Own"], pts], 2000, 0), go.inputs[0])
    return ng


def _build_points(ng, s, classes, before, before_radius, salt):
    """Fill a layer's points group. It works in the terrain's own space with the ground flattened to z = 0, so
    distances are horizontal ones, and outputs
      Points:    the layer's points, with the attributes above
      Obstacles: those and the points of every layer placed before it
    `before`: the points group of the layer placed just before this one (None for the first), and
    `before_radius` the largest radius in its Obstacles."""
    if not ng.interface.items_tree:  # kept on a rebuild: later layers' groups link to these sockets
        for name in ("Points", "Obstacles"):
            ng.interface.new_socket(name, in_out="OUTPUT", socket_type="NodeSocketGeometry")
    g = _Nodes(ng)
    N, L = g.N, g.L
    info = N.new("GeometryNodeObjectInfo")
    info.transform_space, info.location = "ORIGINAL", (-1600, 0)
    info.inputs["Object"].default_value = s.terrain

    # ---- face selection: surface layers, height, slope, mask
    sel = None
    nlayers, allowed = _surface_layers(s)
    if len(allowed) < nlayers:
        mi = N.new("GeometryNodeInputMaterialIndex")
        mi.location = (-1400, 400)
        any_ok = None
        for k, i in enumerate(allowed):
            any_ok = g.boolop("OR", any_ok, g.cmp("EQUAL", mi.outputs[0], i, -1200, 400 - 60 * k), -1000,
                              400 - 60 * k)
        if any_ok is None:  # nothing ticked
            f = N.new("FunctionNodeInputBool")
            f.boolean, f.location = False, (-1000, 400)
            any_ok = f.outputs[0]
        sel = any_ok
    pos = N.new("GeometryNodeInputPosition")
    pos.location = (-1400, 0)
    if s.use_height:
        z = g.split(g.face(pos.outputs[0], "FLOAT_VECTOR", -1250, 0), -1100, 0)["Z"]
        sel = g.boolop("AND", sel, g.boolop("AND", g.cmp("GREATER_EQUAL", z, s.height_min, -950, -50),
                                            g.cmp("LESS_EQUAL", z, s.height_max, -950, -100), -800, -50), -650, -50)
    nrm = N.new("GeometryNodeInputNormal")
    nrm.location = (-1400, -250)
    normal = g.face(nrm.outputs[0], "FLOAT_VECTOR", -1250, -250)
    nz = g.split(normal, -1100, -250)["Z"]
    sel = g.boolop("AND", sel, g.cmp("GREATER_EQUAL", nz, math.cos(s.slope_max), -950, -250), -650, -250)
    if s.mask_name:
        mv = g.face(g.attr(s.mask_name, "FLOAT", -1400, -450), "FLOAT", -1250, -450)
        sel = g.boolop("AND", sel, g.boolop("AND", g.cmp("GREATER_EQUAL", mv, s.mask_min, -950, -450),
                                            g.cmp("LESS_EQUAL", mv, s.mask_max, -950, -500), -800, -450), -650, -450)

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
    boosted = g.mth("ADD", g.mth("MULTIPLY", g.mth("SUBTRACT", noise.outputs["Fac"], 0.5, -800, -700), 5.0,
                                 -700, -700), 0.5, -600, -700)
    clamped = N.new("ShaderNodeClamp")
    clamped.location = (-500, -700)
    L.new(boosted, clamped.inputs["Value"])
    factor = g.mth("ADD", g.mth("MULTIPLY", clamped.outputs[0], s.cluster, -400, -700), 1.0 - s.cluster, -300, -700)

    # ---- the ground to place on: selected faces, remembering position and normal, then flattened
    sep = N.new("GeometryNodeSeparateGeometry")
    sep.domain, sep.location = "FACE", (-400, 0)
    L.new(info.outputs["Geometry"], sep.inputs["Geometry"])
    L.new(sel, sep.inputs["Selection"])
    ground = g.store(sep.outputs[0], A_FAC, "FLOAT", "POINT", factor, -200, 0)
    ground = g.store(ground, A_POS, "FLOAT_VECTOR", "POINT", pos.outputs[0], 0, 0)
    ground = g.store(ground, A_NRM, "FLOAT_VECTOR", "FACE", normal, 200, 0)
    p = g.split(pos.outputs[0], 200, -250)
    ground = g.move(ground, 400, 0, position=g.xyz(300, -250, X=p["X"], Y=p["Y"]))

    theirs = None
    if before is not None:
        bn = N.new("GeometryNodeGroup")
        bn.name, bn.node_tree, bn.location = "Before", before, (400, 400)
        theirs = bn.outputs["Obstacles"]
    own = None
    own_radius = 0.0  # largest so far
    class_ng = _class_group()
    for c, (radius, item, item_r, lo, hi, share) in enumerate(classes):
        nth = sum(1 for o in classes[:c] if o[1] == item)
        n = N.new("GeometryNodeGroup")
        n.node_tree, n.location = class_ng, (700 + 200 * c, 0)
        for socket, value in (
                ("Ground", ground), ("Own", own), ("Theirs", theirs), ("Radius", radius),
                ("Distance", max(s.min_distance, 2.0 * radius) * SLACK), ("Min Distance", s.min_distance),
                ("Reach", max(radius + max(own_radius, before_radius), s.min_distance) * SLACK),
                ("Density", s.density * share), ("Seed", _seed(s.seed + 7919 * (item + 1) + 104729 * nth + salt)),
                ("Scale Min", lo), ("Scale Max", hi), ("Scale Seed", _seed(s.seed + 37 + salt)),
                ("Item", item), ("Item Radius", item_r)):
            g.put(n.inputs[socket], value)
        own = n.outputs[0]
        own_radius = max(own_radius, radius)

    x = 700 + 200 * len(classes)
    go = N.new("NodeGroupOutput")
    go.location = (x + 200, 0)
    if own is not None:
        L.new(own, go.inputs["Points"])
    every = g.join([theirs, own], x, -200)
    if every is not None:
        L.new(every, go.inputs["Obstacles"])


def _points_group(ng, node="Points"):
    """The points group a layer's node group uses, or (node "Before") the one a points group builds on; or None."""
    n = ng.nodes.get(node) if ng is not None else None
    return n.node_tree if n is not None else None


def build_group(obj, plan):
    """The layer's node group, built from its plan (see refresh; None: empty output)."""
    s = obj.reso_scatter
    ng = terrain.object_group(obj, MOD)
    pts_ng = _points_group(ng)
    g = _Nodes(ng)
    N, L = g.N, g.L
    ng.interface.clear()
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    go = N.new("NodeGroupOutput")
    go.location = (1800, 0)
    if plan is None:
        return ng  # empty output until both are set (and the collection doesn't hold this layer or the terrain)

    name = f"{POINTS}: {obj.name}"
    if pts_ng is None:
        pts_ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    elif pts_ng.name != name and bpy.data.node_groups.get(name) is None:
        pts_ng.name = name
    _build_points(pts_ng, s, plan["classes"], plan["before"], plan["before_radius"], plan["salt"])
    pn = N.new("GeometryNodeGroup")
    pn.name, pn.node_tree, pn.location = "Points", pts_ng, (-200, 0)
    placed = g.move(pn.outputs["Points"], 0, 0, position=g.attr(A_POS, "FLOAT_VECTOR", -200, -200))
    # Take the helper attributes off the points, keeping the values as fields. Removing them from the instances
    # instead would turn those into plain geometry, and sync needs to know which object each one is of.
    cap = N.new("GeometryNodeCaptureAttribute")
    cap.domain, cap.location = "POINT", (50, 0)
    L.new(placed, cap.inputs[0])
    for k, (a, dtype) in enumerate(((A_ITEM, "INT"), (A_SCALE, "FLOAT"), (A_NRM, "FLOAT_VECTOR"))):
        cap.capture_items.new("VECTOR" if dtype == "FLOAT_VECTOR" else dtype, a)
        L.new(g.attr(a, dtype, -150, -350 - 150 * k), cap.inputs[1 + k])
    placed = cap.outputs[0]
    item_no, scale, normal = cap.outputs[1], cap.outputs[2], cap.outputs[3]
    for k, a in enumerate((A_POS, A_NRM, A_FAC, A_ITEM, A_SCALE, A_RADIUS)):
        rm = N.new("GeometryNodeRemoveAttribute")
        rm.location = (100 + 20 * k, 100)
        L.new(placed, rm.inputs["Geometry"])
        rm.inputs["Name"].default_value = a
        placed = rm.outputs[0]

    made = []
    for k, item in enumerate(source_items(s.collection)):
        v, y = item_settings(s, item), -700 * k
        if isinstance(item, bpy.types.Collection):
            src = N.new("GeometryNodeCollectionInfo")
            src.inputs["Collection"].default_value = item
            source = src.outputs[0]
        else:
            src = N.new("GeometryNodeObjectInfo")
            src.inputs["Object"].default_value = item
            src.inputs["As Instance"].default_value = True
            source = src.outputs["Geometry"]
        src.transform_space, src.location = "ORIGINAL", (500, y + 250)
        yaw = g.xyz(100, y - 300, Z=g.rand(0.0, math.tau, s.seed + 11, -50, y - 300) if v["random_rotation"] else 0.0)
        e2r = N.new("FunctionNodeEulerToRotation")
        e2r.location = (250, y - 300)
        L.new(yaw, e2r.inputs[0])
        align = N.new("FunctionNodeAlignRotationToVector")
        align.axis, align.location = "Z", (450, y - 300)
        L.new(e2r.outputs[0], align.inputs["Rotation"])
        align.inputs["Factor"].default_value = v["align"]
        L.new(normal, align.inputs["Vector"])
        inst = N.new("GeometryNodeInstanceOnPoints")
        inst.location = (700, y)
        L.new(g.move(placed, 300, y, offset=(0.0, 0.0, -v["sink"])) if v["sink"] else placed, inst.inputs["Points"])
        L.new(g.cmp("EQUAL", item_no, k, 500, y + 100), inst.inputs["Selection"])
        L.new(source, inst.inputs["Instance"])
        L.new(align.outputs[0], inst.inputs["Rotation"])
        L.new(scale, inst.inputs["Scale"])
        out_k = inst.outputs[0]
        if s.mode == "MERGE":  # which item each instance is of, for sync's LODs (proplod)
            out_k = g.store(out_k, proplod.ITEM, "INT", "INSTANCE", k, 800, y)
        made.append(out_k)
    out = g.join(made, 900, 0)
    if out is None:
        return ng

    # from the terrain's space to this object's (the same unless the layer was moved)
    info = N.new("GeometryNodeObjectInfo")
    info.transform_space, info.location = "RELATIVE", (1100, 300)
    info.inputs["Object"].default_value = s.terrain
    tf = N.new("GeometryNodeTransform")
    tf.location = (1300, 0)
    L.new(out, tf.inputs["Geometry"])
    for what, socket in (("Location", "Translation"), ("Rotation", "Rotation"), ("Scale", "Scale")):
        L.new(info.outputs[what], tf.inputs[socket])
    out = tf.outputs[0]
    if s.mode == "MERGE":
        # every instance's transform and number survive realizing as point attributes: sync keeps each instance
        # whole in one chunk and builds the chunks' LOD levels from them (proplod.merged_lods)
        xf = N.new("GeometryNodeInstanceTransform")
        xf.location = (1300, -250)
        out = g.store(out, proplod.XFORM, "FLOAT4X4", "INSTANCE", xf.outputs[0], 1400, -100)
        idx = N.new("GeometryNodeInputIndex")
        idx.location = (1400, -300)
        out = g.store(out, proplod.INST, "INT", "INSTANCE", idx.outputs[0], 1450, -150)
        real = N.new("GeometryNodeRealizeInstances")
        real.location = (1500, 0)
        L.new(out, real.inputs[0])
        out = real.outputs[0]
    L.new(out, go.inputs[0])
    return ng


# ------------------------------------------------------------------------------------------- keeping groups current
_building = set()  # names of layers being set up: no rebuild per property
_state = {"busy": False}


def _layers():
    """Scatter layers per terrain. Not: layers whose modifier was applied or removed, or that are in no
    collection (deleted)."""
    out: dict = {}
    for o in bpy.data.objects:
        s = getattr(o, "reso_scatter", None)
        if (s is not None and s.terrain is not None and o.library is None and o.name not in _building
                and o.users_collection and o.modifiers.get(MOD) is not None):
            out.setdefault(s.terrain, []).append(o)
    return out


def _signature(obj, plan):
    """Everything a layer's groups depend on that can change without its own settings being edited."""
    if plan is None:
        return "empty"
    s = obj.reso_scatter
    items = [(i.name, i.session_uid, sorted(item_settings(s, i).items())) for i in source_items(s.collection)]
    return repr((GROUP_VERSION, obj.name, s.terrain.session_uid, items, plan["classes"], plan["before_radius"], plan["salt"],
                 _surface_layers(s)))


def refresh(depsgraph=None, force=None):
    """Rebuild the groups of layers whose sources, item sizes or preceding layers changed, and of `force`.
    A terrain's layers are placed one after the other, the one with the largest items first, each keeping clear
    of those before it. Returns the number of layers rebuilt."""
    if _state["busy"]:
        return 0
    _state["busy"] = True
    n = 0
    try:
        for layers in _layers().values():
            plans = []
            for o in layers:
                s = o.reso_scatter
                ok = safe_source(s.collection, o, s.terrain)
                plans.append((o, _classes(s, depsgraph) if ok else None))
            plans.sort(key=lambda p: (-(p[1][0][0] if p[1] else 0.0), p[0].name))
            before, before_radius, seeds = None, 0.0, []
            for o, classes in plans:
                plan = None
                if classes is not None:
                    # two layers with the same seed would try the same spots, and the second lose them all
                    salt = 1299709 * seeds.count(o.reso_scatter.seed)
                    seeds.append(o.reso_scatter.seed)
                    plan = {"classes": classes, "before": before, "before_radius": before_radius, "salt": salt}
                mod = o.modifiers[MOD]
                sig = _signature(o, plan)
                if (o == force or mod.node_group is None or mod.node_group.get("rb_signature") != sig
                        or (plan is not None and _points_group(_points_group(mod.node_group), "Before") != before)):
                    ng = build_group(o, plan)
                    ng["rb_signature"] = sig
                    mod.node_group = ng
                    o.data.update()
                    n += 1
                if plan is not None:
                    before = _points_group(mod.node_group)
                    before_radius = max(before_radius, classes[0][0] if classes else 0.0)
    finally:
        _state["busy"] = False
    return n


def settled_depsgraph():
    """The evaluated depsgraph with every scatter layer up to date with its sources."""
    for _ in range(4):
        dg = bpy.context.evaluated_depsgraph_get()
        if not refresh(dg):
            break
    return bpy.context.evaluated_depsgraph_get()


def note_updates(depsgraph):
    """Depsgraph handler body: spacing follows edits of the source objects and collections."""
    for u in depsgraph.updates:
        if isinstance(u.id, bpy.types.Object) and (u.is_updated_geometry or u.is_updated_transform):
            if _points.pop(u.id.original.session_uid, None) is not None:
                _radii.clear()
        elif isinstance(u.id, bpy.types.Collection):
            _radii.clear()
    refresh(depsgraph)


@bpy.app.handlers.persistent
def _on_history(*_):
    """Undo, redo and opening a file change meshes without telling: measure again."""
    _points.clear()
    _radii.clear()


def rebuild(obj):
    if obj.name in _building:
        return
    mod = obj.modifiers.get(MOD) or obj.modifiers.new(MOD, "NODES")
    if obj.reso_scatter.terrain is None:
        mod.node_group = build_group(obj, None)
        mod.node_group["rb_signature"] = "empty"
        obj.data.update()
    refresh(force=obj)  # also the layers placed after this one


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


def set_item(obj, item, **settings):
    """Give a source item its own values in layer `obj` for `settings` (names from ITEM_SETTINGS). Settings it has
    no own value for stay the layer's."""
    s = obj.reso_scatter
    _building.add(obj.name)  # one rebuild at the end
    try:
        e = item_entry(s, item)
        if e is None:
            e = s.items.add()
            for k in ITEM_SETTINGS:  # turning one on starts from the layer's value
                setattr(e, k, getattr(s, k))
        e.name = item.name
        setattr(e, "collection" if isinstance(item, bpy.types.Collection) else "object", item)
        for k, v in settings.items():
            setattr(e, k, v)
            setattr(e, f"use_{k}", True)
    finally:
        _building.discard(obj.name)
    rebuild(obj)
    return e


def clear_item(obj, item):
    """Back to the layer's settings for a source item."""
    s = obj.reso_scatter
    e = item_entry(s, item)
    if e is not None:
        s.items.remove(next(i for i, o in enumerate(s.items) if o == e))
        rebuild(obj)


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


class RESOBUILD_OT_scatter_item(bpy.types.Operator):
    bl_idname = "resobuild.scatter_item"
    bl_label = "Own Settings"
    bl_description = "Give this item its own scatter settings in this layer, or go back to the layer's"
    bl_options = {"REGISTER", "UNDO"}
    item: StringProperty(options={"HIDDEN"})
    is_collection: BoolProperty(options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.reso_scatter.terrain is not None and o.reso_scatter.collection is not None

    def execute(self, context):
        obj = context.active_object
        coll = obj.reso_scatter.collection
        item = (coll.children if self.is_collection else coll.objects).get(self.item)
        if item is None:
            return {"CANCELLED"}
        if item_entry(obj.reso_scatter, item) is None:
            set_item(obj, item)
        else:
            clear_item(obj, item)
        return {"FINISHED"}


def _draw_items(layout, s):
    layout.label(text="Items:")
    for item in source_items(s.collection):
        is_coll = isinstance(item, bpy.types.Collection)
        e = item_entry(s, item)
        box = layout.box()
        row = box.row()
        row.label(text=item.name, icon="OUTLINER_COLLECTION" if is_coll else "OBJECT_DATA")
        op = row.operator("resobuild.scatter_item", text="Use Layer's" if e is not None else "Own Settings",
                          icon="X" if e is not None else "ADD")
        op.item, op.is_collection = item.name, is_coll
        if e is None:
            continue
        for k in ITEM_SETTINGS:
            use = getattr(e, f"use_{k}")
            row = box.row(align=True)
            row.prop(e, f"use_{k}", text="")
            value = row.row(align=True)
            value.enabled = use
            value.prop(e if use else s, k)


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
    if s.collection is not None:
        _draw_items(col, s)


classes = (ScatterItem, ScatterSettings, RESOBUILD_OT_add_scatter, RESOBUILD_OT_scatter_item,
           RESOBUILD_OT_populate)
_HISTORY = (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.reso_scatter = PointerProperty(type=ScatterSettings)
    for handlers in _HISTORY:
        handlers.append(_on_history)


def unregister():
    for handlers in _HISTORY:
        if _on_history in handlers:
            handlers.remove(_on_history)
    del bpy.types.Object.reso_scatter
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
