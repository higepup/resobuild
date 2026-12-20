"""The Resonite World collection: things placed in the world by hand, shown in Blender, and moved from there.

Fetch World reads the world root's children and keeps a stand-in for each item in the `Resonite World` collection:

- procedural meshes (BoxMesh, SphereMesh, QuadMesh, ...) as the same shapes, at their renderer's place in the item;
- images (a mesh whose material shows a StaticTexture2D) as textured planes, the picture read from Resonite's own
  asset folders when it is there;
- Light components as Blender lamps (Live mode, so the range shows), turned off for the bake;
- anything else that renders as a wire box of its colliders, or a small cube when there are none.

Send Moves sends the place of stand-ins the user unlocked and moved: position, rotation and scale of the item's slot,
nothing else. ResoniteLink hides who spawned an item (RefIDs come as `Reso_` ids, there is no creator field), so
every stand-in starts locked.

Nothing is ever written into world items apart from those moves: no tags, no components, no removals. Slot ids
change between Resonite sessions, so stand-ins remember the item's name, a fingerprint of its components and its
place, and a fetch matches by id first, then by name and place.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field

import bpy
from mathutils import Matrix, Quaternion, Vector

from . import convert, reconnect
from .link import Link, LinkError, op_get_component, op_get_slot

COLLECTION = "Resonite World"
DEPTH = 4                 # levels under an item read for its renderers, lights and colliders
NEAR = 1.0                # metres: a stand-in whose slot id is gone takes a slot with its name this close
READBACK_DELAY = 0.25     # seconds between sending moves and reading them back
SYSTEM_NAMES = {"Assets", "Roles", "__TEMP", "Undo Manager"}
MARKER = "rb_world"       # ID property: "item" on a stand-in, "part" on its lamps and data; True on the collection

PROCEDURAL = {"BoxMesh", "SphereMesh", "IcoSphereMesh", "QuadMesh", "GridMesh", "CylinderMesh", "ConeMesh",
              "CapsuleMesh", "TorusMesh", "RingMesh"}
RENDERERS = {"MeshRenderer", "SkinnedMeshRenderer"}
COLLIDERS = {"BoxCollider", "SphereCollider", "CapsuleCollider", "CylinderCollider", "ConeCollider"}
TEXTURE_MEMBERS = ("Texture", "AlbedoTexture", "MainTexture", "EmissiveMap")
COLOUR_MEMBERS = ("TintColor", "AlbedoColor", "Color")


# ------------------------------------------------------------------------------------------- reading members
def short(type_name: str) -> str:
    """`[FrooxEngine]FrooxEngine.BoxMesh` -> `BoxMesh`; generic arguments are dropped."""
    t = type_name.split("<", 1)[0]
    return t.rsplit("]", 1)[-1].rsplit(".", 1)[-1]


def _types(slot) -> list[str]:
    return [c.get("componentType") or "" for c in slot.get("components") or []]


def _member(comp, name):
    m = (comp.get("members") or {}).get(name)
    return m if isinstance(m, dict) else {}


def _value(comp, name, default=None):
    v = _member(comp, name).get("value")
    return default if v is None else v


def _target(comp, name):
    return _member(comp, name).get("targetId")


def _vec(v, keys, default=0.0):
    return [float((v or {}).get(k, default)) for k in keys]


def _enabled(comp) -> bool:
    return _value(comp, "Enabled", True) is not False


def is_protoflux_node(type_name: str) -> bool:
    return type_name.startswith("[ProtoFluxBindings]")


# ------------------------------------------------------------------------------------------- what counts as an item
def skip_reason(slot, include_inactive=False, include_temporary=False) -> str | None:
    """Why a child of the world root gets no stand-in, or None if it gets one. Each rule is from what a live world
    holds at its root."""
    name = reconnect.val(slot, "name") or ""
    tag = reconnect.tag(slot)
    types = _types(slot)
    shorts = {short(t) for t in types}
    if tag == reconnect.ROOT_TAG or name.startswith("ResoBuild:"):
        return "ResoBuild build"            # sync owns these
    if "UserRoot" in shorts or name.startswith("User "):
        return "user"                       # each user's avatar, dash and tools
    if name in SYSTEM_NAMES or "UndoManager" in shorts:
        return "world system"               # assets, permission roles, temporary and undo slots
    if reconnect.val(slot, "isPersistent") is False and not include_temporary:
        return "not saved with the world"   # temporary things (users, __TEMP, Undo Manager)
    if reconnect.val(slot, "isActive") is False and not include_inactive:
        return "inactive"                   # switched off, so not seen in the world
    if tag == "Developer" or shorts & {"SceneInspector", "WorkerInspector"}:
        return "inspector"                  # the developer tool's inspectors (tagged Developer)
    if shorts & {"Canvas", "RectTransform"}:
        return "UI panel"                   # panels and UI pieces dropped at the root
    if any(is_protoflux_node(t) for t in types):
        return "ProtoFlux node"             # loose nodes: a node component on the slot itself
    return None


# ------------------------------------------------------------------------------------------- what an item holds
@dataclass
class Part:
    """One shape of an item: its kind, size, place in the item (a Resonite matrix) and look."""
    shape: str
    size: tuple
    matrix: Matrix
    colour: tuple = (0.8, 0.8, 0.8, 1.0)  # sRGB
    texture: str = ""                      # the texture's asset URL
    plane: bool = False                    # a quad or grid: a flat face with UVs


@dataclass
class Lamp:
    kind: str             # Point, Spot, Directional
    colour: tuple         # linear RGB
    intensity: float
    range: float          # metres in the world (Resonite multiplies Range by the slot's scale)
    angle: float
    shadows: bool
    matrix: Matrix        # place in the item (Resonite)


@dataclass
class Item:
    id: str
    name: str
    pos: tuple
    rot: tuple
    sca: tuple
    fingerprint: str
    parts: list = field(default_factory=list)
    lamps: list = field(default_factory=list)
    bounds: tuple | None = None   # (lo, hi) in the item, from its colliders
    renderers: int = 0

    @property
    def kind(self) -> str:
        if any(p.texture and p.plane for p in self.parts):
            return "image"
        if self.parts:
            return "shape"
        if self.renderers and self.bounds:
            return "bounds"
        if self.renderers:
            return "marker"
        return "light" if self.lamps else "empty"

    @property
    def place(self) -> Matrix:
        return reconnect.compose(self.pos, self.rot, self.sca)


def fingerprint(slot) -> str:
    """The item slot's own component types: they stay the same across sessions, unlike its id."""
    return hashlib.sha1("|".join(sorted(short(t) for t in _types(slot))).encode()).hexdigest()[:12]


def _place(slot):
    p, r, s = (reconnect.val(slot, k) or {} for k in ("position", "rotation", "scale"))
    return (tuple(_vec(p, "xyz")), tuple(_vec(r, "xyz") if r else (0.0, 0.0, 0.0)) + (float(r.get("w", 1.0)),),
            tuple(_vec(s, "xyz", 1.0)))


def _walk(tree):
    """(slot, matrix relative to the item) for the item and its active slots, as deep as read."""
    todo = [(tree, Matrix.Identity(4))]
    while todo:
        s, m = todo.pop()
        yield s, m
        for ch in s.get("children") or []:
            if reconnect.val(ch, "isActive") is not False:
                todo.append((ch, m @ reconnect.matrix(ch)))


def _quat(v) -> Quaternion:
    v = v or {}
    return Quaternion((float(v.get("w", 1.0)), float(v.get("x", 0.0)), float(v.get("y", 0.0)), float(v.get("z", 0.0))))


def _colour(c) -> tuple:
    """A colorX member as sRGB RGBA."""
    rgba = _vec(c, "rgba", 1.0)
    if str((c or {}).get("profile", "sRGB")).startswith("Linear"):
        rgba[:3] = [convert._linear_to_srgb(max(x, 0.0)) for x in rgba[:3]]
    return tuple(min(max(x, 0.0), 1.0) for x in rgba)


def _linear(c) -> tuple:
    rgb = _vec(c, "rgb", 1.0)
    if str((c or {}).get("profile", "sRGB")).startswith("Linear"):
        return tuple(rgb)
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in rgb)


def _shape(mesh) -> tuple[str, tuple, Matrix, bool] | None:
    """A procedural mesh component as (shape, size, its own rotation, flat); None for any other mesh."""
    kind = short(mesh.get("componentType") or "")
    if kind not in PROCEDURAL:
        return None
    turn = _quat(_value(mesh, "Rotation")).to_matrix().to_4x4()
    if kind == "BoxMesh":
        return "box", tuple(_vec(_value(mesh, "Size"), "xyz", 1.0)), Matrix.Identity(4), False
    if kind in ("SphereMesh", "IcoSphereMesh"):
        r = float(_value(mesh, "Radius", 0.5))
        return "sphere", (r, r, r), Matrix.Identity(4), False
    if kind in ("QuadMesh", "GridMesh"):
        w, h = _vec(_value(mesh, "Size"), "xy", 1.0)
        return "quad", (w, h), turn, True
    if kind == "RingMesh":
        d = 2 * float(_value(mesh, "OuterRadius", 0.5))
        return "quad", (d, d), turn, True
    if kind == "CylinderMesh":
        r = float(_value(mesh, "Radius", 0.5))
        return "cone", (r, r, float(_value(mesh, "Height", 1.0))), Matrix.Identity(4), False
    if kind == "ConeMesh":
        return "cone", (float(_value(mesh, "RadiusBase", 0.5)), float(_value(mesh, "RadiusTop", 0.0)),
                        float(_value(mesh, "Height", 1.0))), Matrix.Identity(4), False
    if kind == "CapsuleMesh":
        r = float(_value(mesh, "Radius", 0.5))
        return "sphere", (r, max(float(_value(mesh, "Height", 1.0)) / 2, r), r), Matrix.Identity(4), False
    # TorusMesh: a box around it
    a = float(_value(mesh, "MajorRadius", 0.5)) + float(_value(mesh, "MinorRadius", 0.1))
    return "box", (2 * a, 2 * float(_value(mesh, "MinorRadius", 0.1)), 2 * a), Matrix.Identity(4), False


def _collider_box(c) -> tuple | None:
    """A primitive collider's box (lo, hi) in its slot."""
    kind = short(c.get("componentType") or "")
    off = Vector(_vec(_value(c, "Offset"), "xyz"))
    if kind == "BoxCollider":
        half = Vector(_vec(_value(c, "Size"), "xyz", 1.0)) / 2
    elif kind == "SphereCollider":
        r = float(_value(c, "Radius", 0.5))
        half = Vector((r, r, r))
    elif kind in ("CapsuleCollider", "CylinderCollider", "ConeCollider"):
        r = float(_value(c, "Radius", 0.5))
        half = Vector((r, float(_value(c, "Height", 1.0)) / 2, r))
    else:
        return None
    return off - half, off + half


def _grow(bounds, box, m: Matrix):
    lo, hi = box
    pts = [m @ Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    a = Vector(tuple(min(p[i] for p in pts) for i in range(3)))
    b = Vector(tuple(max(p[i] for p in pts) for i in range(3)))
    if bounds is None:
        return a, b
    return (Vector(tuple(min(a[i], bounds[0][i]) for i in range(3))),
            Vector(tuple(max(b[i], bounds[1][i]) for i in range(3))))


def read_world(link, include_inactive=False, include_temporary=False):
    """The world root's items: ([Item], {reason: [names skipped]}). Reads only."""
    root = link.get_slot("Root", depth=1, components=True)
    kept, skipped = [], {}
    for s in root.get("children") or []:
        why = skip_reason(s, include_inactive, include_temporary)
        if why:
            skipped.setdefault(why, []).append(reconnect.val(s, "name") or "")
        else:
            kept.append(s)
    # an item can go between the two reads
    got = link.batch([op_get_slot(s["id"], DEPTH, True) for s in kept], allow_fail=set(range(len(kept))))
    trees = [(s, r.get("data")) for s, r in zip(kept, got) if r.get("success") and r.get("data")]
    comps = {c["id"]: c for _, t in trees for s, _ in _walk(t) for c in s.get("components") or []}

    def fetch(ids):
        ids = sorted({i for i in ids if i and i not in comps})
        if ids:
            res = link.batch([op_get_component(i) for i in ids], allow_fail=set(range(len(ids))))
            for i, r in zip(ids, res):
                if r.get("success") and r.get("data"):
                    comps[i] = r["data"]

    found = []  # (item, renderers [(renderer, matrix)], lights [(light, matrix)], colliders [(c, matrix)])
    for top, tree in trees:
        it = Item(tree["id"], reconnect.val(tree, "name") or "", *_place(tree), fingerprint(tree))
        rends, lights, cols = [], [], []
        for s, m in _walk(tree):
            particles = reconnect.tag(s) == "AUTO_INJECTED" or any(".PhotonDust." in t for t in _types(s))
            for c in s.get("components") or []:
                kind = short(c.get("componentType") or "")
                if not _enabled(c):
                    continue
                if kind in RENDERERS:
                    rends.append((c, m))
                elif kind == "Light" and not particles:  # a particle system's lights are templates
                    lights.append((c, m))
                elif kind in COLLIDERS:
                    cols.append((c, m))
        found.append((it, rends, lights, cols))
    fetch(_target(r, "Mesh") for _, rends, _, _ in found for r, _ in rends)
    first_mat = {}
    for _, rends, _, _ in found:
        for r, _ in rends:
            els = _member(r, "Materials").get("elements") or []
            first_mat[r["id"]] = next((e.get("targetId") for e in els if e.get("targetId")), None)
    fetch(first_mat.values())

    def texture_of(mat):
        for name in TEXTURE_MEMBERS:
            if _target(mat, name):
                return _target(mat, name)
        return None

    fetch(texture_of(comps[m]) for m in first_mat.values() if m in comps)

    items = []
    for it, rends, lights, cols in found:
        it.renderers = len(rends)
        for r, m in rends:
            mesh = comps.get(_target(r, "Mesh"))
            shape = _shape(mesh) if mesh else None
            if shape is None:
                continue
            kind, size, turn, flat = shape
            part = Part(kind, size, m @ turn, plane=flat)
            mat = comps.get(first_mat.get(r["id"]))
            if mat:
                col = next((_value(mat, n) for n in COLOUR_MEMBERS if isinstance(_value(mat, n), dict)), None)
                if col:
                    part.colour = _colour(col)
                tex = comps.get(texture_of(mat))
                if tex and short(tex.get("componentType") or "") == "StaticTexture2D":
                    part.texture = str(_value(tex, "URL", "") or "")
            it.parts.append(part)
        for c, m in lights:
            world = it.place @ m
            scale = max(sum(abs(v) for v in world.to_scale()) / 3, 1e-6)
            it.lamps.append(Lamp(str(_value(c, "LightType", "Point")), _linear(_value(c, "Color")),
                                 float(_value(c, "Intensity", 1.0)), float(_value(c, "Range", 10.0)) * scale,
                                 float(_value(c, "SpotAngle", 60.0)), str(_value(c, "ShadowType", "None")) != "None",
                                 m))
        for c, m in cols:
            box = _collider_box(c)
            if box:
                it.bounds = _grow(it.bounds, box, m)
        if it.renderers or it.lamps:
            items.append(it)
        else:
            skipped.setdefault("nothing to show", []).append(it.name)
    return items, skipped


# ------------------------------------------------------------------------------------------- pictures from Resonite
def default_folders() -> tuple[str, str]:
    """(data folder, cache folder) where Resonite keeps them by default on Windows."""
    home = os.path.expanduser("~")
    data = os.path.join(home, "AppData", "LocalLow", "Yellow Dog Man Studios", "Resonite")
    temp = os.environ.get("TEMP") or os.environ.get("TMP") or tempfile.gettempdir()
    return data, os.path.join(temp, "Yellow Dog Man Studios", "Resonite", "Cache")


IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga")


class Images:
    """Finds the file behind a texture URL in Resonite's own folders.

    `local://<machine>/<file>` is `<data>/Assets/<file>`. `resdb:///<sha256>.<ext>` names the file by its content:
    Resonite keeps downloads under other names, so files with that extension are hashed (once: the hashes are kept
    in a file in the temp folder, by name, size and time)."""

    INDEX = os.path.join(tempfile.gettempdir(), "resobuild_resonite_images.json")

    def __init__(self, data="", cache="", by_content=True):
        d, c = default_folders()
        self.folders = [f for f in (os.path.join(data or d, "Assets"), cache or c) if os.path.isdir(f)]
        self.by_content = by_content
        self._hashes: dict[str, dict] | None = None
        self._by_hash: dict[tuple, dict] = {}
        self.hashed = 0

    def find(self, url: str) -> str | None:
        if not url:
            return None
        name = url.rsplit("/", 1)[-1]
        if url.startswith("local://"):
            return next((p for f in self.folders if os.path.isfile(p := os.path.join(f, name))), None)
        if not url.startswith("resdb:///"):
            return None
        digest, ext = os.path.splitext(name)
        for f in self.folders:
            for n in (name, digest):
                if os.path.isfile(p := os.path.join(f, n)):
                    return p
        if not self.by_content or ext.lower() not in IMAGE_TYPES:
            return None
        return self._index(ext.lower()).get(digest.lower())

    def _index(self, ext: str) -> dict:
        if ext in self._by_hash:
            return self._by_hash[ext]
        if self._hashes is None:
            try:
                with open(self.INDEX, encoding="utf-8") as fh:
                    self._hashes = json.load(fh)
            except (OSError, ValueError):
                self._hashes = {}
        out = {}
        for folder in self.folders:
            for e in os.scandir(folder):
                if not e.name.lower().endswith(ext) or not e.is_file():
                    continue
                st = e.stat()
                key, stamp = e.path, [st.st_size, st.st_mtime_ns]
                known = self._hashes.get(key)
                if not known or known[:2] != stamp:
                    h = hashlib.sha256()
                    with open(e.path, "rb") as fh:
                        for block in iter(lambda: fh.read(1 << 20), b""):
                            h.update(block)
                    known = self._hashes[key] = stamp + [h.hexdigest()]
                    self.hashed += 1
                out[known[2]] = e.path
        if self.hashed:
            try:
                with open(self.INDEX, "w", encoding="utf-8") as fh:
                    json.dump(self._hashes, fh)
            except OSError:
                pass
        self._by_hash[ext] = out
        return out


def images(context=None) -> Images:
    prefs = (context or bpy.context).preferences.addons.get(__package__)
    p = prefs.preferences if prefs else None
    return Images(getattr(p, "resonite_data", ""), getattr(p, "resonite_cache", ""),
                  getattr(p, "search_by_content", True))


# ------------------------------------------------------------------------------------------- stand-ins in Blender
def clean_name(name: str) -> str:
    """Without rich-text tags and line breaks, short enough for a Blender name."""
    return " ".join(re.sub(r"<[^>]*>", "", name).split())[:56] or "Item"


def collection(scene, create=True):
    coll = next((c for c in bpy.data.collections if c.get(MARKER)), None)
    if coll is None and create:
        coll = bpy.data.collections.new(COLLECTION)
        coll[MARKER] = True
        coll.color_tag = "COLOR_05"
    if coll is not None and create and coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def is_world(obj) -> bool:
    """A stand-in or one of its lamps: never synced, analysed or baked as the user's own."""
    return bool(obj.get(MARKER))


def standins(scene=None) -> list:
    return [o for o in bpy.data.objects if o.get(MARKER) == "item"
            and (scene is None or o.name in scene.objects)]


def last_read(obj) -> Matrix:
    v = list(obj.reso_world.place)
    return reconnect.compose(v[:3], v[3:7], v[7:])


def pending(obj) -> bool:
    """An unlocked stand-in moved in Blender since the world's place was read."""
    w = obj.reso_world
    if not w.allow_moves or w.hide or w.status == "GONE":
        return False
    return not reconnect.same(convert.to_reso_matrix(obj.matrix_world), last_read(obj))


def _set_place(obj, pos, rot, sca):
    obj.reso_world.place = (*pos, *rot, *sca)
    obj.matrix_world = convert.from_reso_matrix(reconnect.compose(pos, rot, sca))


def _material(key, colour, path):
    name = f"RW {os.path.basename(path)}" if path else "RW #" + "".join(f"{round(c * 255):02x}" for c in colour)
    mat = bpy.data.materials.get(name)
    if mat is None or mat.get("rb_world_key") != key:
        mat = bpy.data.materials.new(name)
        mat["rb_world_key"] = key
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in colour[:3]]
        mat.diffuse_color = (*lin, 1.0)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
        if path and bsdf is not None:
            try:
                img = bpy.data.images.load(path, check_existing=True)
            except RuntimeError:
                img = None
            if img is not None:
                node = mat.node_tree.nodes.new("ShaderNodeTexImage")
                node.image = img
                mat.node_tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _quad_face(bm, part, layer):
    w, h = part.size
    corners = [((-w / 2, h / 2, 0), (0, 1)), ((w / 2, h / 2, 0), (1, 1)), ((w / 2, -h / 2, 0), (1, 0)),
               ((-w / 2, -h / 2, 0), (0, 0))]
    verts = [bm.verts.new(convert.C_INV @ (part.matrix @ Vector(p))) for p, _ in corners]
    # Resonite's quads face -Z; the axis change mirrors, so the corners go the other way round
    face = bm.faces.new(list(reversed(verts)))
    for loop, (_, uv) in zip(face.loops, reversed(corners)):
        loop[layer].uv = uv
    return [face]


def _solid(bm, part):
    import bmesh
    m = convert.from_reso_matrix(part.matrix)
    before = set(bm.faces)
    if part.shape == "box":
        sx, sy, sz = part.size
        bmesh.ops.create_cube(bm, size=1.0, matrix=m @ Matrix.Diagonal((abs(sx), abs(sz), abs(sy), 1.0)),
                              calc_uvs=True)
    elif part.shape == "sphere":
        rx, ry, rz = part.size
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0,
                                  matrix=m @ Matrix.Diagonal((rx, rz, ry, 1.0)), calc_uvs=True)
    elif part.shape == "cone":
        r1, r2, height = part.size
        bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=r1, radius2=r2, depth=height, matrix=m,
                              calc_uvs=True)
    return [f for f in bm.faces if f not in before]


def build_mesh(item: Item, finder: Images | None, name: str):
    """The item's shapes as one mesh in its own (Blender) space, or a box of its collider bounds."""
    import bmesh
    bm = bmesh.new()
    layer = bm.loops.layers.uv.new("UVMap")
    mats: list = []
    found = missing = 0
    parts = item.parts
    if not parts and item.bounds:
        lo, hi = item.bounds
        size = hi - lo
        parts = [Part("box", tuple(max(abs(v), 1e-3) for v in size),
                      Matrix.Translation((lo + hi) / 2))]
    for part in parts:
        faces = _quad_face(bm, part, layer) if part.plane else _solid(bm, part)
        path = finder.find(part.texture) if (finder and part.texture) else None
        if part.texture:
            found, missing = found + bool(path), missing + (not path)
        key = path or "#" + ",".join(f"{c:.3f}" for c in part.colour)
        mat = _material(key, part.colour, path)
        if mat not in mats:
            mats.append(mat)
        for f in faces:
            f.material_index = mats.index(mat)
    me = bpy.data.meshes.new(name)
    me[MARKER] = "part"
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    return me, found, missing


def lamp_colour(lamp: Lamp) -> tuple:
    return tuple(min(max(c, 0.0), 1.0) for c in lamp.colour)


def lamp_power(lamp: Lamp) -> float:
    """Blender power that gives this Resonite light back through lamps.live_light (its inverse)."""
    top = max(max(lamp_colour(lamp)), 1e-6)
    linear = max(lamp.intensity, 0.0) ** 2.2
    if lamp.kind == "Directional":
        return linear * math.pi / top
    reach = max(lamp.range, 1e-3)
    at = min(2.0, reach / 3)
    return linear * at ** 2 / (1 + 25 * at ** 2 / reach ** 2) * 4 * math.pi ** 2 / top


# a Resonite light shines along its slot's +Z, a Blender lamp along its -Z (see sync._lamp)
_TURN = reconnect.compose((0, 0, 0), (0.5 ** 0.5, 0, 0, 0.5 ** 0.5), (1, 1, 1))


def _make_lamps(obj, item: Item, coll):
    for ch in list(obj.children):
        if ch.get(MARKER) == "part":
            data = ch.data
            bpy.data.objects.remove(ch)
            if data is not None and data.users == 0:
                bpy.data.lights.remove(data)
    for k, lamp in enumerate(item.lamps):
        kind = {"Directional": "SUN", "Spot": "SPOT"}.get(lamp.kind, "POINT")
        data = bpy.data.lights.new(f"{obj.name} light {k + 1}", kind)
        data[MARKER] = "part"
        data.color = lamp_colour(lamp)
        data.energy = lamp_power(lamp)
        if kind == "SPOT":
            data.spot_size = math.radians(min(max(lamp.angle, 1.0), 180.0))
        for name, value in (("reso_light_mode", "LIVE"), ("reso_light_range", lamp.range),
                            ("reso_light_shadows", lamp.shadows)):
            if hasattr(data, name):
                setattr(data, name, value)
        ch = bpy.data.objects.new(data.name, data)
        ch[MARKER] = "part"
        coll.objects.link(ch)
        ch.parent = obj
        ch.matrix_parent_inverse = Matrix.Identity(4)
        ch.matrix_basis = convert.from_reso_matrix(lamp.matrix @ _TURN.inverted())
        ch.hide_select = True
        _lock(ch, True)


def _lock(obj, on):
    obj.lock_location = obj.lock_rotation = obj.lock_scale = (on, on, on)
    obj.lock_rotation_w = on


def _sync_flags(obj):
    """Locks, viewport and render visibility from the stand-in's settings, on it and its lamps."""
    w = obj.reso_world
    _lock(obj, not w.allow_moves or w.status == "GONE")
    for o in [obj] + [c for c in obj.children if c.get(MARKER) == "part"]:
        o.hide_viewport = w.hide
        o.hide_render = not w.in_bake


def _rebuild(obj, item: Item, finder, coll):
    """Give a stand-in the look of `item`; a mesh object becomes an empty or back when needed. Returns the
    (possibly new) object and the textures (found, missing)."""
    want_mesh = bool(item.parts or item.bounds)
    found = missing = 0
    data = None
    if want_mesh:
        data, found, missing = build_mesh(item, finder, clean_name(item.name))
    if obj is not None and (obj.type == "MESH") != want_mesh:
        new = bpy.data.objects.new(obj.name, data)
        for key in ("slot_id", "slot_name", "path", "fingerprint", "allow_moves", "hide", "in_bake", "status"):
            setattr(new.reso_world, key, getattr(obj.reso_world, key))
        new.reso_world.place = tuple(obj.reso_world.place)
        new.rotation_mode = "QUATERNION"
        new.matrix_world = obj.matrix_world
        name = obj.name
        bpy.data.objects.remove(obj)  # its lamps go with _make_lamps below
        obj = new
        obj.name = name
        obj[MARKER] = "item"
        coll.objects.link(obj)
    elif obj is not None and want_mesh:
        old = obj.data
        obj.data = data
        if old is not None and old.users == 0:
            bpy.data.meshes.remove(old)
    if obj is None:
        obj = bpy.data.objects.new(clean_name(item.name), data)
        obj[MARKER] = "item"
        obj.rotation_mode = "QUATERNION"
        coll.objects.link(obj)
    if want_mesh:
        obj.display_type = "TEXTURED" if item.parts else "WIRE"
    else:
        obj.empty_display_type = "CUBE" if item.renderers else "PLAIN_AXES"
        obj.empty_display_size = 0.05 if item.renderers else 0.2
    _make_lamps(obj, item, coll)
    w = obj.reso_world
    w.slot_id, w.slot_name, w.path, w.fingerprint, w.kind = item.id, item.name, "Root", item.fingerprint, item.kind
    return obj, found, missing


def match(items: list, objs: list) -> dict:
    """{item id: stand-in}: by slot id (with the same name), then by name and fingerprint, the nearest one, within
    NEAR metres or when it is the only candidate either way."""
    out, taken = {}, set()
    by_id = {it.id: it for it in items}
    for o in objs:
        it = by_id.get(o.reso_world.slot_id)
        if it is not None and it.name == o.reso_world.slot_name and it.id not in out:
            out[it.id] = o
            taken.add(o.name)
    rest = [it for it in items if it.id not in out]
    for it in rest:
        cands = [o for o in objs if o.name not in taken and o.reso_world.slot_name == it.name
                 and o.reso_world.fingerprint == it.fingerprint]
        if not cands:
            continue
        at = Vector(it.pos)

        def dist(o):
            return (Vector(o.reso_world.place[:3]) - at).length

        best = min(cands, key=dist)
        twins = [x for x in rest if x.name == it.name and x.fingerprint == it.fingerprint]
        if dist(best) <= NEAR or (len(cands) == 1 and len(twins) == 1):
            out[it.id] = best
            taken.add(best.name)
    return out


def fetch(context, url: str, log=print, link=None) -> dict:
    """Read the world and bring the Resonite World collection up to date. Returns a report."""
    scene = context.scene
    if link is None:
        with Link(url) as lk:
            items, skipped = read_world(lk, scene.reso_world_inactive, scene.reso_world_temporary)
    else:
        items, skipped = read_world(link, scene.reso_world_inactive, scene.reso_world_temporary)
    coll = collection(scene)
    finder = images(context)
    objs = standins()
    pairs = match(items, objs)
    report = {"items": len(items), "new": 0, "moved in Resonite": 0, "gone": 0, "images found": 0,
              "images missing": 0, "conflicts": [], "skipped": {k: len(v) for k, v in skipped.items()}}
    seen = set()
    for it in items:
        obj = pairs.get(it.id)
        old = obj is not None
        if old:
            w = obj.reso_world
            ours = pending(obj)
            moved = not reconnect.same(it.place, last_read(obj))
            keep = obj.matrix_world.copy() if (ours and not moved) else None
            if moved:
                report["moved in Resonite"] += 1
                if ours:
                    report["conflicts"].append(it.name)
                    log(f"{it.name}: moved in Resonite and in Blender; Resonite's place kept")
            if w.status == "GONE":
                w.status = "OK"
        obj, found, missing = _rebuild(obj, it, finder, coll)
        report["images found"] += found
        report["images missing"] += missing
        if not old:
            report["new"] += 1
            obj.reso_world.allow_moves = False
            obj.reso_world.in_bake = False
        _set_place(obj, it.pos, it.rot, it.sca)
        if old and keep is not None:
            obj.matrix_world = keep  # an unsent Blender move stays
        _sync_flags(obj)
        seen.add(obj.name)
    for o in standins():
        if o.name not in seen and o.name in coll.objects and o.reso_world.status != "GONE":
            o.reso_world.status = "GONE"
            _sync_flags(o)
            report["gone"] += 1
    if finder.hashed:
        log(f"hashed {finder.hashed} picture files in Resonite's folders to find cloud pictures (kept for next time)")
    scene.reso_world_when = time.strftime("%H:%M")
    return report


def send_moves(context, url: str, log=print, link=None) -> dict:
    """Send the place of every unlocked stand-in moved in Blender. Each is read first (skipped if it is gone or was
    moved in Resonite since the fetch) and again afterwards (a place that didn't stick locks it: it moves itself)."""
    if link is None:
        with Link(url) as lk:
            return send_moves(context, url, log, lk)
    todo = [o for o in standins(context.scene) if pending(o)]
    report = {"sent": 0, "gone": [], "moved in Resonite": [], "moves itself": []}
    if not todo:
        return report
    before = link.batch([op_get_slot(o.reso_world.slot_id) for o in todo], allow_fail=set(range(len(todo))))
    go = []
    for o, r in zip(todo, before):
        s = r.get("data") if r.get("success") else None
        w = o.reso_world
        if not s or reconnect.val(s, "name") != w.slot_name or (s.get("parent") or {}).get("targetId") != "Root":
            report["gone"].append(o.name)
            log(f"{o.name}: no longer at the world root; not sent")
            continue
        if not reconnect.same(reconnect.matrix(s), last_read(o)):
            report["moved in Resonite"].append(o.name)
            log(f"{o.name}: moved in Resonite since the fetch; not sent (Fetch World first)")
            continue
        pos, rot, sca = convert.transform(o.matrix_world)
        go.append((o, pos, rot, sca))
    if not go:
        return report
    q = link.queue()
    for o, pos, rot, sca in go:
        q.update_slot(o.reso_world.slot_id, position=pos, rotation=rot, scale=sca)
    q.flush()
    report["sent"] = len(go)
    if READBACK_DELAY:
        time.sleep(READBACK_DELAY)
    after = link.batch([op_get_slot(o.reso_world.slot_id) for o, *_ in go], allow_fail=set(range(len(go))))
    for (o, pos, rot, sca), r in zip(go, after):
        s = r.get("data") if r.get("success") else None
        now = _place(s) if s else (pos, rot, sca)
        if not reconnect.same(reconnect.compose(*now), reconnect.compose(pos, rot, sca)):
            report["moves itself"].append(o.name)
            log(f"{o.name}: the place didn't stick (driven, physics or held); locked")
            o.reso_world.status = "MOVES_ITSELF"
            o.reso_world.allow_moves = False
        _set_place(o, *now)
        _sync_flags(o)
    return report


def clear_gone(scene) -> int:
    """Remove the stand-ins of items no longer in the world (only from Blender)."""
    gone = [o for o in standins(scene) if o.reso_world.status == "GONE"]
    for o in gone:
        for ch in list(o.children):
            if ch.get(MARKER) == "part":
                bpy.data.objects.remove(ch)
        bpy.data.objects.remove(o)
    return len(gone)


def summary(scene) -> dict:
    objs = standins(scene)
    return {"items": len(objs), "unlocked": sum(o.reso_world.allow_moves for o in objs),
            "pending": sum(pending(o) for o in objs), "gone": sum(o.reso_world.status == "GONE" for o in objs)}


def report_text(report: dict) -> str:
    parts = []
    for k, v in report.items():
        if isinstance(v, dict):
            v = sum(v.values())
            k = "skipped"
        elif isinstance(v, list):
            v = len(v)
        if v:
            parts.append(f"{k} {v}")
    return ", ".join(parts) or "nothing to do"


# ------------------------------------------------------------------------------------------- settings and UI
def _on_flags(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and obj.get(MARKER) == "item":
        _sync_flags(obj)


class WorldItem(bpy.types.PropertyGroup):
    slot_id: bpy.props.StringProperty(name="Slot ID", description="The item's slot in this Resonite session")
    slot_name: bpy.props.StringProperty(name="Slot Name")
    path: bpy.props.StringProperty(name="Path", description="The item's parents in the world")
    fingerprint: bpy.props.StringProperty(name="Fingerprint", description="Its component types, to find it again")
    kind: bpy.props.StringProperty(name="Kind")
    place: bpy.props.FloatVectorProperty(name="Place", size=10,
                                         description="Position, rotation and scale in Resonite when last read")
    allow_moves: bpy.props.BoolProperty(
        name="Allow Moves", default=False, update=_on_flags,
        description="Send this item's place to Resonite with Send Moves. Off: read-only, Resonite's place wins")
    hide: bpy.props.BoolProperty(name="Hide", default=False, update=_on_flags,
                                 description="Hide in Blender; fetches keep it hidden and moves are not sent")
    in_bake: bpy.props.BoolProperty(
        name="In Bake", default=False, update=_on_flags,
        description="Let the light bake see this item: its shapes cast shadows and its lights count as Live lamps")
    status: bpy.props.EnumProperty(name="Status", default="OK", items=[
        ("OK", "In the World", ""), ("GONE", "Gone", "Not at the world root at the last fetch"),
        ("MOVES_ITSELF", "Moves Itself", "A place sent didn't stick (driven, physics or held)")])


class RESOBUILD_AP_prefs(bpy.types.AddonPreferences):
    bl_idname = __package__

    resonite_data: bpy.props.StringProperty(
        name="Resonite Data Folder", subtype="DIR_PATH",
        description="Where Resonite keeps its local database and Assets folder (empty: the default location)")
    resonite_cache: bpy.props.StringProperty(
        name="Resonite Cache Folder", subtype="DIR_PATH",
        description="Resonite's asset cache (empty: the default location)")
    search_by_content: bpy.props.BoolProperty(
        name="Find Cloud Images by Content", default=True,
        description="Hash image files in those folders to find resdb:/// pictures. Slow once, then remembered")

    def draw(self, context):
        col = self.layout.column()
        data, cache = default_folders()
        col.prop(self, "resonite_data")
        if not self.resonite_data:
            col.label(text=f"Default: {data}")
        col.prop(self, "resonite_cache")
        if not self.resonite_cache:
            col.label(text=f"Default: {cache}")
        col.prop(self, "search_by_content")


def _url(context):
    return context.scene.reso_url


class RESOBUILD_OT_world_fetch(bpy.types.Operator):
    bl_idname = "resobuild.world_fetch"
    bl_label = "Fetch World"
    bl_description = ("Read what is in the Resonite world (not ResoBuild's builds) into the Resonite World "
                      "collection. Reads only")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        notes = []
        try:
            report = fetch(context, _url(context), notes.append)
        except (OSError, LinkError) as e:
            context.scene.reso_world_status = f"ResoniteLink: {e}"
            self.report({"ERROR"}, context.scene.reso_world_status)
            return {"CANCELLED"}
        for n in notes:
            self.report({"WARNING"}, n)
        context.scene.reso_world_status = "Fetched: " + report_text(report)
        self.report({"INFO"}, context.scene.reso_world_status)
        return {"FINISHED"}


class RESOBUILD_OT_world_send(bpy.types.Operator):
    bl_idname = "resobuild.world_send"
    bl_label = "Send Moves"
    bl_description = "Send the place of unlocked items moved in Blender to Resonite (position, rotation, scale)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        notes = []
        try:
            report = send_moves(context, _url(context), notes.append)
        except (OSError, LinkError) as e:
            context.scene.reso_world_status = f"ResoniteLink: {e}"
            self.report({"ERROR"}, context.scene.reso_world_status)
            return {"CANCELLED"}
        for n in notes:
            self.report({"WARNING"}, n)
        context.scene.reso_world_status = "Sent: " + report_text(report)
        self.report({"INFO"}, context.scene.reso_world_status)
        return {"FINISHED"}


class RESOBUILD_OT_world_select(bpy.types.Operator):
    bl_idname = "resobuild.world_select"
    bl_label = "Select Item"
    bl_description = "Select this item's stand-in"
    name: bpy.props.StringProperty()

    def execute(self, context):
        obj = bpy.data.objects.get(self.name)
        if obj is None or obj.name not in context.view_layer.objects:
            return {"CANCELLED"}
        for o in context.view_layer.objects.selected:
            o.select_set(False)
        if obj.visible_get():
            obj.select_set(True)
        context.view_layer.objects.active = obj
        return {"FINISHED"}


class RESOBUILD_OT_world_clear_gone(bpy.types.Operator):
    bl_idname = "resobuild.world_clear_gone"
    bl_label = "Remove Gone"
    bl_description = "Remove the stand-ins of items that were no longer in the world (in Blender only)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        self.report({"INFO"}, f"{clear_gone(context.scene)} stand-in(s) removed")
        return {"FINISHED"}


_STATUS_ICON = {"OK": "BLANK1", "GONE": "GHOST_DISABLED", "MOVES_ITSELF": "DRIVER"}


class RESOBUILD_PT_world(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ResoBuild"
    bl_label = "Resonite World"
    bl_parent_id = "RESOBUILD_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        from . import ui
        scene = context.scene
        ui.header_icon(self.layout, scene.reso_world_status.startswith("ResoniteLink:"))

    def draw(self, context):
        from . import ui
        layout, scene = self.layout, context.scene
        s = summary(scene)
        col = ui.section(layout, "Fetch and Send", "WORLD")
        row = col.row(align=True)
        row.scale_y = 1.3
        row.operator("resobuild.world_fetch", icon="IMPORT")
        row.operator("resobuild.world_send", icon="EXPORT", text=f"Send Moves ({s['pending']})")
        row = col.row(align=True)
        row.prop(scene, "reso_world_inactive", toggle=True)
        row.prop(scene, "reso_world_temporary", toggle=True)
        when = f", fetched {scene.reso_world_when}" if scene.reso_world_when else ""
        col.label(text=f"{s['items']} items, {s['unlocked']} unlocked, {s['pending']} pending{when}")
        if scene.reso_world_status:
            if scene.reso_world_status.startswith("ResoniteLink:"):
                ui.warn(col, scene.reso_world_status)
            else:
                col.label(text=scene.reso_world_status, icon="CHECKMARK")
        if s["gone"]:
            row = col.row()
            row.alert = True
            row.label(text=f"{s['gone']} item(s) gone from the world", icon="GHOST_DISABLED")
            row.operator("resobuild.world_clear_gone", icon="TRASH")
        objs = sorted(standins(scene), key=lambda o: (o.reso_world.hide, o.name.lower()))
        if not objs:
            return
        layout = ui.section(layout, "Items", "OUTLINER")
        layout.prop(scene, "reso_world_filter", text="", icon="VIEWZOOM")
        text = scene.reso_world_filter.lower()
        shown = [o for o in objs if text in o.name.lower()]
        col = layout.column(align=True)
        for o in shown[:scene.reso_world_rows]:
            w = o.reso_world
            row = col.row(align=True)
            row.operator("resobuild.world_select", text=o.name + (" *" if pending(o) else ""),
                         icon=_STATUS_ICON.get(w.status, "BLANK1"), emboss=False).name = o.name
            row.prop(w, "allow_moves", text="", icon="UNLOCKED" if w.allow_moves else "LOCKED", emboss=False)
            row.prop(w, "hide", text="", icon="HIDE_ON" if w.hide else "HIDE_OFF", emboss=False)
            row.prop(w, "in_bake", text="", icon="LIGHT_SUN" if w.in_bake else "SHADING_BBOX", emboss=False)
        if len(shown) > scene.reso_world_rows:
            col.label(text=f"... {len(shown) - scene.reso_world_rows} more")
        layout.prop(scene, "reso_world_rows")
        obj = context.active_object
        if obj is not None and obj.get(MARKER) == "item":
            box = self.layout.box().column(align=True)
            w = obj.reso_world
            box.label(text=w.slot_name[:60] or obj.name, icon="WORLD")
            box.label(text=f"{w.kind}, {w.bl_rna.properties['status'].enum_items[w.status].name}")
            box.prop(w, "allow_moves")
            box.prop(w, "hide")
            box.prop(w, "in_bake")


classes = (WorldItem, RESOBUILD_AP_prefs, RESOBUILD_OT_world_fetch, RESOBUILD_OT_world_send,
           RESOBUILD_OT_world_select, RESOBUILD_OT_world_clear_gone)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    S, P = bpy.types.Scene, bpy.props
    bpy.types.Object.reso_world = P.PointerProperty(type=WorldItem)
    S.reso_world_inactive = P.BoolProperty(name="Inactive", default=False,
                                           description="Fetch World also shows items that are switched off")
    S.reso_world_temporary = P.BoolProperty(name="Temporary", default=False,
                                            description="Fetch World also shows items not saved with the world")
    S.reso_world_filter = P.StringProperty(name="Filter", options={"TEXTEDIT_UPDATE"},
                                           description="Only list items whose name has this text")
    S.reso_world_rows = P.IntProperty(name="Rows", default=15, min=1, max=200, description="How many to list")
    S.reso_world_status = P.StringProperty(name="Status", options={"SKIP_SAVE"})
    S.reso_world_when = P.StringProperty(name="Last Fetch")


def unregister():
    S = bpy.types.Scene
    for name in ("reso_world_when", "reso_world_status", "reso_world_rows", "reso_world_filter",
                 "reso_world_temporary", "reso_world_inactive"):
        delattr(S, name)
    del bpy.types.Object.reso_world
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
