"""Texture atlases: the textures of a group of objects put together at sync, so Resonite has fewer textures, materials
and draw calls. Blender's meshes, UVs, materials and images are never changed.

A group lives on the scene (`Scene.reso_atlas_groups`) and an object names its group by uid (`Object.reso_atlas_group`),
like light groups. At each sync `build()` makes a `Plan` per group:

- Each material of the members becomes a rect in an atlas of its kind (lit or unlit, Closest or Linear, opaque, cutout
  or transparent), with its colour multiplied into the pixels; a material without a texture becomes a small swatch of
  its colour. Identical (texture, colour) pairs share a rect. The packing is atlaspack's.
- Left out, keeping their own texture and material: materials whose UVs leave 0-1 on any member (the texture repeats),
  scrolling materials, textures larger than a page. Terrain, scatter, water and colliders can't join a group.
- `Plan.remap()` moves the texture UVs of atlased faces into their rect and marks the faces with an atlas code
  (`code()`), which sync turns into the atlas material (or its baked-light version).
- With Merge Meshes, the members become one mesh on one slot (`rb:atlas:<group uid>:<hash>`), in the build root's
  space. Members that can't be merged stay separate objects. With Merged Collider, all of that mesh collides; without
  it, only the members whose Collider is Mesh.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid

import bpy
import numpy as np

from . import atlaspack, convert, lightbake, pan
from .atlaspack import Item

P = bpy.props
SIZES = (1024, 2048, 4096)
BASE = 1 << 20   # submesh codes from here on are atlas materials: BASE + k * _K + (slot + 1) * 2 + only
_K = 4096
BLEND_TEXT = {"O": "", "C": ", cutout", "A": ", transparent"}


def code(k, slot, only):
    """The submesh code of atlas material k. slot: the original material slot, when the faces need their own baked
    material (a light map per material), else -1. only: shown with baked light only (lightbake.ONLY)."""
    return BASE + k * _K + (np.asarray(slot) + 1) * 2 + np.asarray(only, np.int64)


def decode(c: int) -> tuple[int, int, bool]:
    """(atlas material, original slot or -1, baked light only) of a submesh code."""
    c = int(c) - BASE
    return c // _K, (c % _K) // 2 - 1, bool(c % 2)


def can_atlas(obj) -> bool:
    """Meshes with materials of their own: not terrain, scatter, water or colliders (like baked light)."""
    return lightbake.can_bake(obj) and not obj.get("reso_water_of")


def kind_text(kind) -> str:
    unlit, point, blend = kind
    return f"{'unlit' if unlit else 'lit'}, {'Closest' if point else 'Linear'}{BLEND_TEXT[blend]}"


def _h(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------- what sync sends
class AtlasMaterial:
    """One page of one kind of a group's atlas, as one Resonite material with white colour."""

    def __init__(self, plan, kind, index, page):
        self.plan, self.kind, self.index, self.page = plan, kind, index, page
        self.unlit, self.point, blend = kind
        self.alpha_clip, self.alpha_blend = blend == "C", blend == "A"
        self.color = (1.0, 1.0, 1.0, 1.0)
        self.uid = f"{plan.uid}a{'U' if self.unlit else 'L'}{'P' if self.point else 'B'}{blend}{index}"
        self.name = f"{plan.name} atlas ({kind_text(kind)}) {index + 1}"

    @property
    def bakes(self) -> bool:
        """Whether it can show baked light (lightbake.material_bakes)."""
        return not (self.unlit or self.alpha_blend)

    @property
    def path(self) -> str:
        return self.plan.page_file(self)


_files: dict[str, str] = {}      # page digest -> PNG written for it
_bounds: dict[str, tuple] = {}   # object uid -> (edit number, {slot: UV bounds})
_status: dict[str, dict] = {}    # group uid -> Plan.summary() of the last sync, Analyze or Check


def forget():
    """Another file was opened."""
    _bounds.clear()
    _status.clear()


def uv_bounds(obj, depsgraph) -> dict:
    """{material slot: (lowest u, lowest v, highest u, highest v)} of the texture UVs of the evaluated mesh. Kept while
    change tracking says the object wasn't edited."""
    from . import sync
    uid = convert.setting(obj, "reso_uid", "")
    keep = bool(uid) and sync._tracking
    hit = _bounds.get(uid) if keep else None
    if hit is not None and sync._edited.get(uid, 0) <= hit[0]:
        return hit[1]
    seq = sync._seq
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        n, nl = len(me.polygons), len(me.loops)
        mat, count = np.empty(n, np.int32), np.empty(n, np.int32)
        me.polygons.foreach_get("material_index", mat)
        me.polygons.foreach_get("loop_total", count)
        start = np.empty(n, np.int32)
        me.polygons.foreach_get("loop_start", start)
        layer = convert.base_uv_layer(me)
        uv = np.zeros((nl, 2), np.float32)
        if layer is not None:
            flat = np.empty(nl * 2, np.float32)
            layer.data.foreach_get("uv", flat)
            uv = flat.reshape(-1, 2)
        order = np.argsort(start, kind="stable")  # a polygon's corners follow each other
        loop_mat = np.repeat(mat[order], count[order])
        out = {}
        for i in np.unique(mat):
            u = uv[loop_mat == i]
            if len(u):
                lo, hi = u.min(axis=0), u.max(axis=0)
                out[int(i)] = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    finally:
        ev.to_mesh_clear()
    if keep:
        _bounds[uid] = (seq, out)
    return out


def _image_key(img) -> str:
    """The content of an image as sync sends it."""
    from .sync import _file_hash
    return _file_hash(convert.image_file(img))


def _pixels(img) -> np.ndarray:
    w, h = img.size
    c = img.channels
    px = np.empty(w * h * c, np.float32)
    img.pixels.foreach_get(px)
    return atlaspack.to_rgba8(px.reshape(h, w, c), c)


def _bake_key(obj):
    """Which bake an object's light comes from: members of one merged mesh must share it."""
    from . import vertexlight
    found = lightbake.images(obj)
    if found is not None:
        return ("split",) if len(getattr(obj, "reso_lightmaps", ())) else ("map", found[0]["rb_light_uid"])
    uid = vertexlight.light(obj)
    return ("vertex", uid) if uid else ("none",)


class Plan:
    """What a group's atlas is this sync: rects, pages and materials, what is left out and why, what is merged."""

    def __init__(self, group, members, depsgraph):
        self.name, self.uid = group.name, group.uid
        self.size, self.merge = int(group.size), bool(group.merge)
        self.collide = self.merge and bool(group.collide)  # the whole merged mesh collides
        self.pads = {False: int(group.padding), True: -(-int(group.padding) // 2)}  # Linear, Closest
        self.objects_left = {o.name: "terrain, scatter, water and colliders keep their own materials"
                             for o in members if not can_atlas(o)}
        self.members = [o for o in members if can_atlas(o)]
        self.left: dict[str, str] = {}          # material name -> why it keeps its own texture
        self.of: dict = {}                      # material -> (atlas material index, rect index)
        self.items: list[Item] = []
        self.sources: dict = {}                 # item key -> (image or None, colour)
        self.materials: list[AtlasMaterial] = []
        self._keys: dict = {}                   # image -> its content (_image_key), read once per sync
        self.split = sorted(o.name for o in self.members if _bake_key(o) == ("split",))
        self._plan_atlas(depsgraph)
        self.merged, self.hidden, self.separate = [], [], {}
        if self.merge:
            self._plan_merge()
        self.xf = np.array([atlaspack.uv_transform(it, self.materials[k].page)
                            for it, k in ((it, self._item_material[id(it)]) for it in self.items)], np.float64) \
            if self.items else np.zeros((0, 4))
        self.digest = _h(self.size, self.pads, sorted((m.name if m else "", k, r) for m, (k, r) in self.of.items()),
                         [[round(v, 9) for v in row] for row in self.xf.tolist()],
                         [(am.uid, am.page.w, am.page.h) for am in self.materials])

    # ---------------------------------------------------------------- the atlas
    def _plan_atlas(self, depsgraph):
        uses: dict = {}
        for o in self.members:
            for i, m in enumerate([convert.slot_material(s) for s in o.material_slots] or [None]):
                uses.setdefault(m, []).append((o, i))
        infos = {m: convert.material_info(m) for m in sorted(uses, key=lambda m: m.name if m else "")}
        cand = {}
        for m, info in infos.items():
            name = info.name
            if info.image is not None and pan.settings(m):
                self.left[name] = "scrolls"
            elif info.image is not None and min(info.image.size) == 0:
                self.left[name] = "its image has no pixels"
            else:
                cand[m] = info
        for m in [m for m, info in cand.items() if info.image is not None]:
            for o, i in uses[m]:
                b = uv_bounds(o, depsgraph).get(i)
                if b is not None and not atlaspack.inside(b[:2], b[2:]):
                    self.left[cand.pop(m).name] = f"its texture repeats on {o.name}"
                    break
        # a colour swatch looks the same filtered either way: it goes with the textures of its kind, Closest first
        filters: dict = {}
        for info in cand.values():
            if info.image is not None:
                filters.setdefault((info.unlit, self._blend(info)), set()).add(info.point_filter)
        kinds: dict = {}  # kind -> {item key: Item}
        wants: dict = {}  # material -> (kind, item key)
        for m, info in cand.items():
            blend = self._blend(info)
            if info.image is not None:
                kind = (bool(info.unlit), bool(info.point_filter), blend)
                tint = tuple(round(float(c), 5) for c in info.color)
                key = ("tex", self._key(info.image), tint)
                size = tuple(info.image.size)
                self.sources[key] = (info.image, tint)
            else:
                kind = (bool(info.unlit), True in filters.get((info.unlit, blend), {True}), blend)
                key = ("col", tuple(round(float(c), 5) for c in info.color))
                size = (atlaspack.SWATCH, atlaspack.SWATCH)
                self.sources[key] = (None, key[1])
            items = kinds.setdefault(kind, {})
            if key not in items:
                items[key] = Item(key, *size, swatch=info.image is None)
            wants[m] = (kind, key)
        self._item_material = {}
        for kind in sorted(kinds):
            items = list(kinds[kind].values())
            pages = atlaspack.pack(items, self.size, self.pads[kind[1]])
            first = len(self.materials)
            for n, page in enumerate(pages):
                self.materials.append(AtlasMaterial(self, kind, n, page))
            for it in items:
                if it.page >= 0:
                    self._item_material[id(it)] = first + it.page
                    self.items.append(it)
        index = {id(it): r for r, it in enumerate(self.items)}
        for m, (kind, key) in wants.items():
            it = kinds[kind][key]
            if it.page < 0:
                self.left[cand[m].name] = f"its texture is larger than {self.size}"
            else:
                self.of[m] = (self._item_material[id(it)], index[id(it)])

    def _key(self, img) -> str:
        if img not in self._keys:
            self._keys[img] = _image_key(img)
        return self._keys[img]

    @staticmethod
    def _blend(info) -> str:
        return "A" if info.alpha_blend else "C" if info.alpha_clip else "O"

    def material_for(self, mat):
        """The atlas material a Blender material's faces get, or None when it keeps its own."""
        found = self.of.get(mat)
        return self.materials[found[0]] if found else None

    def page_file(self, am: AtlasMaterial) -> str:
        """The page as a PNG (made once per content)."""
        page, pad = am.page, self.pads[am.point]
        opaque = am.kind[2] == "O"
        key = _h(page.w, page.h, [(it.x, it.y, it.w, it.h, it.key) for it in page.items], pad, opaque)
        path = _files.get(key)
        if path is None or not os.path.isfile(path):
            pixels = {}
            for it in page.items:
                img, colour = self.sources[it.key]
                pixels[it.key] = atlaspack.swatch(colour) if img is None else atlaspack.tinted(_pixels(img), colour)
            path = _files[key] = convert.png_file(atlaspack.compose(page, pixels, pad, opaque))
        return path

    # ---------------------------------------------------------------- the UVs
    def remap(self, obj, a: convert.MeshArrays, split: bool = False) -> convert.MeshArrays:
        """The mesh with the texture UVs of atlased faces in their rects and those faces marked with atlas codes.
        Vertices shared by faces of different rects are split. split: the object has a light map per material, so
        each original material keeps its own baked material."""
        slots = [convert.slot_material(s) for s in obj.material_slots]
        tri = a.tri_mat.astype(np.int64)
        only = (tri >= lightbake.ONLY) & (tri < BASE)
        base = np.where(only, tri - lightbake.ONLY, tri)
        rect = np.full(len(tri), -1, np.int64)
        out = tri.copy()
        for i in np.unique(base):
            if i < 0 or i >= BASE:
                continue
            m = slots[i] if i < len(slots) else None
            if m is None and i < len(a.materials):
                m = a.materials[i]
            found = self.of.get(m)
            if found is None:
                continue
            sel = base == i
            rect[sel] = found[1]
            out[sel] = code(found[0], int(i) if split else -1, only[sel])
        if not (rect >= 0).any():
            return a
        keys = np.stack([a.tris.reshape(-1).astype(np.int64), np.repeat(rect, 3)], axis=1)
        uniq, inv = convert.unique_rows(keys)
        v, r = uniq[:, 0], uniq[:, 1]
        uv = a.uv[v].copy() if a.uv is not None else np.zeros((len(v), 2), np.float32)
        moved = r >= 0
        uv[moved] = atlaspack.remap(uv[moved], self.xf[r[moved]])
        return convert.MeshArrays(
            pos=a.pos[v], nor=a.nor[v], uv=uv, col=None if a.col is None else a.col[v],
            tris=inv.reshape(-1, 3).astype(np.int32), tri_mat=out.astype(np.int32), materials=a.materials,
            shapes=[(n, d[v]) for n, d in a.shapes], uv2=None if a.uv2 is None else a.uv2[v])

    # ---------------------------------------------------------------- merging
    def _plan_merge(self):
        from . import sync
        ok = []
        for o in self.members:
            if not sync.is_active(o):
                self.hidden.append(o)
            elif convert.shape_keys(o):
                self.separate[o.name] = "has shape keys"
            elif float(convert.setting(o, "reso_chunk", 0.0) or 0.0) > 0:
                self.separate[o.name] = "is split into chunks"
            elif str(convert.setting(o, "reso_collider", "none")).lower() not in ("none", "mesh"):
                self.separate[o.name] = "has a box collider"
            elif _bake_key(o) == ("split",):
                self.separate[o.name] = "has a light map per material"
            else:
                ok.append(o)
        keys = [_bake_key(o) for o in ok]
        if keys:
            common = max(dict.fromkeys(keys), key=keys.count)  # the most common; the first on a tie
            for o, k in zip(ok, keys):
                if k == common:
                    self.merged.append(o)
                else:
                    self.separate[o.name] = "is baked apart from the others"

    @property
    def absorbed(self) -> set:
        """Members that get no slot of their own: merged, or hidden while merging."""
        return set(self.merged) | set(self.hidden)

    # ---------------------------------------------------------------- the panel
    def summary(self) -> dict:
        """Plain values for the panel (no Blender data, so it outlives undo)."""
        def bpp(kind):
            return 4 if kind[1] else 0.5 if kind[2] == "O" else 1

        seen, before = {}, 0
        for m, (k, _) in self.of.items():
            img = convert.material_info(m).image
            if img is not None:
                key = (self._key(img), self.materials[k].point)
                if key not in seen:
                    seen[key] = atlaspack.vram(*img.size, bpp(self.materials[k].kind))
        before = sum(seen.values())
        return {"when": time.strftime("%H:%M"), "atlased": len(self.of),
                "textures": (len(seen), len(self.materials)),
                "memory": (before, sum(atlaspack.vram(am.page.w, am.page.h, bpp(am.kind)) for am in self.materials)),
                "pages": [(kind_text(am.kind), am.page.w, am.page.h) for am in self.materials],
                "left": sorted(self.left.items()), "objects_left": sorted(self.objects_left.items()),
                "merge": self.merge, "collide": self.collide, "merged": len(self.merged), "hidden": len(self.hidden),
                "separate": sorted(self.separate.items()), "split": self.split}


def build(scene, objs, depsgraph, only=None) -> list[Plan]:
    """The plans of the groups that have objects among `objs`. only: just this group uid."""
    groups = getattr(scene, "reso_atlas_groups", None)
    if not groups:
        return []
    by = {g.uid: [] for g in groups}
    for o in objs:
        u = convert.setting(o, "reso_atlas_group", "")
        if u in by:
            by[u].append(o)
    plans = []
    for g in groups:
        if by[g.uid] and only in (None, g.uid):
            p = Plan(g, sorted(by[g.uid], key=lambda o: o.name), depsgraph)
            _status[g.uid] = p.summary()
            plans.append(p)
    return plans


# ------------------------------------------------------------------------------------------- merged meshes
def to_world(a: convert.MeshArrays, m) -> convert.MeshArrays:
    """A mesh moved by a 4x4 matrix in Resonite's axes (convert.to_reso_matrix of the object's world matrix).
    A mirroring matrix turns the triangles round so their fronts stay in front."""
    m = np.array(m, np.float64)
    r = m[:3, :3]
    nor = a.nor.astype(np.float64) @ np.linalg.inv(r)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-12)
    tris = a.tris[:, [0, 2, 1]] if np.linalg.det(r) < 0 else a.tris
    return convert.MeshArrays(pos=(a.pos.astype(np.float64) @ r.T + m[:3, 3]).astype(np.float32),
                              nor=nor.astype(np.float32), uv=a.uv, col=a.col, tris=tris, tri_mat=a.tri_mat,
                              materials=a.materials, uv2=a.uv2)


def concat(parts: list) -> convert.MeshArrays:
    """One mesh of several (their tri_mat already global). Missing UVs are 0, missing colours white."""
    n = [len(p.pos) for p in parts]
    starts = np.cumsum([0] + n[:-1])

    def channel(name, width, fill):
        if all(getattr(p, name) is None for p in parts):
            return None
        return np.concatenate([getattr(p, name) if getattr(p, name) is not None else np.full((k, width), fill, np.float32)
                               for p, k in zip(parts, n)]).astype(np.float32)

    uv2 = channel("uv2", 2, 0.0)
    uv = channel("uv", 2, 0.0)
    if uv2 is not None and uv is None:
        uv = np.zeros((sum(n), 2), np.float32)
    return convert.MeshArrays(
        pos=np.concatenate([p.pos for p in parts]).astype(np.float32),
        nor=np.concatenate([p.nor for p in parts]).astype(np.float32), uv=uv, col=channel("col", 4, 1.0),
        tris=np.concatenate([p.tris + s for p, s in zip(parts, starts)]).astype(np.int32),
        tri_mat=np.concatenate([p.tri_mat for p in parts]).astype(np.int32), uv2=uv2)


# ------------------------------------------------------------------------------------------- groups
def active(scene):
    i = scene.reso_atlas_group_index
    return scene.reso_atlas_groups[i] if 0 <= i < len(scene.reso_atlas_groups) else None


def group_of(scene, obj):
    uid = obj.reso_atlas_group
    return next((g for g in scene.reso_atlas_groups if g.uid == uid), None) if uid else None


def members(scene, group) -> list:
    return sorted((o for o in scene.objects if o.reso_atlas_group == group.uid), key=lambda o: o.name)


def add_group(scene, objs=(), name="Atlas", **settings):
    """A new group of these objects (those that can join), made active. Settings not given are the active group's."""
    old = active(scene)
    taken, base, n = {g.name for g in scene.reso_atlas_groups}, name, 1
    while name in taken:
        n += 1
        name = f"{base} {n}"
    g = scene.reso_atlas_groups.add()
    g.name, g.uid = name, uuid.uuid4().hex[:12]
    for k in ("size", "padding", "merge", "collide"):
        setattr(g, k, settings.get(k, getattr(old, k) if old else getattr(g, k)))
    scene.reso_atlas_group_index = len(scene.reso_atlas_groups) - 1
    for o in objs:
        if can_atlas(o):
            o.reso_atlas_group = g.uid
    return g


def check(context, group) -> dict:
    """Work out the group's atlas now, as the next sync would, for the panel."""
    from . import sync
    scene = context.scene
    objs = sync.synced_objects(scene.reso_collection or scene.collection)
    sync.ensure_uids([o for o in objs if o.reso_atlas_group == group.uid])
    plans = build(scene, objs, context.evaluated_depsgraph_get(), only=group.uid)
    if not plans:
        _status.pop(group.uid, None)
        return {}
    return _status[group.uid]


# ------------------------------------------------------------------------------------------- operators
class RESOBUILD_OT_atlas_group_add(bpy.types.Operator):
    bl_idname = "resobuild.atlas_group_add"
    bl_label = "New Atlas Group"
    bl_description = "Make an atlas group of the selected objects (they leave their old one)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        objs = [o for o in context.selected_objects if can_atlas(o)]
        g = add_group(context.scene, objs)
        self.report({"INFO"}, f"{g.name}: {len(objs)} object(s)")
        return {"FINISHED"}


class RESOBUILD_OT_atlas_group_remove(bpy.types.Operator):
    bl_idname = "resobuild.atlas_group_remove"
    bl_label = "Delete Atlas Group"
    bl_description = "Delete this group. Its objects get their own textures and materials again at the next sync"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return active(context.scene) is not None

    def execute(self, context):
        s = context.scene
        uid = active(s).uid
        for o in s.objects:
            if o.reso_atlas_group == uid:
                o.reso_atlas_group = ""
        s.reso_atlas_groups.remove(s.reso_atlas_group_index)
        s.reso_atlas_group_index = max(min(s.reso_atlas_group_index, len(s.reso_atlas_groups) - 1), 0)
        _status.pop(uid, None)
        return {"FINISHED"}


class RESOBUILD_OT_atlas_group_objects(bpy.types.Operator):
    bl_idname = "resobuild.atlas_group_objects"
    bl_label = "Atlas Group Objects"
    bl_options = {"REGISTER", "UNDO"}
    action: P.EnumProperty(items=[("ADD", "Add", ""), ("REMOVE", "Remove", ""), ("SELECT", "Select", ""),
                                  ("SHOW", "Show", "")], options={"SKIP_SAVE"})
    object: P.StringProperty(name="Object", options={"SKIP_SAVE"}, description="Only this object")

    @classmethod
    def description(cls, context, p):
        if p.action == "SHOW":
            return "Go to the group of the active object"
        if p.object:
            return f"Take {p.object} out of the group" if p.action == "REMOVE" else f"Select {p.object}"
        return {"ADD": "Put the selected objects in this group (they leave their old one)",
                "REMOVE": "Take the selected objects out of this group. They get their own materials again",
                "SELECT": "Select the objects of this group"}[p.action]

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and active(context.scene) is not None

    def execute(self, context):
        s, g = context.scene, active(context.scene)
        if self.action == "SHOW":
            own = group_of(s, context.active_object) if context.active_object else None
            if own is None:
                return {"CANCELLED"}
            s.reso_atlas_group_index = next(i for i, x in enumerate(s.reso_atlas_groups) if x.uid == own.uid)
            return {"FINISHED"}
        if self.action == "SELECT":
            objs = [o for o in members(s, g) if self.object in ("", o.name)]
            vl = context.view_layer
            seen = [o for o in objs if o.name in vl.objects and o.visible_get()]
            for o in vl.objects:
                o.select_set(o in seen)
            if seen:
                vl.objects.active = seen[0]
            if len(seen) < len(objs):
                self.report({"WARNING"}, f"{len(objs) - len(seen)} hidden object(s) can't be selected")
            return {"FINISHED"}
        objs = [o for o in (s.objects if self.object else context.selected_objects) if self.object in ("", o.name)]
        if self.action == "REMOVE":
            objs = [o for o in objs if o.reso_atlas_group == g.uid]
            for o in objs:
                o.reso_atlas_group = ""
            self.report({"INFO"}, f"{len(objs)} object(s) taken out of {g.name}")
            return {"FINISHED"}
        skipped = [o.name for o in objs if o.type == "MESH" and not can_atlas(o)]
        objs = [o for o in objs if can_atlas(o) and o.reso_atlas_group != g.uid]
        moved = sum(group_of(s, o) is not None for o in objs)
        for o in objs:
            o.reso_atlas_group = g.uid
        if skipped:
            self.report({"WARNING"}, "Terrain, scatter, water and colliders keep their own materials: " + ", ".join(skipped))
        self.report({"INFO"}, f"{len(objs)} object(s) added to {g.name}" + (f", {moved} from other groups" if moved else ""))
        return {"FINISHED"}


class RESOBUILD_OT_atlas_check(bpy.types.Operator):
    bl_idname = "resobuild.atlas_check"
    bl_label = "Check"
    bl_description = ("Work out this group's atlas now, as the next sync would: what goes in, what is left out and why, "
                      "and the memory. Nothing is sent")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and active(context.scene) is not None

    def execute(self, context):
        st = check(context, active(context.scene))
        if not st:
            self.report({"WARNING"}, "The group has no objects in the synced collection")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{st['atlased']} material(s) in {len(st['pages'])} atlas page(s)")
        return {"FINISHED"}


# ------------------------------------------------------------------------------------------- panel
def _mb(n: float) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.0f} KB"


class RESOBUILD_UL_atlas_groups(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon="TEXTURE")
        sub = row.row()
        sub.alignment = "RIGHT"
        sub.label(text=str(sum(o.reso_atlas_group == item.uid for o in context.scene.objects)))


class RESOBUILD_PT_atlas(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ResoBuild"
    bl_label = "Texture Atlases"
    bl_parent_id = "RESOBUILD_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        from . import ui
        n = sum(1 for g in context.scene.reso_atlas_groups if _issues(_status.get(g.uid)))
        ui.header_icon(self.layout, n, str(n))

    def draw(self, context):
        layout, s, obj = self.layout, context.scene, context.active_object
        g = active(s)
        if g is None:
            layout.label(text="Objects in an atlas group share their textures", icon="INFO")
            layout.operator("resobuild.atlas_group_add", text="New Group from Selected", icon="ADD")
            return
        row = layout.row()
        row.template_list("RESOBUILD_UL_atlas_groups", "", s, "reso_atlas_groups", s, "reso_atlas_group_index", rows=3)
        col = row.column(align=True)
        col.operator("resobuild.atlas_group_add", text="", icon="ADD")
        col.operator("resobuild.atlas_group_remove", text="", icon="REMOVE")
        if obj is not None:
            own = group_of(s, obj)
            if own is not None and own.uid != g.uid:
                row = layout.row()
                row.label(text=f"{obj.name} is in {own.name}", icon="INFO")
                row.operator("resobuild.atlas_group_objects", text="Show").action = "SHOW"
        _draw_group(layout, s, g)


_ISSUES = (("Left out", "left", "keep their own texture"), ("Not atlased", "objects_left", "keep their own materials"),
           ("Not merged", "separate", "stay separate objects"))


def _issues(st) -> int:
    """How many things in a group's status are left out of the atlas or the merge."""
    return sum(len(st[k]) for _, k, _ in _ISSUES) if st else 0


def _draw_group(layout, s, g):
    from . import ui
    objs = members(s, g)
    col = ui.section(layout, "Objects", "OUTLINER_OB_GROUP_INSTANCE")
    row = col.row(align=True)
    for action, text in (("ADD", "Add"), ("REMOVE", "Remove"), ("SELECT", "Select")):
        row.operator("resobuild.atlas_group_objects", text=text).action = action
    if objs and lightbake.fold(col, s, "reso_show_atlas_objects", f"{len(objs)} object(s)"):
        sub = col.column(align=True)
        for o in objs:
            row = sub.row(align=True)
            op = row.operator("resobuild.atlas_group_objects", text=o.name, emboss=False)
            op.action, op.object = "SELECT", o.name
            op = row.operator("resobuild.atlas_group_objects", text="", icon="X", emboss=False)
            op.action, op.object = "REMOVE", o.name
    col = ui.section(layout, "Settings", "PREFERENCES")
    col.prop(g, "size")
    col.prop(g, "padding")
    col.prop(g, "merge")
    sub = col.row()
    sub.enabled = g.merge
    sub.prop(g, "collide")
    row = col.row()
    row.scale_y = 1.2
    row.operator("resobuild.atlas_check", icon="VIEWZOOM")
    st = _status.get(g.uid)
    if not st:
        ui.hint(layout, "Sync, Analyze or Check to see the atlas")
        return
    if _issues(st):
        box = layout.box().column(align=True)
        ui.warn(box, f"{_issues(st)} item(s) need a look")
        for title, key, what in _ISSUES:
            if st[key]:
                box.label(text=f"{title} ({what}):", icon="ERROR")
                for name, why in st[key]:
                    box.label(text=f"    {name}: {why}")
    box = ui.section(layout, f"Result, as of {st['when']}", "CHECKMARK")
    n_tex, n_pages = st["textures"]
    box.label(text=f"{st['atlased']} material(s) share {n_pages} atlas material(s)", icon="MATERIAL")
    box.label(text=f"{n_tex} texture(s) become {n_pages} page(s)", icon="TEXTURE")
    for text, w, h in st["pages"]:
        box.label(text=f"    {w} x {h}  {text}")
    before, after = st["memory"]
    box.label(text=f"Video memory: ~{_mb(before)} before, ~{_mb(after)} after", icon="MEMORY")
    if st["split"]:
        ui.hint(box, "A light map per material: those materials stay apart")
    if st["merge"]:
        box.label(text=f"{st['merged']} object(s) merged into one mesh", icon="MESH_DATA")
        if st["collide"]:
            box.label(text="All of it collides", icon="MOD_PHYSICS")
        if st["hidden"]:
            ui.hint(box, f"{st['hidden']} hidden object(s) not sent", "HIDE_ON")


# ------------------------------------------------------------------------------------------- registration
ResoAtlasGroup = type("ResoAtlasGroup", (bpy.types.PropertyGroup,), {
    "__doc__": "Objects whose textures share an atlas, and how it is made.",
    "__module__": __name__,
    "__annotations__": {
        "name": P.StringProperty(name="Name", default="Atlas"),
        "uid": P.StringProperty(options={"HIDDEN"}),
        "size": P.EnumProperty(name="Page Size", default="2048", items=[(str(n), str(n), "") for n in SIZES],
                               description="Largest atlas page. What doesn't fit goes on another page; textures are "
                                           "never scaled"),
        "padding": P.IntProperty(name="Padding", default=4, min=0, max=32, subtype="PIXEL",
                                 description="Pixels of edge colour around each texture in Linear atlases, so filtering "
                                             "doesn't pull in its neighbours. Closest atlases use half"),
        "merge": P.BoolProperty(
            name="Merge Meshes", default=True,
            description="Send the group's objects as one mesh with one renderer: the fewest draw calls. Resonite then "
                        "culls the group as one piece, and its items can't be moved one by one there. Best for one "
                        "area, like a room or a shelf"),
        "collide": P.BoolProperty(
            name="Merged Collider", default=False,
            description="Give the merged mesh a MeshCollider over all of it, whatever each object's Collider setting. "
                        "Off: only objects whose Collider is Mesh collide. Objects with a Box collider stay apart either "
                        "way"),
    }})

_classes = (ResoAtlasGroup, RESOBUILD_OT_atlas_group_add, RESOBUILD_OT_atlas_group_remove,
            RESOBUILD_OT_atlas_group_objects, RESOBUILD_OT_atlas_check, RESOBUILD_UL_atlas_groups)
_props = []


def register():
    T = bpy.types
    for c in _classes:
        bpy.utils.register_class(c)

    def prop(owner, name, value):
        setattr(owner, name, value)
        _props.append((owner, name))

    prop(T.Scene, "reso_atlas_groups", P.CollectionProperty(type=ResoAtlasGroup, name="Atlas Groups"))
    prop(T.Scene, "reso_atlas_group_index", P.IntProperty(name="Atlas Group"))
    prop(T.Scene, "reso_show_atlas_objects", P.BoolProperty(name="Objects",
                                                            description="Show the objects of this group"))
    prop(T.Object, "reso_atlas_group", P.StringProperty(
        name="Atlas Group", options={"HIDDEN"}, description="ID of the atlas group this object is in"))


def unregister():
    for owner, name in reversed(_props):
        delattr(owner, name)
    _props.clear()
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
