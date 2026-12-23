"""Push a Blender collection into a running Resonite world over ResoniteLink, incrementally.

The world holds the sync state itself, in slot tags, so it survives Blender restarts:

  ResoBuild: <collection>          tag rb:root
    Assets                         tag rb:assets
      Textures/<image>             tag rb:tex:<content hash>:<P|B>[C][Z][7]  StaticTexture2D (and
                                                                     Texture2DAssetMetadata when converted)
      Materials/<material>         tag rb:mat:<material uid>:<hash>  PBS_Metallic / UnlitMaterial /
                                                                     PBS_MultiUV_Metallic (baked light) /
                                                                     PBS_VertexColorMetallic (baked vertex light)
        Scroll                     tag rb:pan:<settings hash>        Panner2D driving its TextureOffset
      Meshes/<object>              tag rb:mesh:<mesh hash>           StaticMesh
    <object>                       tag rb:obj:<object uid>:<hash>:<transform>
                                                                     MeshRenderer (SkinnedMeshRenderer with
                                                                     blendshapes), colliders
        Light                      tag rb:light:<settings hash>      Light (lamps that are live)
      <child object> ...
    <group> (merged)               tag rb:atlas:<group uid>:<hash>   MeshRenderer, MeshCollider (an atlas group with
                                                                     Merge Meshes: its objects as one mesh)

- Each sync compares Blender with those tags: a moved/renamed/hidden object is a slot update; an object's
  components are rebuilt only when its mesh, materials or collider settings change (the hash in its tag).
- What an earlier sync sent is found again when it was renamed or moved in Resonite, or when the .blend was never
  saved with its uids (see reconnect). A slot moved in Resonite moves its object in Blender, unless that was moved
  too: then Blender wins.
- Meshes and textures are content-addressed: imported once, shared, removed when nothing uses them.
- Objects in an atlas group (atlas.py) show their textures from the group's atlas pages, one material per page.
- A material keeps its component; colour/texture changes update it in place.
- Shape keys become blendshapes (unless the object is chunked or collision only: then they are baked). Their
  values are the renderer's BlendShapeWeights, compared with the world on every sync, so a value change is a
  component update, never a mesh import.
- A slot is active when the object is visible in the viewport (eye, monitor, collections) and enabled for render.
  Collision-only objects only follow render visibility, so hiding them to work doesn't remove their colliders.
- Slots without an rb: tag (things added by hand in Resonite) are never touched. On object slots, ResoBuild
  owns MeshRenderer, SkinnedMeshRenderer, MeshCollider, BoxCollider and LODGroup; other components added by hand
  stay.

Per-object settings: reso_collider "none" | "mesh" | "box"; objects named "*_col" are collision only.
Per-material: reso_unlit, reso_cutout. Texture filtering follows the Image Texture node (Closest -> Point).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix

from . import (atlas, convert, lamps, lightbake, pan as pan_mod, proplod, reconnect, scatter, splat, vertexlight,
               worldview)
from .link import Link, LinkError, b, colorx, enum, enum_n, f, f2, f3, i as i32, ref, uri
from .reconnect import tag as _tag, val as _val

MANAGED = ("MeshRenderer", "SkinnedMeshRenderer", "MeshCollider", "BoxCollider", "StaticMesh", "LODGroup")
LOD_SCREEN = (0.3, 0.1)  # screen-height fractions where LOD0 -> LOD1 and LOD1 -> LOD2 switch
RAW_MAPS = 256           # baked maps up to this size go uncompressed with DirectLoad (see _baked_members)
FORMATS = {"BC7_LZMA": "7"}  # PreferredFormat values sync asks for, and their letter in the texture tag
BC7_BELOW = 2048         # light maps smaller than this go BC7; from this size BC1, half the memory (see _baked_members)
RETRY_AFTER = 120.0      # seconds a converted texture may take to load before it is imported again (see texture_file)
RETRIES = 2              # imports again per texture and Blender session
EPS = 1e-5


def _h(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


_file_hash_cache: dict[tuple, str] = {}


def _file_hash(path: str) -> str:
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    if key not in _file_hash_cache:
        with open(path, "rb") as fh:
            _file_hash_cache[key] = hashlib.sha256(fh.read()).hexdigest()[:16]
    return _file_hash_cache[key]


# (ResoniteLink URL, texture tag) -> [when it was first seen not loaded or last imported again, imports again]
_unloaded: dict[tuple[str, str], list] = {}


def _short(type_name: str) -> str:
    return type_name.split(".")[-1].split("<")[0]


# ---------------------------------------------------------------------------------------- stable IDs
def ensure_uids(blocks) -> dict:
    """Give every ID block a persistent reso_uid. Duplicated objects copy custom properties, so when two
    blocks share one, the one with the shortest name (the original, not "X.001") keeps it."""
    by_uid: dict[str, list] = {}
    for blk in blocks:
        u = convert.setting(blk, "reso_uid", "")
        if u:
            by_uid.setdefault(u, []).append(blk)
    for u, group in by_uid.items():
        for blk in sorted(group, key=lambda x: (len(x.name), x.name))[1:]:
            _set_uid(blk, "")
    out = {}
    for blk in blocks:
        u = convert.setting(blk, "reso_uid", "")
        if not u:
            u = uuid.uuid4().hex[:12]
            _set_uid(blk, u)
        out[blk] = u
    return out


def _set_uid(blk, value):
    if "reso_uid" in type(blk).bl_rna.properties:
        blk.reso_uid = value
    else:
        blk["reso_uid"] = value


# ---------------------------------------------------------------------------------------- change tracking
# The add-on registers a depsgraph handler (note_updates) that records which objects changed since the last sync.
# A sync then reuses what it sent last time for an object that hasn't changed, instead of converting its mesh
# again, after checking that the world still holds exactly those slots. Without the handler (plain scripts that
# don't register the add-on) every sync converts everything.
#
# Edits are numbered, not cleared: each mark records the edit sequence number per uid, and each cache entry records
# the number it was synced at. An object is dirty for a cache entry when it was edited after that entry's sync. So
# syncing collection A never consumes an edit that collection B still has to send, and a failed sync (which writes
# no cache entry) leaves every edit pending.
_tracking = False
_seq = 0                                # edit sequence number; grows with every mark
_edited: dict[str, int] = {}            # uid -> sequence number of its last geometry or settings change
_CACHE: dict[tuple, dict] = {}          # (url, collection) -> {"root": slot id, "seq": edits seen, "objs": {uid: entry}}
_ROOTS: dict[tuple, str] = {}           # (url, collection) -> id of a root that isn't at the world root


def note_updates(depsgraph):
    """Depsgraph handler body: mark objects whose geometry, data or properties changed. Pure transform changes
    don't count: transforms are compared on every sync anyway."""
    if convert.measuring_shapes:  # sync itself is moving shape keys to measure them
        return
    for u in depsgraph.updates:
        idb = u.id
        if isinstance(idb, bpy.types.Object):
            if u.is_updated_transform and not u.is_updated_geometry:
                continue
            _mark(idb.original)
        elif isinstance(idb, (bpy.types.Mesh, bpy.types.Curve)):
            data = idb.original
            for o in bpy.data.objects:
                if o.data == data:
                    _mark(o)


def _mark(obj, seen=None):
    seen = set() if seen is None else seen
    if obj in seen:
        return
    seen.add(obj)
    # an own LOD mesh changes what the objects using it send, and so what the scatter layers placing those send
    for o in proplod.owners(obj) if obj.type == "MESH" else ():
        _mark(o, seen)
        for layer in bpy.data.objects:
            sc = getattr(layer, "reso_scatter", None)
            if sc is not None and sc.terrain is not None and sc.collection is not None \
                    and o.name in sc.collection.all_objects:
                _mark(layer, seen)
    uid = convert.setting(obj, "reso_uid", "")
    if uid:
        global _seq
        _seq += 1
        _edited[uid] = _seq


def dirty_since(seq: int) -> set[str]:
    """uids edited after edit sequence number `seq`."""
    return {u for u, s in _edited.items() if s > seq}


def set_tracking(on: bool):
    global _tracking
    _tracking = on
    forget()


def forget():
    """Drop everything remembered about earlier syncs (another .blend was opened)."""
    _edited.clear()
    _CACHE.clear()
    _ROOTS.clear()
    atlas.forget()
    proplod.forget()


def is_active(obj, collision_only=None) -> bool:
    """Whether an object's slot is active in Resonite: enabled for render and, unless it is collision only,
    visible in the viewport (its eye and monitor toggles and its collections'). An object that isn't in the view
    layer at all (an excluded collection picked explicitly) only follows render visibility."""
    if obj.hide_render:
        return False
    if collision_only is None:
        collision_only = obj.name.lower().endswith("_col")
    if collision_only:
        return True
    vl = bpy.context.view_layer
    if vl is None or obj.name not in vl.objects:
        return True
    return obj.visible_get(view_layer=vl)


def visibility_signature(scene) -> int:
    """Changes whenever an object's viewport visibility does (auto-sync uses it: hiding with the eye icon sends
    no object or collection update)."""
    vl = bpy.context.view_layer
    return hash(frozenset(o.name for o in scene.objects if not o.visible_get(view_layer=vl)))


# ---------------------------------------------------------------------------------------- what a sync sends
def _find_layer_collection(lc, collection):
    if lc.collection == collection:
        return lc
    for ch in lc.children:
        found = _find_layer_collection(ch, collection)
        if found is not None:
            return found
    return None


def synced_objects(collection, view_layer=None) -> list:
    """Objects a sync of `collection` sends as slots: those in it and in its child collections, skipping child
    collections excluded from the view layer or disabled for render (and everything under them), like the
    `RB Assets` scatter sources. Such objects can still be instanced by a scatter layer; they just get no slot of
    their own. The synced collection itself always counts, even when excluded: picking it is explicit. Stand-ins of
    the Resonite World collection (worldview) are never sent: they show what is already in the world."""
    if view_layer is None:
        view_layer = getattr(bpy.context, "view_layer", None)
    lc = _find_layer_collection(view_layer.layer_collection, collection) if view_layer is not None else None
    out, seen = [], set()

    def walk(col, lc):
        for o in col.objects:
            if o not in seen and not worldview.is_world(o):
                seen.add(o)
                out.append(o)
        lcs = {c.collection: c for c in lc.children} if lc is not None else {}
        for ch in col.children:
            clc = lcs.get(ch)
            if ch.hide_render or (clc is not None and clc.exclude) or ch.get(worldview.MARKER):
                continue
            walk(ch, clc)

    walk(collection, lc)
    lods = proplod.lod_meshes()  # shown through the objects that use them as LOD meshes
    return [o for o in out if o not in lods]


# ---------------------------------------------------------------------------------------- syncer
# Reference lists (MeshRenderer.Materials): Resonite 2026.11 / ResoniteLink 0.13 sets each element's target when
# the list is sent with the component, even when the target is created earlier in the same batch. Older builds left
# new elements with a null target; set this to True for a second batched pass that sets targets by element ID.
REF_LIST_TWO_PASS = False


def _ref_list(targets: list[str]) -> dict:
    return {"$type": "list", "elements": [ref(t) for t in targets]}


def _float_list(values, ids=()) -> dict:
    """A list of floats; elements with a known ID are updated in place, the rest are appended."""
    ids = list(ids)
    return {"$type": "list", "elements": [
        {"$type": "float", "value": float(v), **({"id": ids[i]} if i < len(ids) and ids[i] else {})}
        for i, v in enumerate(values)]}


class _Job:
    """Components to (re)build on one slot once the objects pass has decided what changes."""
    __slots__ = ("sid", "fetch", "data", "mats", "kind", "collision_only", "box", "existing", "lods", "cull",
                 "old_lod_slots", "weights", "collider", "screens")

    def __init__(self, sid, fetch, data, mats, kind, collision_only, box, lods=(), cull=0.0, old_lod_slots=(),
                 weights=None, screens=None):
        self.sid, self.fetch, self.data, self.mats = sid, fetch, data, mats
        self.weights = weights  # blendshape weights: the renderer is a SkinnedMeshRenderer
        self.kind, self.collision_only, self.box = kind, collision_only, box
        self.lods, self.cull = list(lods), cull  # coarser (MeshData, mats) levels; cull below this screen size
        self.old_lod_slots = list(old_lod_slots)
        self.screens = screens or LOD_SCREEN  # screen heights where each level hands over to the next
        self.existing: list = []
        self.collider = None  # a mesh of its own for the MeshCollider (a merged atlas group), else the renderer's


class Syncer:
    """One sync. Each phase (load, assets, objects, garbage collection) queues its slot and component operations
    in self.q and sends them as dataModelOperationBatch messages at its end, so round trips stay constant as the
    world grows. New slots and components get client-assigned IDs, so operations can reference them in the same
    batch. Asset imports can't be batched; they are pipelined instead."""

    def __init__(self, link: Link, log=print):
        self.link = link
        self.log = log
        self.q = link.queue()
        self.members_cache: dict[str, set[str]] = {}
        self.missing: set = set()
        self.ref_lists: list[tuple[str, str, list[str]]] = []
        self.offset_resets: list[tuple[str, str]] = []  # (material component, type) whose texture stopped scrolling
        self.pending_meshes: list[tuple[convert.MeshData, dict]] = []
        self.pending_textures: list[tuple[str, dict]] = []
        self.tex_slots: dict[str, dict] = {}   # texture tag -> its slot as loaded (or just made)
        self.tex_checked: set[str] = set()     # converted textures whose loading this sync looked at
        self.stats = {k: 0 for k in ("created", "updated", "rebuilt", "removed", "unchanged",
                                     "chunks sent", "instances sent", "meshes imported", "textures imported", "textures fixed",
                                     "textures retried",
                                     "materials changed", "reused", "weights updated", "lights changed",
                                     "recognized by name", "moved in Resonite")}
        self.cache: dict | None = None   # uid -> entry from the last sync of this collection (None: no reuse)
        self.new_cache: dict = {}
        self.dirty: set = set()
        self._cur_meshes = None
        self._cur_textures = None
        self.mat_digest: dict[str, str] = {}  # material uid -> digest of what it was sent as this sync
        self.weight_checks: list[tuple[str, list[float]]] = []  # (slot id, weights) of existing skinned slots
        self.plans: list = []      # atlas.Plan of each atlas group with objects in this sync
        self.plan_of: dict = {}    # object -> its group's plan
        self.atlas_slots: dict = {}  # group uid -> its merged slot as loaded
        self.atlas_live: set = set()

    # ------------------------------------------------------------------ helpers
    def known_members(self, type_name: str) -> set[str]:
        """Member names of a component type in this Resonite build, asked once per type."""
        if type_name not in self.members_cache:
            known = self.link.component_members(type_name)
            if known is None:  # no reflection: add one to a scratch slot, read it, remove it (one batch)
                q = self.link.queue()
                sid = q.add_slot("Root", "ResoBuild probe", active=False)
                k = q.get_component(q.add_component(sid, type_name))
                q.remove_slot(sid)
                known = set(q.flush()[k]["data"].get("members", {}))
            self.members_cache[type_name] = known
        return self.members_cache[type_name]

    def _filter(self, type_name: str, members: dict) -> dict:
        """Only the members this Resonite build has (unknown ones are reported once)."""
        known = self.known_members(type_name)
        for k in members.keys() - known:
            if (type_name, k) not in self.missing:
                self.missing.add((type_name, k))
                self.log(f"note: {type_name} has no member {k!r}; skipped")
        return {k: v for k, v in members.items() if k in known}

    def add(self, slot: str, type_name: str, members: dict | None = None) -> str:
        """Queue a component with its members set; returns its (client-assigned) id."""
        ok = self._filter(type_name, members or {})
        return self.q.add_component(slot, type_name, ok or None)

    def set_members(self, cid: str, type_name: str, members: dict):
        ok = self._filter(type_name, members)
        if ok:
            self.q.update_component(cid, ok)

    def set_ref_list(self, cid: str, field: str, targets: list[str]):
        self.q.update_component(cid, {field: _ref_list(targets)})
        if REF_LIST_TWO_PASS and targets:
            self.ref_lists.append((cid, field, targets))

    def child_by_tag(self, parent: dict, tag: str, name: str) -> dict:
        for ch in parent.get("children") or []:
            if _tag(ch) == tag:
                return ch
        sid = self.q.add_slot(parent["id"], name, tag=tag)
        node = {"id": sid, "tag": {"value": tag}, "children": [], "components": []}
        if parent.get("children") is None:
            parent["children"] = []
        parent["children"].append(node)
        return node

    @staticmethod
    def component(slot: dict, short: str):
        return next((c for c in slot.get("components") or [] if _short(c.get("componentType", "")) == short), None)

    def flush(self):
        """Import queued assets (pipelined), fill in their URLs, then send the queued operations."""
        if self.pending_textures:
            urls = [r["assetURL"] for r in self.link.pipeline(
                [({"$type": "importTexture2DFile", "filePath": p}, None) for p, _ in self.pending_textures])]
            for (_, members), url in zip(self.pending_textures, urls):
                members["URL"] = uri(url)
            self.pending_textures = []
        if self.pending_meshes:
            urls = self.link.import_meshes_raw([(d.header, d.payload) for d, _ in self.pending_meshes])
            for (_, members), url in zip(self.pending_meshes, urls):
                members["URL"] = uri(url)
            self.pending_meshes = []
        self.q.flush()

    def fill_ref_lists(self):
        """Second pass for reference lists: read the new elements' IDs, then set each target by element ID."""
        if not self.ref_lists:
            return
        q = self.link.queue()
        idx = [q.get_component(cid) for cid, _, _ in self.ref_lists]
        res = q.flush()
        for (cid, field, targets), k in zip(self.ref_lists, idx):
            els = res[k]["data"]["members"][field]["elements"]
            self.q.update_component(cid, {field: {"$type": "list", "elements": [
                {"$type": "reference", "id": e["id"], "targetId": t} for e, t in zip(els, targets)]}})
        self.ref_lists = []
        self.q.flush()

    # ------------------------------------------------------------------ assets
    def direct_load_old_textures(self):
        """Turn DirectLoad on for uncompressed textures sent before sync set it (see texture_file); this also
        loads the ones that had failed. Only exactly these flags: compressed ones (Z, 7 or neither P nor C) need
        DirectLoad off, or Resonite ignores their format."""
        for s in self.tex_root.get("children") or []:
            parts = _tag(s).split(":")
            c = self.component(s, "StaticTexture2D")
            if c is None or len(parts) != 4 or parts[1] != "tex" or parts[3] not in ("P", "PC", "BC"):
                continue
            if (c["members"].get("DirectLoad") or {}).get("value") is False:
                self.q.update_component(c["id"], {"DirectLoad": b(True)})
                self.stats["textures fixed"] += 1

    def texture(self, img, point: bool) -> str:
        return self.texture_file(convert.image_file(img), img.name, point)

    def texture_file(self, path: str, name: str, point: bool, clamp: bool = False, compress: bool = False,
                     fmt: str | None = None, exact: bool = False) -> str:
        """StaticTexture2D component id for a PNG/JPG file (content-addressed: imported once). clamp: the edges
        don't wrap (blend colour maps); uncompressed when point filtered (pixel art) or clamped (weights), unless compress
        is set (baked maps). fmt: the compressed format to ask for (a FORMATS key), else Resonite picks BC1 for opaque
        pixels and BC3 for others. The tag changes with the format, so a world gets the texture again when it does.
        exact: keep the size even when it is close to a power of two (atlas pages). Resonite otherwise resizes a converted
        texture within 5% of one (`PowerOfTwoAlignThreshold`), which would blur the pixels packed into it."""
        raw = (point or clamp) and not compress
        fmt = None if raw else fmt
        tag = (f"rb:tex:{_file_hash(path)}:{'P' if point else 'B'}{'C' if clamp else ''}{'Z' if point and compress else ''}"
               f"{FORMATS[fmt] if fmt else ''}{'E' if exact and not raw else ''}")
        self.used.add(tag)
        if self._cur_textures is not None:
            self._cur_textures.add(tag)
        if tag in self.textures:
            if not raw:
                self._check_loaded(tag, path)
            return self.textures[tag]
        slot = self.q.add_slot(self.tex_root["id"], name, tag=tag)
        wrap = enum("Clamp" if clamp else "Repeat", "TextureWrapMode")
        members = {
            "URL": uri(""),  # filled in by flush() once the import returns
            "FilterMode": enum_n("Point" if point else "Bilinear", "TextureFilterMode"),
            "Uncompressed": b(raw),  # block compression smears pixel art and weight maps
            # load those straight from the file: Resonite now and then (a few % of imports) fails to make the
            # converted variant and remembers that for the session; a missing weight map blends all layers evenly
            "DirectLoad": b(raw),
            "WrapModeU": wrap,
            "WrapModeV": wrap,
        }
        if fmt:  # only used when DirectLoad is off
            members["PreferredFormat"] = enum_n(fmt, "TextureCompression")
        if exact and not raw:  # DirectLoad never resizes
            members["PowerOfTwoAlignThreshold"] = f(0.0)
        members = self._filter("StaticTexture2D", members)
        cid = self.q.add_component(slot, "StaticTexture2D", members)
        self.pending_textures.append((path, members))
        self.textures[tag] = cid
        self.tex_slots[tag] = {"id": slot, "components": []}
        if not raw:
            self._watch(tag, cid)
        self.stats["textures imported"] += 1
        return cid

    def _watch(self, tag: str, cid: str):
        """A Texture2DAssetMetadata next to a converted texture: it tells the next sync whether the texture loaded."""
        slot = self.tex_slots.get(tag)
        if slot is None or self.component(slot, "Texture2DAssetMetadata") or "Texture" not in self.known_members(
                "Texture2DAssetMetadata"):
            return
        mid = self.add(slot["id"], "Texture2DAssetMetadata", {"Texture": ref(cid)})
        slot.setdefault("components", []).append({"id": mid, "componentType": "Texture2DAssetMetadata", "members": {}})

    def _check_loaded(self, tag: str, path: str):
        """Import a converted texture again when it hasn't loaded for RETRY_AFTER seconds, as a file with other bytes.
        Resonite fails to convert a few % of imports and remembers that for the session, also for the same file
        imported again; changed bytes make it a new asset. Each try waits twice as long, at most RETRIES per session."""
        if tag in self.tex_checked:
            return
        self.tex_checked.add(tag)
        key = (self.link.url, tag)
        slot = self.tex_slots.get(tag)
        meta = self.component(slot, "Texture2DAssetMetadata") if slot else None
        if meta is None:
            self._watch(tag, self.textures[tag])
            return
        variant = (meta.get("members") or {}).get("ActualLoadedVariant")
        if not isinstance(variant, dict) or variant.get("value"):  # loaded, or this build can't say
            _unloaded.pop(key, None)
            return
        now = time.monotonic()
        seen = _unloaded.setdefault(key, [now, 0])
        if seen[1] >= RETRIES or now - seen[0] < RETRY_AFTER * 2 ** seen[1]:
            return
        seen[0], seen[1] = now, seen[1] + 1
        members = {"URL": uri("")}  # filled in by flush()
        self.q.update_component(self.textures[tag], members)
        self.pending_textures.append((convert.changed_copy(path, f"ResoBuild try {seen[1] + 1} {time.time_ns()}"),
                                      members))
        self.stats["textures retried"] += 1
        self.log(f"note: Resonite didn't load the texture {_val(slot, 'name') or tag!r}; importing it again")

    def material(self, mat, uid: str) -> str:
        """Material component id; created, updated in place, or replaced when unlit/lit flips. `mat` is a Blender
        material (None: the default one), a splat.SplatSet (a terrain's blended layers) or a
        lightbake.BakedMaterial (a material with baked light) or a vertexlight.LitMaterial (with baked vertex light) or an
        atlas.AtlasMaterial (a page of an atlas group's textures)."""
        if uid in self.mat_done:
            return self.mat_done[uid]
        pan = offset_id = None
        if isinstance(mat, splat.SplatSet):
            type_name, members, digest = self._splat_members(mat)
            name = mat.name
        elif isinstance(mat, lightbake.BakedMaterial):
            type_name, members, digest, name = self._baked_members(mat)
        elif isinstance(mat, vertexlight.LitMaterial):
            type_name, members, digest, name = self._vertex_members(mat)
        else:
            info, tex = self._albedo(mat)
            name = info.name
            pan = pan_mod.settings(mat) if tex and not isinstance(mat, atlas.AtlasMaterial) else None
            type_name = "UnlitMaterial" if info.unlit else "PBS_Metallic"
            digest = _h(type_name, info.color, info.alpha_clip, info.alpha_blend, tex and self._tex_tag_of(tex))
            col = colorx(*info.color)
            blend = enum("Alpha" if info.alpha_blend else "Cutout" if info.alpha_clip else "Opaque", "BlendMode")
            if info.unlit:
                members = {"TintColor": col, "BlendMode": blend, "Texture": ref(tex)}
            else:
                members = {"AlbedoColor": col, "Smoothness": f(0.0), "Metallic": f(0.0), "BlendMode": blend,
                           "AlbedoTexture": ref(tex)}
                if info.alpha_clip:
                    members["AlphaCutoff"] = f(0.5)
        tag = f"rb:mat:{uid}:{digest}"
        self.used.add(f"rb:mat:{uid}")
        self.mat_digest[uid] = digest
        slot = self.materials.get(uid)
        comp = self.component(slot, type_name) if slot else None
        if slot and comp:
            changed = _tag(slot) != tag
            if changed:
                self.set_members(comp["id"], type_name, members)
                self.q.update_slot(slot["id"], tag=tag, name=name)
            cid, sid = comp["id"], slot["id"]
            offset_id = ((comp.get("members") or {}).get("TextureOffset") or {}).get("id")
            if self._pan(sid, slot, cid, type_name, offset_id, pan) or changed:
                self.stats["materials changed"] += 1
        else:
            if slot:  # type flipped: replace the slot; objects using it get their renderers refreshed
                self.q.remove_slot(slot["id"])
                self.mats_replaced.add(uid)
            sid = self.q.add_slot(self.mat_root["id"], name, tag=tag)
            if pan:  # a client-assigned ID on the field, so the Panner2D can target it in the same batch
                offset_id = self.link.new_id()
                members["TextureOffset"] = {**f2(0.0, 0.0), "id": offset_id}
            cid = self.add(sid, type_name, members)
            self._pan(sid, None, cid, type_name, offset_id, pan)
            self.stats["materials changed"] += 1
        self.mat_done[uid] = cid
        return cid

    def _pan(self, sid, slot, cid, type_name, offset_id, pan) -> bool:
        """Create, update or remove the Panner2D that scrolls a material's texture; returns whether it changed.
        It sits on its own tagged child slot, so a Panner2D added by hand to the material's slot is left alone.
        slot: the material's slot as loaded (None: just created)."""
        old = next((ch for ch in (slot or {}).get("children") or [] if _tag(ch).startswith("rb:pan:")), None)
        if pan is None:
            if old is None:
                return False
            self.q.remove_slot(old["id"])
            # only once the panner is gone: while it drives the field, it takes a new value as its own position
            self.offset_resets.append((cid, type_name))
            return True
        p = pan_mod.panner(pan)
        tag = f"rb:pan:{_h(p)}"
        comp = self.component(old, "Panner2D") if old else None
        if comp and _tag(old) == tag:
            return False
        members = {"_target": ref(offset_id), "_speed": f2(*p["speed"]), "_repeat": f2(*p["repeat"]),
                   "_preOffset": f2(*p["pre_offset"]), "_offset": f2(*p["offset"]), "PingPong": b(p["ping_pong"])}
        if comp:
            self.set_members(comp["id"], "Panner2D", members)
            self.q.update_slot(old["id"], tag=tag)
            return True
        if old:
            self.q.remove_slot(old["id"])
        self.add(self.q.add_slot(sid, "Scroll", tag=tag), "Panner2D", members)
        return True

    def _albedo(self, mat):
        """(convert.MaterialInfo, albedo texture component or None) of a Blender material or an atlas material."""
        if isinstance(mat, atlas.AtlasMaterial):
            info = convert.MaterialInfo(mat.name, mat.color, None, mat.point, mat.unlit, mat.alpha_clip, mat.alpha_blend)
            return info, self.texture_file(mat.path, mat.name, mat.point, exact=True)
        info = convert.material_info(mat)
        return info, self.texture(info.image, info.point_filter) if info.image else None

    def _splat_members(self, ss: "splat.SplatSet"):
        """PBS_ColorSplatMetallic members for a set of up to 4 layers: the colour map (bilinear, clamped), packed
        height map (point) and each layer's albedo texture and colour, all four slots filled; plus a digest."""
        infos = [convert.material_info(m) for m in ss.mats]
        for m in ss.mats:
            if pan_mod.settings(m) and ("pan", m.name) not in self.missing:
                self.missing.add(("pan", m.name))
                self.log(f"note: {m.name!r} doesn't scroll where it is blended with other surface layers")
        cmap = self.texture_file(convert.png_file(splat.srgb_encoded(ss.rgba)), f"{ss.name} map", point=False, clamp=True)
        floor = splat.height_floor(ss.transition)
        hkey = tuple((i.image.name, tuple(i.image.size)) if i.image else None for i in infos) + (round(floor, 6),)
        if hkey not in self.height_files:
            self.height_files[hkey] = convert.png_file(
                splat.srgb_encoded(splat.packed_heights([i.image for i in infos], floor)))
        hmap = self.texture_file(self.height_files[hkey], f"{ss.name} heights", point=True)
        members = {"ColorMap": ref(cmap), "ColorMapScale": f2(*ss.scale), "ColorMapOffset": f2(*ss.offset),
                   "PackedHeightMap": ref(hmap), "HeightTransitionRange": f(ss.transition),
                   "TextureScale": f2(1.0, 1.0), "TextureOffset": f2(0.0, 0.0)}
        desc = [self._tex_tag_of(cmap), self._tex_tag_of(hmap), [round(v, 9) for v in ss.scale + ss.offset],
                round(ss.transition, 6)]
        for k in range(splat.MAX_LAYERS):
            # slots past the set's layers repeat layer 0 (weight 0 in the colour map, layer 0's height channel):
            # a null slot renders white wherever the height blend lets a zero-weight slot through
            info = infos[k] if k < len(infos) else infos[0]
            tex = self.texture(info.image, info.point_filter) if info.image else self._white()
            col = info.color[:3] + (1.0,)
            members[f"AlbedoColor{k}"] = colorx(*col)
            members[f"AlbedoTexture{k}"] = ref(tex)
            members[f"Metallic{k}"] = f(0.0)
            members[f"Smoothness{k}"] = f(0.0)
            desc.append([col, tex and self._tex_tag_of(tex)])
        return "PBS_ColorSplatMetallic", members, _h("PBS_ColorSplatMetallic", desc)

    def _baked_members(self, bm: "lightbake.BakedMaterial"):
        """PBS_MultiUV_Metallic (or _Specular, for baked light only) members for a material with baked light: albedo on the first UV channel, the baked
        emission and occlusion maps on the second; plus a digest and the slot name."""
        info, tex = self._albedo(bm.mat)

        def baked(img, fmt=None):
            # compressed: a 1024 map takes 1.4 MB of video memory as BC7, 5.6 MB uncompressed. Maps up to RAW_MAPS go
            # uncompressed with DirectLoad, which never fails to load (see texture_file) and costs little at that size
            small = img.size[0] <= RAW_MAPS
            return self.texture_file(lightbake.image_file(img), img.name, point=bm.point, clamp=small, compress=not small,
                                     fmt=fmt)

        # light as BC7: as small as BC3 and much finer than BC1 on dark gradients. Large maps as BC1 (what Resonite
        # picks for opaque pixels): a 2048 map takes 2.8 MB instead of 5.6, with some banding. Occlusion is blurry grey: BC1
        fmt = "BC7_LZMA" if bm.light.size[0] < BC7_BELOW else None
        light, ao = baked(bm.light, fmt), baked(bm.ao) if bm.ao else None
        gain = lightbake.emission_gain(bm.light)
        members = {"AlbedoColor": colorx(*info.color), "AlbedoTexture": ref(tex), "AlbedoUV": i32(0),
                   "Smoothness": f(0.0), "Metallic": f(0.0),
                   "EmissiveColor": colorx(gain, gain, gain, profile="Linear"), "EmissiveMap": ref(light),
                   "EmissionMapUV": i32(1), "OcclusionMap": ref(ao), "OcclusionMapUV": i32(1),
                   "AlphaHandling": enum("AlphaClip" if info.alpha_clip else "Opaque", "AlphaHandling"),
                   "AlphaClip": f(0.5)}
        type_name = "PBS_MultiUV_Metallic"
        if bm.only:  # nothing but the baked light: no diffuse and no specular for real lights to show on
            type_name = "PBS_MultiUV_Specular"
            for k in ("Smoothness", "Metallic"):
                del members[k]
            members["AlbedoColor"] = colorx(0.0, 0.0, 0.0, info.color[3])
            members["SpecularColor"] = colorx(0.0, 0.0, 0.0, 0.0)
        digest = _h(type_name, info.color, info.alpha_clip, tex and self._tex_tag_of(tex),
                    self._tex_tag_of(light), ao and self._tex_tag_of(ao), round(gain, 6))
        return type_name, members, digest, f"{info.name} (baked light)"

    def _vertex_members(self, lit: "vertexlight.LitMaterial"):
        """PBS_VertexColorMetallic (or _Specular, for baked light only) members for a material with baked vertex light:
        emission = its own texture x its colour x Strength x the vertex colours (the light); plus a digest and the
        slot name."""
        info, tex = self._albedo(lit.mat)
        tint = [lit.gain * (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in info.color[:3]]
        members = {"AlbedoColor": colorx(*info.color), "AlbedoTexture": ref(tex),
                   "Smoothness": f(0.0), "Metallic": f(0.0),
                   "EmissiveColor": colorx(*tint, profile="Linear"), "EmissiveMap": ref(tex),
                   "VertexColorTarget": enum("Emissive", "ColorTarget"),
                   "VertexColorInterpolationSpace": enum("Linear", "ColorProfile"),
                   "AlphaHandling": enum("AlphaClip" if info.alpha_clip else "Opaque", "AlphaHandling"),
                   "AlphaClip": f(0.5)}
        type_name = "PBS_VertexColorMetallic"
        if lit.only:  # nothing but the baked light: no diffuse and no specular for real lights to show on
            type_name = "PBS_VertexColorSpecular"
            for k in ("Smoothness", "Metallic"):
                del members[k]
            members["AlbedoColor"] = colorx(0.0, 0.0, 0.0, info.color[3])
            members["SpecularColor"] = colorx(0.0, 0.0, 0.0, 0.0)
        digest = _h(type_name, info.color, info.alpha_clip, tex and self._tex_tag_of(tex), [round(c, 6) for c in tint])
        return type_name, members, digest, f"{info.name} (baked light)"

    @staticmethod
    def _bakes(mat) -> bool:
        return mat.bakes if isinstance(mat, atlas.AtlasMaterial) else lightbake.material_bakes(mat)

    def _vertex_lit(self, mat, obj, mat_uids, only=False):
        """The vertex-light version of a material on an object (the material itself if it has none), sent or
        updated in place. only: the version that ignores real lights."""
        uid = vertexlight.light(obj)
        if uid is None or not self._bakes(mat):
            return mat
        key = (mat, "vertex", uid, only)
        if key not in self.baked:
            lit = self.baked[key] = vertexlight.LitMaterial(mat, uid, vertexlight.strength(obj), only)
            mat_uids[lit] = vertexlight.uid_for(mat_uids.get(mat, "default"), lit)
            self.material(lit, mat_uids[lit])
        return self.baked[key]

    def _baked(self, mat, obj, mat_uids, only=False, src=lightbake.ANY):
        """The baked-light version of a material on an object (the material itself if it has none), sent or updated
        in place. only: the version that ignores real lights. src: for an atlas material, the original material whose
        maps the faces show (a light map per material), or ANY for the object's one shared map."""
        atlased = isinstance(mat, atlas.AtlasMaterial)
        if not atlased:
            src = lightbake.ANY
        found = lightbake.images(obj, src if atlased else mat)
        if found is None and lightbake.images(obj) is None:
            return self._vertex_lit(mat, obj, mat_uids, only)
        if found is None or not self._bakes(mat):
            return mat
        key = (mat, found[0]["rb_light_uid"], found[1] is not None, only, src)
        if key not in self.baked:
            if atlased:  # like the atlas's own filter, unless the bake has one for all
                fixed = convert.setting(found[0], "reso_light_filter", "FOLLOW")
                point = fixed == "CLOSEST" if fixed != "FOLLOW" else mat.point
            else:
                point = lightbake.point_filter(mat, obj)
            bm = self.baked[key] = lightbake.BakedMaterial(mat, *found, point, only)
            mat_uids[bm] = self._baked_uid(mat, src, bm, mat_uids)
            self.material(bm, mat_uids[bm])
        return self.baked[key]

    @staticmethod
    def _baked_uid(mat, src, bm, mat_uids) -> str:
        """An atlas material shows a light map per material as one baked material per original material."""
        own = "" if src is lightbake.ANY else mat_uids.get(src, "default")
        return lightbake.uid_for(mat_uids.get(mat, "default") + own, bm)

    def _lamp(self, obj, sid, slot):
        """Create, replace or remove a lamp's Resonite light, on a tagged child slot that turns it: Blender's lamps
        shine along -Z, which is down here, Resonite's along +Z. Returns whether something changed."""
        old = next((c for c in (slot or {}).get("children") or [] if _tag(c).startswith("rb:light:")), None)
        spec = lamps.live_light(obj)
        tag = f"rb:light:{_h(spec)}" if spec else None
        if (_tag(old) if old else None) == tag:
            return False
        if old:
            self.q.remove_slot(old["id"])
        if spec:
            r = 0.5 ** 0.5
            lid = self.q.add_slot(sid, "Light", rotation=(r, 0.0, 0.0, r), tag=tag)
            self.add(lid, "Light", {
                "LightType": enum(spec["type"], "LightType"), "Intensity": f(spec["intensity"]),
                # Resonite multiplies the range by the slot's scale; the lamp's range is meant in metres
                "Color": colorx(*spec["colour"]), "Range": f(spec["range"] / spec["scale"]), "SpotAngle": f(spec["angle"]),
                "ShadowType": enum("Soft" if spec["shadows"] else "None", "ShadowType")})
        self.stats["lights changed"] += 1
        return True

    def _white(self) -> str:
        """A 1x1 white texture, for blended layers whose material has a colour but no image."""
        import numpy as np
        return self.texture_file(convert.png_file(np.full((1, 1, 4), 255, np.uint8)), "white", point=True)

    def _tex_tag_of(self, comp_id: str) -> str:
        return next((t for t, c in self.textures.items() if c == comp_id), comp_id)

    def mesh(self, data: convert.MeshData, name: str) -> str:
        tag = f"rb:mesh:{data.digest[:16]}"
        self.used.add(tag)
        if getattr(self, "_cur_meshes", None) is not None:
            self._cur_meshes.add(tag)
        if tag not in self.meshes:
            slot = self.q.add_slot(self.mesh_root["id"], name, tag=tag)
            members = self._filter("StaticMesh", {"URL": uri("")})  # URL filled in by flush()
            self.meshes[tag] = self.q.add_component(slot, "StaticMesh", members)
            self.pending_meshes.append((data, members))
            self.stats["meshes imported"] += 1
        return self.meshes[tag]

    # ------------------------------------------------------------------ load state from the world
    def load(self, collection_name: str, known: set[str] = frozenset()):
        """known: uids of the objects to sync that had one before this sync, so may be in the world already."""
        name = f"ResoBuild: {collection_name}"
        world_root = self.link.get_slot("Root", depth=1)
        root_id = None
        for ch in world_root.get("children") or []:
            if _val(ch, "name") == name:
                if _tag(ch) == "rb:root":
                    root_id = ch["id"]
                else:  # milestone-1 build or a stray slot with our name: start over
                    self.q.remove_slot(ch["id"])
        self.world_tree = None
        if root_id is None:
            root_id = self._find_root(collection_name, name, known)
        self.root_existed = root_id is not None
        if root_id is None:
            self.root = {"id": self.q.add_slot("Root", name, tag="rb:root"), "children": []}
        else:
            self.root = self.link.get_slot(root_id, depth=-1)
        if self.root.get("children") is None:
            self.root["children"] = []
        assets = self.child_by_tag(self.root, "rb:assets", "Assets")
        assets_full = self.link.get_slot(assets["id"], depth=-1, components=True) if assets.get("children") \
            else assets
        self.tex_root = self.child_by_tag(assets_full, "rb:textures", "Textures")
        self.mat_root = self.child_by_tag(assets_full, "rb:materials", "Materials")
        self.mesh_root = self.child_by_tag(assets_full, "rb:meshes", "Meshes")

        self.tex_slots = {_tag(s): s for s in self.tex_root.get("children") or []
                          if _tag(s).startswith("rb:tex:") and self.component(s, "StaticTexture2D")}
        self.textures = {t: self.component(s, "StaticTexture2D")["id"] for t, s in self.tex_slots.items()}
        self.direct_load_old_textures()
        self.meshes = {_tag(s): self.component(s, "StaticMesh")["id"] for s in self.mesh_root.get("children") or []
                       if _tag(s).startswith("rb:mesh:") and self.component(s, "StaticMesh")}
        self.materials = {}
        for s in self.mat_root.get("children") or []:
            parts = _tag(s).split(":")
            if len(parts) == 4 and parts[1] == "mat":
                self.materials[parts[2]] = s
        # object slots anywhere under the root (they nest by parenting)
        self.objects: dict[str, dict] = {}
        self.parent_of: dict[str, str] = {}
        self.where = {self.root["id"]: Matrix.Identity(4)}  # slot id -> transform relative to the root
        for s, pid, at in reconnect.walk(self.root):
            self._take(s, pid, at)
        self.atlas_slots = {_tag(s).split(":")[2]: s for s in self.root["children"]
                            if _tag(s).startswith("rb:atlas:")}
        self._find_strays(known)
        self.flush()

    def _take(self, slot, parent_id, at):
        """Remember an object slot. Of several with one uid (copies made in Resonite) the first counts, unless it was
        moved and a later one is still where sync put it."""
        uid = reconnect.uid(slot)
        old = self.objects.get(uid)
        if uid and (old is None or (reconnect.unmoved(slot) and not reconnect.unmoved(old))):
            self.objects[uid] = slot
            self.parent_of[slot["id"]] = parent_id
            self.where[slot["id"]] = at

    def _whole_world(self) -> dict:
        """Every slot in the world (no components); read once per sync, and only when something isn't in its place."""
        if self.world_tree is None:
            self.world_tree = self.link.get_slot("Root", depth=-1)
        return self.world_tree

    def _find_root(self, collection_name, name, known):
        """The id of this collection's root when it isn't at the world root under its name (None: not in the world)."""
        key = (self.link.url, collection_name)
        root_id = None
        if key in _ROOTS:
            try:
                if _tag(self.link.get_slot(_ROOTS[key])) == reconnect.ROOT_TAG:
                    return _ROOTS[key]
            except LinkError:
                pass  # gone, or another session's world
            del _ROOTS[key]
        others = {f"ResoBuild: {c.name}" for c in (*bpy.data.collections, *(s.collection for s in bpy.data.scenes))
                  if c.name != collection_name}
        root = reconnect.find_root(self._whole_world(), name, known, others)
        if root is not None:
            root_id = _ROOTS[key] = root["id"]
            if _val(root, "name") != name:
                self.q.update_slot(root_id, name=name)
        return root_id

    def _find_strays(self, known):
        """Object slots that were parented somewhere outside the root."""
        missing = known - self.objects.keys()
        if not missing:
            return
        nodes = list(reconnect.walk(self._whole_world()))
        root_at = next((at for s, _, at in nodes if s["id"] == self.root["id"]), Matrix.Identity(4)).inverted_safe()
        for s, pid, at in reconnect.walk(self.world_tree, into_roots=False):
            if reconnect.uid(s) in missing:
                self._take(s, pid, root_at @ at)

    def recognize(self, blocks: dict, slots: dict, pool) -> set[str]:
        """Give blocks whose uid isn't in the world the uid of the slot with their name; returns those uids."""
        found = reconnect.match_names(blocks, slots, pool)
        for blk, uid in found.items():
            _set_uid(blk, uid)
            blocks[blk] = uid
        self.stats["recognized by name"] += len(found)
        return set(found.values())

    def pull_moves(self, objs, obj_uids, outdated=frozenset()) -> bool:
        """Move the Blender objects whose slots were moved in Resonite since the last sync, unless the object was
        moved in Blender too. objs: parents first. outdated: uids whose place in Blender is older than the world's,
        so the world's counts in any case. Returns whether anything moved."""
        in_set = set(objs)
        pulled = {}
        for obj in objs:
            parent = obj.parent if obj.parent in in_set else None
            slot = self.objects.get(obj_uids[obj])
            parent_slot = self.objects.get(obj_uids[parent]) if parent else self.root
            sent = reconnect.sent_place(_tag(slot)) if slot else None
            old = obj_uids[obj] in outdated
            if slot is None or parent_slot is None or obj.library is not None or (sent is None and not old):
                continue
            now = self.where[parent_slot["id"]].inverted_safe() @ self.where[slot["id"]]
            local = convert.to_reso_matrix(parent.matrix_world.inverted_safe() @ obj.matrix_world if parent
                                           else obj.matrix_world)
            if not reconnect.same(now, local) and (old or (not reconnect.same(now, sent)
                                                           and reconnect.same(local, sent))):
                pulled[obj] = (parent, convert.from_reso_matrix(now))
        for obj, (parent, local) in pulled.items():
            bpy.context.view_layer.update()  # a parent may just have moved
            obj.matrix_world = parent.matrix_world @ local if parent else local
        self.stats["moved in Resonite"] += len(pulled)
        return bool(pulled)

    # ------------------------------------------------------------------ objects
    def _attach(self, job: _Job, mat_uids):
        """(Re)create the ResoBuild-owned components on a slot; other components stay."""
        for c in job.existing:
            if _short(c.get("componentType", "")) in MANAGED:
                self.q.remove_component(c["id"])
        for old in job.old_lod_slots:
            self.q.remove_slot(old)
        if job.data:
            sm = self.mesh(job.data, "")
            collider_mesh = sm
            if not job.collision_only:
                mr = self._renderer(job.sid, sm, job.mats, mat_uids, job.weights)
                levels = [[mr]]
                for n, (ldata, lmats) in enumerate(job.lods, start=1):
                    lsm = self.mesh(ldata, "")
                    lsid = self.q.add_slot(job.sid, f"LOD{n}", tag=f"rb:lod:{n}")
                    levels.append([self._renderer(lsid, lsm, lmats, mat_uids)])
                    collider_mesh = lsm  # collide with the coarsest level: much cheaper, same footprint
                if job.lods or job.cull > 0:
                    lod_elements = []
                    for n, renderers in enumerate(levels):
                        last = n == len(levels) - 1
                        screen = job.cull if last else job.screens[min(n, len(job.screens) - 1)]
                        lod_elements.append({"$type": "syncObject", "members": {
                            "ScreenRelativeTransitionHeight": f(screen),
                            "Renderers": {"$type": "list", "elements": [ref(r) for r in renderers]}}})
                    self.add(job.sid, "LODGroup", {"LODs": {"$type": "list", "elements": lod_elements}})
            if job.collider is not None:
                collider_mesh = self.mesh(job.collider, "")
            if job.kind == "mesh":
                self.add(job.sid, "MeshCollider", {"Mesh": ref(collider_mesh), "Type": enum("Static", "ColliderType"),
                                                   "CharacterCollider": b(True)})
        if job.box:
            box = job.box
            self.add(job.sid, "BoxCollider", {"Size": f3(*box[0]), "Offset": f3(*box[1]),
                                              "Type": enum("Static", "ColliderType"), "CharacterCollider": b(True)})

    def _renderer(self, sid, sm, mats, mat_uids, weights=None):
        """MeshRenderer, or SkinnedMeshRenderer with its BlendShapeWeights when the mesh has blendshapes."""
        targets = [self.material(m, mat_uids.get(m, "default")) for m in mats]
        type_name, members = "MeshRenderer", {"Mesh": ref(sm)}
        if weights is not None:
            type_name = "SkinnedMeshRenderer"
            members["BlendShapeWeights"] = _float_list(weights)
        if REF_LIST_TWO_PASS:
            mr = self.add(sid, type_name, members)
            self.set_ref_list(mr, "Materials", targets)
            return mr
        return self.add(sid, type_name, {**members, "Materials": _ref_list(targets)})

    def _mats(self, obj, data, blend=None, mat_uids=None):
        """Material per submesh: the object's slot when it has one, else the evaluated mesh's own (merged scatter
        and other realized instances bring their materials with them). The blended top faces' submesh
        (splat.SPLAT) and side submeshes (splat.side_code) get the chunk's splat.SplatSets ({code: set}); atlased
        faces (atlas.code) their group's atlas material. With mat_uids, an object with baked light gets the baked
        versions of its materials."""
        if not data:
            return []
        slots = obj.material_slots
        out = []
        for i in data.material_indices:
            if i < 0:
                out.append((blend or {}).get(i))
                continue
            if i >= atlas.BASE:
                k, slot, only = atlas.decode(i)
                am = self.plan_of[obj].materials[k]
                if mat_uids is None:
                    out.append(am)
                    continue
                src = lightbake.ANY
                if slot >= 0:
                    src = convert.slot_material(slots[slot]) if slot < len(slots) else None
                    if src is None and slot < len(data.materials):
                        src = data.materials[slot]
                out.append(self._baked(am, obj, mat_uids, only, src))
                continue
            only = mat_uids is not None and i >= lightbake.ONLY
            i -= lightbake.ONLY if only else 0
            m = convert.slot_material(slots[i]) if 0 <= i < len(slots) else None
            if m is None and i < len(data.materials):
                m = data.materials[i]
            out.append(self._baked(m, obj, mat_uids, only) if mat_uids is not None else m)
        return out

    def _stale(self, mats, mat_uids, data):
        """Something the slot points at is gone: a replaced material, a material that wasn't in the world when this
        sync started (deleted in-world, or garbage-collected), or a mesh asset deleted in-world."""
        return (any(mat_uids.get(m, "default") in self.mats_replaced for m in mats)
                or any(mat_uids.get(m, "default") not in self.materials for m in mats)
                or (data is not None and f"rb:mesh:{data.digest[:16]}" not in self.meshes))

    def sync_object(self, obj, uid, parent_slot_id, parent_world, mat_uids, depsgraph, force):
        """Queue the slot changes for one object; component rebuilds go to self.jobs for later."""
        local = parent_world.inverted() @ obj.matrix_world if parent_world is not None else obj.matrix_world
        pos, rot, sca = convert.transform(local)
        collision_only = obj.name.lower().endswith("_col")
        active = is_active(obj, collision_only)
        chunk = float(convert.setting(obj, "reso_chunk", 0.0) or 0.0)
        # shape keys become blendshapes on a single renderer; chunks and colliders get them baked in
        weights = convert.shape_weights(obj) if not collision_only and chunk <= 0 else None

        # unchanged since the last sync, and the world still holds what we sent: reuse it, convert nothing
        settings, baked, vlit = self._object_settings(obj, mat_uids, collision_only)
        slot = self.objects.get(uid)
        entry = self.cache.get(uid) if self.cache is not None else None
        if (entry is not None and not force and uid not in self.dirty and entry["settings"] == settings
                and slot is not None and self._world_matches(slot, entry)
                and all(t in self.meshes for t in entry["meshes"])
                and all(t in self.textures for t in entry.get("textures", ()))
                and all(u in self.materials for u in entry["mat_uids"])
                and not any(u in self.mats_replaced for u in entry["mat_uids"])):
            sid = slot["id"]
            changes = self._slot_changes(slot, obj.name, pos, rot, sca, active, parent_slot_id, entry["tag"])
            self._lamp(obj, sid, slot)
            if changes:
                self._update_slot(sid, changes)
                self.stats["updated"] += 1
            else:
                self.stats["unchanged"] += 1
            self.used.update(entry["meshes"])
            self.used.update(entry.get("textures", ()))  # colour and height maps of its splat materials
            # its renderers still point at these materials; the implicit "default" one isn't in the scene's
            # material list, so without this garbage collection would delete it from under them
            self.used.update(f"rb:mat:{u}" for u in entry["mat_uids"])
            if entry.get("skinned") and weights is not None:
                self.weight_checks.append((sid, weights))
            self.new_cache[uid] = entry
            self.stats["reused"] += 1
            return sid
        self._cur_meshes, self._cur_mats, self._cur_textures = set(), set(), set()
        cur_chunks, cur_insts = {}, {}

        arrays = None
        if obj.type in ("MESH", "CURVE", "SURFACE", "META", "FONT"):
            arrays = convert.mesh_arrays(obj, depsgraph, blendshapes=weights is not None, lightmap=baked,
                                         light_slots=vertexlight.light_slots(obj) if vlit else None)
        if (baked or vlit) and arrays is not None:
            arrays.tri_mat = lightbake.mark_baked_only(obj, arrays, self.avatar_lamps, vertex=vlit)
        if obj in self.plan_of and arrays is not None:  # atlased faces: UVs into their rects, atlas materials
            arrays = self.plan_of[obj].remap(obj, arrays, split=baked and bool(len(getattr(obj, "reso_lightmaps", ()))))
        kind = "mesh" if collision_only else str(convert.setting(obj, "reso_collider", "none")).lower()
        chunked = arrays is not None and chunk > 0
        # blended surface layers: top faces of each chunk get a splat material (marked SPLAT in tri_mat), steep faces
        # next to ground of another layer a side splat material per facing (marked splat.side_code(f))
        blends = {} if collision_only else splat.plan(obj, arrays, chunk if chunked else 0.0)
        for ss in {id(v): v for d in blends.values() for v in d.values()}.values():
            ss.mats = [convert.slot_material(obj.material_slots[i]) if i < len(obj.material_slots) else None
                       for i in ss.layers]
            ss.name = (f"{obj.name} blend " + (f"{ss.ident} " if ss.ident else "")
                       + " + ".join(m.name if m else "Default" for m in ss.mats))
            mat_uids[ss] = f"{uid}b" + _h(list(ss.layers), *([ss.ident] if ss.ident else []),
                                          [mat_uids.get(m, "default") for m in ss.mats])[:8]
            self.material(ss, mat_uids[ss])  # created or updated in place even when no renderer is rebuilt
        data = convert.pack(arrays) if arrays is not None and not chunked else None
        if arrays is None or not arrays.shapes:
            weights = None  # no blendshapes after all (e.g. a modifier changes the topology): baked
        baked_uids = mat_uids if baked or vlit else None
        mats = self._mats(obj, data, blends.get(""), baked_uids)
        mesh_tag = f"rb:mesh:{data.digest[:16]}" if data else None
        box = self._box(obj) if kind == "box" else None
        # prop LODs (proplod): coarser meshes of the whole object. Not for meshes whose LODs couldn't show what the
        # full mesh does (blendshapes, baked light, atlas UVs)
        plods, pcull = [], 0.0
        if data and not collision_only and weights is None and not (baked or vlit) and obj not in self.plan_of:
            for la, lobj in proplod.lod_arrays(obj, depsgraph, arrays):
                ld = convert.pack(la)
                plods.append((ld, self._mats(lobj, ld)))
            pcull = proplod.cull(obj)
        config = _h(mesh_tag, [mat_uids.get(m, "default") for m in mats], collision_only, kind, box,
                    chunk if chunked else 0, *self._lod_key(plods, pcull, mat_uids))
        tag = f"rb:obj:{uid}:{config}"
        rmats = [] if collision_only else mats  # materials a renderer points at (collision-only: none)
        self._cur_mats.update(mat_uids.get(m, "default") for m in rmats)
        self._cur_mats.update(mat_uids.get(m, "default") for _, lm in plods for m in lm)

        if slot is None:
            sid = self.q.add_slot(parent_slot_id, obj.name, position=pos, rotation=rot, scale=sca,
                                  active=active, tag=reconnect.with_place(tag, pos, rot, sca))
            self.stats["created"] += 1
            rebuild = True
        else:
            sid = slot["id"]
            changes = self._slot_changes(slot, obj.name, pos, rot, sca, active, parent_slot_id, tag)
            rebuild = reconnect.base_tag(_tag(slot)) != tag or force or self._stale(rmats, mat_uids, data)
            if changes:
                self._update_slot(sid, changes)
                self.stats["updated"] += 1
            elif not rebuild:
                self.stats["unchanged"] += 1

        self._lamp(obj, sid, slot)
        if data:
            self.mesh(data, obj.name)  # mark the content-addressed mesh used even when nothing changed
        for n, (ld, _) in enumerate(plods, start=1):
            self.mesh(ld, f"{obj.name} LOD{n}")
        if rebuild:
            old_lods = [c["id"] for c in (slot or {}).get("children") or [] if _tag(c).startswith("rb:lod:")]
            self.jobs.append(_Job(sid, slot is not None, data, mats, kind, collision_only, box, plods, pcull, old_lods,
                                  weights=weights, screens=proplod.SCREEN))
            if slot is not None:
                self.stats["rebuilt"] += 1
        elif weights is not None:
            self.weight_checks.append((sid, weights))

        # chunks: child slots tagged rb:chunk:<key>:<hash>, each with its own mesh, renderer and collider
        old_chunks = {_tag(c).split(":")[2]: c for c in (slot or {}).get("children") or []
                      if _tag(c).startswith("rb:chunk:")}
        # LODs: coarser copies of each chunk that keep its border exactly (crack-free between any levels)
        levels = int(convert.setting(obj, "reso_lod", 0) or 0) if chunked else 0
        cull = float(convert.setting(obj, "reso_lod_cull", 0.0) or 0.0) if chunked else 0.0
        if chunked and arrays.instances is not None:  # merged scatter: LODs from its sources' LOD meshes
            pieces, lod_pieces = convert.split(arrays, chunk), proplod.merged_lods(arrays, chunk, obj, depsgraph)
        else:
            pieces, lod_pieces = convert.chunk_lods(arrays, chunk, levels) if chunked else ({}, [])
        pieces = {k: convert.pack(v) for k, v in pieces.items()}
        lod_pieces = [{k: convert.pack(v) for k, v in lp.items()} for lp in lod_pieces]
        for key, piece in pieces.items():
            cmats = self._mats(obj, piece, blends.get(key), baked_uids)
            lods = [(lp[key], self._mats(obj, lp[key], blends.get(key), baked_uids)) for lp in lod_pieces if key in lp]
            ctag = f"rb:chunk:{key}:" + _h(piece.digest[:16], [mat_uids.get(m, "default") for m in cmats],
                                          collision_only, kind, [d.digest[:16] for d, _ in lods], cull,
                                          [[mat_uids.get(m, "default") for m in lm] for _, lm in lods])
            cur_chunks[key] = [ctag, 0 if collision_only else len(lods)]  # LOD slots exist only with renderers
            rmats = [] if collision_only else cmats  # materials a renderer points at (collision-only: none)
            rlods = [(ld, [] if collision_only else lm) for ld, lm in lods]
            self._cur_mats.update(mat_uids.get(m, "default") for m in rmats)
            self._cur_mats.update(mat_uids.get(m, "default") for _, lm in rlods for m in lm)
            old = old_chunks.get(key)
            self.mesh(piece, f"{obj.name} {key}")
            for n, (ld, _) in enumerate(lods, start=1):
                self.mesh(ld, f"{obj.name} {key} LOD{n}")
            if old is None:
                csid = self.q.add_slot(sid, f"{obj.name} {key}", tag=ctag)
                self.jobs.append(_Job(csid, False, piece, cmats, kind, collision_only, None, lods, cull))
                self.stats["chunks sent"] += 1
            elif _tag(old) != ctag or force or self._stale(rmats, mat_uids, piece) or \
                    any(self._stale(lm, mat_uids, ld) for ld, lm in rlods):
                self.q.update_slot(old["id"], tag=ctag)
                old_lods = [c["id"] for c in old.get("children") or [] if _tag(c).startswith("rb:lod:")]
                self.jobs.append(_Job(old["id"], True, piece, cmats, kind, collision_only, None, lods, cull,
                                      old_lods))
                self.stats["chunks sent"] += 1
        for key, old in old_chunks.items():
            if key not in pieces:
                self.q.remove_slot(old["id"])

        # instances (scatter layers in Instances mode): child slots tagged rb:inst:<n>:<hash>, each pointing at
        # its source object's shared mesh asset
        old_insts = {_tag(c).split(":")[2]: c for c in (slot or {}).get("children") or []
                     if _tag(c).startswith("rb:inst:")}
        insts = self.instances.get(obj.name, [])
        inv = obj.matrix_world.inverted()
        for n, (src, mw) in enumerate(insts):
            sdata, smats, skind, sbox, slods, scull = self._source(src, depsgraph)
            ipos, irot, isca = convert.transform(inv @ mw)
            itag = f"rb:inst:{n}:" + _h(sdata.digest[:16] if sdata else None,
                                       [mat_uids.get(m, "default") for m in smats], skind, sbox,
                                       *self._lod_key(slods, scull, mat_uids))
            cur_insts[str(n)] = itag
            self._cur_mats.update(mat_uids.get(m, "default") for m in smats)
            self._cur_mats.update(mat_uids.get(m, "default") for _, lm in slods for m in lm)
            old = old_insts.get(str(n))
            if sdata:
                self.mesh(sdata, src.name)
            for k, (ld, _) in enumerate(slods, start=1):
                self.mesh(ld, f"{src.name} LOD{k}")
            if old is None:
                isid = self.q.add_slot(sid, src.name, position=ipos, rotation=irot, scale=isca, tag=itag)
                self.jobs.append(_Job(isid, False, sdata, smats, skind, False, sbox, slods, scull,
                                      screens=proplod.SCREEN))
                self.stats["instances sent"] += 1
                continue
            changes = {}
            for key, want, axes in (("position", ipos, "xyz"), ("rotation", irot, "xyzw"), ("scale", isca, "xyz")):
                have = _val(old, key) or {}
                if any(abs(have.get(a, 0) - w) > EPS for a, w in zip(axes, want)):
                    changes[key] = want
            rebuild_i = _tag(old) != itag or force or self._stale(smats, mat_uids, sdata)
            if rebuild_i:
                changes["tag"] = itag
                changes["name"] = src.name
                old_lods = [c["id"] for c in old.get("children") or [] if _tag(c).startswith("rb:lod:")]
                self.jobs.append(_Job(old["id"], True, sdata, smats, skind, False, sbox, slods, scull, old_lods,
                                      screens=proplod.SCREEN))
            if changes:
                self.q.update_slot(old["id"], **changes)
                self.stats["instances sent"] += 1
        for key, old in old_insts.items():
            if int(key) >= len(insts):
                self.q.remove_slot(old["id"])
        self.used.update(f"rb:mat:{u}" for u in self._cur_mats)  # also those only an unchanged renderer uses
        self.new_cache[uid] = {"settings": settings, "tag": tag, "chunks": cur_chunks, "insts": cur_insts,
                               "meshes": sorted(self._cur_meshes), "mat_uids": sorted(self._cur_mats),
                               "textures": sorted(self._cur_textures), "skinned": weights is not None}
        self._cur_meshes = self._cur_textures = None
        return sid

    def _object_settings(self, obj, mat_uids, collision_only):
        """(settings fingerprint, has a light map, has vertex light) of an object. Its baked materials are brought up
        to date here, before the reuse check: they follow edits to the originals even when nothing is rebuilt."""
        settings = self._settings_key(obj)
        if settings[-1] is not None:  # blended layers: their materials' content goes into the splat materials
            settings.append([self.mat_digest.get(mat_uids.get(convert.slot_material(s), "default"))
                             for s in obj.material_slots])
        plan = self.plan_of.get(obj)
        if plan is not None:  # where every atlased material's rect is
            settings.append(plan.digest)
        baked = not collision_only and lightbake.images(obj) is not None
        # light in the vertex colours instead (a light map wins when there are both)
        vlit = not collision_only and not baked and obj.type == "MESH" and vertexlight.light(obj) is not None
        if baked or vlit:
            split = baked and bool(len(getattr(obj, "reso_lightmaps", ())))
            pairs = {}  # (material, original) as _mats asks for them
            for m in {convert.slot_material(s) for s in obj.material_slots} or {None}:
                am = plan.material_for(m) if plan is not None else None
                pairs[(m, lightbake.ANY) if am is None else (am, m if split else lightbake.ANY)] = None
            for mat, src in pairs:
                look = src if isinstance(mat, atlas.AtlasMaterial) else mat
                maps = lightbake.images(obj, look) if baked else vlit
                for only in (False, True) if maps else ():
                    if baked:
                        u = self._baked_uid(mat, src, lightbake.BakedMaterial(mat, *maps, only=only), mat_uids)
                    else:
                        u = vertexlight.uid_for(mat_uids.get(mat, "default"),
                                                vertexlight.LitMaterial(mat, vertexlight.light(obj), 1.0, only))
                    if u in self.materials:  # in the world; whether something still uses it shows below
                        was_used = f"rb:mat:{u}" in self.used
                        self._baked(mat, obj, mat_uids, only, src)
                        if not was_used:
                            self.used.discard(f"rb:mat:{u}")
            if self.avatar_lamps:  # which faces ignore real lights depends on where those lamps are
                settings.append([[lamps.live_light(o)["type"], [round(v, 4) for r in
                                 obj.matrix_world.inverted_safe() @ o.matrix_world for v in r]]
                                 for o in lamps.reaching(self.avatar_lamps, obj)])
        return settings, baked, vlit

    @staticmethod
    def _settings_key(obj):
        """Everything besides geometry that decides what an object syncs as; cheap to read every sync."""
        sc = getattr(obj, "reso_scatter", None)
        scat = None
        if sc is not None and sc.terrain:  # with its sources' LOD settings: they decide its LODs
            scat = [sc.mode, sc.collection.name if sc.collection else "",
                    [[o.name, proplod.settings_key(o)] for it in scatter.source_items(sc.collection)
                     for o, _ in proplod.item_objects(it)] if sc.collection else []]
        return [obj.type, obj.name.lower().endswith("_col"), str(convert.setting(obj, "reso_collider", "none")),
                float(convert.setting(obj, "reso_chunk", 0.0) or 0.0), int(convert.setting(obj, "reso_lod", 0) or 0),
                round(float(convert.setting(obj, "reso_lod_cull", 0.0) or 0.0), 6),
                [m.name if m else "" for m in map(convert.slot_material, obj.material_slots)], scat,
                lightbake.settings_key(obj), vertexlight.settings_key(obj), splat.settings_key(obj),
                proplod.settings_key(obj)]

    @staticmethod
    def _world_matches(slot, entry):
        """The world still holds the slots this object sent last time (nobody deleted or replaced them)."""
        if reconnect.base_tag(_tag(slot)) != entry["tag"]:
            return False
        chunks, insts = {}, {}
        for c in slot.get("children") or []:
            t = _tag(c)
            if t.startswith("rb:chunk:"):
                lods = sum(1 for g in c.get("children") or [] if _tag(g).startswith("rb:lod:"))
                chunks[t.split(":")[2]] = [t, lods]
            elif t.startswith("rb:inst:"):
                insts[t.split(":")[2]] = t
        return chunks == entry["chunks"] and insts == entry["insts"]

    def _slot_changes(self, slot, name, pos, rot, sca, active, parent_slot_id, tag):
        """tag: the object's tag without its transform."""
        changes = {}
        if _val(slot, "name") != name:
            changes["name"] = name
        if _val(slot, "isActive") != active:
            changes["isActive"] = active
        for key, want, axes in (("position", pos, "xyz"), ("rotation", rot, "xyzw"), ("scale", sca, "xyz")):
            have = _val(slot, key) or {}
            if any(abs(have.get(a, 0) - w) > EPS for a, w in zip(axes, want)):
                changes[key] = want
        if self.parent_of.get(slot["id"]) != parent_slot_id:
            changes.update(parent=parent_slot_id, position=pos, rotation=rot, scale=sca)
        sent = reconnect.sent_place(_tag(slot))
        if (changes.keys() & {"position", "rotation", "scale"} or reconnect.base_tag(_tag(slot)) != tag
                or sent is None or not reconnect.same(sent, reconnect.compose(pos, rot, sca))):
            changes["tag"] = reconnect.with_place(tag, pos, rot, sca)
        return changes

    def _update_slot(self, sid, changes):
        """A new parent goes first, on its own: the transform is relative to it."""
        if "parent" in changes:
            self.q.update_slot(sid, parent=changes.pop("parent"))
        self.q.update_slot(sid, **changes)

    @staticmethod
    def _lod_key(lods, cull, mat_uids):
        """What an object's or instance's LODGroup is made of, for its tag."""
        return ([d.digest[:16] for d, _ in lods], [[mat_uids.get(m, "default") for m in lm] for _, lm in lods],
                round(cull, 6))

    def _source(self, src, depsgraph):
        """Mesh data, materials, collider kind, box, LOD levels [(MeshData, materials)] and Cull Below of an
        instanced source object (cached per sync)."""
        key = src.original.name
        if key not in self.source_cache:
            arrays = convert.mesh_arrays(src, depsgraph)
            data = convert.pack(arrays) if arrays is not None else None
            orig = src.original
            kind = str(convert.setting(orig, "reso_collider", "none")).lower()
            lods = [(ld := convert.pack(la), self._mats(lobj, ld)) for la, lobj in proplod.lod_arrays(orig, depsgraph, arrays)]
            self.source_cache[key] = (data, self._mats(orig, data), kind, self._box(orig) if kind == "box" else None,
                                      lods, proplod.cull(orig))
        return self.source_cache[key]

    def sync_merged(self, plan, mat_uids, depsgraph, force):
        """One slot for the merged members of an atlas group (Merge Meshes): one mesh in the root's space, one renderer
        with a submesh per material, and a MeshCollider from the members that have one (all of them with the group's
        Merged Collider)."""
        objs = plan.merged
        key = f"atlas:{plan.uid}"
        uids = [convert.setting(o, "reso_uid", "") for o in objs]
        settings = [plan.digest, plan.collide]
        for o in objs:  # also brings their baked materials up to date
            settings.append([self._object_settings(o, mat_uids, False)[0],
                             [round(v, 6) for row in o.matrix_world for v in row]])
        name = f"{plan.name} (merged)"
        slot = self.atlas_slots.get(plan.uid)
        self.atlas_live.add(plan.uid)
        entry = self.cache.get(key) if self.cache is not None else None
        if (entry is not None and not force and not self.dirty & set(uids) and entry["settings"] == settings
                and slot is not None and _tag(slot) == entry["tag"]
                and all(t in self.meshes for t in entry["meshes"])
                and all(u in self.materials and u not in self.mats_replaced for u in entry["mat_uids"])):
            if _val(slot, "name") != name:
                self.q.update_slot(slot["id"], name=name)
            self.used.update(entry["meshes"])
            self.used.update(f"rb:mat:{u}" for u in entry["mat_uids"])
            self.new_cache[key] = entry
            self.stats["reused"] += 1
            return slot["id"]

        parts, colliders, finals = [], [], {}
        for o in objs:
            baked = lightbake.images(o) is not None
            vlit = not baked and vertexlight.light(o) is not None
            a = convert.mesh_arrays(o, depsgraph, lightmap=baked,
                                    light_slots=vertexlight.light_slots(o) if vlit else None)
            if a is None:
                continue
            if baked or vlit:
                a.tri_mat = lightbake.mark_baked_only(o, a, self.avatar_lamps, vertex=vlit)
            a = plan.remap(o, a)
            codes = [int(c) for c in np.unique(a.tri_mat)]
            mats = self._mats(o, SimpleNamespace(material_indices=codes, materials=a.materials), None,
                              mat_uids if baked or vlit else None)
            lut = np.array([finals.setdefault(m, len(finals)) for m in mats], np.int32)  # code -> merged submesh
            a.tri_mat = lut[np.searchsorted(codes, a.tri_mat)]
            a = atlas.to_world(a, convert.to_reso_matrix(o.matrix_world))
            parts.append(a)
            if plan.collide or str(convert.setting(o, "reso_collider", "none")).lower() == "mesh":
                colliders.append(a)
        if not parts:
            self.atlas_live.discard(plan.uid)
            return None
        data = convert.pack(atlas.concat(parts))
        order = list(finals)
        mats = [order[i] for i in data.material_indices]
        kind = "mesh" if colliders else "none"
        cdata = None
        if colliders and len(colliders) < len(parts):  # collide with the members that had a mesh collider only
            cdata = convert.pack(convert.MeshArrays(
                pos=np.concatenate([c.pos for c in colliders]), nor=np.concatenate([c.nor for c in colliders]),
                uv=None, col=None, tris=np.concatenate([c.tris + n for c, n in zip(
                    colliders, np.cumsum([0] + [len(c.pos) for c in colliders[:-1]]))]).astype(np.int32),
                tri_mat=np.zeros(sum(len(c.tris) for c in colliders), np.int32)))
        config = _h(data.digest[:16], [mat_uids.get(m, "default") for m in mats], kind,
                    cdata.digest[:16] if cdata else None)
        tag = f"rb:atlas:{plan.uid}:{config}"
        meshes = []
        for d in (data, cdata):
            if d is not None:
                self.mesh(d, name)
                meshes.append(f"rb:mesh:{d.digest[:16]}")
        if slot is None:
            sid = self.q.add_slot(self.root["id"], name, tag=tag)
            rebuild = True
            self.stats["created"] += 1
        else:
            sid = slot["id"]
            changes = {}
            if _val(slot, "name") != name:
                changes["name"] = name
            for k, want, axes in (("position", (0, 0, 0), "xyz"), ("rotation", (0, 0, 0, 1), "xyzw"),
                                  ("scale", (1, 1, 1), "xyz")):
                have = _val(slot, k) or {}
                if any(abs(have.get(a, w) - w) > EPS for a, w in zip(axes, want)):
                    changes[k] = want
            rebuild = _tag(slot) != tag or force or self._stale(mats, mat_uids, data)
            if rebuild:
                changes["tag"] = tag
                self.stats["rebuilt"] += 1
            if changes:
                self.q.update_slot(sid, **changes)
        if rebuild:
            job = _Job(sid, slot is not None, data, mats, kind, False, None)
            job.collider = cdata
            self.jobs.append(job)
        used = sorted({mat_uids.get(m, "default") for m in mats})
        self.used.update(f"rb:mat:{u}" for u in used)
        self.new_cache[key] = {"settings": settings, "tag": tag, "meshes": meshes, "mat_uids": used}
        return sid

    def build_components(self, mat_uids):
        """Read the current components of every existing slot being rebuilt (one batch), then queue the rebuilds."""
        fetch = [j for j in self.jobs if j.fetch]
        if fetch:
            q = self.link.queue()
            idx = [q.get_slot(j.sid, depth=0, components=True) for j in fetch]
            res = q.flush()
            for j, k in zip(fetch, idx):
                j.existing = res[k]["data"].get("components") or []
        for j in self.jobs:
            self._attach(j, mat_uids)
        self.jobs = []

    def check_weights(self):
        """Blendshape weights of skinned slots that weren't rebuilt: read them from the world (one batch) and set
        the ones that differ. Resonite fills the list in once the mesh asset has loaded, so this also repairs
        weights that didn't stick when the renderer was created."""
        if not self.weight_checks:
            return
        q = self.link.queue()
        idx = [q.get_slot(sid, depth=0, components=True) for sid, _ in self.weight_checks]
        res = q.flush()
        for (sid, weights), k in zip(self.weight_checks, idx):
            comp = self.component(res[k].get("data") or {}, "SkinnedMeshRenderer")
            if comp is None:
                continue
            els = ((comp.get("members") or {}).get("BlendShapeWeights") or {}).get("elements") or []
            have = [e.get("value") for e in els]
            if len(have) == len(weights) and all(h is not None and abs(h - w) <= EPS
                                                 for h, w in zip(have, weights)):
                continue
            self.q.update_component(comp["id"], {"BlendShapeWeights": _float_list(
                weights, [e.get("id") for e in els])})
            self.stats["weights updated"] += 1
        self.weight_checks = []

    @staticmethod
    def _box(obj):
        import numpy as np
        r = convert.to_reso_points(np.array([list(c) for c in obj.bound_box], np.float32))
        lo, hi = r.min(axis=0), r.max(axis=0)
        return tuple(round(float(v), 6) for v in hi - lo), tuple(round(float(v), 6) for v in (lo + hi) / 2)

    # ------------------------------------------------------------------ whole sync
    def run(self, collection, depsgraph, force=False):
        self.used: set[str] = set()
        self.mat_done: dict[str, str] = {}
        self.height_files: dict = {}
        self.baked: dict[tuple, lightbake.BakedMaterial] = {}
        self.mats_replaced: set[str] = set()
        self.jobs: list[_Job] = []
        objs = synced_objects(collection)
        self.load(collection.name, {convert.setting(o, "reso_uid", "") for o in objs} - {""})
        obj_uids = ensure_uids(objs)
        in_set = set(objs)

        def depth(o):
            d = 0
            while o.parent in in_set:
                o, d = o.parent, d + 1
            return d

        cache_key = (self.link.url, collection.name)
        # a file that knows none of the build was closed without saving after it synced: its places are outdated. Not
        # so when this Blender session synced it: then an undo took the uids away, and the places are what it went back to
        unsaved = cache_key not in _CACHE and not any(u in self.objects for u in obj_uids.values())
        recognized = self.recognize(obj_uids, self.objects, bpy.data.objects)
        if self.pull_moves(sorted(objs, key=depth), obj_uids, recognized if unsaved else frozenset()):
            depsgraph = scatter.settled_depsgraph()
        prev = _CACHE.get(cache_key)
        seq = _seq  # edits up to here are what this sync sends; later ones stay dirty for the next
        if _tracking and prev and self.root_existed and prev["root"] == self.root["id"]:
            self.cache = prev["objs"]
            self.dirty = self.dirty | dirty_since(prev["seq"]) | recognized

        self.avatar_lamps = [o for o in objs if lamps.mode(o) == "AVATARS" and is_active(o)]
        mats = {m for o in objs for m in map(convert.slot_material, o.material_slots) if m}
        # scatter layers bring their sources' materials (merged meshes carry them; instances use them)
        self.instances: dict[str, list] = {}
        self.source_cache: dict = {}
        sources = set()
        for o in objs:
            sc = getattr(o, "reso_scatter", None)
            if sc is not None and sc.collection is not None:
                sources |= {s.material for so in sc.collection.all_objects for s in so.material_slots if s.material}
        mats |= sources
        # own LOD meshes are never synced themselves, but their materials show
        mats |= {s.material for lo in proplod.lod_meshes() for s in lo.material_slots if s.material}
        inst_mode = {o.name for o in objs if getattr(getattr(o, "reso_scatter", None), "mode", "") == "INSTANCES"
                     and o.reso_scatter.collection is not None}
        if inst_mode:
            for inst in depsgraph.object_instances:
                if inst.is_instance and inst.parent is not None and inst.parent.original.name in inst_mode:
                    self.instances.setdefault(inst.parent.original.name, []).append(
                        (inst.object.original, inst.matrix_world.copy()))  # iterator refs die after the loop
        mat_uids = ensure_uids(sorted(mats, key=lambda m: m.name))
        # blended and baked materials have longer uids, made from these
        self.recognize(mat_uids, {u: s for u, s in self.materials.items() if len(u) == 12}, bpy.data.materials)
        # atlas groups: their atlased materials become pages of the group's atlas
        self.plans = atlas.build(bpy.context.scene, objs, depsgraph)
        self.plan_of = {o: p for p in self.plans for o in p.members}
        absorbed = set().union(*(p.absorbed for p in self.plans))  # merged members get no slot of their own
        hidden = set().union(*(p.hidden for p in self.plans))
        own = set(sources)  # materials something still shows as themselves
        for o in objs:
            p = self.plan_of.get(o)
            if o not in hidden:
                own |= {m for m in map(convert.slot_material, o.material_slots) if m and (p is None or m not in p.of)}
        for p in self.plans:
            for am in p.materials:
                mat_uids[am] = am.uid
        # assets: materials first, so a material replaced because lit/unlit flipped is known before any object
        # decides whether its renderer needs rebuilding
        for m in sorted(mats & own, key=lambda m: m.name):
            self.material(m, mat_uids[m])
        for p in self.plans:
            for am in p.materials:
                self.material(am, am.uid)
        self.flush()
        for cid, type_name in self.offset_resets:
            self.set_members(cid, type_name, {"TextureOffset": f2(0.0, 0.0)})
        self.offset_resets = []

        # objects and chunks: slots first (new ones get client IDs, so children can name them as parent)
        slot_of: dict = {}
        for obj in sorted(objs, key=depth):
            if obj in absorbed:
                continue
            parent = obj.parent
            while parent in absorbed:  # a merged parent has no slot: the next one up that has
                parent = parent.parent
            parent = parent if parent in in_set else None
            slot_of[obj] = self.sync_object(obj, obj_uids[obj], slot_of[parent] if parent else self.root["id"],
                                            parent.matrix_world if parent else None, mat_uids, depsgraph, force)
        for p in self.plans:
            if p.merged:
                self.sync_merged(p, mat_uids, depsgraph, force)
        self.build_components(mat_uids)
        self.flush()
        self.fill_ref_lists()
        self.check_weights()
        self.flush()

        # garbage collection: deleted objects (their slots go, with anything parented under them)
        live = {u for o, u in obj_uids.items() if o not in absorbed}
        for uid, slot in self.objects.items():
            if uid not in live:
                self.q.remove_slot(slot["id"], may_fail=True)  # may be gone already with a removed parent
                self.stats["removed"] += 1
        for uid, slot in self.atlas_slots.items():  # merged groups that aren't merged any more
            if uid not in self.atlas_live:
                self.q.remove_slot(slot["id"])
                self.stats["removed"] += 1
        # unused assets
        for container, prefix in ((self.tex_root, "rb:tex:"), (self.mesh_root, "rb:mesh:")):
            for s in container.get("children") or []:
                if _tag(s).startswith(prefix) and _tag(s) not in self.used:
                    self.q.remove_slot(s["id"])
        for uid, s in self.materials.items():
            if f"rb:mat:{uid}" not in self.used and uid not in self.mats_replaced:
                self.q.remove_slot(s["id"])
        self.flush()
        if _tracking:  # remember what was sent; a root created just now has a client ID, so start fresh next time
            _CACHE[cache_key] = {"root": self.root["id"] if self.root_existed else None, "seq": seq,
                                 "objs": self.new_cache}


def sync(url: str, collection=None, log=print, force=False) -> dict:
    collection = collection or bpy.context.scene.collection
    # flushes pending updates into the edit marks first; scatter layers catch up with edited source objects
    depsgraph = scatter.settled_depsgraph()
    t0 = time.perf_counter()
    # Syncer.run consumes only the edits made since this collection's last sync, and records what it sent only
    # when it gets to the end: a failed sync leaves every edit pending for the next try.
    with Link(url) as link:
        s = Syncer(link, log)
        s.run(collection, depsgraph, force)
    stats = {k: v for k, v in s.stats.items() if v}
    stats["seconds"] = round(time.perf_counter() - t0, 2)
    return stats


__all__ = ["sync", "Syncer", "LinkError", "ensure_uids"]
