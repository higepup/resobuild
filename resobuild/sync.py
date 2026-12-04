"""Push a Blender collection into a running Resonite world over ResoniteLink, incrementally.

The world holds the sync state itself, in slot tags, so it survives Blender restarts:

  ResoBuild: <collection>          tag rb:root
    Assets                         tag rb:assets
      Textures/<image>             tag rb:tex:<content hash>:<P|B>   StaticTexture2D
      Materials/<material>         tag rb:mat:<material uid>:<hash>  PBS_Metallic / UnlitMaterial
      Meshes/<object>              tag rb:mesh:<mesh hash>           StaticMesh
    <object>                       tag rb:obj:<object uid>:<hash>    MeshRenderer, colliders
      <child object> ...

- Each sync compares Blender with those tags: a moved/renamed/hidden object is a slot update; an object's
  components are rebuilt only when its mesh, materials or collider settings change (the hash in its tag).
- Meshes and textures are content-addressed: imported once, shared, removed when nothing uses them.
- A material keeps its component; colour/texture changes update it in place.
- Slots without an rb: tag (things added by hand in Resonite) are never touched. On object slots, ResoBuild
  owns MeshRenderer, MeshCollider and BoxCollider; other components added by hand stay.

Per-object settings: reso_collider "none" | "mesh" | "box"; objects named "*_col" are collision only.
Per-material: reso_unlit, reso_cutout. Texture filtering follows the Image Texture node (Closest -> Point).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid

import bpy

from . import convert
from .link import Link, LinkError, b, colorx, enum, enum_n, f, f3, ref, uri

MANAGED = ("MeshRenderer", "MeshCollider", "BoxCollider", "StaticMesh")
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


def _tag(slot) -> str:
    return ((slot.get("tag") or {}).get("value")) or ""


def _val(slot, key):
    return (slot.get(key) or {}).get("value")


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


# ---------------------------------------------------------------------------------------- syncer
class Syncer:
    def __init__(self, link: Link, log=print):
        self.link = link
        self.log = log
        self.members_cache: dict[str, set[str]] = {}
        self.missing: set = set()
        self.stats = {k: 0 for k in ("created", "updated", "rebuilt", "removed", "unchanged",
                                     "chunks sent", "meshes imported", "textures imported", "materials changed")}

    # ------------------------------------------------------------------ helpers
    def add(self, slot: str, type_name: str, members: dict | None = None) -> str:
        """Add a component; set only the members this Resonite build has (unknown ones are reported once)."""
        cid = self.link.add_component(slot, type_name)
        if type_name not in self.members_cache:
            self.members_cache[type_name] = set(self.link.get_component(cid).get("members", {}))
        if members:
            self.set_members(cid, type_name, members)
        return cid

    def set_members(self, cid: str, type_name: str, members: dict):
        known = self.members_cache.get(type_name)
        if known is None:
            known = self.members_cache[type_name] = set(self.link.get_component(cid).get("members", {}))
        ok = {k: v for k, v in members.items() if k in known}
        for k in members.keys() - known:
            if (type_name, k) not in self.missing:
                self.missing.add((type_name, k))
                self.log(f"note: {type_name} has no member {k!r}; skipped")
        if ok:
            self.link.update_component(cid, ok)

    def child_by_tag(self, parent: dict, tag: str, name: str) -> dict:
        for ch in parent.get("children") or []:
            if _tag(ch) == tag:
                return ch
        sid = self.link.add_slot(parent["id"], name, tag=tag)
        node = {"id": sid, "tag": {"value": tag}, "children": [], "components": []}
        if parent.get("children") is None:
            parent["children"] = []
        parent["children"].append(node)
        return node

    @staticmethod
    def component(slot: dict, short: str):
        return next((c for c in slot.get("components") or [] if _short(c.get("componentType", "")) == short), None)

    # ------------------------------------------------------------------ assets
    def texture(self, img, point: bool) -> str:
        path = convert.image_file(img)
        tag = f"rb:tex:{_file_hash(path)}:{'P' if point else 'B'}"
        self.used.add(tag)
        if tag in self.textures:
            return self.textures[tag]
        slot = self.link.add_slot(self.tex_root["id"], img.name, tag=tag)
        url = self.link.import_texture_file(path)
        cid = self.add(slot, "StaticTexture2D", {
            "URL": uri(url),
            "FilterMode": enum_n("Point" if point else "Bilinear", "TextureFilterMode"),
            "Uncompressed": b(point),  # block compression smears pixel art
            "WrapModeU": enum("Repeat", "TextureWrapMode"),
            "WrapModeV": enum("Repeat", "TextureWrapMode"),
        })
        self.textures[tag] = cid
        self.stats["textures imported"] += 1
        return cid

    def material(self, mat, uid: str) -> str:
        """Material component id; created, updated in place, or replaced when unlit/lit flips."""
        if uid in self.mat_done:
            return self.mat_done[uid]
        info = convert.material_info(mat)
        tex = self.texture(info.image, info.point_filter) if info.image else None
        type_name = "UnlitMaterial" if info.unlit else "PBS_Metallic"
        digest = _h(type_name, info.color, info.alpha_clip, tex and self._tex_tag_of(tex))
        tag = f"rb:mat:{uid}:{digest}"
        self.used.add(f"rb:mat:{uid}")
        col, blend = colorx(*info.color), enum("Cutout" if info.alpha_clip else "Opaque", "BlendMode")
        if info.unlit:
            members = {"TintColor": col, "BlendMode": blend, "Texture": ref(tex)}
        else:
            members = {"AlbedoColor": col, "Smoothness": f(0.0), "Metallic": f(0.0), "BlendMode": blend,
                       "AlbedoTexture": ref(tex)}
            if info.alpha_clip:
                members["AlphaCutoff"] = f(0.5)
        slot = self.materials.get(uid)
        comp = self.component(slot, type_name) if slot else None
        if slot and comp:
            if _tag(slot) != tag:
                self.set_members(comp["id"], type_name, members)
                self.link.update_slot(slot["id"], tag=tag, name=info.name)
                self.stats["materials changed"] += 1
            cid = comp["id"]
        else:
            if slot:  # type flipped: replace the slot; objects using it get their renderers refreshed
                self.link.remove_slot(slot["id"])
                self.mats_replaced.add(uid)
            sid = self.link.add_slot(self.mat_root["id"], info.name, tag=tag)
            cid = self.add(sid, type_name, members)
            self.stats["materials changed"] += 1
        self.mat_done[uid] = cid
        return cid

    def _tex_tag_of(self, comp_id: str) -> str:
        return next((t for t, c in self.textures.items() if c == comp_id), comp_id)

    def mesh(self, data: convert.MeshData, name: str) -> str:
        tag = f"rb:mesh:{data.digest[:16]}"
        self.used.add(tag)
        if tag not in self.meshes:
            url = self.link.import_mesh_raw(data.header, data.payload)
            slot = self.link.add_slot(self.mesh_root["id"], name, tag=tag)
            self.meshes[tag] = self.add(slot, "StaticMesh", {"URL": uri(url)})
            self.stats["meshes imported"] += 1
        return self.meshes[tag]

    # ------------------------------------------------------------------ load state from the world
    def load(self, collection_name: str):
        name = f"ResoBuild: {collection_name}"
        world_root = self.link.get_slot("Root", depth=1)
        root_id = None
        for ch in world_root.get("children") or []:
            if _val(ch, "name") == name:
                if _tag(ch) == "rb:root":
                    root_id = ch["id"]
                else:  # milestone-1 build or a stray slot with our name: start over
                    self.link.remove_slot(ch["id"])
        if root_id is None:
            root_id = self.link.add_slot("Root", name, tag="rb:root")
        self.root = self.link.get_slot(root_id, depth=-1)
        if self.root.get("children") is None:
            self.root["children"] = []
        assets = self.child_by_tag(self.root, "rb:assets", "Assets")
        assets_full = self.link.get_slot(assets["id"], depth=-1, components=True) if assets.get("children") \
            else assets
        self.tex_root = self.child_by_tag(assets_full, "rb:textures", "Textures")
        self.mat_root = self.child_by_tag(assets_full, "rb:materials", "Materials")
        self.mesh_root = self.child_by_tag(assets_full, "rb:meshes", "Meshes")

        self.textures = {_tag(s): self.component(s, "StaticTexture2D")["id"] for s in self.tex_root.get("children") or []
                         if _tag(s).startswith("rb:tex:") and self.component(s, "StaticTexture2D")}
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

        def walk(s, parent_id):
            t = _tag(s)
            if t.startswith("rb:obj:"):
                self.objects[t.split(":")[2]] = s
                self.parent_of[s["id"]] = parent_id
            if t in ("rb:assets",):
                return
            for ch in s.get("children") or []:
                walk(ch, s["id"])

        for ch in self.root["children"]:
            walk(ch, self.root["id"])

    # ------------------------------------------------------------------ objects
    # ------------------------------------------------------------------ objects
    def _attach(self, sid, existing, data, mats, mat_uids, kind, collision_only, box):
        """(Re)create the ResoBuild-owned components on a slot; other components stay."""
        for c in existing:
            if _short(c.get("componentType", "")) in MANAGED:
                self.link.remove_component(c["id"])
        if data:
            sm = self.mesh(data, "")
            if not collision_only:
                mr = self.add(sid, "MeshRenderer", {"Mesh": ref(sm)})
                self.link.set_ref_list(mr, "Materials", [self.material(m, mat_uids.get(m, "default")) for m in mats])
            if kind == "mesh":
                self.add(sid, "MeshCollider", {"Mesh": ref(sm), "Type": enum("Static", "ColliderType"),
                                               "CharacterCollider": b(True)})
        if box:
            self.add(sid, "BoxCollider", {"Size": f3(*box[0]), "Offset": f3(*box[1]),
                                          "Type": enum("Static", "ColliderType"), "CharacterCollider": b(True)})

    def _mats(self, obj, data):
        slots = obj.material_slots
        return [slots[i].material if i < len(slots) else None for i in (data.material_indices if data else [])]

    def _stale(self, mats, mat_uids, data):
        """Something the slot points at is gone: a replaced material or a mesh asset deleted in-world."""
        return (any(mat_uids.get(m) in self.mats_replaced for m in mats)
                or (data is not None and f"rb:mesh:{data.digest[:16]}" not in self.meshes))

    def sync_object(self, obj, uid, parent_slot_id, parent_world, mat_uids, depsgraph, force):
        local = parent_world.inverted() @ obj.matrix_world if parent_world is not None else obj.matrix_world
        pos, rot, sca = convert.transform(local)
        arrays = None
        if obj.type in ("MESH", "CURVE", "SURFACE", "META", "FONT"):
            arrays = convert.mesh_arrays(obj, depsgraph)
        collision_only = obj.name.lower().endswith("_col")
        kind = "mesh" if collision_only else str(convert.setting(obj, "reso_collider", "none")).lower()
        chunk = float(convert.setting(obj, "reso_chunk", 0.0) or 0.0)
        chunked = arrays is not None and chunk > 0
        data = convert.pack(arrays) if arrays is not None and not chunked else None
        mats = self._mats(obj, data)
        mesh_tag = f"rb:mesh:{data.digest[:16]}" if data else None
        box = self._box(obj) if kind == "box" else None
        config = _h(mesh_tag, [mat_uids.get(m, "default") for m in mats], collision_only, kind, box,
                    chunk if chunked else 0)
        tag = f"rb:obj:{uid}:{config}"
        active = not obj.hide_render

        slot = self.objects.get(uid)
        if slot is None:
            sid = self.link.add_slot(parent_slot_id, obj.name, position=pos, rotation=rot, scale=sca,
                                     active=active, tag=tag)
            self.stats["created"] += 1
            rebuild, existing = True, []
        else:
            sid = slot["id"]
            changes = {}
            if _val(slot, "name") != obj.name:
                changes["name"] = obj.name
            if _val(slot, "isActive") != active:
                changes["isActive"] = active
            for key, want, axes in (("position", pos, "xyz"), ("rotation", rot, "xyzw"), ("scale", sca, "xyz")):
                have = _val(slot, key) or {}
                if any(abs(have.get(a, 0) - w) > EPS for a, w in zip(axes, want)):
                    changes[key] = want
            if self.parent_of.get(sid) != parent_slot_id:
                changes["parent"] = parent_slot_id
            rebuild = _tag(slot) != tag or force or self._stale(mats, mat_uids, data)
            if rebuild:
                changes["tag"] = tag
            if changes:
                self.link.update_slot(sid, **changes)
                self.stats["updated"] += 1
            elif not rebuild:
                self.stats["unchanged"] += 1
            existing = self.link.get_slot(sid, depth=0, components=True).get("components") or [] if rebuild else []

        if data:
            self.mesh(data, obj.name)  # mark the content-addressed mesh used even when nothing changed
        if rebuild:
            self._attach(sid, existing, data, mats, mat_uids, kind, collision_only, box)
            if slot is not None:
                self.stats["rebuilt"] += 1

        # chunks: child slots tagged rb:chunk:<key>:<hash>, each with its own mesh, renderer and collider
        old_chunks = {_tag(c).split(":")[2]: c for c in (slot or {}).get("children") or []
                      if _tag(c).startswith("rb:chunk:")}
        pieces = {k: convert.pack(v) for k, v in convert.split(arrays, chunk).items()} if chunked else {}
        for key, piece in pieces.items():
            cmats = self._mats(obj, piece)
            ctag = f"rb:chunk:{key}:" + _h(piece.digest[:16], [mat_uids.get(m, "default") for m in cmats],
                                          collision_only, kind)
            old = old_chunks.get(key)
            self.mesh(piece, f"{obj.name} {key}")
            if old is None:
                csid = self.link.add_slot(sid, f"{obj.name} {key}", tag=ctag)
                self._attach(csid, [], piece, cmats, mat_uids, kind, collision_only, None)
                self.stats["chunks sent"] += 1
            elif _tag(old) != ctag or force or self._stale(cmats, mat_uids, piece):
                comps = self.link.get_slot(old["id"], depth=0, components=True).get("components") or []
                self.link.update_slot(old["id"], tag=ctag)
                self._attach(old["id"], comps, piece, cmats, mat_uids, kind, collision_only, None)
                self.stats["chunks sent"] += 1
        for key, old in old_chunks.items():
            if key not in pieces:
                self.link.remove_slot(old["id"])
        return sid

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
        self.mats_replaced: set[str] = set()
        self.load(collection.name)

        objs = [o for o in collection.all_objects]
        obj_uids = ensure_uids(objs)
        mats = {s.material for o in objs for s in o.material_slots if s.material}
        mat_uids = ensure_uids(sorted(mats, key=lambda m: m.name))
        in_set = set(objs)
        # materials first, so a material replaced because lit/unlit flipped is known before any object
        # decides whether its renderer needs rebuilding
        for m in sorted(mats, key=lambda m: m.name):
            self.material(m, mat_uids[m])

        def depth(o):
            d = 0
            while o.parent in in_set:
                o, d = o.parent, d + 1
            return d

        slot_of: dict = {}
        for obj in sorted(objs, key=depth):
            parent = obj.parent if obj.parent in in_set else None
            slot_of[obj] = self.sync_object(obj, obj_uids[obj], slot_of[parent] if parent else self.root["id"],
                                            parent.matrix_world if parent else None, mat_uids, depsgraph, force)

        # deleted objects (their slots go, with anything parented under them)
        live = set(obj_uids.values())
        for uid, slot in self.objects.items():
            if uid not in live:
                try:
                    self.link.remove_slot(slot["id"])
                except LinkError:
                    pass  # already gone with a removed parent
                self.stats["removed"] += 1
        # unused assets
        for container, prefix in ((self.tex_root, "rb:tex:"), (self.mesh_root, "rb:mesh:")):
            for s in container.get("children") or []:
                if _tag(s).startswith(prefix) and _tag(s) not in self.used:
                    self.link.remove_slot(s["id"])
        for uid, s in self.materials.items():
            if f"rb:mat:{uid}" not in self.used and uid not in self.mats_replaced:
                self.link.remove_slot(s["id"])


def sync(url: str, collection=None, log=print, force=False) -> dict:
    collection = collection or bpy.context.scene.collection
    depsgraph = bpy.context.evaluated_depsgraph_get()
    t0 = time.perf_counter()
    with Link(url) as link:
        s = Syncer(link, log)
        s.run(collection, depsgraph, force)
    stats = {k: v for k, v in s.stats.items() if v}
    stats["seconds"] = round(time.perf_counter() - t0, 2)
    return stats


__all__ = ["sync", "Syncer", "LinkError", "ensure_uids"]
