"""In-memory fake Resonite world for sync tests that don't need Resonite.

It implements just the ResoniteLink operations sync uses, so tests check sync's choices, not Resonite itself.
Importing it replaces sync's Link with FakeLink; the world is the module's WORLD.

Texture imports get a URL from the file's content, like Resonite's local asset store. A converted texture (DirectLoad
off) whose file content is in WORLD.failing doesn't load: its Texture2DAssetMetadata shows no ActualLoadedVariant.

Things placed by hand (for the Resonite World collection) are added with WORLD.add_foreign. A slot in WORLD.driven
keeps its place whatever is written to it, like a slot driven by ProtoFlux. WORLD.writes lists every write operation.
"""
import hashlib
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resobuild import link as rlink, sync, worldview  # noqa: E402

# ------------------------------------------------------------------------------------------ fake world
MEMBERS = {"URL", "FilterMode", "Uncompressed", "DirectLoad", "PreferredFormat", "PowerOfTwoAlignThreshold", "WrapModeU", "WrapModeV", "TintColor", "BlendMode", "Texture",
           "AlbedoColor", "Smoothness", "Metallic", "AlbedoTexture", "AlphaCutoff", "Mesh", "Materials", "LODs",
           "Type", "CharacterCollider", "Size", "Offset", "BlendShapeWeights",
           # PBS_ColorSplatMetallic (blended surface layers)
           "ColorMap", "ColorMapScale", "ColorMapOffset", "PackedHeightMap", "HeightTransitionRange",
           "TextureScale", "TextureOffset",
           # PBS_MultiUV_Metallic (baked light)
           "AlbedoUV", "EmissiveColor", "EmissiveMap", "EmissionMapUV", "OcclusionMap", "OcclusionMapUV", "AlphaHandling",
           "AlphaClip", "SpecularColor",
           # PBS_VertexColorMetallic (baked vertex light)
           "VertexColorTarget", "VertexColorInterpolationSpace",
           # Light
           "LightType", "Intensity", "Color", "Range", "SpotAngle", "ShadowType",
           # Panner2D (scrolling textures)
           "_target", "_speed", "_repeat", "_preOffset", "_offset", "PingPong"} | {f"{m}{k}" for m in ("AlbedoColor", "AlbedoTexture", "Metallic",
                                                                  "Smoothness") for k in range(4)}


class FakeWorld:
    def __init__(self):
        self.slots = {"Root": {"id": "Root", "parent": None, "name": "Root", "tag": None, "isActive": True,
                               "children": [], "components": []}}
        self.comps = {}
        self.ids = itertools.count(1)
        self.fail_next_batch = False
        self.imports = []  # every import message (header only), in order
        self.payloads = []  # and its binary payload (None without one)
        self.failing = set()  # file contents (sha256, 16 hex characters) Resonite fails to convert
        self.driven = set()  # slots whose place doesn't change when written
        self.writes = []  # (operation type, slot or component id) of every write, in order

    def add_foreign(self, name, parent="Root", components=(), position=(0, 0, 0), rotation=(0, 0, 0, 1),
                    scale=(1, 1, 1), active=True, persistent=True, tag=None):
        """A slot made by hand in Resonite, with components [(type, members)]; returns its id."""
        sid = f"Reso_{next(self.ids):X}"
        self.slots[sid] = {"id": sid, "parent": parent, "name": name, "tag": tag, "isActive": active,
                           "isPersistent": persistent, "children": [], "components": [],
                           "position": dict(zip("xyz", position)), "rotation": dict(zip("xyzw", rotation)),
                           "scale": dict(zip("xyz", scale))}
        self.slots[parent]["children"].append(sid)
        for type_name, members in components:
            self.add_foreign_component(sid, type_name, members)
        return sid

    def add_foreign_component(self, sid, type_name, members=None):
        cid = f"Reso_{next(self.ids):X}"
        self.comps[cid] = {"type": rlink.full_type(type_name), "members": dict(members or {}), "slot": sid}
        self.slots[sid]["components"].append(cid)
        return cid

    def loaded_variant(self, meta):
        """ActualLoadedVariant of a Texture2DAssetMetadata: what its texture loaded, None when it didn't."""
        tex = self.comps.get((meta["members"].get("Texture") or {}).get("targetId"))
        if tex is None or not tex["members"].get("URL", {}).get("value"):
            return None
        m = tex["members"]
        if (m.get("DirectLoad") or {}).get("value"):
            return "original"
        if m["URL"]["value"].rsplit("/", 1)[-1] in self.failing:
            return None
        return (m.get("PreferredFormat") or {}).get("value") or "default"

    def node(self, sid, depth, comps):
        s = self.slots[sid]
        out = {"id": sid, "name": {"value": s["name"]}, "tag": {"value": s["tag"]},
               "isActive": {"value": s["isActive"]}, "isPersistent": {"value": s.get("isPersistent", True)},
               "parent": {"targetId": s["parent"]}}
        for k in ("position", "rotation", "scale"):
            if k in s:
                out[k] = {"value": s[k]}
        if comps:
            for c in s["components"]:
                if self.comps[c]["type"].endswith("Texture2DAssetMetadata"):
                    self.comps[c]["members"]["ActualLoadedVariant"] = {"$type": "string",
                                                                       "value": self.loaded_variant(self.comps[c])}
            out["components"] = [{"id": c, "componentType": self.comps[c]["type"],
                                  "members": self.comps[c]["members"]} for c in s["components"]]
        out["children"] = [self.node(c, depth - 1, comps) for c in s["children"]] if depth != 0 else None
        return out

    def remove(self, sid):
        s = self.slots.pop(sid)
        for c in list(s["children"]):
            self.remove(c)
        for c in s["components"]:
            self.comps.pop(c, None)
        if s["parent"] in self.slots:
            self.slots[s["parent"]]["children"].remove(sid)

    def op(self, op):
        t = op["$type"]
        if t in ("addSlot", "updateSlot", "removeSlot", "addComponent", "updateComponent", "removeComponent"):
            d = op.get("data") or {}
            target = d.get("id") or op.get("slotId") or op.get("componentId") or op.get("containerSlotId")
            self.writes.append((t, target))
        if t == "getSlot":
            if op["slotId"] not in self.slots:
                return {"success": False, "errorInfo": "no slot"}
            return {"success": True, "data": self.node(op["slotId"], op["depth"], op["includeComponentData"])}
        if t == "addSlot":
            d = op["data"]
            sid, parent = d.get("id") or f"S{next(self.ids)}", d["parent"]["targetId"]
            self.slots[sid] = {"id": sid, "parent": parent, "name": d["name"]["value"],
                               "tag": (d.get("tag") or {}).get("value"), "isActive": d["isActive"]["value"],
                               "children": [], "components": []}
            for k in ("position", "rotation", "scale"):
                if k in d:
                    self.slots[sid][k] = d[k]["value"]
            self.slots[parent]["children"].append(sid)
            return {"success": True, "entityId": sid}
        if t == "updateSlot":
            d = op["data"]
            s = self.slots.get(d["id"])
            if s is None:
                return {"success": False, "errorInfo": "no slot"}
            for k, v in d.items():
                if k in ("position", "rotation", "scale") and s["id"] in self.driven:
                    continue
                if k == "parent":
                    self.slots[s["parent"]]["children"].remove(s["id"])
                    s["parent"] = v["targetId"]
                    self.slots[s["parent"]]["children"].append(s["id"])
                elif k != "id":
                    s[k] = v["value"]
            return {"success": True}
        if t == "removeSlot":
            if op["slotId"] not in self.slots:
                return {"success": False, "errorInfo": "no slot"}
            self.remove(op["slotId"])
            return {"success": True}
        if t == "addComponent":
            d = op["data"]
            cid = d.get("id") or f"C{next(self.ids)}"
            self.comps[cid] = {"type": d["componentType"], "members": dict(d.get("members") or {}),
                               "slot": op["containerSlotId"]}
            if d["componentType"].endswith(("PBS_Metallic", "UnlitMaterial")):  # every field has an ID in Resonite
                field = self.comps[cid]["members"].setdefault(
                    "TextureOffset", {"$type": "float2", "value": {"x": 0.0, "y": 0.0}})
                field.setdefault("id", f"M{next(self.ids)}")
            self.slots[op["containerSlotId"]]["components"].append(cid)
            return {"success": True, "entityId": cid}
        if t == "updateComponent":
            have = self.comps[op["data"]["id"]]["members"]
            for k, v in op["data"]["members"].items():
                old_id = (have.get(k) or {}).get("id")  # fields keep their IDs
                have[k] = {"id": old_id, **v} if old_id else v
            return {"success": True}
        if t == "removeComponent":
            c = self.comps.pop(op["componentId"])
            self.slots[c["slot"]]["components"].remove(op["componentId"])
            return {"success": True}
        if t == "getComponent":
            c = self.comps.get(op["componentId"])
            if c is None:
                return {"success": False, "errorInfo": "no component"}
            return {"success": True, "data": {"id": op["componentId"], "componentType": c["type"],
                                              "members": c["members"]}}
        raise AssertionError(f"fake world: unexpected op {t}")


WORLD = FakeWorld()


class FakeLink(rlink.Link):
    def __init__(self, url, timeout=60.0):  # noqa: D401 - no socket
        self.url = url
        self._id_prefix = "F_"
        self._id_counter = next(WORLD.ids) * 100000

    def close(self):
        pass

    def request(self, msg, payload=None, check=True):
        if msg["$type"] == "dataModelOperationBatch":
            if WORLD.fail_next_batch:
                WORLD.fail_next_batch = False
                raise rlink.LinkError("simulated connection loss")
            return {"success": True, "responses": [WORLD.op(o) for o in msg["operations"]]}
        resp = WORLD.op(msg)
        if check and not resp.get("success"):
            raise rlink.LinkError(f"{msg['$type']} failed: {resp.get('errorInfo')}")
        return resp

    def pipeline(self, items, window=16):
        WORLD.imports.extend(msg for msg, _ in items)
        WORLD.payloads.extend(p for _, p in items)
        out = []
        for msg, _ in items:
            if "filePath" in msg:
                with open(msg["filePath"], "rb") as fh:
                    out.append({"success": True, "assetURL": f"local://fake/{hashlib.sha256(fh.read()).hexdigest()[:16]}"})
            else:
                out.append({"success": True, "assetURL": f"local://fake/{next(WORLD.ids)}"})
        return out

    def component_members(self, type_name):
        return MEMBERS


sync.Link = FakeLink
worldview.Link = FakeLink
URL = "ws://fake"
