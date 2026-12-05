"""Minimal synchronous ResoniteLink client: WebSocket (RFC 6455) over a plain socket, JSON messages, binary payloads.

No Blender imports here, so it runs under plain Python too (python -m resobuild.link ws://localhost:PORT).
Protocol: https://github.com/Yellow-Dog-Man/ResoniteLink. Every request carries a messageId; the response's
sourceMessageId matches it. Asset imports with data send the JSON frame, then the payload as one binary frame.
Slot/component operations can be queued (Link.queue) with client-assigned IDs and sent as one
dataModelOperationBatch (Link.batch), so the round trips don't grow with the number of objects.
"""
from __future__ import annotations

import base64
import json
import os
import socket
import struct
import uuid
from urllib.parse import urlparse

FE = "[FrooxEngine]FrooxEngine."
BATCH_SIZE = 1000  # operations per dataModelOperationBatch message


class LinkError(RuntimeError):
    pass


# ---------------------------------------------------------------- member value helpers (ResoniteLink JSON shapes)
def f(v): return {"$type": "float", "value": float(v)}
def i(v): return {"$type": "int", "value": int(v)}
def b(v): return {"$type": "bool", "value": bool(v)}
def s(v): return {"$type": "string", "value": v}
def uri(v): return {"$type": "Uri", "value": v}
def ref(target_id): return {"$type": "reference", "targetId": target_id}
def enum(value, enum_type): return {"$type": "enum", "value": value, "enumType": enum_type}
def enum_n(value, enum_type): return {"$type": "enum?", "value": value, "enumType": enum_type}  # nullable enum
def f2(x, y): return {"$type": "float2", "value": {"x": float(x), "y": float(y)}}
def f3(x, y, z): return {"$type": "float3", "value": {"x": x, "y": y, "z": z}}
def colorx(r, g, bl, a=1.0, profile="sRGB"):
    return {"$type": "colorX", "value": {"r": r, "g": g, "b": bl, "a": a, "profile": profile}}


def _mask(data: bytes, key: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return data
    k = (key * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "little") ^ int.from_bytes(k, "little")).to_bytes(n, "little")


class Link:
    def __init__(self, url: str, timeout: float = 60.0):
        u = urlparse(url)
        if u.scheme != "ws":
            raise LinkError(f"only ws:// URLs are supported, got {url}")
        self.url = url
        self.sock = socket.create_connection((u.hostname or "localhost", u.port or 80), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._buf = b""
        self._responses: dict[str, dict] = {}
        self._id_prefix: str | None = None
        self._id_counter = 0
        key = base64.b64encode(os.urandom(16)).decode()
        host = f"{u.hostname}:{u.port}" if u.port else u.hostname
        req = (f"GET {u.path or '/'} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(req.encode())
        head = self._read_until(b"\r\n\r\n")
        status = head.split(b"\r\n", 1)[0]
        if b" 101 " not in status + b" ":
            raise LinkError(f"handshake failed: {status.decode(errors='replace')}")

    # ------------------------------------------------------------ raw socket / frames
    def _read_until(self, marker: bytes) -> bytes:
        while marker not in self._buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise LinkError("connection closed during handshake")
            self._buf += chunk
        head, self._buf = self._buf.split(marker, 1)
        return head

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise LinkError("connection closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _send_frame(self, opcode: int, data: bytes):
        n = len(data)
        head = bytes([0x80 | opcode])
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", n)
        key = os.urandom(4)
        self.sock.sendall(head + key + _mask(data, key))

    def _recv_message(self) -> tuple[int, bytes]:
        """Next complete data message (text=1 / binary=2); answers pings, raises on close."""
        parts, first_op = [], None
        while True:
            b0, b1 = self._read_exact(2)
            fin, op = b0 & 0x80, b0 & 0x0F
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read_exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read_exact(8))[0]
            key = self._read_exact(4) if b1 & 0x80 else None
            data = self._read_exact(n)
            if key:
                data = _mask(data, key)
            if op == 0x8:
                raise LinkError("server closed the connection")
            if op == 0x9:
                self._send_frame(0xA, data)
                continue
            if op == 0xA:
                continue
            if op != 0:
                first_op = op
            parts.append(data)
            if fin:
                return first_op or 1, b"".join(parts)

    def close(self):
        try:
            self._send_frame(0x8, b"")
        except OSError:
            pass
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------ request / response
    def _send(self, msg: dict, payload: bytes | None = None) -> str:
        mid = str(uuid.uuid4())
        self._send_frame(0x1, json.dumps({**msg, "messageId": mid}).encode())
        if payload is not None:
            self._send_frame(0x2, payload)
        return mid

    def _wait(self, mid: str) -> dict:
        """Response to message mid; responses to other in-flight messages are kept for their own _wait."""
        while mid not in self._responses:
            op, data = self._recv_message()
            if op != 1:
                continue
            resp = json.loads(data)
            src = resp.get("sourceMessageId")
            if src is not None:
                self._responses[src] = resp
        return self._responses.pop(mid)

    def request(self, msg: dict, payload: bytes | None = None, check: bool = True) -> dict:
        resp = self._wait(self._send(msg, payload))
        if check and not resp.get("success", False):
            raise LinkError(f"{msg['$type']} failed: {resp.get('errorInfo')}")
        return resp

    def pipeline(self, items: list[tuple[dict, bytes | None]], window: int = 16) -> list[dict]:
        """Send requests that can't be batched (asset imports) without waiting for each answer: up to `window`
        are in flight at once. Responses come back in request order; any failure raises after all are read."""
        mids: list[str] = []
        out: list[dict] = []
        for msg, payload in items:
            if len(mids) - len(out) >= window:
                out.append(self._wait(mids[len(out)]))
            mids.append(self._send(msg, payload))
        while len(out) < len(mids):
            out.append(self._wait(mids[len(out)]))
        for (msg, _), resp in zip(items, out):
            if not resp.get("success", False):
                raise LinkError(f"{msg['$type']} failed: {resp.get('errorInfo')}")
        return out

    # ------------------------------------------------------------ client-assigned IDs and batches
    def new_id(self) -> str:
        """A fresh ID for a slot or component we create. Unique per Link: Resonite's uniqueSessionId (unique within
        the running ResoniteLink session) plus random bytes per connection, then a counter."""
        if self._id_prefix is None:
            try:
                sess = self.request({"$type": "requestSessionData"}).get("uniqueSessionId") or ""
            except LinkError:
                sess = ""
            self._id_prefix = f"RB{sess}_{os.urandom(4).hex()}_"
        self._id_counter += 1
        return f"{self._id_prefix}{self._id_counter}"

    def batch(self, ops: list[dict], allow_fail: set[int] | frozenset = frozenset(), size: int = BATCH_SIZE) -> list[dict]:
        """Run data model operations (slot/component get/add/update/remove) as dataModelOperationBatch messages:
        one round trip per `size` operations, processed in order with no engine update in between.

        The answer is a batchResponse whose `responses` list holds one response per operation, in order:
        addSlot/addComponent give `entityId`, getSlot/getComponent give `data`. Its own `success` only means the
        batch ran; each operation can still fail on its own. Failures raise LinkError naming every failed
        operation, unless its index is in allow_fail. Returns the per-operation responses."""
        out: list[dict] = []
        failed = []
        for start in range(0, len(ops), size):
            part = ops[start:start + size]
            resp = self.request({"$type": "dataModelOperationBatch", "operations": [
                {**op, "messageId": str(uuid.uuid4())} for op in part]})
            got = resp.get("responses")
            if got is None or len(got) != len(part):
                raise LinkError(f"dataModelOperationBatch: expected {len(part)} responses, got "
                                f"{'none' if got is None else len(got)}")
            for k, (op, r) in enumerate(zip(part, got), start):
                if not r.get("success", False) and k not in allow_fail:
                    failed.append(f"#{k} {_describe(op)}: {r.get('errorInfo')}")
            out.extend(got)
        if failed:
            more = f" (+{len(failed) - 10} more)" if len(failed) > 10 else ""
            raise LinkError(f"{len(failed)} of {len(ops)} batched operations failed: " + "; ".join(failed[:10]) + more)
        return out

    def queue(self) -> "Ops":
        return Ops(self)

    # ------------------------------------------------------------ slots
    def get_slot(self, slot_id="Root", depth=0, components=False) -> dict:
        return self.request(op_get_slot(slot_id, depth, components))["data"]

    def add_slot(self, parent="Root", name="Slot", position=None, rotation=None, scale=None,
                 active=True, tag=None) -> str:
        return self.request(op_add_slot(None, parent, name, position, rotation, scale, active, tag))["entityId"]

    def update_slot(self, slot_id: str, **fields) -> None:
        self.request(op_update_slot(slot_id, **fields))

    def remove_slot(self, slot_id: str) -> None:
        self.request(op_remove_slot(slot_id))

    # ------------------------------------------------------------ components
    def add_component(self, slot_id: str, type_name: str, members: dict | None = None) -> str:
        cid = self.request(op_add_component(None, slot_id, type_name))["entityId"]
        if members:
            self.update_component(cid, members)
        return cid

    def update_component(self, comp_id: str, members: dict) -> None:
        self.request(op_update_component(comp_id, members))

    def remove_component(self, comp_id: str) -> None:
        self.request(op_remove_component(comp_id))

    def get_component(self, comp_id: str) -> dict:
        return self.request(op_get_component(comp_id))["data"]

    def component_members(self, type_name: str) -> set[str] | None:
        """Member names of a component type (inherited ones included), or None if this build can't say."""
        try:
            d = self.request({"$type": "getComponentDefinition", "componentType": full_type(type_name),
                              "flattened": True}).get("definition") or {}
        except LinkError:
            return None
        members = d.get("members")
        if isinstance(members, dict):
            return set(members)
        if isinstance(members, list):
            return {m.get("name") for m in members if isinstance(m, dict) and m.get("name")}
        return None

    def set_ref_list(self, comp_id: str, field: str, targets: list[str]) -> None:
        """Reference lists take two passes: new elements arrive with a null target, then each is set by its id."""
        self.update_component(comp_id, {field: {"$type": "list", "elements": [ref(t) for t in targets]}})
        els = self.get_component(comp_id)["members"][field]["elements"]
        self.update_component(comp_id, {field: {"$type": "list", "elements": [
            {"$type": "reference", "id": e["id"], "targetId": t} for e, t in zip(els, targets)]}})

    # ------------------------------------------------------------ assets
    def import_texture_file(self, path: str) -> str:
        return self.request({"$type": "importTexture2DFile", "filePath": path})["assetURL"]

    def import_mesh_raw(self, header: dict, payload: bytes) -> str:
        return self.request({"$type": "importMeshRawData", **header}, payload)["assetURL"]

    def import_meshes_raw(self, meshes: list[tuple[dict, bytes]]) -> list[str]:
        """Several raw mesh imports, pipelined (imports can't go in a dataModelOperationBatch)."""
        return [r["assetURL"] for r in self.pipeline([({"$type": "importMeshRawData", **h}, p) for h, p in meshes])]


class Ops:
    """A queue of data model operations, sent with Link.batch on flush(). Methods that create something return
    its client-assigned ID at once, so later operations in the same queue can reference it."""

    def __init__(self, link: Link):
        self.link = link
        self.ops: list[dict] = []
        self.allow_fail: set[int] = set()

    def __len__(self):
        return len(self.ops)

    def _push(self, op: dict, may_fail: bool = False) -> int:
        if may_fail:
            self.allow_fail.add(len(self.ops))
        self.ops.append(op)
        return len(self.ops) - 1

    def add_slot(self, parent="Root", name="Slot", position=None, rotation=None, scale=None,
                 active=True, tag=None) -> str:
        sid = self.link.new_id()
        self._push(op_add_slot(sid, parent, name, position, rotation, scale, active, tag))
        return sid

    def update_slot(self, slot_id: str, **fields) -> None:
        self._push(op_update_slot(slot_id, **fields))

    def remove_slot(self, slot_id: str, may_fail: bool = False) -> None:
        self._push(op_remove_slot(slot_id), may_fail)

    def add_component(self, slot_id: str, type_name: str, members: dict | None = None) -> str:
        cid = self.link.new_id()
        self._push(op_add_component(cid, slot_id, type_name, members))
        return cid

    def update_component(self, comp_id: str, members: dict) -> None:
        self._push(op_update_component(comp_id, members))

    def remove_component(self, comp_id: str) -> None:
        self._push(op_remove_component(comp_id))

    def get_slot(self, slot_id: str, depth=0, components=False) -> int:
        """Queue a read; its data is flush()[index]["data"]."""
        return self._push(op_get_slot(slot_id, depth, components))

    def get_component(self, comp_id: str) -> int:
        return self._push(op_get_component(comp_id))

    def flush(self) -> list[dict]:
        """Send everything queued (nothing if empty) and return the per-operation responses."""
        ops, allow = self.ops, self.allow_fail
        self.ops, self.allow_fail = [], set()
        return self.link.batch(ops, allow) if ops else []


# ---------------------------------------------------------------- data model operation messages
def full_type(type_name: str) -> str:
    return type_name if type_name.startswith("[") else FE + type_name


def op_get_slot(slot_id, depth=0, components=False) -> dict:
    return {"$type": "getSlot", "slotId": slot_id, "depth": depth, "includeComponentData": components}


def op_add_slot(slot_id, parent="Root", name="Slot", position=None, rotation=None, scale=None,
                active=True, tag=None) -> dict:
    data: dict = {"parent": {"targetId": parent}, "name": {"value": name}, "isActive": {"value": active}}
    if slot_id is not None:
        data["id"] = slot_id
    if position is not None:
        data["position"] = {"value": dict(zip("xyz", position))}
    if rotation is not None:
        data["rotation"] = {"value": dict(zip("xyzw", rotation))}
    if scale is not None:
        data["scale"] = {"value": dict(zip("xyz", scale))}
    if tag is not None:
        data["tag"] = {"value": tag}
    return {"$type": "addSlot", "data": data}


def op_update_slot(slot_id, **fields) -> dict:
    data: dict = {"id": slot_id}
    for k, v in fields.items():
        if k == "parent":
            data["parent"] = {"targetId": v}
            continue
        if k in ("position", "scale"):
            v = dict(zip("xyz", v))
        elif k == "rotation":
            v = dict(zip("xyzw", v))
        data[k] = {"value": v}
    return {"$type": "updateSlot", "data": data}


def op_remove_slot(slot_id) -> dict:
    return {"$type": "removeSlot", "slotId": slot_id}


def op_add_component(comp_id, slot_id, type_name, members: dict | None = None) -> dict:
    data: dict = {"componentType": full_type(type_name)}
    if comp_id is not None:
        data["id"] = comp_id
    if members:
        data["members"] = members
    return {"$type": "addComponent", "containerSlotId": slot_id, "data": data}


def op_update_component(comp_id, members: dict) -> dict:
    return {"$type": "updateComponent", "data": {"id": comp_id, "members": members}}


def op_remove_component(comp_id) -> dict:
    return {"$type": "removeComponent", "componentId": comp_id}


def op_get_component(comp_id) -> dict:
    return {"$type": "getComponent", "componentId": comp_id}


def _describe(op: dict) -> str:
    """Short label for an operation in error messages."""
    t, d = op.get("$type"), op.get("data") or {}
    if t == "addSlot":
        return f"addSlot {(d.get('name') or {}).get('value')!r} tag={(d.get('tag') or {}).get('value')!r}"
    if t == "addComponent":
        return f"addComponent {d.get('componentType', '').split('.')[-1]} on {op.get('containerSlotId')}"
    if t in ("updateSlot", "updateComponent"):
        return f"{t} {d.get('id')} [{', '.join(k for k in (d.get('members') or d) if k != 'id')}]"
    return f"{t} {op.get('slotId') or op.get('componentId') or ''}".strip()


if __name__ == "__main__":
    import sys
    with Link(sys.argv[1] if len(sys.argv) > 1 else "ws://localhost:23893") as link:
        root = link.get_slot("Root", depth=1)
        print("connected; root children:", [c.get("name", {}).get("value") for c in root.get("children", [])])
