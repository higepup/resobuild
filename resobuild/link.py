"""Minimal synchronous ResoniteLink client: WebSocket (RFC 6455) over a plain socket, JSON messages, binary payloads.

No Blender imports here, so it runs under plain Python too (python -m resobuild.link ws://localhost:PORT).
Protocol: https://github.com/Yellow-Dog-Man/ResoniteLink. Every request carries a messageId; the response's
sourceMessageId matches it. Asset imports with data send the JSON frame, then the payload as one binary frame.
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
    def request(self, msg: dict, payload: bytes | None = None, check: bool = True) -> dict:
        msg = {**msg, "messageId": str(uuid.uuid4())}
        self._send_frame(0x1, json.dumps(msg).encode())
        if payload is not None:
            self._send_frame(0x2, payload)
        while True:
            op, data = self._recv_message()
            if op != 1:
                continue
            resp = json.loads(data)
            if resp.get("sourceMessageId") != msg["messageId"]:
                continue  # unrelated / late response
            if check and not resp.get("success", False):
                raise LinkError(f"{msg['$type']} failed: {resp.get('errorInfo')}")
            return resp

    # ------------------------------------------------------------ slots
    def get_slot(self, slot_id="Root", depth=0, components=False) -> dict:
        return self.request({"$type": "getSlot", "slotId": slot_id, "depth": depth,
                             "includeComponentData": components})["data"]

    def add_slot(self, parent="Root", name="Slot", position=None, rotation=None, scale=None,
                 active=True, tag=None) -> str:
        data: dict = {"parent": {"targetId": parent}, "name": {"value": name}, "isActive": {"value": active}}
        if position is not None:
            data["position"] = {"value": dict(zip("xyz", position))}
        if rotation is not None:
            data["rotation"] = {"value": dict(zip("xyzw", rotation))}
        if scale is not None:
            data["scale"] = {"value": dict(zip("xyz", scale))}
        if tag is not None:
            data["tag"] = {"value": tag}
        return self.request({"$type": "addSlot", "data": data})["entityId"]

    def update_slot(self, slot_id: str, **fields) -> None:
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
        self.request({"$type": "updateSlot", "data": data})

    def remove_slot(self, slot_id: str) -> None:
        self.request({"$type": "removeSlot", "slotId": slot_id})

    # ------------------------------------------------------------ components
    def add_component(self, slot_id: str, type_name: str, members: dict | None = None) -> str:
        if not type_name.startswith("["):
            type_name = FE + type_name
        cid = self.request({"$type": "addComponent", "containerSlotId": slot_id,
                            "data": {"componentType": type_name}})["entityId"]
        if members:
            self.update_component(cid, members)
        return cid

    def update_component(self, comp_id: str, members: dict) -> None:
        self.request({"$type": "updateComponent", "data": {"id": comp_id, "members": members}})

    def remove_component(self, comp_id: str) -> None:
        self.request({"$type": "removeComponent", "componentId": comp_id})

    def get_component(self, comp_id: str) -> dict:
        return self.request({"$type": "getComponent", "componentId": comp_id})["data"]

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


if __name__ == "__main__":
    import sys
    with Link(sys.argv[1] if len(sys.argv) > 1 else "ws://localhost:23893") as link:
        root = link.get_slot("Root", depth=1)
        print("connected; root children:", [c.get("name", {}).get("value") for c in root.get("children", [])])
