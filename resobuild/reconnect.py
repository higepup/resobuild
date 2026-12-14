"""Recognise what an earlier sync left in the world, and where it is now.

Slots are matched to Blender objects by the uid in their tag. This module covers what the uid alone can't:

- the build's root was renamed, moved under another slot, or its collection was renamed in Blender;
- an object's slot was taken out of the build (parented elsewhere in the world);
- the uids were never saved (the .blend was closed without saving): slots are matched by name instead;
- a slot was moved in Resonite. An object slot's tag ends with the transform sync gave it, relative to its parent's
  slot, so a slot that is somewhere else was moved in-world, and an object that is somewhere else was moved in Blender.
"""
from __future__ import annotations

from mathutils import Matrix, Quaternion, Vector

from . import convert

ROOT_TAG = "rb:root"


def tag(slot) -> str:
    return ((slot.get("tag") or {}).get("value")) or ""


def val(slot, key):
    return (slot.get(key) or {}).get("value")


def uid(slot) -> str:
    """The object uid in a slot's tag; empty if it isn't an object slot."""
    t = tag(slot)
    return t.split(":")[2] if t.startswith("rb:obj:") else ""


# ---------------------------------------------------------------------------------------- where things are
def compose(pos, rot, sca) -> Matrix:
    """4x4 from a Resonite position, rotation (x, y, z, w) and scale."""
    return Matrix.LocRotScale(Vector(pos), Quaternion((rot[3], rot[0], rot[1], rot[2])), Vector(sca))


def matrix(slot) -> Matrix:
    """A slot's transform relative to its parent."""
    p, r, s = (val(slot, k) or {} for k in ("position", "rotation", "scale"))
    return compose([p.get(a, 0.0) for a in "xyz"], [r.get(a, float(a == "w")) for a in "xyzw"],
                   [s.get(a, 1.0) for a in "xyz"])


def same(a: Matrix, b: Matrix) -> bool:
    """Equal up to what float32 fields and the rounding in a tag lose."""
    far = 1e-4 + 1e-6 * max(a.translation.length, b.translation.length)
    size = 1e-4 * max(1.0, *(abs(a[i][j]) for i in range(3) for j in range(3)))
    return all(abs(a[i][j] - b[i][j]) <= (far if j == 3 else size) for i in range(3) for j in range(4))


def with_place(base: str, pos, rot, sca) -> str:
    """An object tag (rb:obj:<uid>:<hash>) with the transform the slot is given."""
    return base + ":" + ",".join(f"{round(v, 5) + 0.0:.9g}" for v in (*pos, *rot, *sca))


def base_tag(t: str) -> str:
    """An object tag without its transform."""
    return ":".join(t.split(":")[:4])


def sent_place(t: str) -> Matrix | None:
    """The transform in an object tag; None for tags from versions that didn't write it."""
    parts = t.split(":")
    try:
        v = [float(x) for x in parts[4].split(",")]
    except (IndexError, ValueError):
        return None
    return compose(v[:3], v[3:7], v[7:]) if len(v) == 10 else None


def unmoved(slot) -> bool:
    sent = sent_place(tag(slot))
    return sent is not None and same(sent, matrix(slot))


# ---------------------------------------------------------------------------------------- finding slots
def walk(slot, at=None, parent_id=None, into_roots=True):
    """(slot, parent id, transform relative to where the walk started) of a slot and everything under it, without
    ResoBuild's assets. into_roots=False stays out of other builds."""
    at = Matrix.Identity(4) if at is None else at
    todo = [(slot, parent_id, at)]
    while todo:
        s, pid, m = todo.pop()
        yield s, pid, m
        if tag(s) == "rb:assets":
            continue
        for ch in reversed(s.get("children") or []):
            if into_roots or tag(ch) != ROOT_TAG:
                todo.append((ch, s["id"], m @ matrix(ch)))


def find_root(tree, name: str, uids: set, other_names: set):
    """The root of a build anywhere in the world: the one with this name, else the one whose objects are mostly
    `uids` (it or its collection was renamed). A root named after another collection here belongs to that one."""
    roots = [s for s, _, _ in walk(tree) if tag(s) == ROOT_TAG]
    for s in roots:
        if val(s, "name") == name:
            return s
    best, most = None, 0
    for s in roots:
        if val(s, "name") in other_names:
            continue
        held = {uid(c) for c, _, _ in walk(s)} - {""}
        n = len(held & uids)
        if n > most and 2 * n >= len(held):
            best, most = s, n
    return best


def match_names(uids: dict, slots: dict, pool) -> dict:
    """{block: uid of the slot that has its name} for blocks whose own uid isn't in the world. A slot whose uid any
    block in `pool` has is taken, and a name several slots share is no match."""
    taken = {convert.setting(x, "reso_uid", "") for x in pool}
    free: dict[str, list] = {}
    for u, s in slots.items():
        if u not in taken:
            free.setdefault(val(s, "name"), []).append(u)
    return {blk: free[blk.name][0] for blk, u in uids.items()
            if u not in slots and len(free.get(blk.name, ())) == 1}
