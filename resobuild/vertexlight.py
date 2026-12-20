"""Baked light in the mesh's vertex colours (the Vertex Colours layout of a light group).

Resonite's `PBS_VertexColorMetallic` with `VertexColorTarget` Emissive shows emission = `EmissiveColor` x `EmissiveMap`
x vertex colour. Sync sets the emission map to the material's own albedo texture and the emission colour to its tint
x Strength, so the vertex colours hold only the light: no light textures at all. The light is linear and may go above
1 (Resonite keeps mesh colours as half floats and doesn't convert colours imported over ResoniteLink).

- The light is a corner colour attribute called `RB Light` (FLOAT_COLOR, linear), baked by Cycles at every corner of
  the mesh (through its modifiers), like the light map: diffuse direct + indirect light without colour, Live lamps in
  two passes, the sun and sky only when asked for. Corners of one vertex with one normal are averaged, so smooth
  surfaces show no seams and less noise; hard edges keep their own light per side.
- The object holds the bake's ID and hash (`rb_vlight_uid`, `rb_vlight_hash`), what it was baked for (`rb_vlight_set`),
  the live lamps (`rb_vlight_live`) and its Strength (`reso_vlight_strength`, kept the same on every object of a bake).
- There is no occlusion map: the light is all there is (ambient light in Resonite still lights the albedo).
"""
from __future__ import annotations

import hashlib
import uuid

import bpy
import numpy as np

from . import convert, lightbake

ATTR = convert.LIGHT_COLORS
COARSE = 2.0      # metres: faces wider than this show vertex light coarsely
SAMPLES = 4       # times the group's samples: each corner is one pixel, and there is no denoiser for corners


# ------------------------------------------------------------------------------------------- what sync reads
def light(obj):
    """The ID of an object's vertex light, or None."""
    if not convert.setting(obj, "reso_lightmap_on", True) or obj.type != "MESH":
        return None
    uid = obj.get("rb_vlight_uid")
    return uid if uid and ATTR in obj.data.color_attributes else None


def strength(obj) -> float:
    return float(convert.setting(obj, "reso_vlight_strength", 1.0))


def light_slots(obj) -> set:
    """Material slots whose faces show the vertex light (the others keep the user's vertex colours)."""
    slots = [convert.slot_material(s) for s in obj.material_slots] or [None]
    return {i for i, m in enumerate(slots) if lightbake.material_bakes(m)}


class LitMaterial:
    """A Blender material on objects lit by one vertex-light bake. Sync sends one per (material, bake)."""

    def __init__(self, mat, uid, gain, only=False):
        self.mat, self.uid, self.gain, self.only = mat, uid, gain, only


def uid_for(mat_uid: str, lit: LitMaterial) -> str:
    """Stable ID of a (material, bake) pair; re-bakes keep it. Not like a light map's, so switching layouts replaces
    the material."""
    return f"{mat_uid}{'n' if lit.only else 'v'}" + hashlib.sha256(lit.uid.encode()).hexdigest()[:8]


def settings_key(obj):
    """What a sync depends on, for change tracking."""
    uid = light(obj)
    if uid is None:
        return None
    return [uid, obj.get("rb_vlight_hash"), sorted(light_slots(obj)),
            [convert.setting(m, "reso_light_react", "AUTO") if m else ""
             for m in map(convert.slot_material, obj.material_slots)]]


# ------------------------------------------------------------------------------------------- state
def state(objs, live) -> str:
    """NEW, CHANGED, LAMPS or OK for a group of these objects (see lightgroups.state)."""
    uids = [o.get("rb_vlight_uid") if ATTR in o.data.color_attributes else None for o in objs]
    if not any(uids):
        return "CHANGED" if any(o.reso_lightmap for o in objs) else "NEW"
    tags = [list(o.get("rb_vlight_set") or ()) for o in objs]
    if (not all(uids) or len(set(uids)) > 1 or any(len(t) != 3 for t in tags) or len({t[0] for t in tags}) > 1
            or any(int(t[1]) != len(objs) or int(t[2]) != len(o.data.loops) for o, t in zip(objs, tags))):
        return "CHANGED"
    return "OK" if list(objs[0].get("rb_vlight_live") or ()) == live else "LAMPS"


def clear(obj):
    """Forget an object's vertex light."""
    if obj.type == "MESH" and ATTR in obj.data.color_attributes:
        _keep_user_colours(obj.data, lambda: obj.data.color_attributes.remove(obj.data.color_attributes[ATTR]))
    for k in ("rb_vlight_uid", "rb_vlight_hash", "rb_vlight_set", "rb_vlight_live"):
        obj.pop(k, None)


def _keep_user_colours(me, change):
    """Run change() and put the mesh's active and render colour attributes back (a new attribute takes over when it
    is the first)."""
    ca = me.color_attributes
    active, default = ca.active_color_name, ca.default_color_name
    change()
    for name, value in (("active_color_name", active), ("default_color_name", default)):
        setattr(ca, name, value if value in ca else "")


def _same_strength(obj, context):
    """Every object of a bake keeps one Strength."""
    uid = obj.get("rb_vlight_uid")
    for o in bpy.data.objects if uid else ():
        if o != obj and o.get("rb_vlight_uid") == uid and o.reso_vlight_strength != obj.reso_vlight_strength:
            o.reso_vlight_strength = obj.reso_vlight_strength


# ------------------------------------------------------------------------------------------- the bake
def coarse_faces(obj, depsgraph) -> float:
    """Share of the surface in faces wider than COARSE (their longest edge, in the world), after modifiers."""
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        mw = np.array(obj.matrix_world, np.float64)
        p = co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T
        me.calc_loop_triangles()
        tv = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        poly = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("polygon_index", poly)
        e = np.empty(len(me.edges) * 2, np.int32)
        me.edges.foreach_get("vertices", e)
        e = e.reshape(-1, 2)
        length = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
        longest = np.zeros(len(me.polygons))
        ek = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("edge_index", ek)
        start = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_start", start)
        np.maximum.at(longest, np.repeat(np.arange(len(me.polygons)), np.diff(np.r_[start, len(me.loops)])),
                      length[ek])
        t = p[tv].reshape(-1, 3, 3)
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        total = area.sum()
        return float(area[longest[poly] > COARSE].sum() / total) if total > 0 else 0.0
    finally:
        ev.to_mesh_clear()


def _smooth(me, rgb) -> np.ndarray:
    """Average the corners of one vertex that share a normal."""
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    nrm = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", nrm)
    key = np.concatenate([lv[:, None].astype(np.float32), np.round(nrm.reshape(-1, 3) * 1000)], axis=1)
    _, inv = convert.unique_rows(key)
    n = inv.max() + 1 if len(inv) else 0
    out = np.empty_like(rgb)
    count = np.bincount(inv, minlength=n)
    for c in range(3):
        out[:, c] = (np.bincount(inv, rgb[:, c], minlength=n) / np.maximum(count, 1))[inv]
    return out


def texture_glow(mat) -> bool:
    """Whether a material glows through an image of its own (not its albedo texture). Vertex light shows glow as
    albedo x corner colour, so such glow only lands on the corners that happen to sit on bright texels and smears
    across their faces: the bake leaves it out."""
    socket, unlit = convert._color_socket(mat)
    if socket is None or unlit or socket.node.type != "BSDF_PRINCIPLED":
        return False
    strength, col = socket.node.inputs["Emission Strength"], socket.node.inputs["Emission Color"]
    if not (strength.is_linked or strength.default_value > 0) or not (col.is_linked or max(col.default_value[:3]) > 0):
        return False
    albedo = convert.material_info(mat).image
    return any((tex := convert._upstream_image(s)) is not None and tex.image != albedo
               for s in (strength, col) if s.is_linked)


def _corner_slots(me) -> np.ndarray:
    """The material slot of every corner."""
    n = len(me.polygons)
    idx, start, total = (np.empty(n, np.int32) for _ in range(3))
    me.polygons.foreach_get("material_index", idx)
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    out = np.zeros(len(me.loops), np.int32)
    out[np.repeat(start, total) + np.arange(total.sum()) - np.repeat(np.cumsum(total) - total, total)] = \
        np.repeat(idx, total)
    return out


def bake(context, objs, samples=128, sky=False, log=print, name=None):
    """Bake the light on `objs` into their meshes' `RB Light` colours. Returns the bake's ID.
    name: what the bake is called in messages (default: the first object)."""
    objs = list(objs)
    if not objs:
        raise ValueError("nothing to bake")
    if not any(lightbake.material_bakes(convert.slot_material(s)) for o in objs for s in o.material_slots) \
            and not any(not o.material_slots for o in objs):
        raise ValueError("none of the materials can show baked light")
    # a re-bake keeps its ID and Strength, so sync updates the materials in place; unless objects outside still show
    # the old light (taken out of the group): two bakes with one ID would share their materials
    before = {o.get("rb_vlight_uid") for o in objs} - {None}
    uid, gain = None, 1.0
    if len(before) == 1:
        uid = next(iter(before))
        gain = strength(next(o for o in objs if o.get("rb_vlight_uid") == uid))
    if uid is None or any(o.get("rb_vlight_uid") == uid for o in set(bpy.data.objects) - set(objs)):
        uid = uuid.uuid4().hex[:8]
    for o in objs:
        others = [x for x in bpy.data.objects if x != o and x.type == "MESH" and x.data == o.data]
        if others:  # a shared mesh has one set of colours, but every object needs its own light
            o.data = o.data.copy()
            log(f"{o.name!r} got its own copy of the mesh it shared with {others[0].name!r}")
    depsgraph = context.evaluated_depsgraph_get()
    coarse = [(o.name, share) for o in objs if (share := coarse_faces(o, depsgraph)) > 0.25]
    for n, share in coarse:
        log(f"{n!r}: {share:.0%} of its surface is in faces over {COARSE:g} m across; vertex light shows only at "
            "their corners, so light and shadow there smear. Subdivide it, or use a light map layout")
    for o in objs:
        glowing = [m.name for m in {convert.slot_material(s) for s in o.material_slots} if m and texture_glow(m)]
        if glowing:
            log(f"{o.name!r}: {', '.join(sorted(glowing))} glow through an emission texture, which vertex light can't "
                "show; left out (they still light what's around them). Use a light map layout to keep it")

    scene = context.scene
    live = lightbake.live_lamps(scene)
    context.view_layer.update()  # edits made so far are noted before our own are ignored
    convert.measuring_shapes = True  # change tracking, auto-sync and previews ignore the temporary scene changes
    temps, mats = [], {}
    try:
        with lightbake._selection(context), lightbake._bake_scene(context, set(objs), sky, 1.0) as (dark, light_world):
            try:
                for o in objs:
                    t = o.copy()
                    t.data = o.data.copy()
                    t.name = "RB bake"
                    ca = t.data.color_attributes
                    if ATTR in ca:
                        ca.remove(ca[ATTR])
                    ca.active_color = ca.new(ATTR, "FLOAT_COLOR", "CORNER")
                    if not t.material_slots:
                        t.data.materials.append(None)
                    scene.collection.objects.link(t)
                    t.hide_render = t.hide_viewport = False
                    t.hide_set(False)
                    temps.append((t, [convert.slot_material(s) for s in o.material_slots] or [None]))
                    t.select_set(True)
                context.view_layer.objects.active = temps[0][0]
                for _, slots in temps:
                    for m in slots:
                        if m not in mats:
                            mats[m] = lightbake._bake_materials(m)

                def run(which, n, world, **kw):
                    """Bake every object's corners. Returns [(corners, 3) linear] per object."""
                    for t, slots in temps:
                        for slot, m in zip(t.material_slots, slots):
                            slot.link = "OBJECT"
                            slot.material = mats[m][which]
                    scene.world = world
                    scene.cycles.samples = n
                    bpy.ops.object.bake(target="VERTEX_COLORS", use_clear=True, margin=0, use_selected_to_active=False,
                                        **kw)
                    out = []
                    for t, _ in temps:
                        c = np.empty(len(t.data.loops) * 4, np.float32)
                        t.data.color_attributes[ATTR].data.foreach_get("color", c)
                        out.append(np.maximum(c.reshape(-1, 4)[:, :3], 0))
                    return out

                n = samples * SAMPLES
                for o in live:
                    o.hide_render = True
                lit = run(0, n, light_world, type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"})
                for o in live:
                    o.hide_render = False
                if live:  # Resonite adds their direct light; the bake only their bounce
                    with lightbake._only_lamps(scene, live):
                        bounce = run(0, n, dark, type="DIFFUSE", pass_filter={"INDIRECT"})
                    lit = [a + b for a, b in zip(lit, bounce)]
                if any(g for _, _, g in mats.values()):  # glow / colour: sync multiplies the colour back
                    glow = run(0, 4, dark, type="EMIT")
                    colour = run(1, 4, dark, type="EMIT")
                    for (t, slots), g in zip(temps, glow):
                        skip = [i for i, m in enumerate(slots) if m is not None and texture_glow(m)]
                        if skip:
                            g[np.isin(_corner_slots(t.data), skip)] = 0.0
                    lit = [a + g / np.maximum(c, 0.02) for a, g, c in zip(lit, glow, colour)]
                lit = [_smooth(t.data, a) for (t, _), a in zip(temps, lit)]
            finally:
                for o in live:
                    o.hide_render = False
                for t, _ in temps:
                    me = t.data
                    bpy.data.objects.remove(t)
                    bpy.data.meshes.remove(me)
                for a, b, _ in mats.values():
                    bpy.data.materials.remove(a)
                    bpy.data.materials.remove(b)
    finally:
        context.view_layer.update()  # consume our changes while they are still ignored
        convert.measuring_shapes = False

    if max((float(a.max(initial=0)) for a in lit), default=0) < 1e-4:
        log("no light reached these objects: add a lamp, or a material with Emission Strength above 0")
    set_id = uuid.uuid4().hex[:12]
    for o, a in zip(objs, lit):
        rgba = np.ones((len(a), 4), np.float32)
        rgba[:, :3] = a
        me, ca = o.data, o.data.color_attributes
        _keep_user_colours(me, lambda: ca[ATTR] if ATTR in ca else ca.new(ATTR, "FLOAT_COLOR", "CORNER"))
        ca[ATTR].data.foreach_set("color", rgba.ravel())
        me.update()
        o["rb_vlight_uid"] = uid
        o["rb_vlight_hash"] = hashlib.sha256(rgba.tobytes()).hexdigest()[:16]
        o["rb_vlight_set"] = [set_id, str(len(objs)), str(len(me.loops))]
        o["rb_vlight_live"] = sorted(x.name for x in live)
        lightbake._set(o, "reso_vlight_strength", gain)
        lightbake._set(o, "reso_lightmap_on", True)
        lightbake.clear(o)  # a light map from an earlier layout
    skipped = sorted({m.name for m in mats if m is not None and not lightbake.material_bakes(m)})
    if skipped:
        log("unlit, transparent and scrolling materials show no baked light: " + ", ".join(skipped))
    return uid


# ------------------------------------------------------------------------------------------- properties
def register():
    bpy.types.Object.reso_vlight_strength = bpy.props.FloatProperty(
        name="Strength", default=1.0, min=0.0, soft_max=4.0, update=_same_strength,
        description="Brightness of the baked vertex light in Resonite, for every object of the bake. No new bake needed")


def unregister():
    del bpy.types.Object.reso_vlight_strength
