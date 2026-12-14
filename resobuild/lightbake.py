"""Baked lighting for lit (PBS) materials.

Resonite's PBS shaders have no lightmap slot, and their emission is added to the surface without being multiplied by
the albedo. So the bake stores what the surface should emit: texture colour x baked light. Sync sends it as the
emission map of `PBS_MultiUV_Metallic`, read through a second UV channel, with baked ambient occlusion next to it
(it keeps the world's ambient light out of corners). The albedo texture stays on the first channel, and real lights
in the world still light the surface.

- Lightmap UVs: a UV map called `RB Lightmap`, unwrapped without overlaps and packed into one square shared by every
  object of the bake, at the same texel density for all of them; or, with the Texture layout, in the layout of the
  texture UVs (lightlayout.py), so light and texture pixels line up.
- Lamps can also become lights in Resonite (lamps.py). The bake leaves out the direct light of those marked Live.
- The bake runs in Cycles on temporary copies of the objects. Light is baked at half the map's resolution and denoised;
  the texture colour is baked at the full resolution, so textures stay sharp. By default only lamps and glowing
  materials are baked: the sun, sky and ambient light stay live in Resonite and aren't counted twice.
- The results are packed PNG images on the objects (`reso_lightmap`, `reso_lightmap_ao`), so they are saved with the
  .blend. Dim light is stored brighter to keep its shades: the image holds light / `rb_light_peak`, the material's
  emission colour multiplies it back.
"""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
import uuid
from contextlib import contextmanager

import bpy
import numpy as np

from . import convert, lamps, lightlayout, pan

UV_NAME = convert.LIGHTMAP_UV
MAX_PEAK = 1.0        # brightest emission kept: white on screen. The 8-bit map then is as fine as the screen; a
#                       higher peak makes dark areas grainy
GAP = 4               # pixels between UV islands (2 in the half-resolution light pass)
# modifiers that copy geometry together with its UVs: the copies would share one piece of the lightmap
COPYING = {"MIRROR", "ARRAY", "SOLIDIFY", "SCREW", "BUILD", "REMESH", "NODES"}


# ------------------------------------------------------------------------------------------- what can be baked
def can_bake(obj) -> bool:
    """Meshes ResoBuild doesn't generate itself (terrain, scatter and water have their own materials or no fixed
    mesh), and that get a renderer."""
    if obj.type != "MESH" or obj.library is not None or obj.data.library is not None or not len(obj.data.polygons):
        return False
    if obj.name.lower().endswith("_col") or any(m.name.startswith("ResoBuild") for m in obj.modifiers):
        return False
    surface, scatter = getattr(obj, "reso_surface", None), getattr(obj, "reso_scatter", None)
    return not (surface and surface.layers) and not (scatter and scatter.terrain)


def material_bakes(mat) -> bool:
    """Whether a material shows baked light: lit, not transparent (PBS_MultiUV has no transparent mode), and not
    scrolling (the texture colour is part of the bake)."""
    if mat is None:
        return True
    info = convert.material_info(mat)
    return not (info.unlit or info.alpha_blend or (info.image and pan.settings(mat)))


# ------------------------------------------------------------------------------------------- what sync reads
class BakedMaterial:
    """A Blender material as it shows on objects that share one bake. Sync sends one per (material, bake)."""

    def __init__(self, mat, light, ao, point=False, only=False):
        self.mat, self.light, self.ao = mat, light, ao
        self.only = only    # shows nothing but its baked light: real lights and ambient don't affect it
        self.point = point  # point filter the baked maps, like the material's texture


def point_filter(mat, obj) -> bool:
    """Whether the baked maps are point filtered on this material: like its own texture, or for a material without
    one, like the first textured material on the object; unless the bake has one filter for all (`reso_light_filter`)."""
    found = images(obj, mat)
    fixed = convert.setting(found[0], "reso_light_filter", "FOLLOW") if found else "FOLLOW"
    if fixed != "FOLLOW":
        return fixed == "CLOSEST"
    for m in [mat, *map(convert.slot_material, obj.material_slots)]:
        info = convert.material_info(m)
        if info.image:
            return info.point_filter
    return False


ANY = object()


def images(obj, mat=ANY):
    """(light image, occlusion image or None) of an object with baked light, else None. With a material: its own
    maps when every material has one (None for a material added since the bake)."""
    if not convert.setting(obj, "reso_lightmap_on", True) or obj.type != "MESH" or UV_NAME not in obj.data.uv_layers:
        return None
    light = convert.setting(obj, "reso_lightmap", None)
    if light is None or not light.get("rb_light_uid"):
        return None
    items = getattr(obj, "reso_lightmaps", ())
    if mat is not ANY and len(items):
        return next(((i.light, i.ao) for i in items if i.material == mat and i.light), None)
    return light, convert.setting(obj, "reso_lightmap_ao", None)


def _all_images(obj) -> set:
    """Every image of an object's bake."""
    found = {convert.setting(obj, "reso_lightmap", None), convert.setting(obj, "reso_lightmap_ao", None)}
    for i in getattr(obj, "reso_lightmaps", ()):
        found |= {i.light, i.ao}
    return found - {None}


ONLY = 1000   # added to a triangle's material slot: shown with baked light only (see mark_baked_only)


def mark_baked_only(obj, arrays, avatar_lamps) -> np.ndarray:
    """Material slots per triangle, plus ONLY where real lights are ignored (the material's `reso_light_react`).
    Automatic: on faces turned towards a lamp for avatars, as the bake already holds its light. Per face, because
    houses often use one material inside and outside, and the outside should keep reacting to the sun."""
    near = lamps.reaching(avatar_lamps, obj)
    facing = lamps.facing(near, obj, arrays) if near else np.zeros(len(arrays.tris), bool)
    out = arrays.tri_mat.copy()
    slots = [convert.slot_material(s) for s in obj.material_slots]
    for i in np.unique(arrays.tri_mat):
        mat = slots[i] if 0 <= i < len(slots) else None
        if i < 0 or not material_bakes(mat) or images(obj, mat) is None:
            continue
        react = convert.setting(mat, "reso_light_react", "AUTO") if mat is not None else "AUTO"
        of = arrays.tri_mat == i
        out[of & (facing if react == "AUTO" else react == "BAKED")] += ONLY
    return out


def settings_key(obj):
    """What a sync depends on, for change tracking."""
    found = images(obj)
    if found is None:
        return None
    return [found[0]["rb_light_uid"], *(i["rb_light_hash"] if i else None for i in found),
            [[i.material.name if i.material else "", *(x["rb_light_hash"] if x else None for x in (i.light, i.ao))]
             for i in getattr(obj, "reso_lightmaps", ())],
            [[material_bakes(m), convert.setting(m, "reso_light_react", "AUTO") if m else ""]
             for m in map(convert.slot_material, obj.material_slots)]]


def emission_gain(light) -> float:
    """The emission colour (linear) that gives the light its baked brightness times the user's Strength."""
    return float(light["rb_light_peak"]) * float(convert.setting(light, "reso_light_strength", 1.0))


def image_file(img) -> str:
    """The map as a PNG on disk: the one packed in the .blend, or its current pixels when it was painted on."""
    if img.is_dirty or not img.packed_file:
        return convert.image_file(img)
    data = img.packed_file.data
    path = os.path.join(tempfile.gettempdir(), "resobuild", hashlib.sha256(data).hexdigest()[:16] + ".png")
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)
    return path


# ------------------------------------------------------------------------------------------- lightmap UVs
def _uv_layer(me):
    """The mesh's lightmap UV map, added if needed. Meshes hold 8 UV maps at most; game exports often have all 8
    with some empty (every corner on one point), so one of those is reused. Returns (layer, reused name)."""
    layer = me.uv_layers.get(UV_NAME)
    if layer is not None:
        return layer, None
    active, render = me.uv_layers.active_index, next((i for i, u in enumerate(me.uv_layers) if u.active_render), 0)
    if len(me.uv_layers) < 8:
        me.uv_layers.new(name=UV_NAME, do_init=False)
        if len(me.uv_layers) > 1:
            me.uv_layers.active_index = active
            me.uv_layers[render].active_render = True
        return me.uv_layers[UV_NAME], None
    for i in reversed(range(len(me.uv_layers))):
        uv = _read_uv(me.uv_layers[i])
        if i not in (active, render) and np.ptp(uv, axis=0).max() < 1e-6:
            old = me.uv_layers[i].name
            me.uv_layers[i].name = UV_NAME
            return me.uv_layers[UV_NAME], old
    raise ValueError(f"{me.name!r} already has 8 UV maps, all in use; remove one to make room for the lightmap")


def _read_uv(layer):
    uv = np.empty(len(layer.data) * 2, np.float32)
    layer.data.foreach_get("uv", uv)
    return uv.reshape(-1, 2)


def has_uvs(objs, layout="PACKED", limit=1 << 30) -> bool:
    """Whether these objects' lightmap UVs were made together, for exactly these objects and this layout, and still
    fit their meshes (and the size limit)."""
    tags = [list(o.get("rb_light_set") or ()) for o in objs]
    if not objs or any(len(t) != 6 or not str(t[5]).startswith(layout) for t in tags) or len({o.data for o in objs}) != len(objs):
        return False
    if texture_size(objs[0]) > limit or 0 < objs[0].get("rb_light_limit", 0) < limit:
        return False  # too large now, or it had to give up resolution that fits now
    if layout == "MATERIAL" and any(list(o.get("rb_light_slots") or ()) != _slot_state(o) for o in objs):
        return False
    return (len({t[0] for t in tags}) == 1 and len({t[1] for t in tags}) == len(objs) == int(tags[0][2])
            and all(UV_NAME in o.data.uv_layers and int(t[3]) == len(o.data.polygons)
                    and int(t[4]) == len(o.data.loops) for o, t in zip(objs, tags)))


def _slot_state(obj) -> list:
    """Which material every face has. With a map per material, the UVs only hold for exactly that."""
    idx = np.empty(len(obj.data.polygons), np.int32)
    obj.data.polygons.foreach_get("material_index", idx)
    return [hashlib.sha256(idx.tobytes()).hexdigest()[:16],
            *(m.name if m else "" for m in map(convert.slot_material, obj.material_slots))]


def texture_size(obj) -> int:
    """The (largest) map size the Texture layout chose for an object's lightmap UVs (0 for the Packed layout)."""
    tag = list(obj.get("rb_light_set") or ())
    return int(tag[5].split(":")[1]) if len(tag) == 6 and ":" in tag[5] else 0


@contextmanager
def _selection(context):
    """Restore selection and active object afterwards."""
    vl = context.view_layer
    active, selected = vl.objects.active, [o for o in vl.objects if o.select_get()]
    try:
        for o in selected:
            o.select_set(False)
        yield
    finally:
        for o in vl.objects:
            o.select_set(False)
        for o in selected:
            o.select_set(True)
        vl.objects.active = active


def make_uvs(context, objs, size: int, log=print, layout="PACKED") -> float:
    """Lightmap UVs for objects that share one lightmap, without overlaps. PACKED: a fresh unwrap with the same
    density everywhere. TEXTURE: the layout of the texture UVs, pixel for pixel; `size` is then the largest map.
    MATERIAL: the same, with a map for every material.
    Returns the density in pixels per metre."""
    for o in objs:
        others = [x for x in bpy.data.objects if x != o and x.type == "MESH" and x.data == o.data]
        if others:  # a shared mesh has one set of UVs, but every object needs its own place in the lightmap
            o.data = o.data.copy()
            log(f"{o.name!r} got its own copy of the mesh it shared with {others[0].name!r}")
        copying = [m.name for m in o.modifiers if m.show_render and m.type in COPYING]
        if copying:
            log(f"{o.name!r}: geometry copied by the modifier {copying[0]!r} shares baked light; apply it for its own")
    for o in objs:
        _, reused = _uv_layer(o.data)
        if reused:
            log(f"{o.name!r} had 8 UV maps; its empty one {reused!r} is now {UV_NAME!r}")
    limit, scale, px_area, sizes = size, 1, None, {}
    if layout != "PACKED":
        sizes, scale, px_area = _texture_uvs(objs, size, log, split=layout == "MATERIAL")
        size = max(sizes.values())
    else:
        _unwrap(context, objs, size)

    set_id = uuid.uuid4().hex[:12]
    uv_area = area = 0.0
    for i, o in enumerate(objs):
        o["rb_light_set"] = [set_id, str(i), str(len(objs)), str(len(o.data.polygons)), str(len(o.data.loops)),
                             layout if layout == "PACKED" else f"{layout}:{size}"]
        o["rb_light_limit"] = limit if scale < 1 else 0
        if layout == "MATERIAL":
            o["rb_light_slots"] = _slot_state(o)
            o["rb_light_sizes"] = [sizes.get(m, 0) for m in map(convert.slot_material, o.material_slots)] or [size]
        clear(o)  # an older bake doesn't fit the new UVs
        tris, world, _ = _triangles(o, UV_NAME)
        uv_area += float(_areas(tris).sum())
        area += float(world.sum())
    return math.sqrt((uv_area * size ** 2 if px_area is None else px_area) / area) if area else 0.0


def _areas(p) -> np.ndarray:
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


def _triangles(obj, uv_name):
    """Per triangle: UVs (n, 3, 2), world-space area, and loop indices (n, 3)."""
    me = obj.data
    me.calc_loop_triangles()
    tl = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tl)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    mw = np.array(obj.matrix_world, np.float64)
    p = (co.reshape(-1, 3) @ mw[:3, :3].T)[lv[tl]].reshape(-1, 3, 3)
    world = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    uv = _read_uv(me.uv_layers[uv_name])[tl].reshape(-1, 3, 2).astype(np.float64)
    return uv, world, tl.reshape(-1, 3)


def _texture_uvs(objs, limit: int, log, split: bool):
    """Lightmap UVs in the layout of the texture UVs, in one map or (split) one per material. Returns the map sizes
    by material (all the same without split), the lowest share of texture resolution, and the pixels used."""
    parts, where = [], []
    flat = total = 0.0
    sizes = []
    for o in objs:
        me = o.data
        base = convert.base_uv_layer(me)
        if base is None:
            raise ValueError(f"{o.name!r} has no texture UVs; use the Packed layout")
        uv, world, tl = _triangles(o, base.name)
        n = len(me.polygons)
        start, count, mat = (np.empty(n, np.int32) for _ in range(3))
        me.polygons.foreach_get("loop_start", start)
        me.polygons.foreach_get("loop_total", count)
        me.polygons.foreach_get("material_index", mat)
        lv, le = np.empty(len(me.loops), np.int32), np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        me.loops.foreach_get("edge_index", le)
        isl = lightlayout.islands((start, count), lv, _read_uv(base), le)
        poly = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("polygon_index", poly)
        slots = [convert.slot_material(s) for s in o.material_slots] or [None]
        slot = np.minimum(mat, len(slots) - 1)
        flat += float(world[_areas(uv) < 1e-9].sum())
        total += float(world.sum())
        for i in np.unique(slot[poly]):
            sel = np.flatnonzero(slot[poly] == i)
            img = convert.material_info(slots[i]).image
            tile = tuple(img.size) if img and min(img.size) > 0 else None
            sizes += [tile] if tile else []
            parts.append(lightlayout.Faces(slots[i], tile, uv[sel], poly[sel], isl[poly[sel]]))
            where.append((o, tl[sel]))
    if flat > total * 0.2:
        raise ValueError("many faces have no size in the texture UVs (palette colours?), so they can't hold light; "
                         "use the Packed layout")
    for f in parts:  # a colour-only material has no pixels to line up with: as fine as the largest texture here
        f.tile = f.tile or max(sizes, default=(256, 256))
    result, map_sizes, worst, used = [None] * len(parts), {}, 1.0, 0.0
    groups = list(dict.fromkeys(f.tex for f in parts)) if split else [ANY]
    for g in groups:
        ids = [k for k, f in enumerate(parts) if g is ANY or f.tex == g]
        uvs, size, scale = lightlayout.layout([parts[k] for k in ids], limit, smallest=8 if split else 64)
        for k, uv in zip(ids, uvs):
            result[k] = uv
            map_sizes[parts[k].tex] = size
            used += float(_areas(uv).sum()) * size ** 2
        if scale < 1:
            what = f"the texture of {g.name!r} doesn't" if g is not ANY and g else "the textures don't"
            log(f"{what} fit at full size in a {limit} map: the light has 1/{round(1 / scale)} of its resolution")
        worst = min(worst, scale)
    new = {o: np.zeros((len(o.data.loops), 2), np.float32) for o in objs}
    for (o, loops), uv in zip(where, result):
        new[o][loops.ravel()] = uv.reshape(-1, 2)
    for o, uv in new.items():
        o.data.uv_layers[UV_NAME].data.foreach_set("uv", uv.ravel())
        o.data.update()
    return map_sizes, worst, used


def _unwrap(context, objs, size):
    """Unwrap and pack on temporary copies, then write the UVs back."""
    temps = []
    with _selection(context):
        try:
            for o in objs:
                me = o.data.copy()
                for name in ("shape_keys",):
                    if getattr(me, name):
                        t = bpy.data.objects.new("RB unwrap keys", me)
                        t.shape_key_clear()
                        bpy.data.objects.remove(t)
                me.transform(o.matrix_world)  # real-world sizes, so every object gets the same texel density
                for p in (".hide_poly", ".hide_edge", ".hide_vert", "uv_seam"):
                    if p in me.attributes:
                        me.attributes.remove(me.attributes[p])
                me.polygons.foreach_set("select", np.ones(len(me.polygons), bool))
                me.uv_layers[UV_NAME].active = True
                t = bpy.data.objects.new("RB unwrap", me)
                context.scene.collection.objects.link(t)
                temps.append(t)
            for t in temps:
                t.select_set(True)
            context.view_layer.objects.active = temps[0]
            ts = context.scene.tool_settings
            sync_sel, ts.use_uv_select_sync = ts.use_uv_select_sync, True
            bpy.ops.object.mode_set(mode="EDIT")
            try:
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0, area_weight=0.0,
                                         correct_aspect=False, scale_to_bounds=False)
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.average_islands_scale()
                bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method="FRACTION", margin=GAP / size,
                                        shape_method="CONVEX")
            finally:
                bpy.ops.object.mode_set(mode="OBJECT")
                ts.use_uv_select_sync = sync_sel
            for o, t in zip(objs, temps):
                o.data.uv_layers[UV_NAME].data.foreach_set("uv", _read_uv(t.data.uv_layers[UV_NAME]).ravel())
                o.data.update()
        finally:
            for t in temps:
                me = t.data
                bpy.data.objects.remove(t)
                bpy.data.meshes.remove(me)


def clear(obj):
    """Forget an object's baked light (its UVs stay)."""
    old = _all_images(obj)
    _assign_images(obj, None, None)
    _drop_unused(old)


def remove_occlusion(obj):
    """Drop an object's occlusion maps and keep its light."""
    old = {convert.setting(obj, "reso_lightmap_ao", None), *(i.ao for i in getattr(obj, "reso_lightmaps", ()))} - {None}
    _set(obj, "reso_lightmap_ao", None)
    for i in getattr(obj, "reso_lightmaps", ()):
        i.ao = None
    _drop_unused(old)


def _assign_images(obj, light, ao, by_material=()):
    """Put a bake on an object: the maps, or with by_material [(material, light, ao)] one set per material."""
    _set(obj, "reso_lightmap", light)
    _set(obj, "reso_lightmap_ao", ao)
    if hasattr(obj, "reso_lightmaps"):
        obj.reso_lightmaps.clear()
        for mat, li, oc in by_material:
            item = obj.reso_lightmaps.add()
            item.material, item.light, item.ao = mat, li, oc


def _drop_unused(imgs):
    for img in imgs:
        if img.users == 0:
            bpy.data.images.remove(img)


def _set(idb, name, value):
    if name in type(idb).bl_rna.properties:
        setattr(idb, name, value)
    elif value is None:
        idb.pop(name, None)
    else:
        idb[name] = value


# ------------------------------------------------------------------------------------------- image processing
def fill_gaps(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Give every texel outside the islands the colour of nearby island texels (from ever coarser averages), so
    filtering and mipmaps never pull in black."""
    levels = [(rgb * mask[..., None], mask.astype(np.float32))]
    while levels[-1][0].shape[0] > 1:
        c, w = levels[-1]
        h = c.shape[0] // 2
        w4 = w.reshape(h, 2, h, 2).sum(axis=(1, 3))
        c4 = c.reshape(h, 2, h, 2, 3).sum(axis=(1, 3))
        full = w4 > 0
        levels.append((np.where(full[..., None], c4 / np.maximum(w4, 1e-9)[..., None], 0).astype(np.float32),
                       full.astype(np.float32)))
    out = levels[-1][0]
    for c, w in reversed(levels[:-1]):
        out = np.where(w[..., None] > 0, c, out.repeat(2, axis=0).repeat(2, axis=1))
    return out


def upscale2(a: np.ndarray) -> np.ndarray:
    """Twice the size, bilinear (texel centres), edges clamped."""
    for axis in (0, 1):
        n = a.shape[axis]
        prev = a.take(np.maximum(np.arange(n) - 1, 0), axis=axis)
        nxt = a.take(np.minimum(np.arange(n) + 1, n - 1), axis=axis)
        both = np.stack((a * 0.75 + prev * 0.25, a * 0.75 + nxt * 0.25), axis=axis + 1)
        shape = list(a.shape)
        shape[axis] = n * 2
        a = both.reshape(shape)
    return a


def shrink(a: np.ndarray, mask: np.ndarray, size: int) -> np.ndarray:
    """Average down to `size`, counting only texels inside the islands, so neighbouring islands don't mix."""
    k = a.shape[0] // size
    w = mask.reshape(size, k, size, k).sum(axis=(1, 3)).astype(np.float32)
    c = (a * mask[..., None]).reshape(size, k, size, k, 3).sum(axis=(1, 3))
    return fill_gaps(c / np.maximum(w, 1)[..., None], w > 0)


def srgb8(a: np.ndarray) -> np.ndarray:
    """Linear 0-1 values -> opaque sRGB RGBA8 (Resonite decodes every colour texture as sRGB)."""
    a = np.clip(a, 0, 1)
    a = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - 0.055)
    out = np.full(a.shape[:2] + (4,), 255, np.uint8)
    out[..., :3] = (a * 255 + 0.5).astype(np.uint8)
    return out


def denoise(rgb: np.ndarray) -> np.ndarray:
    """Open Image Denoise, through a compositor render in a temporary scene (baking itself can't denoise)."""
    h, w = rgb.shape[:2]
    scene = bpy.data.scenes.new("RB denoise")
    img = bpy.data.images.new("RB denoise", w, h, float_buffer=True, is_data=True)
    path = os.path.join(tempfile.gettempdir(), f"rb_denoise_{uuid.uuid4().hex[:8]}.exr")
    group = result = None
    try:
        px = np.ones((h, w, 4), np.float32)
        px[..., :3] = rgb
        img.pixels.foreach_set(px.ravel())
        img.update()
        if hasattr(scene, "compositing_node_group"):  # Blender 5
            tree = group = bpy.data.node_groups.new("RB denoise", "CompositorNodeTree")
            tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            scene.compositing_node_group = tree
            out = tree.nodes.new("NodeGroupOutput")
        else:
            scene.use_nodes = True
            tree = scene.node_tree
            tree.nodes.clear()
            out = tree.nodes.new("CompositorNodeComposite")
        src, dn = tree.nodes.new("CompositorNodeImage"), tree.nodes.new("CompositorNodeDenoise")
        src.image = img
        tree.links.new(src.outputs[0], dn.inputs["Image"])
        tree.links.new(dn.outputs[0], out.inputs[0])
        r = scene.render
        r.use_compositing = True
        r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "32"
        r.filepath, r.use_file_extension = path, False
        bpy.ops.render.render(write_still=True, scene=scene.name)
        result = bpy.data.images.load(path)
        result.colorspace_settings.name = "Non-Color"
        if tuple(result.size) != (w, h):
            raise RuntimeError("the denoised image has the wrong size")
        got = np.empty(w * h * result.channels, np.float32)
        result.pixels.foreach_get(got)
        return np.maximum(got.reshape(h, w, -1)[..., :3], 0)
    finally:
        if result is not None:
            bpy.data.images.remove(result)
        bpy.data.scenes.remove(scene)
        bpy.data.images.remove(img)
        if group is not None:
            bpy.data.node_groups.remove(group)
        if os.path.exists(path):
            os.remove(path)


# ------------------------------------------------------------------------------------------- the bake
def _bake_materials(mat):
    """Temporary copies of a material: one that receives light like Resonite's PBS (Metallic 0, Transmission 0), one
    that emits its texture colour. Both with an image node to bake into. Returns (light, colour, glows)."""
    glows = False
    copies = []
    for kind in ("light", "colour"):
        m = mat.copy() if mat is not None else bpy.data.materials.new("RB bake")
        if mat is None:
            m.diffuse_color = (1, 1, 1, 1)
        if not m.use_nodes:
            m.use_nodes = True
            bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = m.diffuse_color
        nt = m.node_tree
        socket, _ = convert._color_socket(m)
        if kind == "light" and socket is not None and socket.node.type == "BSDF_PRINCIPLED":
            for name in ("Metallic", "Transmission Weight", "Subsurface Weight"):
                inp = socket.node.inputs.get(name)
                if inp is not None:
                    for lnk in list(inp.links):
                        nt.links.remove(lnk)
                    inp.default_value = 0.0
            strength, col = socket.node.inputs["Emission Strength"], socket.node.inputs["Emission Color"]
            glows = (strength.is_linked or strength.default_value > 0) and (
                col.is_linked or max(col.default_value[:3]) > 0)
        elif kind == "colour":
            out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) \
                or nt.nodes.new("ShaderNodeOutputMaterial")
            em = nt.nodes.new("ShaderNodeEmission")
            if socket is None:
                em.inputs["Color"].default_value = m.diffuse_color
            elif socket.is_linked:
                # the texture itself, like sync sends it; mixing nodes in between aren't sent
                tex = convert._upstream_image(socket)
                nt.links.new(tex.outputs["Color"] if tex else socket.links[0].from_socket, em.inputs["Color"])
            else:
                em.inputs["Color"].default_value = socket.default_value
            nt.links.new(em.outputs[0], out.inputs["Surface"])
        node = nt.nodes.new("ShaderNodeTexImage")
        node.name = "RB bake target"
        for n in nt.nodes:
            n.select = False
        node.select = True
        nt.nodes.active = node
        copies.append(m)
    return copies[0], copies[1], glows


@contextmanager
def _bake_scene(context, objs, sky, ao_distance):
    """The scene as the bake sees it, put back afterwards: what Resonite shows (hidden objects and *_col colliders
    cast no shadows), without sun and sky unless asked for, and Cycles as the render engine."""
    scene = context.scene
    saved = []

    def put(owner, name, value):
        saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    world = bpy.data.worlds.new("RB bake")
    world.color = (0, 0, 0)
    world.light_settings.distance = ao_distance
    old_world = scene.world
    visible = {o: o.visible_get() for o in scene.objects}
    try:
        put(scene.render, "engine", "CYCLES")
        put(scene.render.bake, "use_selected_to_active", False)
        put(scene.render.bake, "target", "IMAGE_TEXTURES")
        put(scene.cycles, "samples", scene.cycles.samples)
        for o in scene.objects:
            hide = (o in objs or not visible[o] or o.name.lower().endswith("_col")
                    or (o.type == "LIGHT" and o.data.type == "SUN" and not sky and lamps.mode(o) == "BAKED"))
            if hide and not o.hide_render:
                put(o, "hide_render", True)
        yield world, (old_world if sky and old_world else world)
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)
        scene.world = old_world
        bpy.data.worlds.remove(world)


@contextmanager
def _only_lamps(scene, keep):
    """Just these lamps shine: other lamps are hidden and glowing materials switched off."""
    saved = []
    try:
        for o in scene.objects:
            if o.type == "LIGHT" and o not in keep and not o.hide_render:
                saved.append((o, "hide_render", False))
                o.hide_render = True
        for m in bpy.data.materials:
            for n in (m.node_tree.nodes if m.node_tree else ()):
                inp = {"BSDF_PRINCIPLED": "Emission Strength", "EMISSION": "Strength"}.get(n.type)
                inp = n.inputs[inp] if inp else None
                if inp is not None and not inp.is_linked and inp.default_value:
                    saved.append((inp, "default_value", inp.default_value))
                    inp.default_value = 0.0
        yield
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)


def live_lamps(scene) -> list:
    """Lamps whose direct light the bake leaves to Resonite."""
    return [o for o in scene.objects if lamps.mode(o) == "LIVE" and not o.hide_render and o.visible_get()]


def _pixels(img):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


def _store(name, rgba8, uid, peak=None, strength=1.0):
    """A packed image holding exactly the PNG that sync sends."""
    path = convert.png_file(rgba8)
    img = bpy.data.images.load(path)
    img.pack()
    img.name = name
    img.filepath_raw = ""
    img["rb_light_hash"] = os.path.splitext(os.path.basename(path))[0]
    img["rb_light_uid"] = uid
    if peak is not None:
        img["rb_light_peak"] = float(peak)
        _set(img, "reso_light_strength", strength)
    return img


def bake(context, objs, size=2048, samples=128, sky=False, ao=True, ao_distance=1.0, log=print,
         layout="PACKED"):
    """Bake the light on `objs` into one shared lightmap, or with the Material layout one per material, and put it
    on them. Returns the (first) light image. With the Texture and Material layouts, `size` is the largest map."""
    objs = list(objs)
    if not objs:
        raise ValueError("nothing to bake")
    if not has_uvs(objs, layout, size):
        density = make_uvs(context, objs, size, log, layout)
        log(f"new lightmap UVs: {density:.0f} pixels per metre, largest map {texture_size(objs[0]) or size}")
    split = layout == "MATERIAL"
    sizes = {ANY: texture_size(objs[0]) or size}
    if split:
        sizes = {}
        for o in objs:
            for m, s in zip([convert.slot_material(s) for s in o.material_slots] or [None], o["rb_light_sizes"]):
                sizes[m] = max(int(s), sizes.get(m, 8))  # 8: a slot no face uses
    scene = context.scene
    live = live_lamps(scene)
    context.view_layer.update()  # edits made so far are noted before our own are ignored
    convert.measuring_shapes = True  # change tracking, auto-sync and previews ignore the temporary scene changes
    temps, mats, targets = [], {}, []
    try:
        with _selection(context), _bake_scene(context, set(objs), sky, ao_distance) as (dark, light_world):
            try:
                for o in objs:
                    t = o.copy()
                    t.data = o.data.copy()
                    t.name = "RB bake"
                    base = convert.base_uv_layer(t.data)
                    if base is not None:
                        base.active_render = True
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
                            mats[m] = _bake_materials(m)

                # the maps wanted: one, or one for each material that shows baked light
                keys = [k for k in sizes if k is ANY or material_bakes(k)]
                if not keys:
                    raise ValueError("none of the materials can show baked light")

                def run(kind, factor, n, world, **kw):
                    """Bake every map at `factor` x its size. Returns {map: (pixels, texels hit)}."""
                    imgs = {}
                    for k, size in sizes.items():
                        res = max(int(size * factor), 1)
                        img = imgs[k] = bpy.data.images.new(f"RB bake {kind}", res, res, alpha=True, float_buffer=True,
                                                            is_data=True)
                        targets.append(img)
                        img.generated_color = (0, 0, 0, 0)
                    which = 1 if kind == "colour" else 0
                    for t, slots in temps:
                        for slot, m in zip(t.material_slots, slots):
                            slot.link = "OBJECT"
                            slot.material = mats[m][which]
                            slot.material.node_tree.nodes["RB bake target"].image = imgs[m if split else ANY]
                    scene.world = world
                    scene.cycles.samples = n
                    bpy.ops.object.bake(uv_layer=UV_NAME, margin=0, use_clear=False, target="IMAGE_TEXTURES",
                                        save_mode="INTERNAL", use_selected_to_active=False, **kw)
                    out = {}
                    for k in keys:
                        px = _pixels(imgs[k])
                        out[k] = px[..., :3].copy(), px[..., 3] > 0.5
                    for img in imgs.values():
                        targets.remove(img)
                        bpy.data.images.remove(img)
                    return out

                # Packed: half resolution, enlarged smoothly. Texture: islands can touch and pixels can be large, so
                # finer than the map (up to 2048 x 2048 in all), then averaged per pixel; else denoising would smear
                # across pixels
                total = sum(s * s for s in sizes.values())
                factor = 0.5 if layout == "PACKED" else next((x for x in (4, 2) if x * x * total <= 2048 ** 2), 1)

                def smooth(kind, world, **kw):
                    out = {}
                    for k, (px, lit) in run(kind, factor, samples, world, **kw).items():
                        px = denoise(fill_gaps(px, lit))
                        out[k] = shrink(px, lit, sizes[k]) if factor > 1 else px
                    return out

                colour = run("colour", 1, 4, dark, type="EMIT")
                if not any(c.any() for _, c in colour.values()):
                    raise RuntimeError("the bake came out empty; check that the objects' faces have lightmap UVs")
                for o in live:
                    o.hide_render = True
                light = smooth("light", light_world, type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"})
                for o in live:
                    o.hide_render = False
                if live:  # Resonite adds their direct light; the bake only their bounce
                    with _only_lamps(scene, live):
                        bounce = smooth("bounce", dark, type="DIFFUSE", pass_filter={"INDIRECT"})
                    light = {k: light[k] + bounce[k] for k in keys}
                emit = {k: fill_gaps(*colour[k]) * (upscale2(light[k]) if factor < 1 else light[k]) for k in keys}
                if any(g for _, _, g in mats.values()):
                    glow = run("glow", 1, 4, dark, type="EMIT")
                    emit = {k: emit[k] + fill_gaps(*glow[k]) for k in keys}
                occlusion = smooth("occlusion", dark, type="AO") if ao else {}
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
                for img in targets:
                    bpy.data.images.remove(img)
    finally:
        context.view_layer.update()  # consume our changes while they are still ignored
        convert.measuring_shapes = False

    brightest = max(float(e[colour[k][1]].max(initial=0)) for k, e in emit.items())
    if brightest < 1e-4:
        log("no light reached these objects: add a lamp, or a material with Emission Strength above 0")
    peak = min(max(brightest, 1e-3), MAX_PEAK)
    # a re-bake of the same objects keeps its ID and Strength, so sync updates the materials in place
    old = set().union(*map(_all_images, objs))
    uids = {i["rb_light_uid"] if i else None for i in (convert.setting(o, "reso_lightmap", None) for o in objs)}
    prev = convert.setting(objs[0], "reso_lightmap", None) if len(uids) == 1 else None
    uid = prev["rb_light_uid"] if prev else uuid.uuid4().hex[:8]
    strength = float(convert.setting(prev, "reso_light_strength", 1.0)) if prev else 1.0
    filtering = convert.setting(prev, "reso_light_filter", "FOLLOW") if prev else "FOLLOW"
    made = {}
    for k in keys:
        name = objs[0].name if k is ANY else k.name if k else "Default"
        img = _store(f"RB Light {name}", srgb8(emit[k] / peak), uid, peak, strength)
        _set(img, "reso_light_filter", filtering)
        img["rb_light_live"] = sorted(o.name for o in live)
        made[k] = img, _store(f"RB AO {name}", srgb8(occlusion[k]), uid) if ao else None
    for o in objs:
        if split:
            own = [(m, *made[m]) for m in dict.fromkeys([convert.slot_material(s) for s in o.material_slots] or [None])
                   if m in made]
            _assign_images(o, *(own[0][1:] if own else (None, None)), own)
        else:
            _assign_images(o, *made[ANY])
        _set(o, "reso_lightmap_on", True)
    _drop_unused(old)
    skipped = sorted({m.name for m in mats if m is not None and not material_bakes(m)})
    if skipped:
        log("unlit, transparent and scrolling materials show no baked light: " + ", ".join(skipped))
    return made[keys[0]][0]


def uid_for(mat_uid: str, baked: BakedMaterial) -> str:
    """Stable ID of a (material, bake) pair; re-bakes keep it."""
    return f"{mat_uid}{'m' if baked.only else 'l'}" + hashlib.sha256(baked.light["rb_light_uid"].encode()).hexdigest()[:8]


# ------------------------------------------------------------------------------------------- operators, panel
def _layout(scene) -> str:
    """The layout to bake with, from the scene's settings."""
    return "MATERIAL" if scene.reso_light_layout == "TEXTURE" and scene.reso_light_split else scene.reso_light_layout


def _same_settings(img, context):
    """The maps of one bake (one per material) keep one Strength and Filter."""
    uid = img.get("rb_light_uid")
    for other in bpy.data.images if uid else ():
        if other != img and other.get("rb_light_peak") and other.get("rb_light_uid") == uid:
            for name in ("reso_light_strength", "reso_light_filter"):
                if getattr(other, name) != getattr(img, name):
                    setattr(other, name, getattr(img, name))


def _targets(context):
    objs = list(context.selected_objects) or [o for o in (context.active_object,) if o]
    objs.sort(key=lambda o: (o != context.active_object, o.name))
    return [o for o in objs if can_bake(o)], [o for o in objs if o.type == "MESH" and not can_bake(o)]


class _Base:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.active_object is not None

    def _run(self, context, work):
        objs, skipped = _targets(context)
        for o in skipped:
            self.report({"WARNING"}, f"{o.name!r} skipped: terrain, scatter, water and colliders can't be baked")
        if not objs:
            self.report({"ERROR"}, "Select one or more mesh objects to bake")
            return {"CANCELLED"}
        context.window_manager.progress_begin(0, 1)
        try:
            msg = work(objs, lambda m: self.report({"WARNING"}, m))
        except (ValueError, RuntimeError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            context.window_manager.progress_end()
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class RESOBUILD_OT_light_uv(_Base, bpy.types.Operator):
    bl_idname = "resobuild.light_uv"
    bl_label = "Create Lightmap UV"
    bl_description = (f"Give the selected objects a shared, non-overlapping UV map called {UV_NAME}. Their "
                      "texture UVs stay as they are. Bake Lighting does this by itself when it is needed")

    def execute(self, context):
        size = int(context.scene.reso_light_size)
        return self._run(context, lambda objs, log: f"Lightmap UVs for {len(objs)} object(s): "
                         f"{make_uvs(context, objs, size, log, _layout(context.scene)):.0f} "
                         "pixels per metre")


class RESOBUILD_OT_bake_light(_Base, bpy.types.Operator):
    bl_idname = "resobuild.bake_light"
    bl_label = "Bake Lighting"
    bl_description = ("Bake the light of lamps and glowing materials onto the selected objects. "
                      "Blender doesn't respond while it bakes")

    def execute(self, context):
        s = context.scene

        def work(objs, log):
            bake(context, objs, int(s.reso_light_size), s.reso_light_samples, s.reso_light_sky, s.reso_light_ao,
                 s.reso_light_ao_distance, log, _layout(s))
            return f"Baked light for {len(objs)} object(s); Sync sends it"
        return self._run(context, work)


class RESOBUILD_OT_clear_light(_Base, bpy.types.Operator):
    bl_idname = "resobuild.clear_light"
    bl_label = "Remove Baked Light"
    bl_description = "Remove the baked light from the selected objects (their lightmap UVs stay)"

    def execute(self, context):
        def work(objs, log):
            for o in objs:
                clear(o)
            return f"Removed baked light from {len(objs)} object(s)"
        return self._run(context, work)


def fold(layout, scene, name, text) -> bool:
    """A heading with a triangle that opens and closes what follows; returns whether it is open."""
    is_open = getattr(scene, name)
    row = layout.row()
    row.alignment = "LEFT"
    row.prop(scene, name, text=text, icon="TRIA_DOWN" if is_open else "TRIA_RIGHT", emboss=False)
    return is_open


class RESOBUILD_PT_light(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ResoBuild"
    bl_label = "Baked Lighting"
    bl_parent_id = "RESOBUILD_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and (o.type == "LIGHT" or can_bake(o))

    def draw(self, context):
        layout, s, obj = self.layout, context.scene, context.active_object
        if obj.type == "LIGHT":
            lamps.draw(layout, obj)
            return
        col = layout.column()
        col.prop(s, "reso_light_layout")
        if s.reso_light_layout == "TEXTURE":
            col.prop(s, "reso_light_split")
        col.prop(s, "reso_light_size", text="Largest Map" if s.reso_light_layout == "TEXTURE" else "Map Size")
        col.prop(s, "reso_light_samples")
        col.prop(s, "reso_light_sky")
        row = col.row(align=True)
        row.prop(s, "reso_light_ao")
        sub = row.row(align=True)
        sub.enabled = s.reso_light_ao
        sub.prop(s, "reso_light_ao_distance", text="Distance")
        objs, _ = _targets(context)
        col.label(text=f"{len(objs)} object(s), " + ("a map per material" if _layout(s) == "MATERIAL" else "one shared map"), icon="OBJECT_DATA")
        col.operator("resobuild.light_uv", icon="UV")
        col.operator("resobuild.bake_light", icon="LIGHT")
        if obj.reso_lightmap:
            box = layout.box()
            box.prop(obj, "reso_lightmap_on")
            box.prop(obj.reso_lightmap, "reso_light_strength")
            box.prop(obj.reso_lightmap, "reso_light_filter")
            if sorted(o.name for o in live_lamps(s)) != list(obj.reso_lightmap.get("rb_light_live") or ()):
                box.label(text="Live lamps changed: bake again", icon="ERROR")
            mats = [m for m in dict.fromkeys(map(convert.slot_material, obj.material_slots)) if m]
            if mats:
                sub = box.column(align=True)
                if fold(sub, s, "reso_show_react", "React to real lights"):
                    for m in mats:
                        sub.prop(m, "reso_light_react", text=m.name)
            box.operator("resobuild.clear_light", icon="X")


_classes = (RESOBUILD_OT_light_uv, RESOBUILD_OT_bake_light, RESOBUILD_OT_clear_light)
_props = []


class ResoLightmap(bpy.types.PropertyGroup):
    """The baked maps of one material on an object (One Map per Material)."""
    material: bpy.props.PointerProperty(type=bpy.types.Material)
    light: bpy.props.PointerProperty(type=bpy.types.Image)
    ao: bpy.props.PointerProperty(type=bpy.types.Image)


def register():
    T, P = bpy.types, bpy.props
    bpy.utils.register_class(ResoLightmap)

    def prop(owner, name, value):
        setattr(owner, name, value)
        _props.append((owner, name))

    prop(T.Object, "reso_lightmap", P.PointerProperty(type=T.Image, name="Baked Light"))
    prop(T.Object, "reso_lightmap_ao", P.PointerProperty(type=T.Image, name="Baked Occlusion"))
    prop(T.Object, "reso_lightmaps", P.CollectionProperty(type=ResoLightmap, name="Baked Light per Material"))
    prop(T.Object, "reso_lightmap_on", P.BoolProperty(
        name="Use Baked Light", default=True, description="Send this object with its baked light"))
    prop(T.Image, "reso_light_strength", P.FloatProperty(
        name="Strength", default=1.0, min=0.0, soft_max=4.0, update=_same_settings,
        description="Brightness of the baked light in Resonite, for every object sharing this map. No new bake needed"))
    prop(T.Material, "reso_light_react", P.EnumProperty(
        name="Real Lights", default="AUTO", items=[
            ("AUTO", "Automatic", "Ignore real lights on faces that lamps set to Avatars and Props would light twice"),
            ("REACT", "React", "Baked light plus real lights, sun and ambient light"),
            ("BAKED", "Baked Only", "Show only the baked light")],
        description="How this material reacts to lights in Resonite on objects with baked light"))
    prop(T.Scene, "reso_light_layout", P.EnumProperty(
        name="Layout", default="PACKED", items=[
            ("PACKED", "Packed", "A fresh unwrap with the same detail on every surface"),
            ("TEXTURE", "Same as Texture", "The texture UVs' own layout, so light pixels line up with texture pixels. "
                                           "Faces that share texture space get their own copy of it")],
        description="How the light is laid out in its map"))
    prop(T.Image, "reso_light_filter", P.EnumProperty(
        name="Filter", default="FOLLOW", update=_same_settings, items=[
            ("FOLLOW", "Like the Texture", "Closest or Linear like each material's own texture. A map shared by both "
                                           "kinds is sent twice"),
            ("LINEAR", "Linear", "Smooth on every material"), ("CLOSEST", "Closest", "Hard pixels on every material")],
        description="Filtering of the baked maps in Resonite. No new bake needed"))
    prop(T.Scene, "reso_show_react", P.BoolProperty(
        name="React to Real Lights", description="Show how each material reacts to lights in Resonite"))
    prop(T.Scene, "reso_light_split", P.BoolProperty(
        name="One Map per Material", default=False,
        description="Give every material its own light map, laid out like its texture (with extra copies beside it where "
                    "faces share texture space). Easier to paint on by hand (a new bake replaces that); more textures than one shared map"))
    prop(T.Scene, "reso_light_size", P.EnumProperty(
        name="Map Size", default="2048", items=[(str(n), str(n), "") for n in (512, 1024, 2048, 4096)],
        description="Pixels along each side of the map the selected objects share"))
    prop(T.Scene, "reso_light_samples", P.IntProperty(
        name="Samples", default=128, min=1, soft_max=1024, description="Cycles samples per pixel; the result is denoised"))
    prop(T.Scene, "reso_light_sky", P.BoolProperty(
        name="Include Sun and Sky", default=False,
        description="Also bake sun lamps and the World. Leave it off when the Resonite world has its own sun and sky, "
                    "or they count twice"))
    prop(T.Scene, "reso_light_ao", P.BoolProperty(
        name="Occlusion", default=True,
        description="Also bake ambient occlusion, which keeps Resonite's ambient light out of corners"))
    prop(T.Scene, "reso_light_ao_distance", P.FloatProperty(
        name="Occlusion Distance", default=1.0, min=0.01, unit="LENGTH", description="How far surfaces darken each other"))
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
    for owner, name in reversed(_props):
        delattr(owner, name)
    _props.clear()
    bpy.utils.unregister_class(ResoLightmap)
