"""Visualisation: see what the terrain layers do and what the generator knows, without changing the terrain.

* Layer snapshots: every Generate keeps, per layer, its own output (what it added or removed), its mask and the
  terrain after it. They become small thumbnails in the layer list and the layer panel. Between generates, a
  layer edit refreshes the thumbnails (only those) from a quick coarse evaluation.
* Terrain overlay: a GPU shader drawn over the terrain in the 3D view (any shading mode). It colours the terrain
  by a channel (height, slope, flow, sediment, wetness, curvature, the selected layer's output / mask / result,
  surface layers, Resonite chunks) with optional contour lines and a colour-bar legend. It never touches the mesh
  or its materials, so nothing of it reaches Resonite.

The data paths (snapshots, colour maps, per-vertex channel values) need no GPU and are tested headless; the
drawing only runs in a Blender window.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty

THUMB = 64            # thumbnail size in pixels
MAX_SNAPSHOT = 512    # snapshots are downsampled to at most this many cells per side

CHANNELS = [
    ("HEIGHT", "Height", "Terrain height", "continuous"),
    ("SLOPE", "Slope", "Slope angle in degrees", "continuous"),
    ("FLOW", "Flow", "Where water gathers and runs (rb_flow)", "continuous"),
    ("DEPOSIT", "Sediment", "Where erosion left sediment (rb_deposit)", "continuous"),
    ("WET", "Wetness", "Topographic wetness (rb_wet)", "continuous"),
    ("CURV", "Curvature", "Hollows (+) and crests (-) (rb_curv)", "diverging"),
    ("LAYER_DELTA", "Layer Output", "What the selected terrain layer added (red) or removed (blue)", "diverging"),
    ("LAYER_MASK", "Layer Mask", "Where the selected terrain layer applies", "continuous"),
    ("LAYER_AFTER", "Layer Result", "The terrain right after the selected layer", "continuous"),
    ("SURFACE", "Surface Layers", "Which surface layer each face uses", "categorical"),
    ("CHUNKS", "Resonite Chunks", "The chunks the terrain is split into when syncing", "categorical"),
]
KIND = {c[0]: c[3] for c in CHANNELS}
ATTR = {"FLOW": "rb_flow", "DEPOSIT": "rb_deposit", "WET": "rb_wet", "CURV": "rb_curv"}

PERSIST = 256        # snapshots saved in the .blend are downsampled to at most this many cells per side (float16)
_PROP = "_rb_viz"     # object custom property with the saved snapshots (leading underscore: hidden in the UI)
_TOKEN = "_rb_viz_token"  # object custom property naming this object's record and thumbnails (survives renames)
ARRAYS = ("delta", "mask", "after")

LIVE_CELLS = 128     # cells across for the coarse evaluation behind live thumbnails

_live: dict[str, str] = {}       # token -> settings hash its thumbnails show, when they aren't the record's
_pending: set[str] = set()       # names of objects whose thumbnails may be out of date
_records: dict[str, dict] = {}   # token -> {"bounds": (x0, y0, sx, sy), "layers": {index: snapshot}}
_state = {"dirty": True, "key": None, "batch": None, "range": (0.0, 1.0), "kind": "continuous",
          "handlers": None, "shader": None, "thumb_timer": False, "live_timer": False, "live_cost": 0.0}


# ------------------------------------------------------------------------------------------- snapshots
def _shrink(a, size=MAX_SNAPSHOT, dtype=np.float32):
    if a is None:
        return None
    step = max(1, int(math.ceil(max(a.shape) / size)))
    return np.ascontiguousarray(a[::step, ::step], dtype)


def _token(obj):
    t = obj.get(_TOKEN)
    return t if isinstance(t, str) and t else None


def _encode(rec):
    """The record as an ID-property dict: arrays as zlib-compressed float16 bytes, at most PERSIST per side."""
    import zlib
    layers = {}
    for index, snap in rec["layers"].items():
        d = {}
        for k, v in snap.items():
            if k in ARRAYS:
                if v is None:
                    continue
                a = _shrink(v, PERSIST, np.float16)
                d[k] = zlib.compress(a.tobytes(), 6)
                d[k + "_shape"] = list(a.shape)
            elif isinstance(v, (bool, int, float, str)):
                d[k] = v
        layers[str(index)] = d
    return {"version": 1, "bounds": [float(b) for b in rec["bounds"]], "params": rec.get("params", ""),
            "layers": layers}


def _decode(data):
    import zlib
    rec = {"bounds": tuple(float(b) for b in data["bounds"]), "params": data.get("params", ""), "layers": {}}
    for key, d in data["layers"].items():
        snap = {k: d[k] for k in d.keys() if k not in ARRAYS and not k.endswith("_shape")}
        for k in ARRAYS:
            raw = d.get(k)
            if raw is None:
                snap[k] = None
                continue
            shape = tuple(int(n) for n in d[k + "_shape"])
            snap[k] = np.frombuffer(zlib.decompress(bytes(raw)), np.float16).reshape(shape).astype(np.float32)
        snap.setdefault("index", int(key))
        rec["layers"][int(key)] = snap
    return rec


def _layer_dict(snapshots):
    return {snap["index"]: {k: (_shrink(v) if k in ARRAYS else v) for k, v in snap.items()} for snap in snapshots}


def store(obj, snapshots, bounds, params=""):
    """Keep this generate's layer snapshots (from stack.evaluate), save them in the object and refresh the
    thumbnails. params: hash of the stack settings they were made with. Each generate gets a new token, so duplicates of the object keep their own (old) snapshots."""
    import uuid
    rec = {"bounds": bounds, "params": params, "layers": _layer_dict(snapshots)}
    old = _token(obj)
    token = uuid.uuid4().hex[:12]
    try:
        obj[_PROP] = _encode(rec)
        obj[_TOKEN] = token
    except Exception as e:  # e.g. linked (read-only) object: keep the record for this session only
        print("ResoBuild: could not save layer snapshots:", e)
        token = old or token
    _records[token] = rec
    _live.pop(token, None)
    if old and old != token:
        _forget(old)
    try:
        _thumbnails(token, rec)
    except Exception as e:  # thumbnails are a nicety; never let them break generation
        print("ResoBuild: thumbnails failed:", e)
    mark_dirty()


def _forget(token):
    """Drop a superseded record and its thumbnails, unless another object (a duplicate) still uses it."""
    if any(o.get(_TOKEN) == token for o in bpy.data.objects):
        return
    _records.pop(token, None)
    _live.pop(token, None)
    for img in [i for i in bpy.data.images if i.name.startswith(f".RB {token} ")]:
        try:
            bpy.data.images.remove(img)
        except Exception:
            pass


def record(obj):
    """This object's snapshots: from memory, or (after reopening the file) decoded from the object."""
    token = _token(obj)
    if token is None:
        return None
    rec = _records.get(token)
    if rec is None:
        data = obj.get(_PROP)
        if data is None:
            return None
        try:
            rec = _decode(data)
        except Exception as e:
            print("ResoBuild: could not read saved layer snapshots:", e)
            return None
        _records[token] = rec
    return rec


def sample(rec, arr, x, y):
    """Bilinear sample of a snapshot array at object-space x, y (edges clamp)."""
    x0, y0, sx, sy = rec["bounds"]
    ny, nx = arr.shape
    u = np.clip((np.asarray(x) - x0) / max(sx, 1e-9) * (nx - 1), 0, nx - 1)
    v = np.clip((np.asarray(y) - y0) / max(sy, 1e-9) * (ny - 1), 0, ny - 1)
    i0, j0 = np.floor(u).astype(int), np.floor(v).astype(int)
    i1, j1 = np.minimum(i0 + 1, nx - 1), np.minimum(j0 + 1, ny - 1)
    fu, fv = u - i0, v - j0
    return ((arr[j0, i0] * (1 - fu) + arr[j0, i1] * fu) * (1 - fv)
            + (arr[j1, i0] * (1 - fu) + arr[j1, i1] * fu) * fv).astype(np.float32)


# ------------------------------------------------------------------------------------------- colour maps
# The same maps run in Python (thumbnails, legend) and GLSL (overlay); keep the stops in sync.
RAMP = np.array([(0.05, 0.10, 0.35), (0.10, 0.45, 0.75), (0.20, 0.65, 0.35), (0.85, 0.80, 0.30),
                 (0.65, 0.35, 0.20), (0.97, 0.97, 0.97)], np.float32)  # deep -> shallow -> grass -> sand -> rock -> snow
DIVERGE = np.array([(0.15, 0.30, 0.85), (0.97, 0.97, 0.97), (0.85, 0.20, 0.15)], np.float32)


def ramp(t, stops=RAMP):
    t = np.clip(np.asarray(t, np.float32), 0, 1) * (len(stops) - 1)
    i = np.minimum(np.floor(t).astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def category_color(ids):
    """Stable, well separated colours for integer ids (golden-ratio hue walk)."""
    ids = np.asarray(ids, np.float64)
    h = np.mod(ids * 0.61803398875 + 0.13, 1.0)
    return _hsv(h, 0.55, 0.92)


def _hsv(h, s, v):
    h = np.asarray(h) * 6.0
    c = v * s
    x = c * (1 - np.abs(np.mod(h, 2) - 1))
    z = np.zeros_like(h)
    k = np.floor(h).astype(int) % 6
    r = np.choose(k, [c + z, x, z, z, x, c + z])
    g = np.choose(k, [x, c + z, c + z, x, z, z])
    b = np.choose(k, [z, z, x, c + z, c + z, x])
    m = v - c
    return np.stack([r + m, g + m, b + m], axis=-1).astype(np.float32)


def colorize(arr, kind, lo=None, hi=None):
    """RGB float array for a 2D field: 'continuous' (lo..hi on RAMP), 'diverging' (symmetric around 0)."""
    a = np.asarray(arr, np.float32)
    if kind == "diverging":
        m = max(float(np.percentile(np.abs(a), 99)), 1e-6) if hi is None else hi
        return ramp(a / (2 * m) + 0.5, DIVERGE)
    if lo is None or hi is None:
        lo, hi = float(np.percentile(a, 1)), float(np.percentile(a, 99))
    return ramp((a - lo) / max(hi - lo, 1e-6))


# ------------------------------------------------------------------------------------------- thumbnails
def _thumb_pixels(arr, kind):
    """THUMB x THUMB RGBA (rows bottom-up, like Blender images and the Field)."""
    ny, nx = arr.shape
    yi = np.linspace(0, ny - 1, THUMB).round().astype(int)
    xi = np.linspace(0, nx - 1, THUMB).round().astype(int)
    small = arr[yi][:, xi]
    if kind == "mask":
        rgb = np.repeat(np.clip(small, 0, 1)[..., None], 3, axis=2)
    else:
        rgb = colorize(small, kind)
    rgba = np.ones((THUMB, THUMB, 4), np.float32)
    rgba[..., :3] = rgb
    return rgba


def _thumb_name(token, index, what):
    return f".RB {token} L{index} {what}"  # leading dot: hidden from image lists


def thumb_image(obj, index, what):
    token = _token(obj)
    return bpy.data.images.get(_thumb_name(token, index, what)) if token else None


def _thumbnails(token, rec):
    for index, snap in rec["layers"].items():
        for what, arr, kind in (("output", snap["delta"], "diverging"), ("result", snap["after"], "continuous"),
                                ("mask", snap["mask"], "mask")):
            if arr is None:
                continue
            name = _thumb_name(token, index, what)
            img = bpy.data.images.get(name) or bpy.data.images.new(name, THUMB, THUMB, alpha=True)
            px = _thumb_pixels(arr, kind)
            img.pixels.foreach_set(px.ravel())
            img.update()
            prev = img.preview_ensure() if hasattr(img, "preview_ensure") else img.preview
            if prev is not None:
                prev.image_size = (THUMB, THUMB)
                prev.image_pixels_float.foreach_set(px.ravel())
                prev.icon_size = (32, 32)
                small = px[::2, ::2]
                prev.icon_pixels_float.foreach_set(small.ravel())


def restore_thumbnails(objects=None):
    """Rebuild missing thumbnail images from saved snapshots (thumbnail images aren't saved in the file).
    Returns how many objects got thumbnails. Needs write access to bpy.data (not inside a draw callback)."""
    n = 0
    for obj in (bpy.data.objects if objects is None else objects):
        token = _token(obj)
        if token is None or token in _live or obj.get(_PROP) is None:
            continue
        rec = record(obj)
        if not rec or not rec["layers"]:
            continue
        index = next(iter(rec["layers"]))
        if bpy.data.images.get(_thumb_name(token, index, "result")) is not None:
            continue
        try:
            _thumbnails(token, rec)
            n += 1
        except Exception as e:
            print("ResoBuild: thumbnails failed:", e)
    return n


def _redraw_all():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()


def _thumb_timer():
    _state["thumb_timer"] = False
    if restore_thumbnails():
        _redraw_all()
    return None


# Live thumbnails: the layers changed but the terrain wasn't generated. The record (and so the overlay, which colours
# the terrain as it is) stays that of the last generate; only the thumbnail images change.
def refresh_live(obj):
    """Make obj's thumbnails match its current layer settings without touching the terrain. Returns True when they
    changed."""
    import uuid

    from . import stack
    if obj.type != "MESH" or not len(obj.data.vertices):
        return False
    s = obj.reso_stack
    token, rec = _token(obj), record(obj)
    bounds = stack._bounds(obj)
    params = stack._params_hash(obj, bounds)
    shown = _live.get(token) or (rec.get("params") if rec else None)
    if shown == params:  # a record saved before settings hashes existed has "", so it always refreshes once
        return False
    if token is None or any(o is not obj and o.get(_TOKEN) == token for o in bpy.data.objects):
        token = uuid.uuid4().hex[:12]  # a duplicate shares its original's thumbnails until either one changes
        obj[_TOKEN] = token
        if rec is not None:
            _records[token] = rec
    if rec is not None and rec.get("params") == params:  # back to what was generated
        layers = rec["layers"]
        _live.pop(token, None)
    else:
        snapshots = []
        cell = max(s.cell, max(bounds[2:]) / LIVE_CELLS)
        stack.evaluate(obj, record=snapshots, cell=cell, allow_tiles=False)
        layers = _layer_dict(snapshots)
        _live[token] = params
    _thumbnails(token, {"layers": layers})
    keep = {_thumb_name(token, i, what) for i, snap in layers.items()
            for what, key in (("output", "delta"), ("result", "after"), ("mask", "mask")) if snap[key] is not None}
    for img in [i for i in bpy.data.images if i.name.startswith(f".RB {token} ") and i.name not in keep]:
        bpy.data.images.remove(img)  # disabled or removed layers, masks turned off
    return True


def schedule_live(obj):
    """Refresh obj's thumbnails soon, from a timer (property updates can't safely edit bpy.data)."""
    if bpy.app.background:
        return  # no event loop: scripts call refresh_live themselves
    _pending.add(obj.name)
    if not _state["live_timer"]:
        _state["live_timer"] = True
        # not restarted by further edits, so thumbnails follow a slider drag; slow stacks refresh less often
        bpy.app.timers.register(_live_tick, first_interval=min(1.0, max(0.05, 2 * _state["live_cost"])))


def _live_tick():
    import time
    _state["live_timer"] = False
    names = list(_pending)
    _pending.clear()
    t0, changed = time.perf_counter(), False
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        try:
            changed |= refresh_live(obj)
        except Exception as e:  # never let a thumbnail break editing
            print("ResoBuild: live thumbnails failed:", e)
    if changed:
        _state["live_cost"] = time.perf_counter() - t0
        _redraw_all()
    return None


@bpy.app.handlers.persistent
def _on_undo(*_args):
    """Undo and redo change layer settings without calling their update functions."""
    obj = getattr(bpy.context, "active_object", None)
    if obj is not None and obj.reso_stack.layers:
        schedule_live(obj)


@bpy.app.handlers.persistent
def _on_load(*_args):
    _records.clear()
    _live.clear()
    _pending.clear()
    mark_dirty()
    try:
        restore_thumbnails()
    except Exception as e:
        print("ResoBuild: thumbnails failed:", e)
    for obj in bpy.data.objects:  # layers edited but not generated before saving
        if obj.get(_PROP) is not None:
            schedule_live(obj)


def icon_id(obj, index, what):
    img = thumb_image(obj, index, what)
    if img is None:
        # saved snapshots but no images yet (e.g. appended object): build them outside the draw callback
        if obj.get(_PROP) is not None and _token(obj) not in _live and not _state["thumb_timer"] and not bpy.app.background:
            _state["thumb_timer"] = True
            bpy.app.timers.register(_thumb_timer, first_interval=0.0)
        return 0
    if img.preview is None:
        return 0
    return img.preview.icon_id


# ------------------------------------------------------------------------------------------- channel values
def _chunk_size(obj):
    """Chunk size as sync reads it (add-on property, else a plain custom property); 0 = not chunked."""
    if "reso_chunk" in type(obj).bl_rna.properties:
        v = obj.reso_chunk
    else:
        v = obj.get("reso_chunk", 0.0)
    try:
        return max(0.0, float(v or 0.0))
    except (TypeError, ValueError):
        return 0.0


def channel_values(obj, depsgraph, channel, layer_index=None):
    """Per-corner data for the overlay: world-space triangle corners (n*3, 3), values (n*3,), face normals
    (n*3, 3) and the value kind. Pure numpy; works headless."""
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        tv = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        P = co[tv].reshape(-1, 3, 3)
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        kind = KIND[channel]
        if channel == "HEIGHT":
            val = P[:, :, 2]
        elif channel == "SLOPE":
            val = np.repeat(np.degrees(np.arccos(np.clip(n[:, 2], -1, 1)))[:, None], 3, axis=1)
        elif channel in ATTR:
            a = me.attributes.get(ATTR[channel])
            if a is None or a.domain != "POINT":
                val = np.zeros((nt, 3), np.float32)
            else:
                v = np.empty(len(a.data), np.float32)
                a.data.foreach_get("value", v)
                val = v[tv].reshape(-1, 3)
        elif channel.startswith("LAYER_"):
            rec = record(obj)
            snap = rec["layers"].get(layer_index) if rec else None
            key = {"LAYER_DELTA": "delta", "LAYER_MASK": "mask", "LAYER_AFTER": "after"}[channel]
            arr = snap.get(key) if snap else None
            if arr is None:
                val = np.zeros((nt, 3), np.float32)
            else:
                val = sample(rec, arr, P[:, :, 0].ravel(), P[:, :, 1].ravel()).reshape(-1, 3)
        elif channel == "SURFACE":
            mi = np.empty(nt, np.int32)
            me.loop_triangles.foreach_get("material_index", mi)
            val = np.repeat(mi[:, None], 3, axis=1).astype(np.float32)
        elif channel == "CHUNKS":
            size = _chunk_size(obj)
            if size <= 0:  # sync sends an unchunked object as one mesh: one chunk
                val = np.zeros((nt, 3), np.float32)
            else:
                c = P.mean(axis=1)  # Resonite ground plane is (-x, -y) of Blender object space
                i = np.floor(-c[:, 0] / size).astype(np.int64)
                j = np.floor(-c[:, 1] / size).astype(np.int64)
                val = np.repeat(((i * 7919 + j * 104729) % 9973)[:, None], 3, axis=1).astype(np.float32)
        else:
            raise ValueError(channel)
        mw = np.array(obj.matrix_world, np.float32)
        world = P.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        nw = n @ np.linalg.inv(mw[:3, :3]).astype(np.float32)  # normals: inverse transpose (row vectors)
        nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-12)
        return (world.astype(np.float32), np.asarray(val, np.float32).reshape(-1),
                np.repeat(nw, 3, axis=0).astype(np.float32), kind)
    finally:
        ev.to_mesh_clear()


def value_range(values, kind, settings=None):
    if settings is not None and not settings.auto_range and kind != "categorical":
        return settings.range_min, settings.range_max
    if kind == "diverging":
        m = max(float(np.percentile(np.abs(values), 99)), 1e-6)
        return -m, m
    if kind == "categorical":
        return 0.0, 1.0
    lo, hi = float(np.percentile(values, 1)), float(np.percentile(values, 99))
    return lo, max(hi, lo + 1e-6)


# ------------------------------------------------------------------------------------------- settings
def _redraw(self, context):
    mark_dirty()
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


class VizSettings(bpy.types.PropertyGroup):
    enabled: BoolProperty(name="Overlay", default=False, update=_redraw,
                          description="Colour the terrain by a channel in the 3D view (never synced)")
    channel: EnumProperty(name="Channel", items=[c[:3] for c in CHANNELS], default="HEIGHT", update=_redraw)
    opacity: FloatProperty(name="Opacity", default=0.75, min=0.0, max=1.0, subtype="FACTOR", update=_redraw)
    contours: BoolProperty(name="Contours", default=True, update=_redraw)
    interval: FloatProperty(name="Interval", default=2.0, min=0.001, update=_redraw,
                            description="Value step between contour lines (metres for height)")
    auto_range: BoolProperty(name="Auto Range", default=True, update=_redraw)
    range_min: FloatProperty(name="Min", default=0.0, update=_redraw)
    range_max: FloatProperty(name="Max", default=1.0, update=_redraw)
    target: PointerProperty(name="Terrain", type=bpy.types.Object, update=_redraw,
                            description="Terrain to colour (empty: the active object)")


def mark_dirty():
    _state["dirty"] = True


def note_updates(depsgraph):
    """Rebuild the overlay when the drawn terrain changes."""
    if _state["key"] is None:
        return
    name = _state["key"][0]
    for u in depsgraph.updates:
        if isinstance(u.id, bpy.types.Object) and u.id.original.name == name:
            mark_dirty()
            return


# ------------------------------------------------------------------------------------------- drawing
VERT = """
void main() {
  v_val = val;
  // lift off the surface by a distance-proportional amount: depth precision falls with distance squared,
  // so a fixed offset z-fights far away (near clip 1 cm -> ~10 cm precision at 150 m)
  float lift = max(offset, 0.0015 * distance(pos, camPos));
  gl_Position = viewProjectionMatrix * vec4(pos + nrm * lift, 1.0);
}
"""
FRAG = """
vec3 ramp6(float t) {
  vec3 c[6] = vec3[6](vec3(0.05,0.10,0.35), vec3(0.10,0.45,0.75), vec3(0.20,0.65,0.35),
                      vec3(0.85,0.80,0.30), vec3(0.65,0.35,0.20), vec3(0.97,0.97,0.97));
  t = clamp(t, 0.0, 1.0) * 5.0;
  int i = int(min(floor(t), 4.0));
  return mix(c[i], c[i + 1], t - float(i));
}
vec3 diverge(float t) {
  vec3 a = vec3(0.15,0.30,0.85), w = vec3(0.97), b = vec3(0.85,0.20,0.15);
  t = clamp(t, 0.0, 1.0);
  return t < 0.5 ? mix(a, w, t * 2.0) : mix(w, b, t * 2.0 - 1.0);
}
vec3 hsv(float h, float s, float v) {
  vec3 k = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
  return v * mix(vec3(1.0), k, s);
}
void main() {
  vec3 col;
  float t = (v_val - lo) / max(hi - lo, 1e-6);
  if (mode == 2) { col = hsv(fract(floor(v_val + 0.5) * 0.61803398875 + 0.13), 0.55, 0.92); }
  else if (mode == 1) { col = diverge(t); }
  else { col = ramp6(t); }
  float a = opacity;
  if (contours > 0.5 && mode != 2) {
    float x = v_val / interval;
    float d = abs(fract(x - 0.5) - 0.5) / max(fwidth(x), 1e-6);
    float line = 1.0 - clamp(d - 0.5, 0.0, 1.0);
    col = mix(col, vec3(0.05), line * 0.85);
    a = max(a, line * 0.9);
  }
  if (mode == 2) {  // outline categories: darken where the id changes inside a pixel
    float e = clamp(fwidth(v_val) * 4.0, 0.0, 1.0);
    col = mix(col, vec3(0.05), e);
  }
  FragColor = vec4(col, a);
}
"""


def _shader():
    if _state["shader"] is None:
        import gpu
        iface = gpu.types.GPUStageInterfaceInfo("rb_viz_iface")
        iface.smooth("FLOAT", "v_val")
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "FLOAT", "val")
        info.vertex_in(2, "VEC3", "nrm")
        info.vertex_out(iface)
        info.push_constant("MAT4", "viewProjectionMatrix")
        info.push_constant("VEC3", "camPos")
        for name in ("lo", "hi", "opacity", "contours", "interval", "offset"):
            info.push_constant("FLOAT", name)
        info.push_constant("INT", "mode")
        info.fragment_out(0, "VEC4", "FragColor")
        info.vertex_source(VERT)
        info.fragment_source(FRAG)
        _state["shader"] = gpu.shader.create_from_info(info)
    return _state["shader"]


def _target(context):
    v = context.scene.reso_viz
    obj = v.target or context.active_object
    if obj is None or obj.type != "MESH":
        return None
    return obj


def _ensure_batch(context):
    v = context.scene.reso_viz
    obj = _target(context)
    if obj is None:
        return None
    layer = obj.reso_stack.active if hasattr(obj, "reso_stack") else None
    key = (obj.name, v.channel, layer, v.auto_range, v.range_min, v.range_max)
    if _state["batch"] is not None and not _state["dirty"] and _state["key"] == key:
        return _state["batch"]
    from gpu_extras.batch import batch_for_shader
    pos, val, nrm, kind = channel_values(obj, context.evaluated_depsgraph_get(), v.channel, layer)
    _state["range"] = value_range(val, kind, v)
    _state["kind"] = kind
    _state["batch"] = batch_for_shader(_shader(), "TRIS", {"pos": pos, "val": val, "nrm": nrm})
    _state["key"], _state["dirty"] = key, False
    return _state["batch"]


def _draw_view():
    import gpu
    context = bpy.context
    v = getattr(context.scene, "reso_viz", None)
    if v is None or not v.enabled:
        return
    batch = _ensure_batch(context)
    if batch is None:
        return
    sh = _shader()
    lo, hi = _state["range"]
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    sh.bind()
    sh.uniform_float("viewProjectionMatrix", context.region_data.perspective_matrix)
    sh.uniform_float("camPos", context.region_data.view_matrix.inverted().translation)
    sh.uniform_float("lo", lo)
    sh.uniform_float("hi", hi)
    sh.uniform_float("opacity", v.opacity)
    sh.uniform_float("contours", 1.0 if v.contours else 0.0)
    sh.uniform_float("interval", v.interval)
    sh.uniform_float("offset", 0.02)
    sh.uniform_int("mode", {"continuous": 0, "diverging": 1, "categorical": 2}[_state["kind"]])
    batch.draw(sh)
    gpu.state.depth_mask_set(True)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def _draw_legend():
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    context = bpy.context
    v = getattr(context.scene, "reso_viz", None)
    if v is None or not v.enabled or _state["batch"] is None:
        return
    label = next(c[1] for c in CHANNELS if c[0] == v.channel)
    lo, hi = _state["range"]
    x0, y0, w, h = 20, 30, 220, 12
    kind = _state["kind"]
    if kind != "categorical":
        n = 32
        ts = np.linspace(0, 1, n + 1)
        cols = ramp(ts, DIVERGE if kind == "diverging" else RAMP)
        verts, colors, idx = [], [], []
        for k, t in enumerate(ts):
            x = x0 + t * w
            verts += [(x, y0), (x, y0 + h)]
            c = tuple(cols[k]) + (1.0,)
            colors += [c, c]
            if k:
                b = 2 * k
                idx += [(b - 2, b - 1, b), (b - 1, b + 1, b)]
        sh = gpu.shader.from_builtin("SMOOTH_COLOR")
        batch = batch_for_shader(sh, "TRIS", {"pos": verts, "color": colors}, indices=idx)
        gpu.state.blend_set("ALPHA")
        sh.bind()
        batch.draw(sh)
        gpu.state.blend_set("NONE")
        text = f"{label}: {lo:.3g} .. {hi:.3g}" + (f"   contours every {v.interval:g}" if v.contours else "")
    else:
        text = f"{label} (one colour per {'surface layer' if v.channel == 'SURFACE' else 'chunk'})"
    blf.size(0, 13)
    blf.color(0, 1, 1, 1, 0.95)
    blf.position(0, x0, y0 + h + 8, 0)
    blf.draw(0, text)


def register_draw():
    if _state["handlers"] is None:
        _state["handlers"] = (
            bpy.types.SpaceView3D.draw_handler_add(_draw_view, (), "WINDOW", "POST_VIEW"),
            bpy.types.SpaceView3D.draw_handler_add(_draw_legend, (), "WINDOW", "POST_PIXEL"),
        )


def unregister_draw():
    if _state["handlers"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_state["handlers"][0], "WINDOW")
        bpy.types.SpaceView3D.draw_handler_remove(_state["handlers"][1], "WINDOW")
        _state["handlers"] = None
    _state["batch"] = _state["shader"] = _state["key"] = None


# ------------------------------------------------------------------------------------------- UI
def draw_panel(layout, context):
    v = context.scene.reso_viz
    box = layout.box()
    row = box.row(align=True)
    row.prop(v, "enabled", text="Terrain Overlay", icon="SHADING_TEXTURE", toggle=True)
    if not v.enabled:
        return
    col = box.column(align=True)
    col.prop(v, "channel", text="")
    col.prop(v, "target")
    r = col.row(align=True)
    r.prop(v, "opacity")
    r = col.row(align=True)
    r.prop(v, "contours")
    sub = r.row(align=True)
    sub.active = v.contours
    sub.prop(v, "interval")
    r = col.row(align=True)
    r.prop(v, "auto_range")
    if not v.auto_range:
        r.prop(v, "range_min")
        r.prop(v, "range_max")
    if v.channel.startswith("LAYER_"):
        col.label(text="Uses the layer selected in Terrain layers", icon="INFO")


def draw_layer_thumbs(layout, obj, index):
    """Thumbnails for one terrain layer: its output, its mask (if any) and the terrain after it."""
    icons = [(icon_id(obj, index, what), label)
             for what, label in (("output", "Output"), ("mask", "Mask"), ("result", "Result"))]
    if not any(icon for icon, _ in icons):
        layout.label(text="Generate to see this layer's previews", icon="INFO")
        return
    row = layout.row()
    for icon, label in icons:
        if not icon:
            continue
        col = row.column(align=True)
        col.template_icon(icon_value=icon, scale=4.0)
        col.label(text=label)


classes = (VizSettings,)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.reso_viz = PointerProperty(type=VizSettings)
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _on_undo not in handlers:
            handlers.append(_on_undo)
    if not bpy.app.background:
        register_draw()


def unregister():
    unregister_draw()
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _on_undo in handlers:
            handlers.remove(_on_undo)
    for timer, flag in ((_live_tick, "live_timer"), (_thumb_timer, "thumb_timer")):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
        _state[flag] = False
    del bpy.types.Scene.reso_viz
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
