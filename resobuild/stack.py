"""Terrain layer stack: an ordered list of height layers evaluated by the heightfield engine.

Each terrain object can carry a stack (``obj.reso_stack``). Generating runs the layers top to bottom on a
`heightfield.Field` covering the object's footprint (in object space, so moving the object doesn't change the
terrain), then writes the results onto the base grid as point attributes:

  rb_height   metres, added on top of the base grid by the terrain modifier (your sculpting stays)
  rb_flow     0..1, where water gathers and runs (log-scaled contributing area)
  rb_deposit  0..1, where erosion laid down sediment
  rb_wet      0..1, topographic wetness (valley floors, basins)
  rb_curv     curvature in 1/m (positive in hollows)

Surface layers and scatter rules can use those masks. Big terrains are generated in tiles with overlap aprons
(`heightfield.run_tiled`), so there is no size limit beyond memory and time.
"""
from __future__ import annotations

import hashlib
import json
import math

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)

from . import heightfield as hf
from . import terrain as terrain_mod

TYPES = [
    ("FBM", "Noise (fBm)", "Rolling noise hills"),
    ("RIDGED", "Ridged", "Sharp mountain ridges"),
    ("BILLOW", "Billow", "Puffy, rounded hills"),
    ("WORLEY", "Cells", "Worley cell noise: craters, scales, dunes"),
    ("ISLAND", "Island Falloff", "Radial falloff that sinks the edges"),
    ("IMAGE", "Heightmap Image", "Height from a greyscale image"),
    ("CONSTANT", "Offset", "Raise or lower everything"),
    ("TERRACE", "Terrace", "Flat benches with steep risers"),
    ("SMOOTH", "Smooth", "Blur the heights"),
    ("CLAMP", "Clamp", "Cut off heights below/above a level"),
    ("HYDRAULIC", "Hydraulic Erosion", "Rain carves channels and deposits sediment"),
    ("THERMAL", "Thermal Erosion", "Slopes collapse to the talus angle"),
    ("PATH", "Path / River", "Flatten or carve along a curve object"),
    ("RIDGE", "Ridge", "Raise a ridge along a curve object"),
]
NOISES = {"FBM", "RIDGED", "BILLOW", "WORLEY"}
GENERATORS = {"FBM", "RIDGED", "BILLOW", "WORLEY", "ISLAND", "IMAGE", "CONSTANT"}
BLENDS = [("ADD", "Add", ""), ("MAX", "Max", ""), ("MIN", "Min", ""), ("MULTIPLY", "Multiply", ""),
          ("REPLACE", "Replace", "Lerp to this layer by opacity and mask")]
MASKS = [("NONE", "None", ""), ("HEIGHT", "Height", "Only between two heights"),
         ("SLOPE", "Slope", "Only between two slope angles (degrees)"), ("NOISE", "Noise", "Patchy noise mask")]


def _layers_changed(obj):
    """Generate (Auto Generate on) and keep the layer thumbnails in step with the settings either way."""
    if obj.reso_stack.auto:
        generate(obj)
    from . import viz
    viz.schedule_live(obj)


def _changed(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object):
        _layers_changed(obj)


class HeightLayer(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="Layer", update=_changed)
    kind: EnumProperty(name="Type", items=TYPES, default="FBM", update=_changed)
    enabled: BoolProperty(name="Enabled", default=True, update=_changed)
    # generators
    blend: EnumProperty(name="Blend", items=BLENDS, default="ADD", update=_changed)
    opacity: FloatProperty(name="Opacity", default=1.0, min=0.0, max=1.0, update=_changed)
    height: FloatProperty(name="Height", default=10.0, unit="LENGTH", update=_changed,
                          description="Metres of relief (noise spans roughly -height..+height)")
    scale: FloatProperty(name="Scale", default=100.0, min=0.1, unit="LENGTH", update=_changed,
                         description="Feature size in metres")
    octaves: IntProperty(name="Detail", default=6, min=1, max=12, update=_changed)
    seed: IntProperty(name="Seed", default=0, update=_changed)
    offset_x: FloatProperty(name="Offset X", default=0.0, unit="LENGTH", update=_changed,
                            description="Slide the noise (and this layer's noise mask) along X, in metres")
    offset_y: FloatProperty(name="Y", default=0.0, unit="LENGTH", update=_changed,
                            description="Slide the noise (and this layer's noise mask) along Y, in metres")
    warp: FloatProperty(name="Warp", default=0.0, min=0.0, unit="LENGTH", update=_changed,
                        description="Domain warp amount in metres (twists the shapes)")
    image: PointerProperty(name="Image", type=bpy.types.Image, update=_changed)
    radius: FloatProperty(name="Radius", default=0.45, min=0.01, max=2.0, update=_changed,
                          description="Island radius as a fraction of the terrain size")
    # operators
    step: FloatProperty(name="Step", default=4.0, min=0.01, unit="LENGTH", update=_changed)
    sharpness: FloatProperty(name="Sharpness", default=4.0, min=1.0, max=20.0, update=_changed)
    strata: FloatProperty(name="Strata", default=0.3, min=0.0, max=2.0, update=_changed,
                          description="Wobble of the terrace levels")
    radius_m: FloatProperty(name="Radius", default=2.0, min=0.0, unit="LENGTH", update=_changed)
    low: FloatProperty(name="Low", default=-1000.0, unit="LENGTH", update=_changed)
    high: FloatProperty(name="High", default=1000.0, unit="LENGTH", update=_changed)
    iterations: IntProperty(name="Iterations", default=40, min=1, max=5000, update=_changed)
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=5.0, update=_changed,
                            description="Hydraulic: erodibility multiplier; thermal: fraction moved per step")
    deposition: FloatProperty(name="Deposition", default=0.2, min=0.0, max=1.0, update=_changed)
    reach: FloatProperty(name="River Reach", default=100.0, min=5.0, unit="LENGTH", update=_changed,
                         description="How far water accumulates (longer = bigger rivers; 1 / evaporation)")
    talus: FloatProperty(name="Talus Angle", default=38.0, min=1.0, max=89.0, update=_changed)
    curve: PointerProperty(name="Curve", type=bpy.types.Object, update=_changed,
                           poll=lambda self, o: o.type == "CURVE")
    width: FloatProperty(name="Width", default=4.0, min=0.0, unit="LENGTH", update=_changed)
    falloff: FloatProperty(name="Falloff", default=4.0, min=0.0, unit="LENGTH", update=_changed)
    depth: FloatProperty(name="Depth", default=0.0, unit="LENGTH", update=_changed)
    carve_only: BoolProperty(name="Carve Only", default=False, update=_changed,
                             description="Only lower the terrain (a channel), never build an embankment")
    # mask
    mask: EnumProperty(name="Mask", items=MASKS, default="NONE", update=_changed)
    mask_lo: FloatProperty(name="From", default=0.0, update=_changed)
    mask_hi: FloatProperty(name="To", default=10.0, update=_changed)
    mask_scale: FloatProperty(name="Mask Scale", default=60.0, min=0.1, update=_changed)


def _preview_changed(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object):
        generate(obj)


def _active_changed(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and self.preview_upto:
        generate(obj)
    if isinstance(obj, bpy.types.Object):
        from . import viz
        viz.mark_dirty()


class StackSettings(bpy.types.PropertyGroup):
    layers: CollectionProperty(type=HeightLayer)
    active: IntProperty(default=0, update=_active_changed)
    cell: FloatProperty(name="Resolution", default=0.5, min=0.05, max=16.0, unit="LENGTH", update=_changed,
                        description="Simulation metres per cell (finer = more detail, slower)")
    seed: IntProperty(name="World Seed", default=0, update=_changed, description="Added to every layer's seed")
    auto: BoolProperty(name="Auto Generate", default=False,
                       description="Regenerate whenever a layer changes")
    tile_size: FloatProperty(name="Tile Size", default=256.0, min=16.0, unit="LENGTH", update=_changed,
                             description="Terrains bigger than this are generated in tiles")
    apron: FloatProperty(name="Tile Overlap", default=64.0, min=4.0, unit="LENGTH", update=_changed,
                         description="Overlap between tiles; wider matches erosion across tiles better")
    preview_upto: BoolProperty(name="Preview Up To Layer", default=False, update=_preview_changed,
                               description="Generate only down to the selected layer, to see how the terrain builds up "
                                           "(turn off before syncing the final terrain)")
    last_hash: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    last_time: FloatProperty(options={"HIDDEN", "SKIP_SAVE"})


# ------------------------------------------------------------------------------------------- evaluation
def _curve_points(curve_obj, terrain_obj, samples_per_segment=8):
    """Polyline (n, 3) in the terrain's object space from a curve object (evaluated, so bevel etc. ignored)."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = curve_obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        m = terrain_obj.matrix_world.inverted() @ curve_obj.matrix_world
        pts = [m @ v.co for v in me.vertices]
        # order along edges (curves convert to a chain)
        if len(me.edges) and len(pts) > 2:
            adj = {i: [] for i in range(len(pts))}
            for e in me.edges:
                a, b = e.vertices
                adj[a].append(b)
                adj[b].append(a)
            start = next((i for i, n in adj.items() if len(n) == 1), 0)
            order, prev, cur = [start], None, start
            while True:
                nxt = [n for n in adj[cur] if n != prev]
                if not nxt or nxt[0] in order:
                    break
                prev, cur = cur, nxt[0]
                order.append(cur)
            pts = [pts[i] for i in order]
        return np.array([[p.x, p.y, p.z] for p in pts], np.float64)
    finally:
        ev.to_mesh_clear()


def _noise_xy(field, ly):
    """Coordinates to sample the layer's noise at: the pattern moves by +offset."""
    if not ly.offset_x and not ly.offset_y:
        return field
    x, y = field.xy
    return x - ly.offset_x, y - ly.offset_y


def _layer_mask(field, ly):
    if ly.mask == "HEIGHT":
        return hf.band(field.h, ly.mask_lo, ly.mask_hi)
    if ly.mask == "SLOPE":
        return hf.band(hf.slope(field), ly.mask_lo, ly.mask_hi)
    if ly.mask == "NOISE":
        return hf.band(hf.mask_noise(_noise_xy(field, ly), ly.mask_scale, seed=ly.seed + 991),
                       0.5 - 0.1, 0.5 + 0.1)
    return None


def _apply(field, ly, world_seed, terrain_obj, bounds):
    seed = ly.seed + world_seed
    k = ly.kind
    if k in GENERATORS:
        xy = _noise_xy(field, ly) if k in NOISES else field
        if ly.warp > 0 and k in NOISES:
            xy = hf.domain_warp(xy, amount=ly.warp, scale=ly.scale, octaves=4, seed=seed + 101)
        if k == "FBM":
            v = hf.fbm(xy, ly.scale, ly.octaves, seed=seed) * ly.height
        elif k == "RIDGED":
            v = hf.ridged(xy, ly.scale, ly.octaves, seed=seed) * ly.height
        elif k == "BILLOW":
            v = hf.billow(xy, ly.scale, ly.octaves, seed=seed) * ly.height
        elif k == "WORLEY":
            v = hf.worley(xy, ly.scale, seed=seed) * ly.height
        elif k == "ISLAND":
            x0, y0, sx, sy = bounds
            centre = (x0 + sx / 2, y0 + sy / 2)
            v = hf.radial_gradient(field, centre, radius=ly.radius * max(sx, sy)) * ly.height
        elif k == "IMAGE":
            if ly.image is None:
                return
            w, h = ly.image.size
            px = np.empty(w * h * 4, np.float32)
            ly.image.pixels.foreach_get(px)
            grey = px.reshape(h, w, 4)[..., :3].mean(axis=2)  # rows bottom-up = low y first, like Field
            x0, y0, sx, sy = bounds
            v = hf.from_array(field, grey, origin=(x0, y0), size=(sx, sy)) * ly.height
        else:  # CONSTANT
            v = np.full(field.shape, ly.height, np.float32)
        mode = {"ADD": "add", "MAX": "max", "MIN": "min", "MULTIPLY": "multiply", "REPLACE": "lerp"}[ly.blend]
        if k == "ISLAND" and ly.blend == "ADD":
            v = v - ly.height  # 0 in the middle, -height at the rim: sinks the edges
        field.h = hf.blend(field.h, v, mode, mask=_layer_mask(field, ly), opacity=ly.opacity)
        return
    mask = _layer_mask(field, ly)
    before = field.h.copy() if (mask is not None or ly.opacity < 1) else None
    if k == "TERRACE":
        strata = hf.fbm(field, max(ly.step * 20, 20.0), 3, seed=seed + 7) * ly.strata if ly.strata else None
        field.h = hf.terrace(field.h, ly.step, strata, ly.sharpness)
    elif k == "SMOOTH":
        field.h = hf.smooth(field.h, ly.radius_m, field.cell)
    elif k == "CLAMP":
        field.h = hf.clamp(field.h, ly.low, ly.high)
    elif k == "HYDRAULIC":
        hf.hydraulic_erosion(field, iterations=ly.iterations, erodibility=0.002 * ly.strength,
                             deposition=ly.deposition, evaporation=1.0 / max(ly.reach, 1.0))
    elif k == "THERMAL":
        hf.thermal_erosion(field, talus_deg=ly.talus, iterations=ly.iterations, strength=min(1.0, ly.strength * 0.5))
    elif k in ("PATH", "RIDGE"):
        if ly.curve is None:
            return
        pts = _curve_points(ly.curve, terrain_obj)
        if len(pts) < 2:
            return
        if k == "PATH":
            hf.carve_path(field, pts[:, :2], ly.width, ly.falloff, ly.depth, "carve" if ly.carve_only else "flatten")
        else:
            hf.raise_ridge(field, pts[:, :2], ly.width, ly.falloff, ly.height)
    if before is not None:
        w = np.float32(ly.opacity) if mask is None else mask * np.float32(ly.opacity)
        field.h = (before + (field.h - before) * w).astype(np.float32)


def _bounds(obj):
    """(x0, y0, sx, sy) of the base grid in object space."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lo, hi = co[:, :2].min(axis=0), co[:, :2].max(axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])


def _params_hash(obj, bounds):
    s = obj.reso_stack
    rows = []
    for ly in s.layers:
        d = {p.identifier: getattr(ly, p.identifier) for p in ly.bl_rna.properties if p.identifier != "rna_type"}
        for key in ("image", "curve"):
            o = d.get(key)
            d[key] = None if o is None else (o.name, _curve_points(o, obj).round(3).tolist() if key == "curve"
                                            else (o.name, tuple(o.size)))
        rows.append(d)
    upto = s.active if s.preview_upto else None
    return hashlib.sha256(json.dumps([rows, s.cell, s.seed, s.tile_size, s.apron, bounds, upto],
                                     default=str, sort_keys=True).encode()).hexdigest()[:16]


def run_layers(s):
    """(index, layer) pairs to run: the enabled ones, stopping at the selected layer when previewing."""
    out = []
    for i, ly in enumerate(s.layers):
        if ly.enabled:
            out.append((i, ly))
        if s.preview_upto and i == s.active:
            break
    return out


def evaluate(obj, record=None, cell=None, allow_tiles=True) -> hf.Field:
    """Run the stack and return the Field (with masks) over the object's footprint.

    record: optional list; gets one snapshot per layer run ({index, name, kind, delta, mask, after}) for the
    visualisation tools. Snapshots are only taken untiled (pass allow_tiles=False and a coarser cell for big
    terrains)."""
    s = obj.reso_stack
    bounds = _bounds(obj)
    layers = run_layers(s)
    cell = cell or s.cell

    def build(field):
        for i, ly in layers:
            if record is not None:
                before = field.h.copy()
                mask = _layer_mask(field, ly)
            _apply(field, ly, s.seed, obj, bounds)
            if record is not None:
                record.append({"index": i, "name": ly.name, "kind": ly.kind, "delta": field.h - before,
                               "mask": mask, "after": field.h.copy()})
        return field

    x0, y0, sx, sy = bounds
    if allow_tiles and max(sx, sy) > s.tile_size:
        return hf.run_tiled(build, bounds, s.tile_size, s.apron, cell)
    return build(hf.Field((x0, y0), (sx, sy), cell))


def _write_attr(me, name, values):
    a = me.attributes.get(name)
    if a is not None and (a.domain != "POINT" or a.data_type != "FLOAT"):
        me.attributes.remove(a)
        a = None
    if a is None:
        a = me.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", np.ascontiguousarray(values, np.float32))


def generate(obj, force=False) -> dict:
    """Evaluate the stack and write rb_* attributes onto the base grid. Skips work when nothing changed."""
    import time
    if obj.type != "MESH":
        return {}
    s = obj.reso_stack
    bounds = _bounds(obj)
    h = _params_hash(obj, bounds)
    if not force and h == s.last_hash and obj.data.attributes.get("rb_height") is not None:
        return {"skipped": True}
    t0 = time.perf_counter()
    snapshots = []
    x0, y0, sx, sy = bounds
    tiled = max(sx, sy) > s.tile_size
    field = evaluate(obj, record=None if tiled else snapshots)
    if tiled:  # snapshots for the visualisation from a quick coarse untiled pass
        evaluate(obj, record=snapshots, cell=max(sx, sy) / 256, allow_tiles=False)
    from . import viz
    viz.store(obj, snapshots, (x0, y0, sx, sy), params=h)
    me = obj.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    x, y = co[:, 0], co[:, 1]
    _write_attr(me, "rb_height", field.sample(x, y))
    area = field.masks.get("flow")
    if area is None:
        area = hf.flow(field)
        field.masks["flow"] = area
    # fixed scale (tiles must agree): channels sit around 10^1.5-10^2.5 m2 of contributing area
    flow01 = hf.band(np.log10(np.maximum(area, 1e-6)), 1.2, 2.2)
    _write_attr(me, "rb_flow", _sample_array(field, flow01, x, y))
    dep = field.masks.get("deposit")
    _write_attr(me, "rb_deposit", _sample_array(field, hf.band(dep, 0.1, 1.0), x, y) if dep is not None
                else np.zeros(len(x), np.float32))
    _write_attr(me, "rb_wet", _sample_array(field, hf.wetness(field), x, y))
    _write_attr(me, "rb_curv", _sample_array(field, hf.curvature(field), x, y))
    me.update()
    s.last_hash = h
    s.last_time = time.perf_counter() - t0
    return {"seconds": round(s.last_time, 2), "cells": int(field.h.size)}


def _sample_array(field, arr, x, y):
    tmp = "_rb_tmp"
    field.masks[tmp] = arr
    try:
        return field.sample(x, y, tmp)
    finally:
        del field.masks[tmp]


# ------------------------------------------------------------------------------------------- presets
def _L(kind, name=None, **kw):
    return dict(kind=kind, name=name or dict((t[0], t[1]) for t in TYPES)[kind], **kw)


PRESETS = {
    "ROLLING": ("Rolling Hills", 0.0, None, [
        _L("FBM", "Hills", scale=120, height=10, octaves=5, warp=20),
        _L("FBM", "Bumps", scale=30, height=1.5, octaves=3, seed=5),
        _L("HYDRAULIC", "Erosion", iterations=25, strength=0.6),
        _L("THERMAL", "Settle", iterations=8, talus=35),
    ]),
    "PLATEAUS": ("Terraced Plateaus", 2.0, None, [
        _L("FBM", "Hills", scale=60, height=12, octaves=4, warp=15),
    ]),
    "MOUNTAINS": ("Eroded Mountains", 0.0, 22.0, [
        _L("FBM", "Base", scale=110, height=14, octaves=6, warp=14),
        _L("RIDGED", "Peaks", scale=140, height=30, octaves=5, seed=2, warp=14, mask="NOISE", mask_scale=220),
        _L("HYDRAULIC", "Erosion", iterations=40),
        _L("THERMAL", "Scree", iterations=10, talus=38),
    ]),
    "ISLAND": ("Island", 0.0, 10.0, [
        _L("FBM", "Land", scale=90, height=10, octaves=5, warp=20),
        _L("RIDGED", "Hills", scale=70, height=12, octaves=4, seed=3, mask="NOISE", mask_scale=120),
        _L("CONSTANT", "Lift", height=4),
        _L("ISLAND", "Coast", radius=0.42, height=14),
        _L("HYDRAULIC", "Erosion", iterations=30),
        _L("THERMAL", "Settle", iterations=6, talus=36),
    ]),
    "CANYON": ("Canyon Lands", 0.0, None, [
        _L("BILLOW", "Mesas", scale=90, height=16, octaves=4, warp=25),
        _L("CONSTANT", "Lift", height=20),
        _L("TERRACE", "Strata", step=5, sharpness=6, strata=0.4),
        _L("HYDRAULIC", "Canyons", iterations=50, strength=2.0, reach=150),
        _L("THERMAL", "Scree", iterations=6, talus=45),
    ]),
}


def apply_preset(obj, key):
    name, gn_terrace, snow_line, layers = PRESETS[key]
    s = obj.reso_stack
    auto = s.auto
    s.auto = False
    try:
        s.layers.clear()
        for spec in layers:
            ly = s.layers.add()
            for k2, v in spec.items():
                setattr(ly, k2, v)
        s.active = 0
    finally:
        s.auto = auto
    # snow line for this kind of terrain (None: no snow)
    surf = getattr(obj, "reso_surface", None)
    if surf is not None:
        for sl in surf.layers:
            if sl.name.lower() == "snow":
                sl.enabled = snow_line is not None
                if snow_line is not None:
                    sl.height_min = snow_line
    # the terrain modifier's own noise off (the stack makes the shape); its terraces per preset
    mod = obj.modifiers.get("ResoBuild Terrain")
    if mod and mod.node_group:
        for item in mod.node_group.interface.items_tree:
            if getattr(item, "in_out", "") == "INPUT" and item.name in ("Height", "Terrace Step"):
                mod[item.identifier] = 0.0 if item.name == "Height" else gn_terrace
        obj.update_tag()
    return generate(obj, force=True)


# ------------------------------------------------------------------------------------------- UI
class RESOBUILD_UL_stack(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        from . import viz
        icon = viz.icon_id(data.id_data, index, "result")
        if icon:
            row.label(text=item.name, icon_value=icon)
        else:
            row.label(text=item.name, icon="MOD_DISPLACE" if item.kind in GENERATORS else "MODIFIER")


# ------------------------------------------------------------------------------------------- resize
def grid_cell(obj) -> float:
    """The base grid's spacing: the usual length of the edges along X or Y (a round grid's rim is off the grid), or
    without any the usual gap between neighbouring vertex x positions."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    d = np.sort(np.abs(co.reshape(-1, 3)[ev[:, 0], :2] - co.reshape(-1, 3)[ev[:, 1], :2]), axis=1)
    along = d[(d[:, 0] < 1e-4) & (d[:, 1] > 1e-4), 1]
    if len(along):
        return float(np.round(np.median(along), 6))
    xs = np.unique(np.round(co[0::3], 4))
    gaps = np.diff(xs)
    gaps = gaps[gaps > 1e-4]
    return float(np.median(gaps)) if len(gaps) else 1.0


def _base_heights(me, x, y, cell):
    """The base grid's z (your sculpting) at points x, y; 0 outside the old footprint. Bilinear on a regular
    grid, a ray from above otherwise."""
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    x0, y0 = co[:, 0].min(), co[:, 1].min()
    fi, fj = (co[:, 0] - x0) / cell, (co[:, 1] - y0) / cell
    i, j = np.round(fi).astype(int), np.round(fj).astype(int)
    nx, ny = i.max(), j.max()
    regular = (np.abs(fi - i).max() < 1e-3 and np.abs(fj - j).max() < 1e-3
               and len(co) == (nx + 1) * (ny + 1) and len(np.unique(j * (nx + 1) + i)) == len(co))
    if regular:
        z = np.zeros((ny + 1, nx + 1))
        z[j, i] = co[:, 2]
        gx, gy = (x - x0) / cell, (y - y0) / cell
        inside = (gx >= -1e-6) & (gx <= nx + 1e-6) & (gy >= -1e-6) & (gy <= ny + 1e-6)
        gx, gy = np.clip(gx, 0, nx), np.clip(gy, 0, ny)
        ix, iy = np.minimum(gx.astype(int), max(nx - 1, 0)), np.minimum(gy.astype(int), max(ny - 1, 0))
        tx, ty = gx - ix, gy - iy
        ix1, iy1 = np.minimum(ix + 1, nx), np.minimum(iy + 1, ny)
        h = (z[iy, ix] * (1 - tx) * (1 - ty) + z[iy, ix1] * tx * (1 - ty)
             + z[iy1, ix] * (1 - tx) * ty + z[iy1, ix1] * tx * ty)
        return np.where(inside, h, 0.0)
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([tuple(v) for v in co], [tuple(p.vertices) for p in me.polygons])
    top = co[:, 2].max() + 1.0
    out = np.zeros(len(x))
    mx, my = (co[:, 0].min() + co[:, 0].max()) / 2, (co[:, 1].min() + co[:, 1].max()) / 2
    for k, (px, py) in enumerate(zip(x, y)):
        # a point on a round rim can fall just outside the old outline: retry a little closer to the centre
        dist = max(math.hypot(px - mx, py - my), 1e-9)
        for step in (0.0, 0.01 * cell, 0.3 * cell):
            f = 1.0 - min(step / dist, 1.0)
            hit = bvh.ray_cast(Vector((mx + (px - mx) * f, my + (py - my) * f, top)), Vector((0, 0, -1)))
            if hit[0] is not None:
                out[k] = hit[0].z
                break
    return out


def resize(obj, width: float, depth: float, cell: float | None = None, round_: bool | None = None) -> dict:
    """Rebuild the base grid at width x depth metres around the same centre, keeping your sculpting where the old
    grid was (unstretched; new ground is flat before the layers run). cell: grid spacing, default the current one.
    round_: a disc (True) or a rectangle (False), default the current shape.
    Then regenerates the layers, rebuilds the surface layers and resizes the terrain's water."""
    old = obj.data
    x0, y0, sx, sy = _bounds(obj)
    cx, cy = x0 + sx / 2, y0 + sy / 2
    old_cell = grid_cell(obj)
    cell = cell or old_cell
    if round_ is None:
        round_ = bool(getattr(obj, "reso_round", False))
    pts, faces = terrain_mod.grid_points(width, depth, cell, round_)
    x, y = pts[:, 0] + cx, pts[:, 1] + cy
    z = _base_heights(old, x, y, old_cell)
    me = terrain_mod.quad_mesh(old.name, np.column_stack([x, y, z]), faces)
    for m in old.materials:
        me.materials.append(m)
    obj.data = me
    obj.reso_round = round_
    if old.users == 0:
        bpy.data.meshes.remove(old)
    out = {"width": float(np.ptp(x)), "depth": float(np.ptp(y)), "cell": cell, "faces": len(faces)}
    if obj.reso_stack.layers:
        out["generate"] = generate(obj, force=True)
    if getattr(obj, "reso_surface", None) is not None and obj.reso_surface.layers:
        from . import surface
        surface.rebuild(obj)
    from . import viz, water
    viz.mark_dirty()
    out["water"] = water.resize_water(obj)
    return out


class RESOBUILD_OT_resize_terrain(bpy.types.Operator):
    bl_idname = "resobuild.resize_terrain"
    bl_label = "Resize Terrain"
    bl_description = ("Make the terrain bigger, smaller, round or square around its centre. Your sculpting stays where it is, "
                      "unstretched; then the layers regenerate and the water follows")
    bl_options = {"REGISTER", "UNDO"}
    shape: EnumProperty(name="Shape", items=terrain_mod.SHAPES, default="SQUARE", options={"SKIP_SAVE"})
    width: FloatProperty(name="Width", default=256.0, min=1.0, unit="LENGTH", description="Size along X")
    depth: FloatProperty(name="Depth", default=256.0, min=1.0, unit="LENGTH", description="Size along Y")
    cell: FloatProperty(name="Cell", default=1.0, min=0.05, unit="LENGTH",
                        description="Grid spacing, one quad per cell. Keep it to keep the mesh detail")

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == "MESH" and context.mode == "OBJECT"

    def invoke(self, context, event):
        obj = context.active_object
        _, _, sx, sy = _bounds(obj)
        self.width, self.depth, self.cell = sx, sy, grid_cell(obj)
        self.shape = "ROUND" if obj.reso_round else "SQUARE"
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        col = self.layout.column()
        col.row().prop(self, "shape", expand=True)
        col.prop(self, "width")
        col.prop(self, "depth")
        col.prop(self, "cell")
        faces = round(self.width / self.cell) * round(self.depth / self.cell)
        if self.shape == "ROUND":
            faces = round(faces * math.pi / 4)
        col.label(text=f"{faces:,} faces", icon="ERROR" if faces > 2_000_000 else "INFO")

    def execute(self, context):
        obj = context.active_object
        # called from a script without a shape: keep the terrain's
        round_ = self.shape == "ROUND" if self.properties.is_property_set("shape") else None
        st = resize(obj, self.width, self.depth, self.cell, round_)
        self.report({"INFO"}, f"Terrain is now {st['width']:g} x {st['depth']:g} m ({st['faces']:,} faces)"
                    + (f", {st['water']} water plane(s) resized" if st["water"] else ""))
        return {"FINISHED"}


class RESOBUILD_OT_stack_generate(bpy.types.Operator):
    bl_idname = "resobuild.stack_generate"
    bl_label = "Generate"
    bl_description = "Run the terrain layers and update the terrain"

    def execute(self, context):
        st = generate(context.active_object, force=True)
        self.report({"INFO"}, f"Generated in {st.get('seconds', 0)} s ({st.get('cells', 0)} cells)")
        return {"FINISHED"}


class RESOBUILD_OT_stack_preset(bpy.types.Operator):
    bl_idname = "resobuild.stack_preset"
    bl_label = "Terrain Preset"
    bl_description = "Replace the terrain layers with a preset"
    bl_options = {"REGISTER", "UNDO"}
    preset: EnumProperty(items=[(k, v[0], "") for k, v in PRESETS.items()])

    def execute(self, context):
        apply_preset(context.active_object, self.preset)
        return {"FINISHED"}


class RESOBUILD_OT_stack_add(bpy.types.Operator):
    bl_idname = "resobuild.stack_add"
    bl_label = "Add Terrain Layer"
    bl_options = {"REGISTER", "UNDO"}
    kind: EnumProperty(items=TYPES)

    def execute(self, context):
        obj = context.active_object
        s = obj.reso_stack
        ly = s.layers.add()
        ly.kind = self.kind
        ly.name = dict((t[0], t[1]) for t in TYPES)[self.kind]
        s.layers.move(len(s.layers) - 1, min(s.active + 1, len(s.layers) - 1))
        s.active = min(s.active + 1, len(s.layers) - 1)
        _layers_changed(obj)
        return {"FINISHED"}


class RESOBUILD_OT_stack_remove(bpy.types.Operator):
    bl_idname = "resobuild.stack_remove"
    bl_label = "Remove Terrain Layer"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = context.active_object
        s = obj.reso_stack
        if s.layers:
            s.layers.remove(s.active)
            s.active = max(0, min(s.active, len(s.layers) - 1))
            _layers_changed(obj)
        return {"FINISHED"}


class RESOBUILD_OT_stack_move(bpy.types.Operator):
    bl_idname = "resobuild.stack_move"
    bl_label = "Move Terrain Layer"
    bl_options = {"REGISTER", "UNDO"}
    direction: EnumProperty(items=[("UP", "Up", ""), ("DOWN", "Down", "")])

    def execute(self, context):
        obj = context.active_object
        s = obj.reso_stack
        j = s.active + (-1 if self.direction == "UP" else 1)
        if 0 <= j < len(s.layers):
            s.layers.move(s.active, j)
            s.active = j
            _layers_changed(obj)
        return {"FINISHED"}


FIELDS = {
    "FBM": ("height", "scale", "octaves", "warp", "seed"), "RIDGED": ("height", "scale", "octaves", "warp", "seed"),
    "BILLOW": ("height", "scale", "octaves", "warp", "seed"), "WORLEY": ("height", "scale", "warp", "seed"),
    "ISLAND": ("height", "radius"), "IMAGE": ("image", "height"), "CONSTANT": ("height",),
    "TERRACE": ("step", "sharpness", "strata", "seed"), "SMOOTH": ("radius_m",), "CLAMP": ("low", "high"),
    "HYDRAULIC": ("iterations", "strength", "deposition", "reach"), "THERMAL": ("iterations", "talus", "strength"),
    "PATH": ("curve", "width", "falloff", "depth", "carve_only"), "RIDGE": ("curve", "width", "falloff", "height"),
}


def draw(layout, obj):
    s = obj.reso_stack
    box = layout.box()
    head = box.row(align=True)
    head.label(text="Terrain layers", icon="RNDCURVE")
    head.operator_menu_enum("resobuild.stack_preset", "preset", text="Preset", icon="PRESET")
    row = box.row()
    row.template_list("RESOBUILD_UL_stack", "", s, "layers", s, "active", rows=4)
    col = row.column(align=True)
    col.operator_menu_enum("resobuild.stack_add", "kind", text="", icon="ADD")
    col.operator("resobuild.stack_remove", text="", icon="REMOVE")
    col.operator("resobuild.stack_move", text="", icon="TRIA_UP").direction = "UP"
    col.operator("resobuild.stack_move", text="", icon="TRIA_DOWN").direction = "DOWN"
    r = box.row(align=True)
    r.operator("resobuild.stack_generate", icon="FILE_REFRESH")
    r.prop(s, "auto", toggle=True)
    box.operator("resobuild.resize_terrain", text="Size and Shape...", icon="FULLSCREEN_ENTER")
    r = box.row(align=True)
    r.prop(s, "preview_upto", toggle=True, icon="HIDE_OFF")
    if s.preview_upto:
        from . import ui
        ui.warn(box, "Partial terrain: turn off before syncing")
    if s.last_time:
        box.label(text=f"Last generate: {s.last_time:.2f} s")
    sub = box.column(align=True)
    sub.prop(s, "cell")
    sub.prop(s, "seed")
    tiles = box.box()
    tiles.label(text="Tiling", icon="MESH_GRID")
    tc = tiles.column(align=True)
    tc.prop(s, "tile_size")
    tc.prop(s, "apron")
    if not s.layers or s.active >= len(s.layers):
        return
    ly = s.layers[s.active]
    from . import viz
    viz.draw_layer_thumbs(box, obj, s.active)
    col = box.column()
    col.prop(ly, "name")
    col.prop(ly, "kind")
    if ly.kind in GENERATORS:
        r = col.row(align=True)
        r.prop(ly, "blend")
        r.prop(ly, "opacity")
    else:
        col.prop(ly, "opacity")
    for f_ in FIELDS.get(ly.kind, ()):
        col.prop(ly, f_)
    if ly.kind in NOISES or ly.mask == "NOISE":
        r = col.row(align=True)
        r.prop(ly, "offset_x")
        r.prop(ly, "offset_y")
    col.prop(ly, "mask")
    if ly.mask != "NONE":
        r = col.row(align=True)
        r.prop(ly, "mask_lo")
        r.prop(ly, "mask_hi")
        if ly.mask == "NOISE":
            col.prop(ly, "mask_scale")


classes = (HeightLayer, StackSettings, RESOBUILD_UL_stack, RESOBUILD_OT_stack_generate, RESOBUILD_OT_stack_preset,
           RESOBUILD_OT_stack_add, RESOBUILD_OT_stack_remove, RESOBUILD_OT_stack_move,
           RESOBUILD_OT_resize_terrain)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.reso_stack = PointerProperty(type=StackSettings)


def unregister():
    del bpy.types.Object.reso_stack
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
