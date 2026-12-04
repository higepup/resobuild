"""Water: a flat, chunked, pixel-tiled sea plane at a chosen level over a terrain.

Adding water also moves the terrain's beach (the Sand surface layer, if present) to the water line, so sand
sits just above and below the water. Rivers along carved splines come with the terrain generator.
"""
from __future__ import annotations

import bpy
from mathutils import Vector
import numpy as np

from . import terrain as terrain_mod


def _water_tile(xx, yy, rng):
    wave = ((xx + (yy // 3) * 2) % 8 < 2) & (yy % 3 == 0)
    return np.where(wave, 2, rng.choice([0, 0, 1], size=xx.shape))


def water_material(px: int = 16):
    img = terrain_mod._tile_image(f"water_{px}", px,
                                  [(0.06, 0.20, 0.38), (0.09, 0.27, 0.48), (0.55, 0.75, 0.90)], _water_tile)
    mat = terrain_mod._material("Water", img)
    if mat.node_tree:
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Roughness"].default_value = 0.2
            bsdf.inputs["Alpha"].default_value = 0.8
    if "reso_alpha" in type(mat).bl_rna.properties:
        mat.reso_alpha = True
    else:
        mat["reso_alpha"] = True
    return mat


def add_water(context, terrain, level: float = -3.0, margin: float = 0.0, px: int = 16):
    """A water plane covering the terrain's footprint (plus margin) at `level` metres in terrain space."""
    corners = np.array([list(c) for c in terrain.bound_box])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    size = float(max(hi[0] - lo[0], hi[1] - lo[1]) + 2 * margin)
    cell = max(1.0, float(getattr(terrain, "reso_chunk", 0.0) or 16.0))
    me = terrain_mod.grid_mesh("Water", size, cell)
    # UVs: one tile per metre, from above
    me.uv_layers.new(name="UVMap")
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    me.uv_layers["UVMap"].data.foreach_set("uv", co[lv][:, :2].ravel())
    me.materials.append(water_material(px))
    obj = bpy.data.objects.new("Water", me)
    for c in terrain.users_collection:
        c.objects.link(obj)
    centre = (lo + hi) / 2
    obj.matrix_world = terrain.matrix_world.copy()
    obj.location = terrain.matrix_world @ Vector((centre[0], centre[1], level))
    if hasattr(obj, "reso_chunk"):
        obj.reso_chunk = cell
    else:
        obj["reso_chunk"] = cell
    terrain["reso_water_level"] = float(level)  # scatter (Populate) keeps plants above it
    _set_beach(terrain, level)
    return obj


def _set_beach(terrain, level):
    layers = getattr(terrain, "reso_surface", None)
    if layers is None:
        return
    for ly in layers.layers:
        if ly.name.lower() == "sand":
            ly.use_height = True
            ly.height_min = level - 3.0
            ly.height_max = level + 0.6


class RESOBUILD_OT_add_water(bpy.types.Operator):
    bl_idname = "resobuild.add_water"
    bl_label = "Add Water"
    bl_description = "Flat pixel-water plane over the active terrain; moves its beach to the water line"
    bl_options = {"REGISTER", "UNDO"}
    level: bpy.props.FloatProperty(name="Water Level", default=-3.0, unit="LENGTH")

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "MESH"

    def execute(self, context):
        terrain = context.active_object
        obj = add_water(context, terrain, self.level)
        for o in context.view_layer.objects.selected:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {"FINISHED"}


classes = (RESOBUILD_OT_add_water,)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
