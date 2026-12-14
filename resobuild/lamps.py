"""Blender lamps as Resonite lights.

Each lamp has a mode (`Light.reso_light_mode`):

- BAKED: only in the light bake; nothing is created in Resonite.
- LIVE: a Resonite `Light`. The bake leaves out what the lamp lights directly and keeps its bounce light, so nothing is
  lit twice.
- AVATARS: a Resonite `Light` for avatars and props, next to the full bake. Resonite's lights have no culling mask, so
  the baked surfaces step aside instead: faces this lamp would light a second time get a "baked light only" material
  (black albedo, no specular, just the baked emission). See `lightbake.mark_baked_only`.

Brightness: Blender lamps fall off with 1/d2. Unity's (Resonite's renderer) fall off as 1 / (1 + 25 d2 / range2), and its
intensity is a gamma value (`m_LightsUseLinearIntensity: 0`). The two are matched at avatar distance from the lamp.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Vector

from . import convert

MODES = [("BAKED", "Baked Only", "Only used by Bake Lighting; no light in Resonite"),
         ("LIVE", "Live", "Create this light in Resonite. The bake then only holds its bounce light"),
         ("AVATARS", "Avatars and Props", "Create this light in Resonite for avatars and everything without baked light. "
                                          "Baked surfaces it would light twice ignore all real lights")]
MATCH_AT = 2.0    # metres from the lamp where both falloffs agree
DIMMEST = 0.02    # automatic range: where a white surface gets this much light


def mode(obj) -> str:
    return str(convert.setting(obj.data, "reso_light_mode", "BAKED")) if obj.type == "LIGHT" else "BAKED"


def _power(light) -> float:
    return float(light.energy) * 2.0 ** float(getattr(light, "exposure", 0.0))


def _colour(light) -> tuple:
    """Linear colour, with the temperature newer Blender versions have."""
    col = tuple(light.color)
    if getattr(light, "use_temperature", False):
        col = tuple(a * b for a, b in zip(col, light.temperature_color))
    return col


def live_light(obj) -> dict | None:
    """The Resonite light for a lamp: type, range, angle, intensity, sRGB colour, shadows. None if it has none."""
    if mode(obj) == "BAKED":
        return None
    light = obj.data
    col = _colour(light)
    top = max(max(col), 1e-6)
    strength = float(convert.setting(light, "reso_light_live_strength", 1.0))
    out = {"type": "Point", "range": 10.0, "angle": 0.0,
           "colour": tuple(round(convert._linear_to_srgb(max(c, 0) / top), 6) for c in col),
           "shadows": bool(convert.setting(light, "reso_light_shadows", False))}
    if light.type == "SUN":
        out["type"] = "Directional"
        linear = _power(light) * top / math.pi  # what a white surface facing it shows
    else:
        one_metre = _power(light) * top / (4 * math.pi ** 2)  # the same, 1 m from a point or spot lamp
        if light.type == "SPOT":
            out["type"], out["angle"] = "Spot", math.degrees(light.spot_size)
        elif light.type == "AREA":  # lights one side only; a wide spot comes closest
            out["type"], out["angle"] = "Spot", 150.0
            one_metre *= 4
        reach = float(convert.setting(light, "reso_light_range", 0.0)) or min(max(math.sqrt(one_metre / DIMMEST), 2), 30)
        at = min(MATCH_AT, reach / 3)
        linear = one_metre / at ** 2 * (1 + 25 * at ** 2 / reach ** 2)
        out["range"] = reach
    out["intensity"] = (linear * strength) ** (1 / 2.2)
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in out.items()}


def reaching(lamps, obj) -> list:
    """The lamps whose live light gets to an object's bounding box."""
    corners = np.array([obj.matrix_world @ Vector(c) for c in obj.bound_box])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    out = []
    for lamp in lamps:
        spec, at = live_light(lamp), np.array(lamp.matrix_world.translation)
        if spec["type"] == "Directional" or np.linalg.norm(at - at.clip(lo, hi)) < spec["range"]:
            out.append(lamp)
    return out


def facing(lamps, obj, arrays) -> np.ndarray:
    """Per triangle of convert.MeshArrays: whether it faces one of these lamps, so their live light would land on it.
    Walls in between don't count, because lights without shadows shine through them. Range and cone are left out too:
    a flat wall then never changes halfway."""
    p = arrays.pos[arrays.tris].astype(np.float64)
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    inv = obj.matrix_world.inverted_safe()
    hit = np.zeros(len(p), bool)
    for lamp in lamps:
        if live_light(lamp)["type"] == "Directional":
            to = inv.to_3x3() @ lamp.matrix_world.col[2].xyz  # towards the sun: the lamp's +Z
            hit |= normal @ convert.to_reso_points(np.array([to]))[0] > 0
        else:
            at = convert.to_reso_points(np.array([inv @ lamp.matrix_world.translation]))[0]
            hit |= (normal * (at - p[:, 0])).sum(axis=1) > 0
    return hit


def draw(layout, obj):
    light = obj.data
    col = layout.column()
    col.prop(light, "reso_light_mode")
    if light.reso_light_mode != "BAKED":
        col.prop(light, "reso_light_live_strength")
        col.prop(light, "reso_light_range", text="Range (0: automatic)")
        col.prop(light, "reso_light_shadows")


_PROPS = ("reso_light_mode", "reso_light_live_strength", "reso_light_range", "reso_light_shadows")


def register():
    L, P = bpy.types.Light, bpy.props
    L.reso_light_mode = P.EnumProperty(name="In Resonite", items=MODES, default="BAKED",
                                       description="Whether this lamp also becomes a light in Resonite")
    L.reso_light_live_strength = P.FloatProperty(
        name="Live Strength", default=1.0, min=0.0, soft_max=4.0,
        description="Brightness of the light in Resonite; the bake isn't affected")
    L.reso_light_range = P.FloatProperty(
        name="Range", default=0.0, min=0.0, unit="LENGTH",
        description="How far the light reaches in Resonite (0: from the lamp's power)")
    L.reso_light_shadows = P.BoolProperty(
        name="Shadows", default=False,
        description="Cast shadows in Resonite. Without them the light shines through walls; with them it costs a lot more")


def unregister():
    for name in reversed(_PROPS):
        delattr(bpy.types.Light, name)
