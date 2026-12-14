"""Scrolling textures: a material's texture moves at a constant speed, as a Panner2D in Resonite.

The settings are Panner2D's own (Speed, Repeat, Ping Pong), kept as material properties. Sync gives the material a
Panner2D driving its TextureOffset (Syncer._pan). In Blender the same motion is a driven Mapping node in front of
the image that gets synced, so playing the timeline shows it; at any time t (seconds) both use the offset

  Speed * t, wrapped at Repeat     or, with Ping Pong, going 0 -> Repeat -> 0 (towards -Repeat if Speed < 0).
"""
from __future__ import annotations

import bpy

from . import convert

NODE = "ResoBuild Pan"           # the driven Mapping node
UV_NODE = "ResoBuild Pan UV"     # its input when the image had none of its own


def settings(mat) -> dict | None:
    """{"speed": (x, y), "repeat": (x, y), "ping_pong": bool}, or None when the texture doesn't move."""
    if mat is None or not convert.setting(mat, "reso_pan", False):
        return None
    speed = tuple(round(float(v), 6) for v in convert.setting(mat, "reso_pan_speed", (0.1, 0.0)))
    repeat = tuple(round(float(v), 6) for v in convert.setting(mat, "reso_pan_repeat", (1.0, 1.0)))
    if not any(s and r for s, r in zip(speed, repeat)):
        return None
    return {"speed": speed, "repeat": repeat, "ping_pong": bool(convert.setting(mat, "reso_pan_ping_pong", False))}


def panner(pan: dict) -> dict:
    """Panner2D's values for these settings: {"speed", "repeat", "pre_offset", "offset", "ping_pong"}.

    Panner2D's ping-pong only works forwards (a negative speed runs out of the range and jumps), so a negative
    speed is sent as a positive one starting half a cycle in, moved back by Repeat."""
    speed, repeat = list(pan["speed"]), pan["repeat"]
    pre, offset = [0.0, 0.0], [0.0, 0.0]
    if pan["ping_pong"]:
        for a in (0, 1):
            if speed[a] < 0:
                speed[a], pre[a], offset[a] = -speed[a], repeat[a], -repeat[a]
    return {"speed": tuple(speed), "repeat": repeat, "pre_offset": tuple(pre), "offset": tuple(offset),
            "ping_pong": pan["ping_pong"]}


def _expression(speed: float, repeat: float, ping_pong: bool) -> str:
    """Driver expression of one axis, in Blender's "simple" subset: it runs without the Python interpreter, so it
    is fast and works in files opened without permission to run scripts."""
    if not speed or not repeat:
        return "0"
    t = "frame*base/fps"
    if not ping_pong:
        return f"fmod({t}*{speed:g}, {repeat:g})"
    if speed > 0:
        return f"abs(fmod({t}*{speed:g}+{repeat:g}, {2 * repeat:g})-{repeat:g})"
    return f"abs(fmod({t}*{-speed:g}+{2 * repeat:g}, {2 * repeat:g})-{repeat:g})-{repeat:g}"


def _remove(mat):
    """Take the preview out of the node tree; the image gets back what fed it before."""
    nt = mat.node_tree
    node = nt.nodes.get(NODE)
    if node is not None:
        vec = node.inputs["Vector"]
        source = vec.links[0].from_socket if vec.is_linked else None
        if source is not None and source.node.name == UV_NODE:
            source = None
        targets = [lnk.to_socket for lnk in node.outputs[0].links]
        node.inputs["Location"].driver_remove("default_value")
        nt.nodes.remove(node)
        if source is not None:
            for t in targets:
                nt.links.new(source, t)
    uv = nt.nodes.get(UV_NODE)
    if uv is not None:
        nt.nodes.remove(uv)


def refresh(mat):
    """Make the material's preview nodes match its settings."""
    if mat is None or mat.library is not None or not mat.node_tree:
        return
    _remove(mat)
    pan = settings(mat)
    tex = convert.texture_node(mat) if pan else None
    if tex is None:
        return
    nt, vec = mat.node_tree, tex.inputs["Vector"]
    node = nt.nodes.new("ShaderNodeMapping")
    node.name, node.label = NODE, "Scroll (Panner2D)"
    node.location = (tex.location.x - 200, tex.location.y)
    if vec.is_linked:
        source = vec.links[0].from_socket
    else:
        uv = nt.nodes.new("ShaderNodeTexCoord")
        uv.name, uv.location = UV_NODE, (tex.location.x - 400, tex.location.y)
        source = uv.outputs["UV"]
    nt.links.new(source, node.inputs["Vector"])
    nt.links.new(node.outputs[0], vec)
    for a in (0, 1):
        d = node.inputs["Location"].driver_add("default_value", a).driver
        d.type = "SCRIPTED"
        for name, path in (("fps", "render.fps"), ("base", "render.fps_base")):
            v = d.variables.new()
            v.name, v.type = name, "CONTEXT_PROP"
            v.targets[0].context_property = "ACTIVE_SCENE"
            v.targets[0].data_path = path
        d.expression = _expression(pan["speed"][a], pan["repeat"][a], pan["ping_pong"])


def _on_change(mat, context):
    refresh(mat)


def copy_settings(source, mats):
    """Give materials the speed, repeat and ping pong of another one."""
    for m in mats:
        if source is not None and m != source:
            for name in _PROPS[1:]:
                setattr(m, name, getattr(source, name))


def draw(layout, mat):
    """The scroll values of a material that scrolls."""
    if convert.texture_node(mat) is None:
        layout.label(text="Needs an image on Base Color", icon="ERROR")
        return
    layout.row(align=True).prop(mat, "reso_pan_speed")
    layout.row(align=True).prop(mat, "reso_pan_repeat")
    layout.prop(mat, "reso_pan_ping_pong")
    layout.label(text="Play the timeline to preview", icon="PLAY")


_PROPS = ("reso_pan", "reso_pan_speed", "reso_pan_repeat", "reso_pan_ping_pong")


def register():
    M, P = bpy.types.Material, bpy.props
    M.reso_pan = P.BoolProperty(
        name="Scroll Texture", update=_on_change,
        description="Move the texture over the surface all the time (a Panner2D on the texture offset in Resonite)")
    M.reso_pan_speed = P.FloatVectorProperty(
        name="Speed", size=2, default=(0.1, 0.0), step=1, precision=3, update=_on_change,
        description="Texture offset per second along U and V, in repeats of the texture (Panner2D Speed). "
                    "Negative goes the other way")
    M.reso_pan_repeat = P.FloatVectorProperty(
        name="Repeat", size=2, default=(1.0, 1.0), min=0.0, step=10, precision=3, update=_on_change,
        description="Offset at which the motion starts over, or turns back with Ping Pong (Panner2D Repeat). "
                    "Without Ping Pong keep whole numbers, or the texture jumps. 0 stops that direction")
    M.reso_pan_ping_pong = P.BoolProperty(
        name="Ping Pong", update=_on_change, description="Go back and forth instead of round and round")


def unregister():
    for name in reversed(_PROPS):
        delattr(bpy.types.Material, name)
