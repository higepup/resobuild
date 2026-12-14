"""Scrolling textures (Panner2D) test: settings, Blender preview and sync against the fake world.

  blender -b --factory-startup --python tools/test_pan.py
"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fakeworld import URL, WORLD, sync  # noqa: E402
import resobuild  # noqa: E402
from resobuild import convert, pan, splat  # noqa: E402

failures = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def run(**kw):
    notes = []
    bpy.context.view_layer.update()
    return sync.sync(URL, log=notes.append, **kw), notes


def comps(short):
    return [(i, c) for i, c in WORLD.comps.items() if c["type"].endswith(short)]


def xy(member):
    return member["value"]["x"], member["value"]["y"]


def close(a, b):
    return all(abs(x - y) < 1e-4 for x, y in zip(a, b))


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
scene = bpy.context.scene
bpy.ops.mesh.primitive_cube_add()
ob = bpy.context.active_object
mat = bpy.data.materials.new("Lava")
mat.use_nodes = True
nt = mat.node_tree
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.new("lava", 4, 4)
nt.links.new(tex.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
ob.data.materials.append(mat)
before = len(nt.nodes)


# ------------------------------------------------------------------------------------------ Panner2D's formula
def panner2d(p, t):
    """What Resonite's Panner2D outputs: Position = wrapped(Speed * t + PreOffset) + Offset (C-like remainder)."""
    from math import fmod
    out = []
    for s, r, pre, off in zip(p["speed"], p["repeat"], p["pre_offset"], p["offset"]):
        u = s * t + pre
        out.append(((abs(fmod(u + r, 2 * r) - r) if p["ping_pong"] else fmod(u, r)) if r else 0.0) + off)
    return tuple(out)


def preview(t):
    """The driven Mapping node's offset at t seconds."""
    fps = scene.render.fps / scene.render.fps_base
    scene.frame_set(int(t * fps), subframe=t * fps - int(t * fps))
    m = mat.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return tuple(m.node_tree.nodes[pan.NODE].inputs["Location"].default_value)[:2]


print("settings and preview")
check("off by default", pan.settings(mat) is None)
mat.reso_pan = True
node = nt.nodes.get(pan.NODE)
check("turning it on puts a Mapping node before the image", node and tex.inputs["Vector"].links[0].from_node == node
      and node.inputs["Vector"].links[0].from_node.name == pan.UV_NODE)
check("sync still finds the image", convert.material_info(mat).image == tex.image)
scene.render.fps = 30
cases = [((0.25, -0.5), (1, 1), False), ((0.25, -0.5), (1, 2), True), ((-0.3, 0.1), (0.5, 0.0), True),
         ((0.0, 1.7), (1, 1), False)]
for speed, repeat, pp in cases:
    mat.reso_pan_speed, mat.reso_pan_repeat, mat.reso_pan_ping_pong = speed, repeat, pp
    p = pan.panner(pan.settings(mat))
    bad = [(t, panner2d(p, t), preview(t)) for t in (0, 0.5, 1.3, 2.5, 3.9, 7.25, 40.1)
           if not close(panner2d(p, t), preview(t))]
    check(f"preview moves like Panner2D: speed {speed}, repeat {repeat}, ping pong {pp}", not bad, bad[:2])
    if pp:
        vals = [panner2d(p, t / 10) for t in range(400)]
        ok = all(min(0, r if s > 0 else -r) - 1e-6 <= v[a] <= max(0, r if s > 0 else -r) + 1e-6
                 for v in vals for a, (s, r) in enumerate(zip(speed, repeat)))
        step = max(abs(x[a] - y[a]) for x, y in zip(vals, vals[1:]) for a in (0, 1))
        check("  ping pong stays in range and never jumps", ok and step <= max(map(abs, speed)) / 10 + 1e-6, step)
drivers = [f.driver for f in nt.animation_data.drivers]
check("drivers are simple expressions (run without script permission)",
      len(drivers) == 2 and all(d.is_valid and d.is_simple_expression for d in drivers), [d.expression for d in drivers])
mat.reso_pan = False
check("turning it off takes the nodes and drivers out", len(nt.nodes) == before and not tex.inputs["Vector"].is_linked
      and not nt.animation_data.drivers[:])
own = nt.nodes.new("ShaderNodeMapping")
nt.links.new(own.outputs[0], tex.inputs["Vector"])
mat.reso_pan = True
check("the image's own mapping is kept in front", nt.nodes[pan.NODE].inputs["Vector"].links[0].from_node == own)
mat.reso_pan = False
check("and is connected again when off", tex.inputs["Vector"].links[0].from_node == own)

# playing the timeline must not look like an edit to auto-sync
mat.reso_pan = True
bpy.context.view_layer.update()
calls = []
probe = lambda s, d: calls.append([u.id.name for u in d.updates])  # noqa: E731
bpy.app.handlers.depsgraph_update_post.append(probe)
for fr in range(1, 6):
    scene.frame_set(fr)
bpy.context.view_layer.update()
bpy.app.handlers.depsgraph_update_post.remove(probe)
check("playback isn't reported as an edit", not any(calls), calls)

print("sync")
mat.reso_pan = False
mat.reso_pan_speed, mat.reso_pan_repeat, mat.reso_pan_ping_pong = (0.25, -0.5), (1, 1), False
run()
check("no Panner2D without scrolling", not comps("Panner2D"))
mid, m = comps("PBS_Metallic")[0]


def panner_ok(speed, pre=(0, 0), off=(0, 0), pp=False, kind="PBS_Metallic"):
    ps = comps(".Panner2D")
    if len(ps) != 1:
        return False
    c, (_, mc) = ps[0][1]["members"], comps(kind)[0]
    return (c["_target"]["targetId"] == mc["members"]["TextureOffset"]["id"] and close(xy(c["_speed"]), speed)
            and close(xy(c["_preOffset"]), pre) and close(xy(c["_offset"]), off) and c["PingPong"]["value"] == pp)


mat.reso_pan = True
st, _ = run()
check("turned on: a Panner2D drives the existing material's TextureOffset",
      panner_ok((0.25, -0.5)) and comps("PBS_Metallic")[0][0] == mid, st)
check("nothing else is sent", st.get("materials changed") == 1 and not st.get("rebuilt"), st)
st, _ = run()
check("resync sends nothing", not st.get("materials changed"), st)
pid = comps(".Panner2D")[0][0]
mat.reso_pan_ping_pong = True
st, _ = run()
check("changed settings update it in place", panner_ok((0.25, 0.5), (0, 1), (0, -1), True)
      and comps(".Panner2D")[0][0] == pid, comps(".Panner2D"))

mslot = WORLD.comps[mid]["slot"]
WORLD.op({"$type": "addComponent", "containerSlotId": mslot, "data": {"componentType": "[FrooxEngine]FrooxEngine.Panner2D",
                                                                      "id": "HAND"}})
WORLD.remove(WORLD.comps[pid]["slot"])
run()
check("one deleted in-world comes back, one added by hand stays", len(comps(".Panner2D")) == 2 and "HAND" in WORLD.comps)
WORLD.comps[mid]["members"]["TextureOffset"]["value"] = {"x": 0.4, "y": 0.2}  # wherever the panner had got to
mat.reso_pan = False
run()
check("turned off: only ours goes and the offset is back at 0", [i for i, _ in comps(".Panner2D")] == ["HAND"]
      and xy(WORLD.comps[mid]["members"]["TextureOffset"]) == (0, 0))
WORLD.op({"$type": "removeComponent", "componentId": "HAND"})

mat.reso_pan, mat.reso_pan_ping_pong = True, False
run()
mat.reso_unlit = True
run()
check("a lit to unlit flip moves it to the new material", panner_ok((0.25, -0.5), kind="UnlitMaterial"), comps(".Panner2D"))
mat.reso_pan_speed = (0, 0)
run()
check("speed 0 means no Panner2D", not comps(".Panner2D"))
mat.reso_pan_speed = (0.1, 0)
ob.hide_render = True
bpy.data.objects.remove(ob)
run()
check("it goes with its material", not comps(".Panner2D"))

# the same image scrolling on a new material (made in one go), and a blended terrain
bpy.ops.mesh.primitive_cube_add()
bpy.context.active_object.data.materials.append(mat)
run()
check("new material and its Panner2D in one sync", panner_ok((0.1, 0), kind="UnlitMaterial"), comps(".Panner2D"))
bpy.ops.resobuild.add_terrain(size=32, preset="NONE")
t = bpy.context.active_object
for ly in t.reso_surface.layers:
    ly.material.reso_pan = True
splat.refresh_preview(t)
_, notes = run()
blended = bool(comps("PBS_ColorSplatMetallic"))
check("blended layers report that they don't scroll", not blended or any("doesn't scroll" in n for n in notes), notes)
print("  (terrain had blended chunks:", blended, ")")

resobuild.unregister()
check("unregister removes the properties", not hasattr(bpy.types.Material, "reso_pan"))
print("RESULT", "PASS" if not failures else f"FAIL {failures}")
