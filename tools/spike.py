"""Milestone 1 spike: build a tiny pixel-style test scene and push it to Resonite.

  blender.exe -b --factory-startup --python tools/spike.py -- ws://localhost:PORT
  blender.exe -b --factory-startup --python tools/spike.py -- --dry-run      (convert only, no Resonite)
"""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resobuild import convert, sync  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def checker_image(name, size=16, a=(0.35, 0.65, 0.25), b=(0.25, 0.5, 0.2)):
    img = bpy.data.images.new(name, size, size, alpha=True)
    px = np.zeros((size, size, 4), np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    mask = ((xx // 2 + yy // 2) % 2 == 0)
    px[mask, :3], px[~mask, :3] = a, b
    px[0, :, :3] = (0.8, 0.1, 0.1)  # bottom row red: shows V direction in-world
    px[..., 3] = 1
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def material(name, img=None, color=(1, 1, 1, 1), unlit=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = color
    if img:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image, tex.interpolation = img, "Closest"
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if unlit:
        mat["reso_unlit"] = True
    return mat


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.data.collections.new("World")
    bpy.context.scene.collection.children.link(world)

    # terrain: 16 x 16 m, 1 quad per metre, rolling hills, flat shaded, top-down UVs (1 texel = 1/16 m per tile)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=16)
    terrain = bpy.context.active_object
    terrain.name = "Terrain"
    me = terrain.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[:, 2] = np.round((np.sin(co[:, 0] * 0.6) + np.cos(co[:, 1] * 0.5)) * 0.75 * 2) / 2  # terraced 0.5 m steps
    me.vertices.foreach_set("co", co.ravel())
    me.uv_layers.new(name="UV")
    uv = np.empty(len(me.loops) * 2, np.float32)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    uv = co[lv][:, :2]  # 1 UV unit per metre -> the 16 px checker repeats every metre
    me.uv_layers["UV"].data.foreach_set("uv", uv.ravel())
    for p in me.polygons:
        p.use_smooth = False
    terrain.data.materials.append(material("Grass", checker_image("grass16")))
    terrain["reso_collider"] = "mesh"

    # prop cube on a hill, box collider
    bpy.ops.mesh.primitive_cube_add(size=1, location=(2, -3, 2.5))
    cube = bpy.context.active_object
    cube.name = "Crate"
    cube.rotation_euler[2] = 0.4
    cube.data.materials.append(material("Crate", checker_image("crate16", a=(0.6, 0.4, 0.2), b=(0.45, 0.3, 0.15))))
    cube["reso_collider"] = "box"

    # unlit flat-colour pillar, child of the crate (tests parenting)
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.3, depth=2, location=(2, -3, 4))
    pillar = bpy.context.active_object
    pillar.name = "Pillar"
    pillar.data.materials.append(material("Glow", color=(1.0, 0.6, 0.1, 1), unlit=True))
    pillar.parent = cube
    pillar.matrix_parent_inverse = cube.matrix_world.inverted()

    for o in (terrain, cube, pillar):
        for c in o.users_collection:
            c.objects.unlink(o)
        world.objects.link(o)
    return world


if __name__ == "__main__":
    world = build_scene()
    dg = bpy.context.evaluated_depsgraph_get()
    if not args or args[0] == "--dry-run":
        out = {}
        for o in world.all_objects:
            m = convert.mesh_from_object(o, dg)
            out[o.name] = {"verts": m.vertex_count, "tris": m.triangle_count, "bytes": len(m.payload),
                           "submeshes": m.header["submeshes"], "xform": convert.transform(o.matrix_world),
                           "materials": [convert.material_info(s.material).__dict__ | {"image": bool(s.material and convert.material_info(s.material).image)}
                                         for s in o.material_slots]}
            for s in o.material_slots:
                info = convert.material_info(s.material)
                if info.image:
                    out[o.name]["png"] = convert.image_file(info.image)
        print("RESULT " + json.dumps(out, default=str))
    else:
        stats = sync.sync(args[0], world)
        print("RESULT " + json.dumps(stats))
