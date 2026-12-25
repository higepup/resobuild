"""Sidebar layout: shared helpers for sections, warnings and hints, and the panels for the active object, its
materials, terrain and scatter layers. The main panel (connection and sync) is in `__init__`; Baked Lighting, Texture
Atlases, Diagnostics and Resonite World are in their own modules.

Every panel is a top-level one in the ResoBuild tab: Blender indents the headers of nested panels but not their
contents, which then stick out to the left. Order: Object, Materials, Terrain, Surface Layers, Terrain Overlay,
Scatter Layer, Baked Lighting, Texture Atlases, Diagnostics, Resonite World (`PANELS` here, then the modules' panels,
see `__init__`).

Conventions: a box per concern with a heading (`section`); problems that need doing something red with ERROR
(`warn`); things worth knowing with INFO (`hint`); a panel header shows an ERROR icon when something inside needs
attention (`header_icon`)."""
import bpy

CATEGORY = "ResoBuild"
COLLIDER_TRIS = 3000  # a mesh collider above this many triangles gets a hint


def section(layout, text, icon="NONE"):
    """A box with a heading; returns the column to draw its contents in."""
    col = layout.box().column()
    col.label(text=text, icon=icon)
    return col


def warn(layout, text, icon="ERROR"):
    """A red line: something needs doing."""
    row = layout.row()
    row.alert = True
    row.label(text=text, icon=icon)
    return row


def hint(layout, text, icon="INFO"):
    """A line worth knowing; nothing is wrong."""
    layout.label(text=text, icon=icon)


def header_icon(layout, attention, text=""):
    """In a panel's draw_header: an ERROR icon (and text) when something inside needs attention."""
    if attention:
        row = layout.row()
        row.alert = True
        row.label(text=text, icon="ERROR")


class _Panel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY


# ----------------------------------------------------------------------------------------------- object
def _is_terrain(obj):
    return obj is not None and obj.type == "MESH" and bool(obj.reso_surface.layers or obj.modifiers.get("ResoBuild Terrain"))


def _object_notes(layout, context, obj):
    """Which groups the object is in, and what that changes about its settings."""
    from . import atlas, lightgroups
    s = context.scene
    ag = atlas.group_of(s, obj) if hasattr(obj, "reso_atlas_group") else None
    lg = lightgroups.group_of(s, obj) if hasattr(obj, "reso_light_group") else None
    if ag is None and lg is None:
        return
    col = section(layout, "Groups", "GROUP")
    if lg is not None:
        col.label(text=f"Light group: {lg.name}", icon="LIGHT")
    if ag is not None:
        col.label(text=f"Atlas group: {ag.name}" + (" (merged)" if ag.merge else ""), icon="TEXTURE")
        if ag.merge and ag.collide and obj.reso_collider != "box":
            hint(col, "Collides through the group's Merged Collider")


class RESOBUILD_PT_object(_Panel, bpy.types.Panel):
    bl_label = "Object"

    @classmethod
    def poll(cls, context):
        return context.active_object is not None

    def draw_header(self, context):
        obj = context.active_object
        header_icon(self.layout, obj is not None and _collider_heavy(obj))

    def draw(self, context):
        from . import lamps
        layout, obj = self.layout, context.active_object
        layout.label(text=obj.name, icon="OBJECT_DATA")
        if obj.type == "LIGHT":
            lamps.draw(section(layout, "In Resonite", "LIGHT"), obj)
            return
        col = section(layout, "Collision", "MOD_PHYSICS")
        if obj.name.lower().endswith("_col"):
            hint(col, "Collision only: never rendered")
        col.prop(obj, "reso_collider")
        if obj.type == "MESH" and obj.reso_collider == "mesh" and _collider_lod(obj):
            hint(col, "Collides with its coarsest LOD" if obj.reso_chunk == 0 else "Each chunk collides with its coarsest LOD")
        elif _collider_heavy(obj):
            warn(col, f"Mesh collider on {len(obj.data.polygons):,} faces")
            hint(col, "Use Box, or a simple *_col object", "BLANK1")
        col = section(layout, "Chunks and Distance", "MESH_GRID")
        col.prop(obj, "reso_chunk")
        sc = getattr(obj, "reso_scatter", None)
        if sc is not None and sc.terrain is not None:  # a scatter layer: its sources' LOD settings count
            r = col.row(align=True)
            r.enabled = obj.reso_chunk > 0
            r.prop(obj, "reso_lod_cull")
            hint(col, "LODs come from each scattered object's own LOD Levels")
        elif obj.reso_chunk > 0:
            r = col.row(align=True)
            r.prop(obj, "reso_lod")
            r.prop(obj, "reso_lod_cull")
        elif obj.type == "MESH":
            _prop_lods(col, obj)
        _object_notes(layout, context, obj)


def _prop_lods(col, obj):
    """LODs of a whole object (proplod): levels, how much each keeps, own meshes, culling."""
    from . import lightbake, proplod, vertexlight
    r = col.row(align=True)
    r.prop(obj, "reso_lod")
    r.prop(obj, "reso_lod_cull")
    if obj.reso_lod == 0:
        return
    col.prop(obj, "reso_lod_ratio")
    for k in range(1, obj.reso_lod + 1):
        col.prop(obj, f"reso_lod{k}")
    if obj in proplod.lod_meshes():
        warn(col, "This object is another object's LOD mesh")
    if lightbake.images(obj) is not None or vertexlight.light(obj) is not None:
        hint(col, "Objects with baked light are sent without LODs")
    elif proplod.levels(obj) and obj.data.shape_keys is not None:
        hint(col, "Objects with shape keys are sent without LODs")


def _collider_lod(obj):
    """Objects and chunks with LODs collide with their coarsest level, not the full mesh (sync._attach)."""
    from . import proplod
    return (obj.reso_chunk > 0 and obj.reso_lod > 0) or proplod.levels(obj) > 0


def _collider_heavy(obj):
    return (obj.type == "MESH" and getattr(obj, "reso_collider", "none") == "mesh"
            and not obj.name.lower().endswith("_col") and not _collider_lod(obj)
            and len(obj.data.polygons) > COLLIDER_TRIS)


# ----------------------------------------------------------------------------------------------- materials
def draw_materials(layout, context):
    """Every material of the selected objects with its own settings; with several, a row above sets them all
    and the list folds away."""
    from . import _MATERIAL_SETTINGS, _target_materials, convert, lightbake, pan
    mats = _target_materials(context)
    if len(mats) > 1:
        col = section(layout, f"All {len(mats)} materials", "MATERIAL")
        row = col.row(align=True)
        for key, label in _MATERIAL_SETTINGS:
            able = [m for m in mats if key != "reso_pan" or convert.texture_node(m)]
            on = bool(able) and all(getattr(m, key) for m in able)
            op = row.operator("resobuild.material_setting", text=label, depress=on)
            op.setting, op.value, op.source = key, not on, ""
        if not lightbake.fold(layout, context.scene, "reso_show_materials", "Each material"):
            return
    for m in mats:
        col = layout.box().column(align=True)
        col.label(text=m.name, icon_value=layout.icon(m))
        row = col.row(align=True)
        for key, label in _MATERIAL_SETTINGS:
            row.prop(m, key, text=label, toggle=True)
        if m.reso_pan:
            pan.draw(col, m)
            if len(mats) > 1 and convert.texture_node(m):
                op = col.operator("resobuild.material_setting", text="Use this scroll for all", icon="DUPLICATE")
                op.setting, op.value, op.source = "reso_pan", True, m.name


class RESOBUILD_PT_materials(_Panel, bpy.types.Panel):
    bl_label = "Materials"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type in {"MESH", "CURVE", "SURFACE", "META", "FONT"}

    def draw(self, context):
        self.layout.operator("resobuild.pixel_setup", icon="TEXTURE")
        draw_materials(self.layout, context)


# ----------------------------------------------------------------------------------------------- terrain
class RESOBUILD_PT_terrain(_Panel, bpy.types.Panel):
    bl_label = "Terrain"

    def draw_header(self, context):
        obj = context.active_object
        header_icon(self.layout, _is_terrain(obj) and obj.reso_stack.preview_upto)

    def draw(self, context):
        from . import stack, surface
        layout, obj = self.layout, context.active_object
        if obj is not None and obj.type in {"MESH", "CURVE"} and surface.draw_brush(layout, obj):
            return
        if not _is_terrain(obj):
            hint(layout, "Select a terrain to edit it")
            layout.operator("resobuild.add_terrain", icon="RNDCURVE")
            return
        stack.draw(layout, obj)
        col = section(layout, "Add to this terrain", "ADD")
        row = col.row(align=True)
        row.operator("resobuild.add_scatter", icon="PARTICLES")
        row.operator("resobuild.add_water", icon="MOD_OCEAN")
        row = col.row(align=True)
        row.operator("resobuild.populate", icon="OUTLINER_OB_POINTCLOUD")
        row.operator("resobuild.add_assets", icon="MESH_CONE")
        layout.operator("resobuild.add_terrain", icon="RNDCURVE")


class _TerrainPanel(_Panel):
    @classmethod
    def poll(cls, context):
        return _is_terrain(context.active_object)


class RESOBUILD_PT_surface(_TerrainPanel, bpy.types.Panel):
    bl_label = "Surface Layers"

    def draw(self, context):
        from . import surface
        surface.draw(self.layout, context.active_object)


class RESOBUILD_PT_overlay(_TerrainPanel, bpy.types.Panel):
    bl_label = "Terrain Overlay"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        from . import viz
        viz.draw_panel(self.layout, context)


# ----------------------------------------------------------------------------------------------- scatter
class RESOBUILD_PT_scatter(_Panel, bpy.types.Panel):
    bl_label = "Scatter Layer"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and obj.reso_scatter.terrain is not None

    def draw(self, context):
        from . import scatter
        scatter.draw(self.layout, context.active_object)


PANELS = (RESOBUILD_PT_object, RESOBUILD_PT_materials, RESOBUILD_PT_terrain, RESOBUILD_PT_surface,
          RESOBUILD_PT_overlay, RESOBUILD_PT_scatter)
