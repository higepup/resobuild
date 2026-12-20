"""Light groups: objects that share one light bake, with the settings to bake them with.

A group lives on the scene (`Scene.reso_light_groups`) and an object names its group by uid (`Object.reso_light_group`),
so it is in one group at most, a renamed object stays in, a duplicate joins and a deleted one is gone. The baking itself
is in lightbake.
"""
from __future__ import annotations

import uuid

import bpy

from . import convert, lightbake, vertexlight
from .lightbake import can_bake, fold

P = bpy.props
SIZES = (512, 1024, 2048, 4096)


def _settings() -> dict:
    """The settings of a bake, by name. Scenes have them too, as `reso_light_<name>`: the first group starts with
    those (files from before groups keep their settings there)."""
    return {
        "layout": P.EnumProperty(name="Layout", default="PACKED", description="How the light is laid out in its map", items=[
            ("PACKED", "Packed", "A fresh unwrap with the same detail on every surface"),
            ("TEXTURE", "Same as Texture", "The texture UVs' own layout, so light pixels line up with texture pixels. "
                                           "Faces that share texture space get their own copy of it"),
            ("VERTEX", "Vertex Colours", "Light in the meshes' vertex colours: no light textures and no lightmap UVs. "
                                         "For props and finely meshed objects; big faces show it coarsely")]),
        "split": P.BoolProperty(
            name="One Map per Material", default=False,
            description="Give every material its own light map, laid out like its texture (with extra copies beside it "
                        "where faces share texture space). Easier to paint on by hand (a new bake replaces that); more "
                        "textures than one shared map"),
        "size": P.EnumProperty(name="Map Size", default="2048", items=[(str(n), str(n), "") for n in SIZES],
                               description="Pixels along each side of the map the group's objects share"),
        "samples": P.IntProperty(name="Samples", default=128, min=1, soft_max=1024,
                                 description="Cycles samples per pixel; the result is denoised"),
        "sky": P.BoolProperty(
            name="Include Sun and Sky", default=False,
            description="Also bake sun lamps and the World. Leave it off when the Resonite world has its own sun and "
                        "sky, or they count twice"),
        "ao": P.BoolProperty(
            name="Occlusion", default=True,
            description="Also bake ambient occlusion, which keeps Resonite's ambient light out of corners"),
        "ao_distance": P.FloatProperty(name="Occlusion Distance", default=1.0, min=0.01, unit="LENGTH",
                                       description="How far surfaces darken each other"),
    }


_NAMES = tuple(_settings())


# ------------------------------------------------------------------------------------------- groups
def active(scene):
    i = scene.reso_light_group_index
    return scene.reso_light_groups[i] if 0 <= i < len(scene.reso_light_groups) else None


def group_of(scene, obj):
    """The group an object is in, in this scene."""
    uid = obj.reso_light_group
    return next((g for g in scene.reso_light_groups if g.uid == uid), None) if uid else None


def by_group(scene) -> dict:
    """{group uid: its objects that can be baked, by name} of the whole scene, in one pass."""
    out: dict[str, list] = {g.uid: [] for g in scene.reso_light_groups}
    for o in scene.objects:
        if o.reso_light_group in out and can_bake(o):
            out[o.reso_light_group].append(o)
    for objs in out.values():
        objs.sort(key=lambda o: o.name)
    return out


def members(scene, group) -> list:
    return by_group(scene).get(group.uid, [])


def add_group(scene, objs=(), name="Light Group", **settings):
    """A new group, made active. Settings not given are the active group's, or the scene's for the first one."""
    old = active(scene)
    values = {k: getattr(old, k) if old else getattr(scene, f"reso_light_{k}") for k in _NAMES} | settings
    taken, base, n = {g.name for g in scene.reso_light_groups}, name, 1
    while name in taken:
        n += 1
        name = f"{base} {n}"
    g = scene.reso_light_groups.add()
    g.name, g.uid = name, uuid.uuid4().hex[:12]
    for k, v in values.items():
        setattr(g, k, v)
    scene.reso_light_group_index = len(scene.reso_light_groups) - 1
    for o in objs:
        o.reso_light_group = g.uid
    return g


def layout_of(group) -> str:
    """The layout as lightbake names it."""
    return "MATERIAL" if group.layout == "TEXTURE" and group.split else group.layout


def state(group, objs, live) -> str:
    """EMPTY, NEW (never baked), CHANGED (its objects or layout aren't the baked ones), LAMPS (the live lamps
    changed) or OK. Cheap enough for drawing. live: names of the live lamps."""
    if not objs:
        return "EMPTY"
    if group.layout == "VERTEX":
        return vertexlight.state(objs, live)
    maps = [o.reso_lightmap for o in objs]
    if not any(maps):
        return "CHANGED" if any(o.get("rb_vlight_uid") for o in objs) else "NEW"
    tags = [list(o.get("rb_light_set") or ()) for o in objs]
    if (not all(maps) or len({m.get("rb_light_uid") for m in maps}) > 1 or any(len(t) != 6 for t in tags)
            or len({t[0] for t in tags}) > 1 or len({t[1] for t in tags}) != len(objs) or int(tags[0][2]) != len(objs)
            or any(t[5].split(":")[0] != layout_of(group) or int(t[3]) != len(o.data.polygons)
                   for o, t in zip(objs, tags))):
        return "CHANGED"
    return "OK" if list(maps[0].get("rb_light_live") or ()) == live else "LAMPS"


_STALE = ("CHANGED", "LAMPS")
_STATES = {"EMPTY": ("No objects yet", "RADIOBUT_OFF"), "NEW": ("Not baked yet", "RADIOBUT_OFF"),
           "CHANGED": ("Objects or layout changed: bake again", "ERROR"),
           "LAMPS": ("Live lamps changed: bake again", "ERROR"), "OK": ("Baked", "CHECKMARK")}


def _ready(scene, group, log) -> list:
    """The objects to work on, or an error; says what is left out."""
    for o in scene.objects:
        if o.reso_light_group == group.uid and not can_bake(o):
            log(f"{o.name!r} skipped: terrain, scatter, water and colliders can't be baked")
    objs = members(scene, group)
    if not objs:
        raise ValueError(f"{group.name!r} has no objects to bake")
    return objs


def make_uvs(context, group, log=print) -> str:
    if group.layout == "VERTEX":
        raise ValueError("Vertex Colours needs no lightmap UVs")
    objs = _ready(context.scene, group, log)
    density = lightbake.make_uvs(context, objs, int(group.size), log, layout_of(group))
    return f"Lightmap UVs for {len(objs)} object(s): {density:.0f} pixels per metre"


def bake(context, group, log=print) -> str:
    objs = _ready(context.scene, group, log)
    hidden = [o.name for o in objs if o.hide_render or not o.visible_get()]
    if hidden:
        log(f"hidden, but baked as if visible: {', '.join(hidden)}")
    if group.layout == "VERTEX":
        vertexlight.bake(context, objs, group.samples, group.sky, log, group.name)
        return f"Baked vertex light for {len(objs)} object(s); Sync sends it"
    lightbake.bake(context, objs, int(group.size), group.samples, group.sky, group.ao, group.ao_distance, log,
                   layout_of(group), group.name)
    for o in objs:
        vertexlight.clear(o)  # from an earlier Vertex Colours bake
    return f"Baked light for {len(objs)} object(s); Sync sends it"


def groups_from_bakes(scene) -> int:
    """A group for every bake that isn't in one, with the settings that can be read off it."""
    bakes: dict[str, list] = {}
    for o in sorted(scene.objects, key=lambda o: o.name):
        if o.type == "MESH" and o.reso_lightmap and can_bake(o) and group_of(scene, o) is None:
            bakes.setdefault(o.reso_lightmap.get("rb_light_uid", ""), []).append(o)
    for objs in bakes.values():
        o = objs[0]
        tag = list(o.get("rb_light_set") or ())
        made = tag[5].split(":")[0] if len(tag) == 6 else "PACKED"
        size = o.reso_lightmap.size[0]
        if made != "PACKED":  # the setting is the largest the map may get
            size = max(lightbake.texture_size(o), int(scene.reso_light_size))
        add_group(scene, objs, o.name, layout="PACKED" if made == "PACKED" else "TEXTURE", split=made == "MATERIAL",
                  size=str(next((n for n in SIZES if n >= size), SIZES[-1])),
                  ao=bool(o.reso_lightmap_ao or any(i.ao for i in o.reso_lightmaps)))
    return len(bakes)


def upgrade():
    """Files from before groups: put their bakes in groups, once."""
    for scene in bpy.data.scenes:
        if scene.library is None and not scene.reso_light_upgraded:
            scene.reso_light_upgraded = True
            groups_from_bakes(scene)


# ------------------------------------------------------------------------------------------- operators
class _Base:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and active(context.scene) is not None

    def _run(self, context, groups, work):
        done = []
        context.window_manager.progress_begin(0, len(groups))
        try:
            for i, g in enumerate(groups):
                context.window_manager.progress_update(i)
                try:
                    done.append(work(context, g, lambda m: self.report({"WARNING"}, m)))
                except (ValueError, RuntimeError) as e:
                    self.report({"ERROR"}, str(e) if len(groups) == 1 else f"{g.name}: {e}")
        finally:
            context.window_manager.progress_end()
        if done:
            self.report({"INFO"}, done[0] if len(groups) == 1 else f"Baked {len(done)} of {len(groups)} groups")
        return {"FINISHED"} if done else {"CANCELLED"}


class RESOBUILD_OT_light_uv(_Base, bpy.types.Operator):
    bl_idname = "resobuild.light_uv"
    bl_label = "Create Lightmap UV"
    bl_description = (f"Give the group's objects a shared, non-overlapping UV map called {lightbake.UV_NAME}. Their "
                      "texture UVs stay as they are. Bake Lighting does this by itself when it is needed")

    def execute(self, context):
        return self._run(context, [active(context.scene)], make_uvs)


class RESOBUILD_OT_bake_light(_Base, bpy.types.Operator):
    bl_idname = "resobuild.bake_light"
    bl_label = "Bake Lighting"
    all_groups: P.BoolProperty(name="All Groups", default=False, options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        return ("Bake the light of lamps and glowing materials onto the objects of "
                + ("every group, each with its own settings" if properties.all_groups else "this group")
                + ". Blender doesn't respond while it bakes")

    def execute(self, context):
        s = context.scene
        groups = [active(s)]
        if self.all_groups:
            objs = by_group(s)
            groups = [g for g in s.reso_light_groups if objs[g.uid]]
        if not groups:
            self.report({"ERROR"}, "The groups have no objects to bake")
            return {"CANCELLED"}
        return self._run(context, groups, bake)


class RESOBUILD_OT_clear_light(bpy.types.Operator):
    bl_idname = "resobuild.clear_light"
    bl_label = "Remove Baked Light"
    bl_options = {"REGISTER", "UNDO"}
    selected: P.BoolProperty(name="Selected Objects", default=False, options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        return (f"Remove the baked light from {'the selected objects' if properties.selected else 'this group'} "
                "(lightmap UVs stay)")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        g = active(context.scene)
        objs = list(context.selected_objects) if self.selected else members(context.scene, g) if g else []
        objs = [o for o in objs if o.type == "MESH" and (o.reso_lightmap or o.get("rb_vlight_uid"))]
        for o in objs:
            lightbake.clear(o)
            vertexlight.clear(o)
        self.report({"INFO"}, f"Removed baked light from {len(objs)} object(s)")
        return {"FINISHED"}


class RESOBUILD_OT_light_group_add(bpy.types.Operator):
    bl_idname = "resobuild.light_group_add"
    bl_label = "New Light Group"
    bl_options = {"REGISTER", "UNDO"}
    from_bakes: P.BoolProperty(name="From Existing Bakes", default=False, options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def description(cls, context, properties):
        if properties.from_bakes:
            return "Make a group for every bake that isn't in one, with its objects and layout"
        return ("Make a light group of the selected objects (they leave their old one), with the settings of the "
                "current group")

    def execute(self, context):
        if self.from_bakes:
            self.report({"INFO"}, f"{groups_from_bakes(context.scene)} group(s) made")
            return {"FINISHED"}
        objs = [o for o in context.selected_objects if can_bake(o)]
        g = add_group(context.scene, objs)
        self.report({"INFO"}, f"{g.name}: {len(objs)} object(s)")
        return {"FINISHED"}


class RESOBUILD_OT_light_group_remove(bpy.types.Operator):
    bl_idname = "resobuild.light_group_remove"
    bl_label = "Delete Light Group"
    bl_description = "Delete this group. Its objects stay, with the light already baked on them"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return active(context.scene) is not None

    def execute(self, context):
        s = context.scene
        uid = active(s).uid
        for o in s.objects:
            if o.reso_light_group == uid:
                o.reso_light_group = ""
        s.reso_light_groups.remove(s.reso_light_group_index)
        s.reso_light_group_index = max(min(s.reso_light_group_index, len(s.reso_light_groups) - 1), 0)
        s.reso_light_upgraded = True  # opening the file again doesn't bring it back
        return {"FINISHED"}


class RESOBUILD_OT_light_group_objects(bpy.types.Operator):
    bl_idname = "resobuild.light_group_objects"
    bl_label = "Light Group Objects"
    bl_options = {"REGISTER", "UNDO"}
    action: P.EnumProperty(items=[("ADD", "Add", ""), ("REMOVE", "Remove", ""), ("SELECT", "Select", ""),
                                  ("SHOW", "Show", "")], options={"SKIP_SAVE"})
    object: P.StringProperty(name="Object", options={"SKIP_SAVE"}, description="Only this object")

    @classmethod
    def description(cls, context, p):
        if p.action == "SHOW":
            return "Go to the group of the active object"
        if p.object:
            return f"Take {p.object} out of the group" if p.action == "REMOVE" else f"Select {p.object}"
        return {"ADD": "Put the selected objects in this group (they leave their old one)",
                "REMOVE": "Take the selected objects out of this group. Light already baked on them stays",
                "SELECT": "Select the objects of this group"}[p.action]

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and active(context.scene) is not None

    def execute(self, context):
        s, g = context.scene, active(context.scene)
        if self.action == "SHOW":
            own = group_of(s, context.active_object) if context.active_object else None
            if own is None:
                return {"CANCELLED"}
            s.reso_light_group_index = next(i for i, x in enumerate(s.reso_light_groups) if x.uid == own.uid)
        elif self.action == "SELECT":
            self._select(context, [o for o in members(s, g) if self.object in ("", o.name)])
        else:
            objs = [o for o in (s.objects if self.object else context.selected_objects) if self.object in ("", o.name)]
            (self._add if self.action == "ADD" else self._remove)(s, g, objs)
        return {"FINISHED"}

    def _select(self, context, objs):
        vl = context.view_layer
        seen = [o for o in objs if o.name in vl.objects and o.visible_get()]
        for o in vl.objects:
            o.select_set(o in seen)
        if seen:
            vl.objects.active = seen[0]
        if len(seen) < len(objs):
            self.report({"WARNING"}, f"{len(objs) - len(seen)} hidden object(s) can't be selected")

    def _remove(self, s, g, objs):
        objs = [o for o in objs if o.reso_light_group == g.uid]
        for o in objs:
            o.reso_light_group = ""
        self.report({"INFO"}, f"{len(objs)} object(s) taken out of {g.name}")

    def _add(self, s, g, objs):
        skipped = [o.name for o in objs if o.type == "MESH" and not can_bake(o)]
        objs = [o for o in objs if can_bake(o) and o.reso_light_group != g.uid]
        moved = sum(group_of(s, o) is not None for o in objs)
        for o in objs:
            o.reso_light_group = g.uid
        if skipped:
            self.report({"WARNING"}, "Terrain, scatter, water and colliders can't be baked: " + ", ".join(skipped))
        self.report({"INFO"}, f"{len(objs)} object(s) added to {g.name}" + (f", {moved} from other groups" if moved else ""))


# ------------------------------------------------------------------------------------------- panel
_drawn: dict[str, tuple] = {}  # group uid -> (object count, state), for the list drawn right after


class RESOBUILD_UL_light_groups(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index=0, flt_flag=0):
        n, st = _drawn.get(item.uid, (0, "EMPTY"))
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon=_STATES[st][1])
        sub = row.row()
        sub.alignment = "RIGHT"
        sub.label(text=str(n))


class RESOBUILD_PT_light(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ResoBuild"
    bl_label = "Baked Lighting"
    bl_parent_id = "RESOBUILD_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        from . import ui
        s = context.scene
        groups, live = by_group(s), sorted(o.name for o in lightbake.live_lamps(s))
        stale = sum(state(g, groups[g.uid], live) in _STALE for g in s.reso_light_groups)
        ui.header_icon(self.layout, stale, str(stale))

    def draw(self, context):
        from . import ui
        layout, s, obj = self.layout, context.scene, context.active_object
        if obj is not None and obj.type == "LIGHT":
            ui.hint(layout, f"{obj.name}: its Resonite settings are in the Object panel", "LIGHT")
        groups = by_group(s)
        live = sorted(o.name for o in lightbake.live_lamps(s))
        _drawn.clear()
        _drawn.update({g.uid: (len(groups[g.uid]), state(g, groups[g.uid], live)) for g in s.reso_light_groups})
        g = active(s)
        if g is None:
            layout.label(text="Objects in a light group are baked together")
            layout.operator("resobuild.light_group_add", text="New Group from Selected", icon="ADD")
        else:
            row = layout.row()
            row.template_list("RESOBUILD_UL_light_groups", "", s, "reso_light_groups", s, "reso_light_group_index", rows=3)
            col = row.column(align=True)
            col.operator("resobuild.light_group_add", text="", icon="ADD")
            col.operator("resobuild.light_group_remove", text="", icon="REMOVE")
        if obj is not None and can_bake(obj):
            own = group_of(s, obj)
            if own is None and (obj.reso_lightmap or obj.get("rb_vlight_uid")):
                box = layout.box()
                ui.warn(box, f"{obj.name} has baked light but no group")
                row = box.row(align=True)
                row.operator("resobuild.light_group_add", text="Make Groups from Bakes").from_bakes = True
                row.operator("resobuild.clear_light", text="Remove Light").selected = True
            elif own is not None and own.uid != g.uid:
                row = layout.row()
                row.label(text=f"{obj.name} is in {own.name}", icon="INFO")
                row.operator("resobuild.light_group_objects", text="Show").action = "SHOW"
        if g is not None:
            _draw_group(layout, s, g, groups[g.uid])


def _draw_group(layout, s, g, objs):
    """The current group: its state, objects, settings, bake buttons and baked light."""
    from . import ui
    text, icon = _STATES[_drawn[g.uid][1]]
    if _drawn[g.uid][1] in _STALE:
        ui.warn(layout, text, icon)
    else:
        layout.label(text=text, icon=icon)
    col = ui.section(layout, "Objects", "OUTLINER_OB_GROUP_INSTANCE")
    layout_ = layout
    layout = col
    row = layout.row(align=True)
    for action, text in (("ADD", "Add"), ("REMOVE", "Remove"), ("SELECT", "Select")):
        row.operator("resobuild.light_group_objects", text=text).action = action
    if objs and fold(layout, s, "reso_show_light_objects", f"{len(objs)} object(s)"):
        col = layout.column(align=True)
        for o in objs:
            row = col.row(align=True)
            op = row.operator("resobuild.light_group_objects", text=o.name, emboss=False)
            op.action, op.object = "SELECT", o.name
            if o.reso_lightmap or o.get("rb_vlight_uid"):
                row.prop(o, "reso_lightmap_on", text="", icon="LIGHT")
            op = row.operator("resobuild.light_group_objects", text="", icon="X", emboss=False)
            op.action, op.object = "REMOVE", o.name

    layout = layout_
    col = ui.section(layout, "Bake Settings", "PREFERENCES")
    col.prop(g, "layout")
    vertex = g.layout == "VERTEX"  # no maps: no size, split or occlusion, and no lightmap UVs
    if g.layout == "TEXTURE":
        col.prop(g, "split")
    if not vertex:
        col.prop(g, "size", text="Largest Map" if g.layout == "TEXTURE" else "Map Size")
    col.prop(g, "samples")
    col.prop(g, "sky")
    if not vertex:
        row = col.row(align=True)
        row.prop(g, "ao")
        sub = row.row(align=True)
        sub.enabled = g.ao
        sub.prop(g, "ao_distance", text="Distance")
    col = ui.section(layout, "Bake", "RENDER_STILL")
    if not vertex:
        col.operator("resobuild.light_uv", icon="UV")
    row = col.row(align=True)
    row.scale_y = 1.3
    row.operator("resobuild.bake_light", icon="LIGHT")
    if len(s.reso_light_groups) > 1:
        row.operator("resobuild.bake_light", text="Bake All Groups").all_groups = True

    light = next((o.reso_lightmap for o in objs if o.reso_lightmap), None)
    lit = next((o for o in objs if o.get("rb_vlight_uid")), None) if vertex or light is None else None
    if light is None and lit is None:
        return
    box = ui.section(layout, "Baked Light", "SHADING_RENDERED")
    box.prop(g, "use")
    if lit is not None:  # vertex light: Strength is on the objects (kept the same on all of them)
        box.prop(lit, "reso_vlight_strength")
    else:
        box.prop(light, "reso_light_strength")
        box.prop(light, "reso_light_filter")
    mats = [m for m in dict.fromkeys(convert.slot_material(x) for o in objs for x in o.material_slots) if m]
    if mats:
        sub = box.column(align=True)
        if fold(sub, s, "reso_show_react", "React to real lights"):
            for m in mats:
                sub.prop(m, "reso_light_react", text=m.name)
    box.operator("resobuild.clear_light", icon="X")


# ------------------------------------------------------------------------------------------- registration
def _get_use(group):
    return any(o.reso_lightmap_on for o in members(group.id_data, group) if o.reso_lightmap or o.get("rb_vlight_uid"))


def _set_use(group, value):
    for o in members(group.id_data, group):
        o.reso_lightmap_on = value


ResoLightGroup = type("ResoLightGroup", (bpy.types.PropertyGroup,), {
    "__doc__": "Objects baked together, and the settings to bake them with.",
    "__module__": __name__,
    "__annotations__": {
        "name": P.StringProperty(name="Name", default="Light Group"),
        "uid": P.StringProperty(options={"HIDDEN"}),
        "use": P.BoolProperty(name="Use Baked Light", get=_get_use, set=_set_use,
                              description="Send the group's objects with their baked light"),
        **_settings()}})

# the panel itself is registered by the add-on, after the panel it sits in
_classes = (ResoLightGroup, RESOBUILD_OT_light_uv, RESOBUILD_OT_bake_light, RESOBUILD_OT_clear_light,
            RESOBUILD_OT_light_group_add, RESOBUILD_OT_light_group_remove, RESOBUILD_OT_light_group_objects,
            RESOBUILD_UL_light_groups)
_props = []


def register():
    T = bpy.types
    for c in _classes:
        bpy.utils.register_class(c)

    def prop(owner, name, value):
        setattr(owner, name, value)
        _props.append((owner, name))

    for k, p in _settings().items():
        prop(T.Scene, f"reso_light_{k}", p)
    prop(T.Scene, "reso_light_groups", P.CollectionProperty(type=ResoLightGroup, name="Light Groups"))
    prop(T.Scene, "reso_light_group_index", P.IntProperty(name="Light Group"))
    prop(T.Scene, "reso_light_upgraded", P.BoolProperty(options={"HIDDEN"}))
    prop(T.Scene, "reso_show_light_objects", P.BoolProperty(name="Objects", description="Show the objects of this group"))
    prop(T.Object, "reso_light_group", P.StringProperty(
        name="Light Group", options={"HIDDEN"}, description="ID of the light group this object is in"))
    if not bpy.app.background:  # the add-on was turned on in an open file; opening one calls upgrade() itself
        bpy.app.timers.register(upgrade, first_interval=0.1)


def unregister():
    if bpy.app.timers.is_registered(upgrade):
        bpy.app.timers.unregister(upgrade)
    for owner, name in reversed(_props):
        delattr(owner, name)
    _props.clear()
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
