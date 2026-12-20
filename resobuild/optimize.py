"""Suggestions that make a collection cheaper in Resonite, worked out from a diagnostics report, and what their
buttons do. Each one changes ordinary Blender settings, so Undo takes it back."""
from __future__ import annotations

import math
from dataclasses import dataclass

import bpy

from . import convert, lightbake, lightgroups, sync
from .diagnostics import MIPMAPS, size_text

SHARP_ENOUGH = 1200   # pixels per metre: about what a headset can show from 1 m away
PIXEL_ART = 512       # Closest textures smaller than this are taken to be pixel art
DENSE = 5000          # triangles that are a lot for something under a metre
DECIMATE = "ResoBuild Decimate"


@dataclass
class Suggestion:
    key: str            # which button
    title: str
    effect: str         # what changes in how it looks
    items: list         # image names (textures) or object names
    objects: list       # objects to select
    saves: int = 0      # bytes of video memory
    saving: str = ""    # shown when it isn't memory


# ------------------------------------------------------------------------------------------- what to suggest
def _n(count: int, what: str) -> str:
    return f"{count} {what}" + ("" if count == 1 else "s")


def halvings(t) -> int:
    """How often a texture can be halved and still be sharp enough on the largest thing using it."""
    if not t.images or t.kind != "Textures" or not t.density or min(t.width, t.height) < 256:
        return 0
    n = int(math.log2(max(t.density / SHARP_ENOUGH, 1)))
    return min(n, int(math.log2(min(t.width, t.height) / 128)))


def suggestions(report, names=None) -> list[Suggestion]:
    """For all objects or the named ones; the largest memory saving first, then the others. Savings are estimates
    and can overlap (a texture that becomes smaller has less to gain from Linear)."""
    objs = report.pick(names)
    tex = report.textures_of(objs)
    out = []

    def users(ts):
        return sorted({u for t in ts for u in report.users(t)})

    raw = [t for t in tex if t.kind == "Textures" and t.images and t.uncompressed and min(t.width, t.height) >= PIXEL_ART]
    if raw:
        out.append(Suggestion("LINEAR", f"Set {_n(len(raw), 'large Closest texture')} to Linear", "Smooth up close, no hard pixels",
                              sorted(set().union(*(t.images for t in raw))), users(raw), sum(t.vram - t.vram_smooth for t in raw)))
    big = [t for t in tex if halvings(t)]
    if big:
        out.append(Suggestion("SHRINK", f"Shrink {_n(len(big), 'texture')} finer than a headset shows",
                              f"Still {SHARP_ENOUGH}+ pixels per metre", sorted(set().union(*(t.images for t in big))), users(big),
                              sum(int(t.vram * (1 - 0.25 ** halvings(t))) for t in big)))

    data = bpy.data.objects
    baked = [data[o.name] for o in objs if o.name in data and lightbake.images(data[o.name])]
    groups: dict[str, list] = {}
    for o in baked:
        if len(o.reso_lightmaps) > 1:
            groups.setdefault(o.reso_lightmap["rb_light_uid"], []).append(o)
    for uid, some in groups.items():
        # everything that shares the bake, selected or not: its maps go together
        group = [o for o in data if lightbake.images(o) and o.reso_lightmap["rb_light_uid"] == uid]
        maps = {m["rb_light_hash"]: (m.size[0], m == i.ao) for o in group for i in o.reso_lightmaps
                for m in (i.light, i.ao) if m}
        now = sum(_map_vram(*m) for m in maps.values())  # identical maps are sent once
        pixels = sum(i.size[0] ** 2 for i in {i.light for o in group for i in o.reso_lightmaps if i.light})
        one = min(2 ** math.ceil(math.log2(math.sqrt(pixels * 0.6))), 4096)
        # a shared map is sent once per filter its materials use
        filters = {lightbake.point_filter(i.material, o) for o in group for i in o.reso_lightmaps}
        ao = any(i.ao for o in group for i in o.reso_lightmaps)
        saves = now - len(filters) * (_map_vram(one) + (_map_vram(lightbake.occlusion_size(one), True) if ao else 0))
        label = repr(group[0].name) + (f" and {len(group) - 1} more" if len(group) > 1 else "")
        if saves > 5e6:
            out.append(Suggestion("SHARE", f"Bake {label} into one shared light map instead of {len(maps)} maps",
                                  "New bake; same detail if it fits in 4096, else coarser", [uid], [o.name for o in group], int(saves)))
    by_file: dict[str, list] = {}
    for tag, t in report.textures.items():
        if t.kind.startswith("Baked") and t in tex:
            by_file.setdefault(tag.split(":")[2], []).append(t)
    twice = [ts for ts in by_file.values() if len(ts) > 1]
    if twice:
        out.append(Suggestion("ONE_FILTER", f"Send {_n(len(twice), 'baked map')} once instead of twice",
                              "Linear light on Closest materials too", users([t for ts in twice for t in ts]),
                              users([t for ts in twice for t in ts]), sum(t.vram for ts in twice for t in ts[1:])))
    ao = [t for t in tex if t.kind == "Baked occlusion"]
    if sum(t.vram for t in ao) > 5e6:
        out.append(Suggestion("NO_AO", f"Remove {_n(len(ao), 'baked occlusion map')}", "Corners get more ambient light",
                              users(ao), users(ao), sum(t.vram for t in ao)))
    out.sort(key=lambda s: -s.saves)

    dense = []
    for o in objs:
        ob = data.get(o.name)
        if (o.active and o.triangles > DENSE and ob is not None and ob.type == "MESH" and max(ob.dimensions) < 1
                and ob.data.shape_keys is None and DECIMATE not in ob.modifiers and ob.library is None):
            dense.append(o)
    if dense:
        out.append(Suggestion("DECIMATE", f"Halve the triangles of {_n(len(dense), 'small, dense object')}",
                              "Adds a Decimate modifier you can tune", [o.name for o in dense], [o.name for o in dense],
                              saving=f"{sum(o.triangles for o in dense) // 2:,} triangles"))
    flat = [o for o in objs if o.active and o.triangles > 20000 and o.name in data
            and "ResoBuild Terrain" in data[o.name].modifiers and not data[o.name].reso_lod]
    if flat:
        out.append(Suggestion("LOD", f"Add LODs to {_n(len(flat), 'terrain')}", "Coarser in the distance", [o.name for o in flat],
                              [o.name for o in flat], saving="far triangles"))
    shadows = [o.name for o in objs if o.active and o.shadow_lights]
    if len(shadows) > 3:
        out.append(Suggestion("SHADOWS", f"Turn off shadows on {len(shadows)} lamps", "Their light shines through walls",
                              shadows, shadows, saving="render time"))
    hidden = [o for o in objs if not o.active and o.renderers]
    if hidden:
        shown = set().union(*(o.textures for o in report.objects if o.active))
        only = set().union(*(o.textures for o in hidden)) - shown
        saves = sum(report.textures[t].vram for t in only)
        if saves > 5e6:
            out.append(Suggestion("HIDDEN", f"{_n(len(hidden), 'hidden object')} still using memory",
                                  "Move them out of the collection if you don't need them", [], [o.name for o in hidden], saves))
    return out


def _map_vram(size: int, occlusion: bool = False) -> int:
    """A baked map as sync sends it (see Syncer._baked_members): uncompressed up to sync.RAW_MAPS, else light as BC7
    (1 byte per pixel) below sync.BC7_BELOW, and larger light maps and all occlusion as BC1 (opaque: half a byte)."""
    half = occlusion or size >= sync.BC7_BELOW
    return int(size * size * (4 if size <= sync.RAW_MAPS else 0.5 if half else 1) * MIPMAPS)


BUTTONS = {"LINEAR": "Set to Linear", "SHRINK": "Shrink", "SHARE": "Bake Shared", "ONE_FILTER": "Use Linear", "NO_AO": "Remove", "DECIMATE": "Decimate",
           "LOD": "Add LODs", "SHADOWS": "Turn Off"}   # HIDDEN only selects


# ------------------------------------------------------------------------------------------- doing it
def _nodes(report, images):
    """The Image Texture nodes sync reads these images from, with their materials."""
    mats = set().union(*(t.materials for t in report.textures.values() if t.images & images))
    for name in sorted(mats):
        mat = bpy.data.materials.get(name)
        node = convert.texture_node(mat) if mat is not None and mat.library is None else None
        if node is not None and node.image.name in images:
            yield mat, node


def _refresh_blends(mats):
    """Blended terrains preview copies of their layer materials."""
    from . import splat
    for o in bpy.data.objects:
        if o.type == "MESH" and o.reso_surface.blend and any(convert.slot_material(s) in mats for s in o.material_slots):
            splat.schedule(o)


def apply(context, report, s: Suggestion, log=print) -> str:
    objs = [bpy.data.objects[n] for n in s.items if n in bpy.data.objects]
    if s.key == "LINEAR":
        done = list(_nodes(report, set(s.items)))
        for _, node in done:
            node.interpolation = "Linear"
        _refresh_blends({m for m, _ in done})
        return f"{len({n.image for _, n in done})} textures set to Linear"
    if s.key == "SHRINK":
        small = {}
        by_image = {i: t for t in report.textures.values() for i in t.images}
        done = list(_nodes(report, set(s.items)))
        for _, node in done:
            img = node.image
            if img not in small:
                t = by_image[img.name]
                w, h = (max(v >> halvings(t), 1) for v in img.size)
                new = small[img] = img.copy()
                new.name = f"{img.name} {w}x{h}"
                new.scale(w, h)
                new.pack()
                img.use_fake_user = True  # keep the original in the .blend
            node.image = small[img]
        _refresh_blends({m for m, _ in done})
        return f"{len(small)} textures shrunk; the originals stay in the file"
    if s.key == "SHARE":
        scene = context.scene
        group = [bpy.data.objects[n] for n in s.objects if n in bpy.data.objects]
        own = next(filter(None, (lightgroups.group_of(scene, o) for o in group)), None)
        if own is None:
            own = lightgroups.add_group(scene, group, group[0].name,
                                        ao=any(i.ao for o in group for i in o.reso_lightmaps))
        own.layout, own.split, own.size = "TEXTURE", False, "4096"  # the next Bake Lighting does the same
        lightbake.bake(context, group, 4096, own.samples, own.sky, own.ao, own.ao_distance, log, "TEXTURE", own.name)
        return f"{len(group)} object(s) now share one light map"
    if s.key == "ONE_FILTER":
        for o in objs:
            if o.reso_lightmap:
                o.reso_lightmap.reso_light_filter = "LINEAR"
        return "Baked maps are Linear on every material"
    if s.key == "NO_AO":
        for o in objs:
            lightbake.remove_occlusion(o)
            own = lightgroups.group_of(context.scene, o)
            if own:
                own.ao = False  # or the next Bake Lighting would bring it back
        return f"Removed baked occlusion from {len(objs)} object(s)"
    if s.key == "DECIMATE":
        for o in objs:
            m = o.modifiers.new(DECIMATE, "DECIMATE")
            m.ratio = 0.5
        return f"Added a Decimate modifier to {len(objs)} object(s)"
    if s.key == "LOD":
        for o in objs:
            o.reso_chunk = o.reso_chunk or 16.0
            o.reso_lod = 2
        return f"2 LOD levels on {len(objs)} terrain(s)"
    if s.key == "SHADOWS":
        for o in objs:
            o.data.reso_light_shadows = False
        return f"Shadows off on {len(objs)} lamp(s)"
    raise ValueError(f"nothing to apply for {s.key}")


# ------------------------------------------------------------------------------------------- operators, panel
def _find(context, key, item):
    from . import diagnostics
    r = diagnostics._reports.get(context.scene.name)
    if r is None:
        return None, None
    return r, next((s for s in suggestions(r, diagnostics._names(context)) if s.key == key and s.title == item), None)


class RESOBUILD_OT_optimize(bpy.types.Operator):
    bl_idname = "resobuild.optimize"
    bl_label = "Apply Suggestion"
    bl_options = {"REGISTER", "UNDO"}
    key: bpy.props.StringProperty(options={"HIDDEN"})
    title: bpy.props.StringProperty(options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    @classmethod
    def description(cls, context, properties):
        _, s = _find(context, properties.key, properties.title)
        if s is None:
            return "Apply this suggestion"
        more = {"SHRINK": ". Uses smaller copies; the originals stay in the file",
                "SHARE": ". Blender doesn't respond while it bakes, which can take minutes"}.get(s.key, "")
        return f"{s.title}. {s.effect}{more}"

    def invoke(self, context, event):
        if self.key == "SHARE":
            return context.window_manager.invoke_confirm(self, event)
        return self.execute(context)

    def execute(self, context):
        from . import diagnostics
        r, s = _find(context, self.key, self.title)
        if s is None:
            self.report({"WARNING"}, "This suggestion is out of date; click Analyze Again")
            return {"CANCELLED"}
        try:
            msg = apply(context, r, s, lambda m: self.report({"WARNING"}, m))
        except (ValueError, RuntimeError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        diagnostics.refresh(context)
        self.report({"INFO"}, msg + "; Sync sends the change")
        return {"FINISHED"}


class RESOBUILD_OT_optimize_select(bpy.types.Operator):
    bl_idname = "resobuild.optimize_select"
    bl_label = "Select Objects"
    bl_description = "Select the objects this is about"
    bl_options = {"REGISTER", "UNDO"}
    key: bpy.props.StringProperty(options={"HIDDEN"})
    title: bpy.props.StringProperty(options={"HIDDEN"})

    def execute(self, context):
        from . import diagnostics
        _, s = _find(context, self.key, self.title)
        if s is None or not diagnostics.select(context, s.objects):
            self.report({"WARNING"}, "Those objects are hidden or gone")
            return {"CANCELLED"}
        return {"FINISHED"}


def draw(layout, report, names):
    found = suggestions(report, names)
    box = layout.box().column()
    if not found:
        box.label(text="No suggestions", icon="CHECKMARK")
        return
    row = box.row()
    row.alert = True
    row.label(text=f"{len(found)} suggestion(s)", icon="LIGHT")
    for s in found:
        col = box.box().column(align=True)
        col.label(text=s.title, icon="RIGHTARROW_THIN")
        col.label(text=f"    {s.effect}")
        row = col.row(align=True)
        if s.key in BUTTONS:
            gain = f"saves ~{size_text(s.saves)}" if s.saves else f"saves {s.saving}"
            op = row.operator("resobuild.optimize", text=f"{BUTTONS[s.key]} ({gain})")
            op.key, op.title = s.key, s.title
        else:
            row.label(text=f"    ~{size_text(s.saves)}")
        op = row.operator("resobuild.optimize_select", text="", icon="RESTRICT_SELECT_OFF")
        op.key, op.title = s.key, s.title


classes = (RESOBUILD_OT_optimize, RESOBUILD_OT_optimize_select)
