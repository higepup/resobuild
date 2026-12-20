"""Diagnostics: what the synced collection costs in Resonite (textures, baked light, meshes, lights).

The numbers come from a dry run of the sync itself: `DrySyncer` converts everything like a first sync does, but talks to
an empty pretend world and writes down what it would have sent. So shared textures count once, and filtering,
compression, chunks, LODs, instances and baked materials are all as Resonite gets them. No connection is needed.

Video memory is an estimate of what Resonite allocates: uncompressed textures take 4 bytes per pixel. Compressed ones
take what sync asks for (BC7: 1 byte), else what Resonite picks from the pixels: BC1 (1/2 byte) when every pixel is
opaque, also in a file with an alpha channel, and BC3 (1 byte) otherwise. Plus a third for mipmaps. Resonite users can
also lower their texture size limit.
"""
from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass, field

import bpy
import numpy as np

from . import convert, lamps, lightbake, splat, sync, vertexlight
from .link import Link

KINDS = ("Textures", "Baked light", "Baked occlusion", "Blend maps")
_KIND_OF_MEMBER = {"EmissiveMap": "Baked light", "OcclusionMap": "Baked occlusion", "ColorMap": "Blend maps",
                   "PackedHeightMap": "Blend maps"}
MIPMAPS = 4 / 3
BYTES_PER_PIXEL = {"RGBA32": 4, "BC1": 0.5, "BC3": 1, "BC7": 1}


# ------------------------------------------------------------------------------------------- results
@dataclass
class Texture:
    name: str
    width: int
    height: int
    alpha: bool          # the file has an alpha channel
    uncompressed: bool
    file_bytes: int
    kind: str = "Textures"
    images: set = field(default_factory=set)      # names of the Blender images it comes from (identical ones share it)
    density: float | None = None   # pixels per metre where it is stretched the most (0: no UVs)
    materials: set = field(default_factory=set)   # names of the Blender materials showing it
    opaque: bool | None = None     # every pixel is opaque (None: not known, the alpha channel decides)
    preferred: str | None = None   # the compressed format sync asks for (PreferredFormat), as in BYTES_PER_PIXEL

    @property
    def picked(self) -> str:
        """The format Resonite picks when compressing it by itself."""
        return "BC1" if self.opaque or (self.opaque is None and not self.alpha) else "BC3"

    @property
    def format(self) -> str:
        return "RGBA32" if self.uncompressed else self.preferred or self.picked

    @property
    def vram(self) -> int:
        return int(self.width * self.height * BYTES_PER_PIXEL[self.format] * MIPMAPS)

    @property
    def vram_smooth(self) -> int:
        """Its memory with Linear filtering, so compressed."""
        return int(self.width * self.height * BYTES_PER_PIXEL[self.preferred or self.picked] * MIPMAPS)


@dataclass
class ObjectCost:
    name: str
    active: bool = True
    triangles: int = 0       # at full detail, instances counted every time
    draws: int = 0           # one per material of every renderer, at full detail
    renderers: int = 0
    meshes: dict = field(default_factory=dict)      # digest -> bytes, LOD levels included
    textures: set = field(default_factory=set)      # texture tags
    lights: int = 0
    shadow_lights: int = 0
    colliders: int = 0


@dataclass
class Report:
    textures: dict                    # tag -> Texture
    objects: list
    materials: int
    when: str
    seconds: float

    def pick(self, names=None) -> list:
        return [o for o in self.objects if names is None or o.name in names]

    def textures_of(self, objects) -> list:
        tags = set().union(*(o.textures for o in objects)) if objects else set()
        return sorted((self.textures[t] for t in tags), key=lambda t: (-t.vram, t.name))

    def users(self, texture) -> list:
        """Names of the objects showing a texture."""
        return [o.name for o in self.objects if any(self.textures[t] is texture for t in o.textures)]


_opaque: dict[str, bool] = {}   # content hash -> every pixel is opaque


def opaque(path: str, alpha: bool, image=None) -> bool | None:
    """Whether every pixel of a texture file is opaque: known for files without an alpha channel and the PNGs the
    add-on writes itself; else read from the Blender image it comes from (None without one)."""
    if not alpha:
        return True
    if path in convert.opaque_files:
        return convert.opaque_files[path]
    if image is None or not image.has_data and not image.size[0]:
        return None
    key = sync._file_hash(path)
    if key not in _opaque:
        px = np.empty(image.size[0] * image.size[1] * image.channels, np.float32)
        image.pixels.foreach_get(px)
        _opaque[key] = image.channels < 4 or bool(px[3::image.channels].min(initial=1.0) >= 1 - 0.5 / 255)
    return _opaque[key]


def image_info(path: str) -> tuple[int, int, bool]:
    """(width, height, has an alpha channel) from a PNG or JPEG file's header."""
    with open(path, "rb") as fh:
        head = fh.read(26)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", head[16:24])
            alpha = head[25] in (4, 6)
            fh.seek(8)
            while not alpha:  # palette images can have transparency in a chunk before the pixels
                size, kind = struct.unpack(">I4s", fh.read(8).ljust(8, b"\0"))
                if kind in (b"IDAT", b"IEND", b"\0\0\0\0"):
                    break
                alpha = kind == b"tRNS"
                fh.seek(size + 4, 1)
            return w, h, alpha
        fh.seek(2)
        while True:
            mark = fh.read(4)
            if len(mark) < 4 or mark[0] != 0xFF:
                raise ValueError(f"not a PNG or JPEG file: {path}")
            if 0xC0 <= mark[1] <= 0xCF and mark[1] not in (0xC4, 0xC8, 0xCC):
                _, h, w = struct.unpack(">BHH", fh.read(5))
                return w, h, False
            fh.seek(struct.unpack(">H", mark[2:])[0] - 2, 1)


# ------------------------------------------------------------------------------------------- the dry run
class _EmptyWorld(Link):
    """Stands in for the connection: a world with nothing in it, so everything would have to be sent."""

    def __init__(self):  # noqa: D401 - no socket
        self.url = "dry run"
        self._id_prefix, self._id_counter = "DRY", 0

    def get_slot(self, slot_id="Root", depth=0, components=False) -> dict:
        return {"id": slot_id, "children": [], "components": []}

    def request(self, msg, payload=None, check=True):
        raise AssertionError("a dry run sends nothing")

    def close(self):
        pass


class DrySyncer(sync.Syncer):
    def __init__(self, log=print):
        super().__init__(_EmptyWorld(), log)
        self.found: dict[str, Texture] = {}          # tag -> texture
        self.material_textures: dict[str, set] = {}  # material component -> texture tags
        self.costs: dict[str, ObjectCost] = {}

    def _filter(self, type_name, members):
        return members

    def flush(self):
        self.pending_textures, self.pending_meshes = [], []
        self.q = self.link.queue()

    def _watch(self, tag, cid):
        pass  # nothing is loaded, so there is nothing to watch

    def texture(self, img, point):
        cid = super().texture(img, point)
        self.found[self._tex_tag_of(cid)].images.add(img.name)
        return cid

    def texture_file(self, path, name, point, clamp=False, compress=False, fmt=None, exact=False):
        cid = super().texture_file(path, name, point, clamp, compress, fmt, exact)
        tag = self._tex_tag_of(cid)
        if tag not in self.found:
            w, h, alpha = image_info(path)
            raw = (point or clamp) and not compress
            # the Blender image of the same name, if any: textures and baked maps are sent under their image's name
            self.found[tag] = Texture(name, w, h, alpha, raw, os.path.getsize(path),
                                      opaque=None if raw else opaque(path, alpha, bpy.data.images.get(name)),
                                      preferred=None if raw or not fmt else fmt.split("_")[0])
        return cid

    def add(self, slot, type_name, members=None):
        cid = super().add(slot, type_name, members)
        by_id = {c: t for t, c in self.textures.items()}
        for key, value in (members or {}).items():
            tag = by_id.get(value.get("targetId")) if isinstance(value, dict) else None
            if tag:
                self.material_textures.setdefault(cid, set()).add(tag)
                if not type_name.startswith("PBS_VertexColor"):  # its emission map is the albedo texture itself
                    self.found[tag].kind = _KIND_OF_MEMBER.get(key, self.found[tag].kind)
        return cid

    def _note_use(self, m, mat_uids, per_metre):
        """Remember which Blender materials show a texture, and how far it is stretched."""
        tags = self.material_textures.get(self.material(m, mat_uids.get(m, "default")), ())
        splats = isinstance(m, splat.SplatSet)
        sources = m.mats if splats else [m.mat if isinstance(m, (lightbake.BakedMaterial, vertexlight.LitMaterial)) else m]
        for t in (self.found[x] for x in tags):
            if t.kind != "Textures":
                continue
            t.materials |= {s.name for s in sources if s is not None}
            d = 0.0 if splats else per_metre * (t.width * t.height) ** 0.5
            t.density = d if t.density is None else min(t.density, d)

    def sync_object(self, obj, uid, parent_slot_id, parent_world, mat_uids, depsgraph, force):
        first = len(self.jobs)
        sid = super().sync_object(obj, uid, parent_slot_id, parent_world, mat_uids, depsgraph, force)
        cost = self._cost(obj.name, sync.is_active(obj), first, mat_uids, obj.matrix_world.median_scale)
        light = lamps.live_light(obj)
        if light:
            cost.lights, cost.shadow_lights = 1, int(light["shadows"])
        return sid

    def sync_merged(self, plan, mat_uids, depsgraph, force):
        """A merged atlas group counts as one object, named after its slot."""
        first = len(self.jobs)
        sid = super().sync_merged(plan, mat_uids, depsgraph, force)
        if sid is not None:
            self._cost(f"{plan.name} (merged)", True, first, mat_uids, 1.0)
        return sid

    def _cost(self, name, active, first, mat_uids, scale) -> ObjectCost:
        """What the jobs queued from `first` on cost, as one object's."""
        cost = self.costs[name] = ObjectCost(name, active)
        for job in self.jobs[first:]:
            cost.colliders += bool(job.box) + bool(job.data and job.kind == "mesh")
            if not job.data:
                continue
            cost.meshes[job.data.digest] = len(job.data.payload)
            if job.collider is not None:
                cost.meshes[job.collider.digest] = len(job.collider.payload)
            for data, _ in job.lods:
                cost.meshes[data.digest] = len(data.payload)
            if job.collision_only:
                continue
            cost.renderers += 1
            cost.triangles += job.data.triangle_count
            cost.draws += len(job.mats)
            for m in job.mats + [m for _, mats in job.lods for m in mats]:
                cid = self.material(m, mat_uids.get(m, "default"))
                cost.textures |= self.material_textures.get(cid, set())
            for m, per_metre in zip(job.mats, uv_density(job.data)):
                self._note_use(m, mat_uids, per_metre / max(scale, 1e-9))
        return cost


def uv_density(data) -> list[float]:
    """Texture repeats per metre (object space) of each submesh: the square root of its UV area over its area."""
    h, n = data.header, data.vertex_count
    if not h["uvChannelDimensions"]:
        return [0.0] * len(h["submeshes"])
    pos = np.frombuffer(data.payload, "<f4", n * 3).reshape(-1, 3)
    at = n * 24 + (n * 16 if h["hasColors"] else 0)
    uv = np.frombuffer(data.payload, "<f4", n * 2, at).reshape(-1, 2)
    at += n * 8 * len(h["uvChannelDimensions"])
    out = []
    for s in h["submeshes"]:
        tris = np.frombuffer(data.payload, "<i4", s["triangleCount"] * 3, at).reshape(-1, 3)
        at += tris.nbytes
        p, t = pos[tris].astype(np.float64), uv[tris].astype(np.float64)
        area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        out.append(float(np.sqrt(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / area)) if area > 0 else 0.0)
    return out


def analyze(collection, log=print) -> Report:
    """Measure what a sync of this collection would put into Resonite."""
    from . import scatter
    start = time.perf_counter()
    dry = DrySyncer(log)
    try:
        dry.run(collection, scatter.settled_depsgraph())
    finally:
        sync._CACHE.pop((dry.link.url, collection.name), None)  # nothing was sent, so there is nothing to reuse
    used = set().union(*(c.textures for c in dry.costs.values())) if dry.costs else set()
    return Report({t: dry.found[t] for t in used}, sorted(dry.costs.values(), key=lambda c: -c.triangles),
                  len(dry.mat_done), time.strftime("%H:%M"), round(time.perf_counter() - start, 1))


# ------------------------------------------------------------------------------------------- text
def size_text(n: float) -> str:
    return f"{n / 1e6:.0f} MB" if n >= 1e7 else f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.0f} KB"


def summary(report: Report, names=None) -> dict:
    """Totals over all objects, or the named ones. Meshes and textures they share count once."""
    objs = report.pick(names)
    tex = report.textures_of(objs)
    meshes = {d: n for o in objs for d, n in o.meshes.items()}
    out = {"kinds": {k: (sum(t.kind == k for t in tex), sum(t.vram for t in tex if t.kind == k)) for k in KINDS},
           "textures": (len(tex), sum(t.vram for t in tex)), "meshes": (len(meshes), sum(meshes.values())),
           "objects": len(objs)}
    for key in ("triangles", "draws", "renderers", "lights", "shadow_lights", "colliders"):
        out[key] = sum(getattr(o, key) for o in objs if o.active or key == "colliders")
    return out


def as_text(report: Report, names=None) -> str:
    """The whole report as plain text."""
    s = summary(report, names)
    lines = [f"ResoBuild diagnostics, {report.when}" + (", selected objects" if names is not None else ""),
             "Video memory is an estimate.", "",
             f"Textures in all: {s['textures'][0]}, {size_text(s['textures'][1])}"]
    lines += [f"  {k}: {n}, {size_text(v)}" for k, (n, v) in s["kinds"].items() if n]
    lines += [f"Meshes: {s['meshes'][0]}, {size_text(s['meshes'][1])}",
              f"Triangles: {s['triangles']:,}", f"Draw calls: {s['draws']:,}", f"Renderers: {s['renderers']:,}",
              f"Lights: {s['lights']} ({s['shadow_lights']} with shadows)", f"Colliders: {s['colliders']:,}"]
    from . import optimize
    found = optimize.suggestions(report, names)
    if found:
        lines += ["", "Suggestions:"] + [f"  {x.title} (saves {f'~{size_text(x.saves)}' if x.saves else x.saving}). "
                                         f"{x.effect}" for x in found]
    lines += ["", "Textures (video memory, size, format in Resonite, kind, name, used by):"]
    for t in report.textures_of(report.pick(names)):
        users = report.users(t)
        lines.append(f"  {size_text(t.vram):>8}  {t.width} x {t.height}  {t.format}  {t.kind}  {t.name}  "
                     f"[{', '.join(users[:5])}{f' and {len(users) - 5} more' if len(users) > 5 else ''}]")
    lines += ["", "Objects (triangles, draw calls, texture memory, name; shared textures count for each):"]
    for o in report.pick(names):
        if o.renderers:
            lines.append(f"  {o.triangles:>9,}  {o.draws:>4}  "
                         f"{size_text(sum(t.vram for t in report.textures_of([o]))):>8}  {o.name}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------- operators, panel
_reports: dict[str, Report] = {}   # scene name -> last report; not saved with the .blend


def _names(context):
    """The objects the panel is limited to (None: all)."""
    return {o.name for o in context.selected_objects} if context.scene.reso_diag_selected else None


def refresh(context, log=print) -> Report:
    """Analyze the scene's collection again, for the panel."""
    scene = context.scene
    _reports[scene.name] = r = analyze(scene.reso_collection or scene.collection, log)
    return r


def select(context, names) -> bool:
    """Select just these objects, as far as they are visible."""
    objs = [o for o in (context.view_layer.objects.get(n) for n in names) if o is not None and o.visible_get()]
    if objs:
        for o in list(context.selected_objects):
            o.select_set(False)
        for o in objs:
            o.select_set(True)
        context.view_layer.objects.active = objs[0]
    return bool(objs)


class RESOBUILD_OT_analyze(bpy.types.Operator):
    bl_idname = "resobuild.analyze"
    bl_label = "Analyze"
    bl_description = ("Measure what the collection takes in Resonite: texture memory, baked light, meshes, lights. "
                      "Nothing is sent. Takes about as long as Rebuild all without the upload")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        notes = []
        r = refresh(context, notes.append)
        for n in notes:
            self.report({"WARNING"}, n)
        s = summary(r)
        self.report({"INFO"}, f"{s['textures'][0]} textures, {size_text(s['textures'][1])} of video memory; "
                              f"{s['triangles']:,} triangles ({r.seconds} s)")
        return {"FINISHED"}


class RESOBUILD_OT_diag_copy(bpy.types.Operator):
    bl_idname = "resobuild.diag_copy"
    bl_label = "Copy Full Report"
    bl_description = "Copy the report with every texture and object as text"

    def execute(self, context):
        r = _reports.get(context.scene.name)
        if r is None:
            return {"CANCELLED"}
        context.window_manager.clipboard = as_text(r, _names(context))
        self.report({"INFO"}, "Report copied")
        return {"FINISHED"}


class RESOBUILD_OT_diag_select(bpy.types.Operator):
    bl_idname = "resobuild.diag_select"
    bl_label = "Select Objects"
    bl_description = "Select the objects that use this texture"
    bl_options = {"REGISTER", "UNDO"}
    tag: bpy.props.StringProperty(options={"HIDDEN"})

    def execute(self, context):
        r = _reports.get(context.scene.name)
        if r is None or self.tag not in r.textures:
            return {"CANCELLED"}
        if not select(context, r.users(r.textures[self.tag])):
            self.report({"WARNING"}, "The objects using it are hidden")
            return {"CANCELLED"}
        return {"FINISHED"}


class RESOBUILD_PT_diagnostics(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ResoBuild"
    bl_label = "Diagnostics"
    bl_parent_id = "RESOBUILD_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        from . import optimize
        r = _reports.get(context.scene.name)
        if r is not None:
            n = len(optimize.suggestions(r, _names(context)))
            if n:
                self.layout.label(text=str(n), icon="LIGHT")

    def draw(self, context):
        from . import optimize, ui
        layout, scene = self.layout, context.scene
        r = _reports.get(scene.name)
        row = layout.row()
        row.scale_y = 1.3
        row.operator("resobuild.analyze", icon="VIEWZOOM", text="Analyze Again" if r else "Analyze")
        if r is None:
            ui.hint(layout, "Counts what the world will cost, without syncing")
            return
        row = layout.row()
        row.prop(scene, "reso_diag_selected")
        row.label(text=f"as of {r.when}")
        names = _names(context)
        s = summary(r, names)

        def line(col, name, value, icon="NONE"):
            split = col.split(factor=0.5)
            split.label(text=name, icon=icon)
            split.label(text=value)

        optimize.draw(layout, r, names)

        box = ui.section(layout, "Cost", "INFO").column(align=True)
        line(box, "Texture memory", f"~{size_text(s['textures'][1])} ({s['textures'][0]})", "TEXTURE")
        for k, (n, v) in s["kinds"].items():
            if n:
                line(box, f"    {k}", f"{size_text(v)} ({n})")
        line(box, "Meshes", f"{size_text(s['meshes'][1])} ({s['meshes'][0]})", "MESH_DATA")
        line(box, "Triangles", f"{s['triangles']:,}", "MESH_ICOSPHERE")
        line(box, "Draw calls", f"{s['draws']:,}", "MATERIAL")
        line(box, "Lights", f"{s['lights']} ({s['shadow_lights']} with shadows)", "LIGHT")
        line(box, "Colliders", f"{s['colliders']:,}", "MOD_PHYSICS")

        tex = r.textures_of(r.pick(names))
        tags = {id(t): tag for tag, t in r.textures.items()}
        col = ui.section(layout, "Largest textures (click to select their objects)", "TEXTURE").column(align=True)
        for t in tex[:scene.reso_diag_rows]:
            split = col.split(factor=0.68, align=True)
            split.operator("resobuild.diag_select", text=t.name, emboss=False).tag = tags[id(t)]
            split.label(text=f"{size_text(t.vram)}  {t.width}" + ("" if t.width == t.height else f" x {t.height}")
                        + f"  {t.format}")
        heavy = [o for o in r.pick(names) if o.active and o.triangles][:scene.reso_diag_rows]
        if heavy:
            col = layout.column(align=True)
            col.label(text="Most triangles")
            for o in heavy:
                split = col.split(factor=0.68, align=True)
                split.label(text=o.name)
                split.label(text=f"{o.triangles:,}")
        row = layout.row()
        row.prop(scene, "reso_diag_rows")
        row.operator("resobuild.diag_copy", icon="COPYDOWN", text="Copy All")


_classes = (RESOBUILD_OT_analyze, RESOBUILD_OT_diag_copy, RESOBUILD_OT_diag_select)


def register():
    S, P = bpy.types.Scene, bpy.props
    S.reso_diag_selected = P.BoolProperty(
        name="Selected Only", description="Only count the selected objects and the textures they use")
    S.reso_diag_rows = P.IntProperty(name="Rows", default=8, min=1, max=100, description="How many to list")
    from . import optimize
    for c in _classes + optimize.classes:
        bpy.utils.register_class(c)


def unregister():
    from . import optimize
    for c in reversed(_classes + optimize.classes):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.reso_diag_rows, bpy.types.Scene.reso_diag_selected
    _reports.clear()
