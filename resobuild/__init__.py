"""ResoBuild: build Resonite worlds in Blender and push them live over ResoniteLink."""

bl_info = {
    "name": "ResoBuild",
    "author": "resobuild contributors",
    "version": (0, 3, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > ResoBuild",
    "description": "Push a collection into a running Resonite world over ResoniteLink",
    "category": "Import-Export",
}

try:
    import bpy
except ImportError:  # imported outside Blender (e.g. python -m resobuild.link)
    bpy = None

if bpy is not None:
    import time

    from bpy.app.handlers import persistent
    from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

    def run_sync(context, force=False):
        """Sync the scene's chosen collection; returns (ok, message)."""
        from . import sync
        scene = context.scene
        notes = []
        try:
            stats = sync.sync(scene.reso_url, scene.reso_collection or scene.collection, log=notes.append, force=force)
        except (OSError, sync.LinkError) as e:
            return False, f"ResoniteLink: {e}", notes
        return True, "Synced: " + ", ".join(f"{k} {v}" for k, v in stats.items()), notes

    class RESOBUILD_OT_sync(bpy.types.Operator):
        bl_idname = "resobuild.sync"
        bl_label = "Sync"
        bl_description = "Send what changed in the chosen collection to the running Resonite world"
        force: BoolProperty(name="Rebuild all", description="Rebuild every object's components", default=False)

        def execute(self, context):
            ok, msg, notes = run_sync(context, self.force)
            for n in notes:
                self.report({"WARNING"}, n)
            context.scene.reso_status = msg
            self.report({"INFO"} if ok else {"ERROR"}, msg)
            return {"FINISHED"} if ok else {"CANCELLED"}

    def _target_objects(context):
        """The selected objects, the active one first (only the active one if nothing is selected)."""
        active = context.active_object
        objs = list(context.selected_objects) or [active] * (active is not None)
        return sorted(objs, key=lambda o: o != active)

    def _target_materials(context):
        """Every editable material of those objects, once each, in slot order."""
        from . import convert
        # slot_material: a blended terrain's slots hold preview materials; the layer materials are what counts
        mats = dict.fromkeys(m for o in _target_objects(context) for m in map(convert.slot_material, o.material_slots))
        return [m for m in mats if m is not None and m.library is None]

    class RESOBUILD_OT_pixel_setup(bpy.types.Operator):
        bl_idname = "resobuild.pixel_setup"
        bl_label = "Pixel-sharp textures"
        bl_description = ("Set every Image Texture node in all materials of the selected objects to Closest "
                          "interpolation (the active object's if nothing is selected)")
        bl_options = {"REGISTER", "UNDO"}

        def execute(self, context):
            from . import splat
            objs = _target_objects(context)
            mats = [m for m in _target_materials(context) if m.node_tree]
            n = 0
            for mat in mats:
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE":
                        node.interpolation = "Closest"
                        n += 1
            for o in objs:
                if o.type == "MESH" and o.reso_surface.blend:
                    splat.schedule(o)  # its preview copies the layer materials' interpolation
            self.report({"INFO"}, f"{n} texture node(s) in {len(mats)} material(s) set to Closest")
            return {"FINISHED"}

    _MATERIAL_SETTINGS = (("reso_unlit", "Unlit"), ("reso_cutout", "Cutout"), ("reso_alpha", "Transparent"),
                          ("reso_pan", "Scroll"))

    class RESOBUILD_OT_material_setting(bpy.types.Operator):
        bl_idname = "resobuild.material_setting"
        bl_label = "Set on all materials"
        bl_options = {"REGISTER", "UNDO"}
        setting: EnumProperty(name="Setting", items=[(k, label, "") for k, label in _MATERIAL_SETTINGS])
        value: BoolProperty(name="On", default=True)
        source: StringProperty(name="Copy From", options={"HIDDEN"},
                               description="Material whose scroll values the others get (empty: each keeps its own)")

        @classmethod
        def description(cls, context, properties):
            if properties.source:
                return (f"Scroll all materials of the selected objects like {properties.source}: "
                        "same speed, repeat and ping pong")
            label = dict(_MATERIAL_SETTINGS)[properties.setting]
            return f"Turn {label} {'on' if properties.value else 'off'} for all materials of the selected objects"

        def execute(self, context):
            from . import convert, pan
            mats = _target_materials(context)
            if self.setting == "reso_pan" and self.value:
                mats = [m for m in mats if convert.texture_node(m)]  # nothing to scroll without an image
                pan.copy_settings(next((m for m in mats if m.name == self.source), None), mats)
            for m in mats:
                setattr(m, self.setting, self.value)
            self.report({"INFO"}, f"{dict(_MATERIAL_SETTINGS)[self.setting]} {'on' if self.value else 'off'} "
                                  f"for {len(mats)} material(s)")
            return {"FINISHED"}

    class RESOBUILD_OT_add_terrain(bpy.types.Operator):
        bl_idname = "resobuild.add_terrain"
        bl_label = "Add Terrain"
        bl_description = ("Sculptable low-poly terrain: noise height, terraces, flat shading, pixel UVs, "
                          "ground/cliff materials by slope. Tweak it in the modifier panel")
        bl_options = {"REGISTER", "UNDO"}
        size: FloatProperty(name="Size", default=64.0, min=1.0, unit="LENGTH", description="Width and depth")
        cell: FloatProperty(name="Cell", default=1.0, min=0.05, unit="LENGTH",
                            description="Grid spacing; one quad per cell")
        chunk: FloatProperty(name="Chunk Size", default=16.0, min=0.0, unit="LENGTH",
                             description="Split into chunks of this size when syncing (0: one mesh)")
        px: IntProperty(name="Pixels per Tile", default=16, min=2, max=1024,
                        description="Resolution of the placeholder textures")
        tile: FloatProperty(name="Tile Size", default=1.0, min=0.01, unit="LENGTH",
                            description="Metres per texture repeat; pixels per metre = Pixels per Tile / Tile Size")
        height: FloatProperty(name="Height", default=20.0, min=0.0, unit="LENGTH")
        terrace: FloatProperty(name="Terrace Step", default=2.0, min=0.0, unit="LENGTH", description="0: smooth")
        seed: FloatProperty(name="Seed", default=0.0)
        preset: EnumProperty(name="Preset", default="PLATEAUS", items=[
            ("PLATEAUS", "Terraced Plateaus", ""), ("ROLLING", "Rolling Hills", ""),
            ("MOUNTAINS", "Eroded Mountains", ""), ("ISLAND", "Island", ""), ("CANYON", "Canyon Lands", ""),
            ("NONE", "Modifier noise only", "No layer stack; the modifier's own noise shapes the terrain")])

        def execute(self, context):
            from . import stack, surface, terrain
            if context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            obj = terrain.add_terrain(context, self.size, self.cell, self.chunk, self.px, self.height, self.terrace,
                                      self.seed, self.tile)
            surface.add_default_layers(obj, self.px)
            if self.preset != "NONE":
                obj.reso_stack.seed = int(self.seed)
                stack.apply_preset(obj, self.preset)
            obj.location = context.scene.cursor.location
            for o in context.view_layer.objects.selected:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            return {"FINISHED"}

    def _menu_add(self, context):
        self.layout.operator("resobuild.add_terrain", icon="RNDCURVE")

    # ------------------------------------------------------------------ auto-sync
    _auto = {"last_edit": 0.0, "timer": False, "busy": False}
    _RELEVANT = None

    @persistent
    def _on_depsgraph(scene, depsgraph):
        from . import convert as _convert, sync as _sync
        if _convert.measuring_shapes:  # a sync is moving shape keys to measure them; nothing was edited
            return
        _sync.note_updates(depsgraph)  # change tracking for every sync, auto or manual
        from . import scatter as _scatter, splat as _splat, viz as _viz
        _viz.note_updates(depsgraph)
        _splat.note_updates(depsgraph)  # blend previews follow terrain edits
        _scatter.note_updates(depsgraph)  # spacing follows the size of the scattered objects
        if _auto["busy"] or not getattr(scene, "reso_auto", False):
            return
        # the Resonite World collection's stand-ins are never synced: a fetch or a move there needs no sync
        if not any(isinstance(u.id, _RELEVANT) and not u.id.original.get("rb_world") for u in depsgraph.updates):
            # hiding with the eye icon only sends a scene update: sync when viewport visibility changed
            vis = _sync.visibility_signature(scene)
            if vis == _auto.get("vis"):
                return
            _auto["vis"] = vis
        _auto["last_edit"] = time.monotonic()
        if not _auto["timer"]:
            _auto["timer"] = True
            bpy.app.timers.register(_auto_tick, first_interval=0.4)

    @persistent
    def _on_load(*_):
        from . import lightgroups as _lightgroups, sync as _sync
        _sync.forget()  # another file's edits and what it sent
        _lightgroups.upgrade()

    def _auto_tick():
        ctx = bpy.context
        scene = ctx.scene
        if not getattr(scene, "reso_auto", False):
            _auto["timer"] = False
            return None
        if time.monotonic() - _auto["last_edit"] < 0.4:
            return 0.2   # still editing
        if ctx.mode != "OBJECT":
            return 0.5   # edit/sculpt/paint mode: wait until back in Object mode
        _auto["busy"] = True
        try:
            ok, msg, _ = run_sync(ctx)
        finally:
            _auto["busy"] = False
            _auto["timer"] = False
        scene.reso_status = msg
        if not ok:
            scene.reso_auto = False
            print("ResoBuild auto-sync stopped:", msg)
        return None

    # ------------------------------------------------------------------ UI
    def _draw_materials(layout, context):
        """Every material of the selected objects with its own settings; with several, a row above sets them all
        and the list folds away."""
        from . import convert, lightbake, pan
        mats = _target_materials(context)
        if len(mats) > 1:
            col = layout.column(align=True)
            col.label(text=f"All {len(mats)} materials", icon="MATERIAL")
            row = col.row(align=True)
            for key, label in _MATERIAL_SETTINGS:
                able = [m for m in mats if key != "reso_pan" or convert.texture_node(m)]
                on = bool(able) and all(getattr(m, key) for m in able)
                op = row.operator("resobuild.material_setting", text=label, depress=on)
                op.setting, op.value, op.source = key, not on, ""
            if not lightbake.fold(layout, context.scene, "reso_show_materials", "Each material"):
                return
        for m in mats:
            col = layout.column(align=True)
            col.label(text=m.name, icon_value=layout.icon(m))
            row = col.row(align=True)
            for key, label in _MATERIAL_SETTINGS:
                row.prop(m, key, text=label, toggle=True)
            if m.reso_pan:
                pan.draw(col, m)
                if len(mats) > 1 and convert.texture_node(m):
                    op = col.operator("resobuild.material_setting", text="Use this scroll for all", icon="DUPLICATE")
                    op.setting, op.value, op.source = "reso_pan", True, m.name

    class RESOBUILD_PT_panel(bpy.types.Panel):
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "ResoBuild"
        bl_label = "ResoBuild"

        def draw(self, context):
            layout, scene = self.layout, context.scene
            col = layout.column()
            col.prop(scene, "reso_url", text="Link")
            col.prop(scene, "reso_collection", text="Collection")
            row = col.row(align=True)
            row.operator("resobuild.sync", icon="EXPORT").force = False
            row.operator("resobuild.sync", text="Rebuild all", icon="FILE_REFRESH").force = True
            col.prop(scene, "reso_auto", text="Auto-sync on edit")
            col.operator("resobuild.add_terrain", icon="RNDCURVE")
            if scene.reso_status:
                col.label(text=scene.reso_status)
            obj = context.active_object
            if obj:
                box = layout.box()
                box.label(text=obj.name, icon="OBJECT_DATA")
                box.prop(obj, "reso_collider")
                box.prop(obj, "reso_chunk")
                if obj.reso_chunk > 0:
                    r = box.row(align=True)
                    r.prop(obj, "reso_lod")
                    r.prop(obj, "reso_lod_cull")
                box.operator("resobuild.pixel_setup", icon="TEXTURE")
                _draw_materials(box, context)
            if obj and obj.type in {"MESH", "CURVE"}:
                from . import surface
                surface.draw_brush(layout, obj)
            if obj and obj.type == "MESH" and (obj.reso_surface.layers or obj.modifiers.get("ResoBuild Terrain")):
                from . import stack
                stack.draw(layout, obj)
                from . import viz
                viz.draw_panel(layout, context)
                from . import surface
                surface.draw(layout, obj)
                row = layout.row(align=True)
                row.operator("resobuild.add_scatter", icon="PARTICLES")
                row.operator("resobuild.add_water", icon="MOD_OCEAN")
                row = layout.row(align=True)
                row.operator("resobuild.populate", icon="OUTLINER_OB_POINTCLOUD")
                row.operator("resobuild.add_assets", icon="MESH_CONE")
            if obj and obj.type == "MESH" and obj.reso_scatter.terrain is not None:
                from . import scatter
                scatter.draw(layout, obj)

    _classes = (RESOBUILD_OT_sync, RESOBUILD_OT_pixel_setup, RESOBUILD_OT_material_setting,
                RESOBUILD_OT_add_terrain, RESOBUILD_PT_panel)
    _props = []

    def _prop(owner, name, value):
        setattr(owner, name, value)
        _props.append((owner, name))

    def register():
        global _RELEVANT
        T = bpy.types
        _RELEVANT = (T.Object, T.Mesh, T.Material, T.Image, T.Collection, T.Curve, T.NodeTree, T.Light)
        _prop(T.Scene, "reso_url", StringProperty(name="ResoniteLink URL", default="ws://localhost:23893",
              description="Shown in Resonite's Session dash when ResoniteLink is enabled"))
        _prop(T.Scene, "reso_collection", PointerProperty(type=T.Collection, name="Collection",
              description="What to sync (empty: the whole scene)"))
        _prop(T.Scene, "reso_auto", BoolProperty(name="Auto-sync", default=False,
              description="Sync shortly after each edit (waits while you are in Edit/Sculpt/Paint mode)"))
        _prop(T.Scene, "reso_show_materials", BoolProperty(name="Each Material", default=False,
              description="Show the settings of every material of the selected objects"))
        _prop(T.Scene, "reso_status", StringProperty(name="Status", options={"SKIP_SAVE"}))
        _prop(T.Object, "reso_collider", EnumProperty(name="Collider", items=[
            ("none", "None", "No collider"),
            ("mesh", "Mesh", "MeshCollider from this mesh (use a simplified *_col object for complex meshes)"),
            ("box", "Box", "BoxCollider around the object's bounds"),
        ], default="none"))
        _prop(T.Object, "reso_chunk", FloatProperty(name="Chunk Size", default=0.0, min=0.0, unit="LENGTH",
              description="Split this mesh into chunks of this size in Resonite (0: one mesh). Edits then "
                          "re-send only the chunks they touch, and Resonite can cull chunks out of view"))
        _prop(T.Object, "reso_lod", IntProperty(name="LOD Levels", default=0, min=0, max=2,
              description="Coarser copies of each chunk for distance (needs Chunk Size): 1 = chunk/8 grid, 2 = also chunk/4"))
        _prop(T.Object, "reso_lod_cull", FloatProperty(name="Cull Below", default=0.0, min=0.0, max=1.0,
              subtype="FACTOR", description="Hide chunks smaller than this fraction of the screen height (0: never)"))
        _prop(T.Object, "reso_uid", StringProperty(name="ResoBuild ID", options={"HIDDEN"},
              description="Links this object to its slot in Resonite"))
        _prop(T.Material, "reso_uid", StringProperty(name="ResoBuild ID", options={"HIDDEN"}))
        _prop(T.Material, "reso_unlit", BoolProperty(name="Unlit", description="Use Resonite's UnlitMaterial"))
        _prop(T.Material, "reso_cutout", BoolProperty(name="Cutout", description="Alpha clip at 0.5"))
        _prop(T.Material, "reso_alpha", BoolProperty(name="Transparent",
              description="Alpha blending; opacity is the Principled BSDF Alpha value"))
        from . import (assets, atlas, diagnostics, lamps, lightbake, lightgroups, pan, scatter, stack, surface,
                       vertexlight, viz, water, worldview)
        worldview.register()
        pan.register()
        lamps.register()
        lightbake.register()
        vertexlight.register()
        lightgroups.register()
        atlas.register()
        diagnostics.register()
        for c in assets.classes:
            bpy.utils.register_class(c)
        stack.register()
        viz.register()
        surface.register()
        scatter.register()
        water.register()
        for c in _classes:
            bpy.utils.register_class(c)
        bpy.utils.register_class(lightgroups.RESOBUILD_PT_light)  # children of the panel above
        bpy.utils.register_class(atlas.RESOBUILD_PT_atlas)
        bpy.utils.register_class(diagnostics.RESOBUILD_PT_diagnostics)
        bpy.utils.register_class(worldview.RESOBUILD_PT_world)
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
        bpy.app.handlers.load_post.append(_on_load)
        from . import sync as _sync
        _sync.set_tracking(True)
        T.VIEW3D_MT_mesh_add.append(_menu_add)

    def unregister():
        from . import sync as _sync
        _sync.set_tracking(False)
        bpy.types.VIEW3D_MT_mesh_add.remove(_menu_add)
        if _on_depsgraph in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph)
        if _on_load in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.remove(_on_load)
        if bpy.app.timers.is_registered(_auto_tick):
            bpy.app.timers.unregister(_auto_tick)
        from . import atlas, diagnostics, lamps, lightbake, lightgroups, vertexlight, worldview
        bpy.utils.unregister_class(worldview.RESOBUILD_PT_world)
        bpy.utils.unregister_class(diagnostics.RESOBUILD_PT_diagnostics)
        bpy.utils.unregister_class(atlas.RESOBUILD_PT_atlas)
        bpy.utils.unregister_class(lightgroups.RESOBUILD_PT_light)
        for c in reversed(_classes):
            bpy.utils.unregister_class(c)
        diagnostics.unregister()
        atlas.unregister()
        lightgroups.unregister()
        vertexlight.unregister()
        lightbake.unregister()
        lamps.unregister()
        worldview.unregister()
        from . import assets, pan, scatter, stack, surface, viz, water
        pan.unregister()
        viz.unregister()
        water.unregister()
        scatter.unregister()
        surface.unregister()
        stack.unregister()
        for c in reversed(assets.classes):
            bpy.utils.unregister_class(c)
        for owner, name in reversed(_props):
            delattr(owner, name)
        _props.clear()
