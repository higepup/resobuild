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

    class RESOBUILD_OT_pixel_setup(bpy.types.Operator):
        bl_idname = "resobuild.pixel_setup"
        bl_label = "Pixel-sharp textures"
        bl_description = "Set every Image Texture node in the active object's materials to Closest interpolation"

        def execute(self, context):
            n = 0
            for slot in context.active_object.material_slots if context.active_object else []:
                if slot.material and slot.material.node_tree:
                    for node in slot.material.node_tree.nodes:
                        if node.type == "TEX_IMAGE":
                            node.interpolation = "Closest"
                            n += 1
            self.report({"INFO"}, f"{n} texture node(s) set to Closest")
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
        from . import splat as _splat, viz as _viz
        _viz.note_updates(depsgraph)
        _splat.note_updates(depsgraph)  # blend previews follow terrain edits
        if _auto["busy"] or not getattr(scene, "reso_auto", False):
            return
        if not any(isinstance(u.id, _RELEVANT) for u in depsgraph.updates):
            # hiding with the eye icon only sends a scene update: sync when viewport visibility changed
            vis = _sync.visibility_signature(scene)
            if vis == _auto.get("vis"):
                return
            _auto["vis"] = vis
        _auto["last_edit"] = time.monotonic()
        if not _auto["timer"]:
            _auto["timer"] = True
            bpy.app.timers.register(_auto_tick, first_interval=0.4)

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
                mat = obj.active_material
                if mat is not None and isinstance(mat.get("rb_preview_of"), bpy.types.Material):
                    mat = mat["rb_preview_of"]  # a blend preview stands for its layer material
                if mat:
                    box.label(text=mat.name, icon="MATERIAL")
                    row = box.row()
                    row.prop(mat, "reso_unlit")
                    row.prop(mat, "reso_cutout")
                    row.prop(mat, "reso_alpha")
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

    _classes = (RESOBUILD_OT_sync, RESOBUILD_OT_pixel_setup, RESOBUILD_OT_add_terrain, RESOBUILD_PT_panel)
    _props = []

    def _prop(owner, name, value):
        setattr(owner, name, value)
        _props.append((owner, name))

    def register():
        global _RELEVANT
        T = bpy.types
        _RELEVANT = (T.Object, T.Mesh, T.Material, T.Image, T.Collection, T.Curve, T.NodeTree)
        _prop(T.Scene, "reso_url", StringProperty(name="ResoniteLink URL", default="ws://localhost:23893",
              description="Shown in Resonite's Session dash when ResoniteLink is enabled"))
        _prop(T.Scene, "reso_collection", PointerProperty(type=T.Collection, name="Collection",
              description="What to sync (empty: the whole scene)"))
        _prop(T.Scene, "reso_auto", BoolProperty(name="Auto-sync", default=False,
              description="Sync shortly after each edit (waits while you are in Edit/Sculpt/Paint mode)"))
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
        from . import assets, scatter, stack, surface, viz, water
        for c in assets.classes:
            bpy.utils.register_class(c)
        stack.register()
        viz.register()
        surface.register()
        scatter.register()
        water.register()
        for c in _classes:
            bpy.utils.register_class(c)
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
        from . import sync as _sync
        _sync.set_tracking(True)
        T.VIEW3D_MT_mesh_add.append(_menu_add)

    def unregister():
        from . import sync as _sync
        _sync.set_tracking(False)
        bpy.types.VIEW3D_MT_mesh_add.remove(_menu_add)
        if _on_depsgraph in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph)
        if bpy.app.timers.is_registered(_auto_tick):
            bpy.app.timers.unregister(_auto_tick)
        for c in reversed(_classes):
            bpy.utils.unregister_class(c)
        from . import assets, scatter, stack, surface, viz, water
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
