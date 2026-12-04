"""Screenshots of the visualisation in a real Blender window (the overlay needs a GPU context).

  blender --factory-startup --python tools/shot_viz.py -- OUTPUT_DIR

Opens a window, builds a terrain, cycles through overlay channels and writes one PNG per channel plus one of the
whole window (sidebar with layer thumbnails), then quits.
"""
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402

OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else os.path.abspath("viz_shots")
os.makedirs(OUT, exist_ok=True)
SHOTS = [("HEIGHT", None, True), ("SLOPE", None, False), ("FLOW", None, False),
         ("LAYER_DELTA", 2, False), ("LAYER_MASK", 1, False), ("SURFACE", None, False), ("CHUNKS", None, False)]
state = {"step": -1, "wait": 0}
bpy.context.preferences.view.show_splash = False


def view3d():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                return win, area
    return None, None


def setup():
    for o in list(bpy.data.objects):  # --factory-startup scene: drop the default cube, camera and light
        bpy.data.objects.remove(o)
    resobuild.register()
    bpy.ops.resobuild.add_terrain(size=96, preset="MOUNTAINS")
    t = bpy.context.view_layer.objects.active
    win, area = view3d()
    space = area.spaces.active
    space.shading.type = "SOLID"
    space.show_region_ui = True
    space.overlay.show_floor = False
    r3d = space.region_3d
    r3d.view_perspective = "PERSP"
    r3d.view_location = (0, 0, 6)
    r3d.view_distance = 150
    from mathutils import Euler
    r3d.view_rotation = Euler((math.radians(58), 0, math.radians(35))).to_quaternion()
    for region in area.regions:
        if region.type == "UI":
            try:
                region.active_panel_category = "ResoBuild"
            except Exception:
                pass
    v = bpy.context.scene.reso_viz
    v.enabled, v.opacity, v.interval = True, 0.85, 2.0
    return t


def tick():
    win, area = view3d()
    if state["step"] == -1:
        with bpy.context.temp_override(window=win, area=area):
            state["terrain"] = setup()
        state["step"] = 0
        return 1.5
    if state["step"] >= len(SHOTS):
        with bpy.context.temp_override(window=win):
            bpy.ops.screen.screenshot(filepath=os.path.join(OUT, "window.png"))
        bpy.ops.wm.quit_blender()
        return None
    for region in area.regions:  # the ResoBuild tab exists once the panel has been drawn
        if region.type == "UI" and getattr(region, "active_panel_category", None) != "ResoBuild":
            try:
                region.active_panel_category = "ResoBuild"
            except Exception as e:
                print("TAB", e)
    ch, layer, contours = SHOTS[state["step"]]
    v = bpy.context.scene.reso_viz
    if state["wait"] == 0:
        if layer is not None:
            state["terrain"].reso_stack.active = layer
        v.channel, v.contours = ch, contours
        v.interval = 2.0 if ch == "HEIGHT" else 0.1
        area.tag_redraw()
        state["wait"] = 1
        return 0.8
    with bpy.context.temp_override(window=win, area=area):
        bpy.ops.screen.screenshot_area(filepath=os.path.join(OUT, f"{state['step']}_{ch.lower()}.png"))
    print("SHOT", ch)
    state["wait"] = 0
    state["step"] += 1
    return 0.2


bpy.app.timers.register(tick, first_interval=1.0)
