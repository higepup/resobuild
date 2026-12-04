# Development

## Layout
- `resobuild/link.py`: minimal ResoniteLink client (WebSocket over a plain socket, JSON + binary payloads). No
  Blender imports, so it also runs under plain Python.
- `resobuild/convert.py`: Blender → Resonite data (axes, winding, UVs, mesh buffers, materials, textures, chunk split).
- `resobuild/sync.py`: incremental sync (see below).
- `resobuild/terrain.py`: the terrain Geometry Nodes group and placeholder pixel tiles.
- `resobuild/heightfield.py`: pure-numpy terrain engine (noises, erosion, masks, splines, tiling). No Blender imports.
- `resobuild/stack.py`: terrain layer stack and presets; writes `rb_*` attributes onto the base grid.
- `resobuild/surface.py`, `scatter.py`, `water.py`, `assets.py`: surface layers, scatter + Populate, water,
  procedural assets.
- `resobuild/viz.py`: layer snapshots, thumbnails and the GPU terrain overlay.
- `resobuild/__init__.py`: add-on UI, properties, operators, auto-sync.
- `tools/`: headless tests and the dev install scripts. Design notes are in `docs/`.

Axis conversion: Blender (right-handed, Z up) to Resonite (left-handed, Y up): `(x, y, z) → (-x, z, -y)`,
triangle winding reversed, UVs unchanged.

## How sync tracks things
The world holds the sync state in slot tags, so it survives Blender restarts:
- each object has a hidden ID (saved in the .blend); its slot is tagged `rb:obj:<id>:<config hash>`. A move,
  rename or hide is a slot update. Components are rebuilt only when the mesh, materials or collider change.
- chunked objects get child slots tagged `rb:chunk:<i_j>:<hash>`, each with its own mesh, renderer and collider.
- meshes and textures live under `Assets` tagged by content hash (`rb:mesh:`, `rb:tex:`): imported once, shared,
  removed when unused. Materials (`rb:mat:<id>:<hash>`) keep their component and are updated in place.
- slots without an `rb:` tag are never touched. On object slots ResoBuild owns MeshRenderer, MeshCollider and
  BoxCollider; other components stay, even through Rebuild all.
- deleting an object in Blender deletes its slot, including anything parented under it in Resonite.
- change tracking: with the add-on registered, a depsgraph handler records which objects changed since the last
  sync (geometry, data or properties; pure moves don't count, transforms are compared every sync). An unchanged
  object is reused without converting its mesh, after checking its settings fingerprint (collider, chunk, LOD,
  slot materials, scatter mode) and that the world still holds exactly the slot, chunk, LOD and instance tags
  it sent. Anything else, or Rebuild all, converts it again. Plain scripts without the add-on convert
  everything.

## Tests
They run headless in Blender. Set `BLENDER` to your Blender executable, or have `blender` on PATH. Tests that
talk to Resonite need it running with ResoniteLink enabled; pass the URL it shows.

```sh
blender -b --factory-startup --python tools/test_incremental.py -- ws://localhost:<port>
blender -b --factory-startup --python tools/test_terrain.py -- ws://localhost:<port>
blender -b --factory-startup --python tools/test_terrain.py -- --preview out.png   # no Resonite needed
blender -b --factory-startup --python tools/spike.py -- --dry-run                  # convert only
```
- `test_incremental.py`: eight sync steps (no-op, move, geometry edit, material edit, lit↔unlit, delete,
  duplicate, hand-made content, rebuild all), checking the world after each.
- `test_terrain.py`: chunked terrain sync (first sync, no-op, a local edit re-sends only its chunk, chunking
  off and on).
- `test_surface.py`, `test_scatter.py`, `test_stack.py`, `test_heightfield.py`, `test_assets.py`: no Resonite
  needed (scatter also syncs when given a URL).
- `test_world.py`: preset terrain + water + Populate, synced, with LOD checks and an optional preview render.
- `test_scale.py`: a 1 km world end to end with timings (about 11 s generation, 14 s first sync, 0.2 s no-op
  resync on a typical desktop).
- `test_viz.py`: layer snapshots, thumbnails, Preview Up To Layer and every overlay channel's values (headless).
  `blender --factory-startup --python tools/shot_viz.py -- OUT_DIR` opens a window and screenshots the overlay
  channels and the sidebar (the drawing itself needs a GPU context).
- `test_changes.py`: change tracking (no-op, move, geometry edit, setting change, a chunk deleted in-world,
  Rebuild all), ending with a full-conversion sync that must find nothing to change.
Each prints a final `RESULT PASS` or `RESULT FAIL [...]`. The tests leave their scene in the world.
