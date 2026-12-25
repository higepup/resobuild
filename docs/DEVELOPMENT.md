# Development

How the code works is in [ARCHITECTURE.md](ARCHITECTURE.md). This page covers the layout, setup and tests.

## Layout

- `resobuild/`: the add-on (also the extension package; `blender_manifest.toml` is its manifest).
  - `link.py`: minimal ResoniteLink client (WebSocket over a plain socket, JSON + binary payloads, batches,
    pipelined imports). No Blender imports, so it also runs under plain Python.
  - `convert.py`: Blender → Resonite data (axes, winding, UVs, mesh buffers, materials, textures, chunk split,
    LOD decimation).
  - `sync.py`: incremental sync, slot tags, garbage collection, change tracking.
  - `reconnect.py`: finds what earlier syncs left in the world, and what was moved there.
  - `terrain.py`: the `ResoBuild Terrain` Geometry Nodes group, base grid and placeholder pixel tiles.
  - `heightfield.py`: pure-numpy terrain engine (noises, erosion, masks, splines, tiling). No Blender imports.
  - `stack.py`: terrain layer stack and presets; writes `rb_*` attributes onto the base grid.
  - `surface.py`, `scatter.py`, `water.py`, `assets.py`: surface layers, scatter layers and Populate, water,
    procedural assets.
  - `proplod.py`: LODs of whole objects and scatter sources (generated or the user's own LOD meshes).
  - `splat.py`: blended surface layers (colour and height maps, sets of 4 per chunk, viewport preview).
  - `lightbake.py`: baked lighting (lightmap UVs, Cycles bake, baked materials).
  - `lightgroups.py`: light groups (what is baked together), their settings, operators and panel.
  - `vertexlight.py`: baked light in the meshes' vertex colours (the Vertex Colours layout).
  - `lightlayout.py`: lightmap UVs in the textures' layout. No Blender imports.
  - `atlas.py`: texture atlas groups, their settings, operators and panel, and their plan at sync (UVs moved into the
    atlas, merged meshes).
  - `atlaspack.py`: atlas packing and pixels. No Blender imports.
  - `lamps.py`: lamps as Resonite lights.
  - `diagnostics.py`: texture, mesh and light statistics from a dry run of the sync.
  - `optimize.py`: suggestions from those statistics, with the buttons that apply them.
  - `worldview.py`: the Resonite World collection (stand-ins for things placed in the world by hand) and Send Moves.
  - `viz.py`: layer snapshots, thumbnails and the GPU terrain overlay.
  - `ui.py`: sidebar layout helpers (sections, warnings, hints, header icons) and the Object, Materials, Terrain,
    Surface Layers, Terrain Overlay and Scatter Layer panels.
  - `__init__.py`: add-on registration, properties, operators, main sidebar panel (connection and sync), auto-sync.
- `tools/`: test scripts, `fakeworld.py` (an in-memory Resonite world for sync tests that don't need Resonite; it
  can also pretend a texture fails to convert, hold slots placed by hand and keep a driven slot from moving),
  `worldview_probe.py` (what Fetch World makes of a live world, read only),
  `shot_viz.py` (overlay screenshots) and the dev install scripts.
- `docs/`: this page and [ARCHITECTURE.md](ARCHITECTURE.md). User documentation (features, usage, the art
  workflow) is in the [wiki](https://github.com/higepup/resobuild/wiki).

Axis conversion, in short: Blender (right-handed, Z up) to Resonite (left-handed, Y up) is
`(x, y, z) → (-x, z, -y)`, triangle winding reversed, UVs unchanged.

## Setup

Link the clone into Blender's add-ons folder, then enable **ResoBuild** in *Preferences › Add-ons*:

```powershell
tools\install_dev.ps1 -BlenderVersion 5.1      # Windows: a junction in %APPDATA%\Blender Foundation\Blender\5.1\scripts\addons
```
```sh
tools/install_dev.sh 5.1                       # Linux / macOS: a symlink in Blender's user scripts/addons folder
```

Restart Blender (or toggle the add-on) after pulling changes. To build an installable extension zip:

```sh
mkdir dist
blender --command extension build --source-dir resobuild --output-dir dist
```

`python -m resobuild.link ws://localhost:<port>` (from the repo root) checks the connection without Blender: it
prints the names of the world root's children.

## Tests

The tests are Blender scripts. Each one starts from a factory-fresh empty scene and imports `resobuild` from
the clone (not the installed add-on). Run them with Blender in background mode:

```sh
blender -b --factory-startup --python tools/<script>.py -- [arguments]
```

Use the full path to the Blender executable if `blender` isn't on your PATH.

Tests that talk to Resonite need it running with ResoniteLink enabled; pass the URL it shows in the Session
dash, e.g. `ws://localhost:<port>`. The port changes between sessions. Those tests sync a collection called
`World`, so they all write to the `ResoBuild: World` slot and replace whatever the previous test left there.
They leave their scene in the world to look at.

| Script | Resonite | Window / GPU | What it checks |
|---|---|---|---|
| `test_heightfield.py` | no | no | Heightfield engine: determinism per seed, seamless generator tiles, tiled vs untiled erosion, erosion effects, thermal talus limit and mass conservation, operators and masks, a time budget (512² default stack under 5 s). |
| `test_stack.py` | no | `--preview-dir` renders | Every preset (attributes, relief, under 10 s at 128 m), sculpt preservation, skipping unchanged generation, a road along a curve, noise offsets, seamless tiled generation. |
| `test_surface.py` | no | `--preview` renders | Default surface layers and their rules (rock on steep faces, sand low, snow high, dirt from `rb_flow`), reordering. |
| `test_scatter.py` | optional | `--preview` renders | Scatter on the Grass layer only, slope limit, determinism, minimum distance, Merged mode. With a URL: merged and Instances sync, transparent water, no-op resync, reseed. |
| `test_scatter_spacing.py` | no | no | Per-item settings (own scale, alignment, rotation and sink, the rest following the layer) and spacing: no two instances overlap, measured on the placed geometry, with mixed sizes, several layers, the same seed twice, duplicated and renamed layers, child collections, edited or modified sources and Populate; small items still stand close together. |
| `test_assets.py` | no | `--preview` renders | Every asset generator: determinism, triangle budgets, base at z = 0, flat shading, 16 px/m UVs, Closest materials, conversion, `RB Assets` collections. |
| `test_pixel_setup.py` | no | no | Pixel-sharp textures covers every material of all selected objects (the active object when nothing is selected), and a blended terrain's layer materials rather than its previews. |
| `test_pan.py` | no | no | Scrolling textures: the Blender preview moves like Panner2D's formula (wrapping, ping-pong, negative speeds), its nodes come and go cleanly, playback isn't seen as an edit; against the fake world the Panner2D targets the material's `TextureOffset`, is updated in place, repaired, removed with the offset reset, and follows a lit/unlit flip. |
| `test_lightbake.py` | no | no | Baked lighting: lightmap UVs without overlaps and at the density reported, 8 UV maps, a small CPU bake (brightness, colour, what is left out, nothing left behind), occlusion at half the map's size, and against the fake world the materials, second UV channel, Strength, re-bakes, chunks, switching it off, the texture members and tags (small maps uncompressed with DirectLoad, larger light maps BC7 and occlusion compressed with DirectLoad off, a world from before getting the maps again) and a converted map that doesn't load being imported again as other bytes, after a wait and at most twice. About 100 s. |
| `test_lightgroups.py` | no | no | Light groups: adding, moving and taking out objects, renames and duplicates, settings per group, baking one or all without a selection, what asks for a new bake, objects taken out keeping their light with their own materials, the panel, files from before groups. |
| `test_vertexlight.py` | no | no | Baked vertex light: a small CPU bake (a lit corner brighter than a shadowed one, brightness, no colour, what is left out, the user's colour attributes kept, nothing left behind), and against the fake world the colours in the meshes (light on lit faces, the user's colours on unlit ones), the materials' members, Strength without a bake, re-bakes in place, Live and Avatars and Props lamps, switching to a light map and back, the warning about big faces, diagnostics. |
| `test_atlas.py` | no | no | Texture atlases against the fake world: the packer (no overlaps, positions on multiples of 4, gutters of edge pixels, the same result twice, further pages when full, too large left out), tints in linear light; groups (terrain can't join, Merge Meshes on by default), one merged slot with a submesh per material, its collider (none, the Mesh-collider members' part only, all of it with Merged Collider, box colliders kept apart), one atlas material per kind, identical textures sharing a rect, every sampled texel of the sent meshes the original one (Closest, Linear, swatches, alpha, merged), a repeating material left out with its reason in the panel, fully atlased materials not sent, no-op resync sending nothing, a texture edit sending only its page, taking an object out and back, Merge off and on, diagnostics counting like the world, Packed, One Map per Material and Vertex Colours bakes on atlased objects, merging only one bake, deleting the group. About 50 s. |
| `test_lamps.py` | no | no | Against the fake world: the texture layout (pixels line up, stacked, tiled and mirrored faces, too little space, one map per material), lamps as lights (type, direction, brightness, edits), Live and Avatars and Props with small bakes, occlusion at half the light map's size in both texture layouts. |
| `test_diagnostics.py` | no | no | Diagnostics: texture sizes and formats as Resonite allocates them (BC1 for opaque pixels with an alpha channel, written by the add-on or on disk; BC3; BC7 light maps; BC1 half-size occlusion; uncompressed), the baked-map estimate of the suggestions, totals for all or selected objects, every suggestion and its button, the panel, and the same counts of meshes, textures, draw calls and colliders as a sync to the fake world; a vertex-lit object counts no light textures. |
| `test_material_settings.py` | no | no | The Unlit / Cutout / Transparent / Scroll buttons set every material of the selected objects (a blended terrain's layer materials, not its previews), Scroll only where there is an image, each keeping its own values unless one's are copied to all; the panel lists every material with its own toggles. |
| `test_viz.py` | no | no | Layer snapshots, thumbnails, thumbnails following layer edits without a Generate, Preview Up To Layer, every overlay channel's values, chunk channel matches sync's chunks, overlay never changes the mesh. |
| `test_viz_persist.py` | no | no | Tiling settings in the stack panel, one chunk for unchunked objects, snapshots and thumbnails surviving a rename, save + reopen and a duplicate. |
| `test_scatter_source.py` | no | no | Add Scatter Layer never picks a source holding the terrain or the layer (falls back to `RB Assets`, warns otherwise); the Collection picker refuses such collections. |
| `test_sync_bugs.py` | no | no | Sync against an in-memory fake world: an edit in collection B survives a sync of A, a failed sync keeps edits, the default material survives reuse, a scene sync skips excluded and render-disabled collections while their scatter instances still work. |
| `test_worldview.py` | no | no | The Resonite World collection against the fake world: which root children get stand-ins, their kinds (shapes, images found in the data folder or by content, lights, collider boxes, markers), places that round-trip exactly with rotation and non-uniform scale, quads facing like Resonite's, lamps with the same type, range, brightness and direction; sync, diagnostics and the bake leaving them alone; locked items never sent, only the moved unlocked one sent, skipped when moved in Resonite since the fetch, Moves Itself when a place doesn't stick, conflicts going to Resonite; found again after the ids change, Gone, Hide, a deleted stand-in coming back, nothing in the world written but slot moves. |
| `test_reconnect.py` | no | no | Connecting to a world synced before, against the fake world: a build renamed or parented elsewhere, a renamed collection, slots taken out of the build, copies, a file closed without saving, a uid lost to an undo; moves in Resonite come to Blender, also under parents, and Blender wins when both moved. |
| `test_shapes_visibility.py` | no | no | Against the fake world: shape keys become blendshapes on a `SkinnedMeshRenderer` (basis with keys at 0, deltas through modifiers), value changes update only the weights, lost weights are repaired, chunked objects bake; slots follow the eye icon, the viewport toggle, hidden collections and render visibility, collision-only objects only render visibility. |
| `test_surface_brushes.py` | no | no | Surface layer brushes against the fake world: paint and erase per layer, paint wins over rules, the later layer wins on overlap, paint on the base layer, path brushes, moving and deleting brushes, scatter following painted areas, sync skipping `RB Brushes`, the brush panel's way back to the terrain. |
| `test_splat.py` | no | no | Blended surface layers against the fake world: the colour map lines up with the grid (sampled at each top face's own UVs it gives that face's layer; texel centres on cell centres), texels sum to 255, Width sets the fade distance, a chunk with 5 layers drops the least used without zero-weight texels, steep faces keep per-face submeshes and LODs the same split, the preview leaves the mesh's materials alone; sync makes `PBS_ColorSplatMetallic` materials with the right maps, mapping and transition, a resync and a full re-conversion send nothing, a layer edit sends only colour maps, Blend off goes back to per-face materials. Also: adding a terrain keeps other terrains' modifier inputs and a renamed terrain's surface group. |
| `test_resize.py` | no | no | Resize Terrain against the fake world: footprint, centre and cell, sculpting kept unstretched, new ground regenerated, surface layers and water following, a different cell, shrinking, a non-regular grid, chunk counts after a sync. |
| `test_round.py` | no | `--preview` renders | Round terrain against the fake world: a smooth circular rim, whole upright quads, bounds and cell, sculpting (rim included) kept by Resize Terrain, square to round and back, ovals, round water, blended layers, sync and no-op resync. |
| `test_lod_seams.py` | no | no | Terraced, eroded, round and off-grid terrains split into chunks and LODs like a sync: every pair of neighbouring chunks is watertight at all 9 combinations of their LOD levels, no LOD mesh has holes or a border unlike its full-resolution chunk, no level adds downward-facing (see-through) triangles, each level no larger than the one before. |
| `test_terrain.py` | optional | `--preview` renders | Add Terrain defaults. With a URL: 16 chunks, no-op sends nothing, a local edit re-sends only its chunks, LOD groups and 48 mesh assets, chunking off and on. |
| `test_world.py` | optional | `--preview` renders | Preset terrain + water + Populate: every layer placed something, under 400k scatter triangles, nothing below the water line. With a URL: sync, no-op resync, terrain chunks with 3 LOD levels, scatter chunks with a cull-only LOD group. |
| `test_scale.py` | optional | no | A 1 km world end to end with timings: tiled generation (under 60 s), LOD triangle counts, scatter triangles. With a URL: first sync (under 120 s) and no-op resyncs (under 3 s, everything reused). |
| `test_incremental.py` | **required** | no | Incremental sync without the add-on registered: first sync, no-op, move, geometry edit, material edit in place, unlit → lit flip, delete + duplicate with hand-made content present, Rebuild all keeps hand-added components. |
| `test_changes.py` | **required** | no | Change tracking with the add-on registered: no-op reuses everything, transform-only change, geometry edit converts only the terrain and its scatter layers, setting change, a chunk deleted in-world is repaired, Rebuild all, and a final full conversion that must find nothing to change. |
| `worldview_probe.py` | **required** | no | Not a pass/fail test: runs Fetch World into an empty scene over a connection that refuses every write, and prints the items by kind with examples, what was skipped and why, and which pictures were found on disk. |
| `spike.py` | optional | no | The original link spike: a terrain, a crate and a parented unlit pillar. Without a URL (or with `--dry-run`) it only converts and prints the data. |
| `shot_viz.py` | no | **yes** | Not a pass/fail test: opens a Blender window, builds a terrain and screenshots each overlay channel plus the whole window. |

Commands:

```sh
# no Resonite needed
blender -b --factory-startup --python tools/test_heightfield.py [-- --preview [DIR]]
blender -b --factory-startup --python tools/test_stack.py [-- --preview-dir DIR]
blender -b --factory-startup --python tools/test_surface.py [-- --preview out.png]
blender -b --factory-startup --python tools/test_scatter.py [-- --preview out.png]
blender -b --factory-startup --python tools/test_round.py [-- --preview out.png]
blender -b --factory-startup --python tools/test_assets.py [-- --preview out.png]
blender -b --factory-startup --python tools/test_pixel_setup.py
blender -b --factory-startup --python tools/test_pan.py
blender -b --factory-startup --python tools/test_lightbake.py
blender -b --factory-startup --python tools/test_lightgroups.py
blender -b --factory-startup --python tools/test_atlas.py
blender -b --factory-startup --python tools/test_lamps.py
blender -b --factory-startup --python tools/test_vertexlight.py
blender -b --factory-startup --python tools/test_diagnostics.py
blender -b --factory-startup --python tools/test_material_settings.py
blender -b --factory-startup --python tools/test_viz.py
blender -b --factory-startup --python tools/test_viz_persist.py [-- --blend PATH]
blender -b --factory-startup --python tools/test_scatter_source.py
blender -b --factory-startup --python tools/test_scatter_spacing.py
blender -b --factory-startup --python tools/test_sync_bugs.py
blender -b --factory-startup --python tools/test_reconnect.py
blender -b --factory-startup --python tools/test_worldview.py
blender -b --factory-startup --python tools/test_shapes_visibility.py
blender -b --factory-startup --python tools/test_surface_brushes.py
blender -b --factory-startup --python tools/test_resize.py
blender -b --factory-startup --python tools/test_splat.py
blender -b --factory-startup --python tools/test_lod_seams.py
blender -b --factory-startup --python tools/spike.py -- --dry-run

# Resonite optional (pass the URL to sync)
blender -b --factory-startup --python tools/test_terrain.py -- [ws://localhost:<port>] [--preview out.png]
blender -b --factory-startup --python tools/test_world.py -- [ws://localhost:<port>] [--preview out.png] [--preset ISLAND] [--size 128]
blender -b --factory-startup --python tools/test_scale.py -- [ws://localhost:<port>] [--size 1024] [--cell 2] [--sim-cell 1] [--chunk 64] [--populate 0.5]
blender -b --factory-startup --python tools/test_scatter.py -- ws://localhost:<port>
blender -b --factory-startup --python tools/spike.py -- ws://localhost:<port>

# Resonite required
blender -b --factory-startup --python tools/test_incremental.py -- ws://localhost:<port>
blender -b --factory-startup --python tools/worldview_probe.py -- ws://localhost:<port>   # read only: prints what Fetch World makes of the world
blender -b --factory-startup --python tools/test_changes.py -- ws://localhost:<port>

# needs a window (no -b)
blender --factory-startup --python tools/shot_viz.py -- OUT_DIR
```

Notes:
- `test_heightfield.py` can also be started with plain `python`: it relaunches itself in Blender (the `BLENDER`
  environment variable, or `blender` on PATH), or runs in the current Python if numpy is there and Blender isn't.
- `--preview` options render a still with Blender's default render engine, which may need a working GPU even in
  background mode. Everything else runs headless.
- The overlay's drawing is only registered when Blender isn't in background mode, so `test_viz.py` checks its
  data and `shot_viz.py` is the way to see it.
- Each test prints a final result line: `RESULT PASS` or `RESULT FAIL [...]` (`test_assets.py` writes
  `RESULT: PASS` / `RESULT: FAIL ...`). Only `test_heightfield.py` also sets a non-zero exit code on failure, so
  check the result line.
