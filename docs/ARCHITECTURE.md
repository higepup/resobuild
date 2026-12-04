# Architecture: Blender → Resonite world builder

Status: milestones 1-3 work end to end (live sync, incremental sync and auto-sync, terrain generator with
chunked sync), checked in-world. A `.resonitepackage` writer for offline export is a possible later milestone
(low priority).

## Key findings that shape this

- **ResoniteLink can import meshes directly.** `importMeshRawData` takes positions, normals, tangents, vertex colours,
  UVs and submeshes as a binary payload; `importMeshJSON` does the same for small meshes. The official Resonite
  Unity SDK uses the same link to live-build scenes. So no GLB drag-and-drop is needed: Blender can push geometry
  straight into a running world. ([ResoniteLink](https://github.com/Yellow-Dog-Man/ResoniteLink),
  [Unity SDK](https://github.com/Yellow-Dog-Man/Resonite.UnitySDK))
- **Generating `.resonitepackage` files ourselves is a bad idea.** The format is a ZIP of Resonite's *internal*
  records and data trees. The wiki lists third-party export as a non-goal, says the internals "are subject to change
  at any moment", and recommends ResoniteLink instead. ([ResonitePackage](https://wiki.resonite.com/ResonitePackage))
  → **Get packages by building live with the link, then exporting in-game** (Files tab, green + while holding the
  root slot). That's one click, and the package is always valid.
- ResoniteLink has no save/export message, and slot IDs change after a world reload. So the sync tool must find its
  slots by a **stable tag** (e.g. a `Comment`/tag component holding a Blender object ID), not by stored IDs.

## Architecture

```
┌──────────────────── Blender add-on "ResoBuild" (Python) ────────────────────┐
│ Authoring tools                         Sync                                 │
│  • Pixel terrain generator (Geo Nodes:   • Walk a "World" collection         │
│    grid, noise/heightmap, terracing,     • Per object: mesh → raw buffers,   │
│    chunking, flat shading)                 material → Resonite material spec │
│  • Texel-density UV tools (top-down,     • Per-object hash → only send what  │
│    cube projection snapped to px grid)     changed                           │
│  • Pixel paint setup (Closest, constant  • Custom props: collider type,      │
│    brush, palette from .gpl/.hex)          material preset, grabbable, etc.  │
│  • Atlas / palette manager               • "Sync" button + optional auto-sync│
└───────────────────────────────┬─────────────────────────────────────────────┘
                                │ ResoniteLink WebSocket (JSON + binary)
                                ▼
                    Resonite (running world)
       root slot "ResoBuild:<world>" ── one child slot per Blender object
       StaticMesh + MeshRenderer, shared materials, StaticTexture2D (Point,
       uncompressed), MeshCollider/BoxCollider, tag component with Blender ID
                                │
                                ▼  (manual, in-game, when happy)
                    Save world / export .resonitepackage
```

The add-on talks to ResoniteLink directly from Blender's Python, so there's no separate process to run.
A pure-Python WebSocket client is vendored into the add-on.

## Milestones

1. **Link spike:** a Blender script sends one cube via `importMeshRawData`, creates a slot with a mesh renderer and
   Point-filtered texture. Proves the protocol end to end.
2. **Sync core:** collection → slot tree, transforms (Blender Z-up → Resonite Y-up), shared materials,
   change detection, deleting slots for deleted objects.
3. **Terrain generator:** Geometry Nodes asset plus panel: size, resolution, height source, terrace steps, chunk size,
   auto collision mesh.
4. **Pixel texturing tools:** texel-density UVs, paint setup, palette, re-pushing only the edited texture.
5. **Resonite extras:** collider presets, spawn point, lights/skybox, grabbable props, maybe simple ProtoFlux.

## Decisions

- Blender talks to ResoniteLink directly from Python (`resobuild/link.py`, a small vendored WebSocket client):
  one button, live updates, no extra process.
- Component member names are checked against what Resonite reports at runtime; unknown ones are skipped and
  reported, so a Resonite update that renames a field degrades gracefully.

## Procedural environment framework (done)

- **Heightfield engine** (`resobuild/heightfield.py`, pure numpy): world-coordinate noises (fBm, ridged, billow,
  Worley, domain warp), blend/remap/terrace, thermal and grid-based hydraulic erosion, masks (slope, curvature,
  flow, wetness, deposition), spline carving, tiled evaluation with overlap aprons (no world-size cap).
- **Layer stack** on the terrain object: ordered height layers evaluated to point attributes (`rb_height`,
  `rb_flow`, ...) on a sculptable base grid; regenerating never destroys sculpting.
- **Surface layers**: rule-based materials (height, slope, masks, noise) compiled into Geometry Nodes.
- **Water**: sea plane, river strips from carved splines.
- **Scatter**: per-layer objects (Poisson distribution, mask rules) from user collections or built-in low-poly
  asset generators; synced merged per chunk or as instances sharing one mesh asset.
- **Sync batching**: client-assigned IDs + `dataModelOperationBatch`.
- **Scaling**: tiled generation, per-chunk LODs, coarse collision meshes.

Open: a no-op resync still re-converts every object to find that nothing changed (about 8 s for a 1 km world
with dense scatter, 0.4 s at 128 m). Tracking which objects changed since the last sync would skip that work.
Generation re-runs every tile on a layer change; caching per tile only pays off for local layers (splines).
