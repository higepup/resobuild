# Architecture

ResoBuild is a Blender add-on (version 0.3.0, Blender 4.2+) that builds low-poly, pixel-textured worlds in
Blender and syncs them live into a running Resonite session over
[ResoniteLink](https://github.com/Yellow-Dog-Man/ResoniteLink), a WebSocket JSON protocol. Everything runs inside
Blender's Python; there is no separate process.

## Overview and data flow

```
Blender scene                                     Resonite (running world)
─────────────                                     ────────────────────────
terrain object ── layer stack ── heightfield ─┐
  (base grid + rb_* attributes)               │
  ├ ResoBuild Terrain modifier (GN)           │   Root
  └ ResoBuild Surface modifier (GN)           │   └ ResoBuild: <collection>    rb:root
scatter objects (GN), water, props ───────────┤      ├ Assets                  rb:assets
                                              │      │  ├ Textures / Materials / Meshes
            sync.py: one Syncer per Sync      │      └ <object> slots          rb:obj, rb:chunk, ...
  evaluate mesh (modifiers applied)           │
  → convert.py (axes, buffers, materials)     │
  → link.py (WebSocket, batches, imports) ────┴──►  slots, components, assets
```

1. **Authoring.** A terrain is a flat base grid (which you may sculpt) plus point attributes written by the
   terrain layer stack. Geometry Nodes modifiers turn that into the final shape, UVs and per-face materials.
   Scatter layers and water are separate objects.
2. **Conversion.** On Sync, each object in the chosen collection is evaluated (modifiers applied), converted to
   Resonite's axes and packed as raw mesh buffers. Materials become Resonite material specs, images become PNG
   files.
3. **Transport.** Slot and component operations go out in `dataModelOperationBatch` messages; mesh and texture
   imports are pipelined.
4. **Result.** A slot tree under `ResoBuild: <collection>` at the world root. The sync state lives in slot tags,
   so it survives Blender restarts.

## Module map

All modules are in `resobuild/`.

**`reconnect`**: finds earlier syncs' slots and where they are now. See [Connecting again](#connecting-again).

**`link`**: minimal synchronous ResoniteLink client. RFC 6455 WebSocket over a plain socket (`ws://` only),
JSON text frames, binary payload frames for imports. Request/response matching by `messageId`. Helpers for
ResoniteLink member value shapes (`f`, `b`, `ref`, `enum`, `colorx`, ...), client-assigned IDs, `batch()`
(`dataModelOperationBatch`, 1000 operations per message), `pipeline()` (up to 16 imports in flight) and an `Ops`
queue. No Blender imports; `python -m resobuild.link ws://localhost:PORT` lists the world root's children.

**`convert`**: Blender to Resonite data. Coordinate change, evaluated mesh to per-vertex arrays (vertices split
where corner normal, UV or colour differ), `importMeshRawData` packing, chunk split, LOD decimation, material
info (Principled / Emission / Background, first upstream Image Texture, Unlit / Cutout / Transparent flags) and
image to PNG file.

**`sync`**: incremental sync. Reads the existing ResoBuild slot tree, decides per object what to create, update,
rebuild or remove, imports assets, garbage-collects, and keeps the in-memory change-tracking cache. See
[The sync model](#the-sync-model).

**`terrain`**: the shared `ResoBuild Terrain` Geometry Nodes group (adds modifier noise and `rb_height`, terrace
snap, flat shading, per-face UVs, ground/cliff material index), the base grid mesh (square, or round: the cells
whose centre is inside the disc, with the outline's vertices moved onto the circle; `obj.reso_round`), seeded placeholder pixel
tiles and materials, and `add_terrain()`, which sets the terrain's sync defaults (chunk size, 2 LOD levels, mesh
collider).

**`heightfield`**: pure-numpy terrain engine, no `bpy`. A `Field` is a grid of heights over a world-space
rectangle. Generators (fBm, ridged, billow, Worley, domain warp, radial / linear gradients, image) sample world
coordinates, so the same seed gives the same terrain wherever a field sits. Operators: blend, remap, clamp,
smooth, terrace, thermal erosion, grid-based hydraulic erosion, path carving, ridges. Masks: slope, curvature,
flow accumulation, wetness, noise, distance to a polyline. `run_tiled()` evaluates a recipe tile by tile with
overlap aprons and feathered blending.

**`stack`**: the terrain layer stack (`obj.reso_stack`): 14 layer types, blend modes, masks, the five presets,
generation (writes `rb_*` attributes onto the base grid), change detection by parameter hash, resizing (a new
base grid around the same centre, sculpted heights resampled bilinearly, or by raycast when the grid isn't
regular, as a round one never is; then regenerate, surface rebuild and `water.resize_water`), and its UI.

**`surface`**: surface layers (`obj.reso_surface`): an ordered list of materials with height, slope and
attribute-mask rules plus noise breakup, and per-layer paint and erase brush collections (under `RB Brushes`,
disabled for render), compiled into a per-object `ResoBuild Surface: <object>` node group (the modifier keeps its own group across
renames; `terrain.object_group`, also used for scatter groups). Default layers
Grass, Dirt, Sand, Snow, Rock with seeded placeholder tiles.

**`splat`**: blended surface layers (Blend Layers). Builds each blended chunk's colour (weight) map from the
evaluated terrain, picks the at most 4 layers per chunk, packs per-layer height maps, marks the blended top
triangles for sync, and keeps the Blender viewport preview (object-linked preview materials). See
[Blended surface layers](#blended-surface-layers).

**`proplod`**: LODs of whole objects: settings, generated (Decimate Collapse) and own LOD meshes, and the LOD
levels of merged scatter chunks from their instances. See [Prop LODs](#prop-lods).

**`scatter`**: scatter layers (`obj.reso_scatter`): a separate object whose `ResoBuild Scatter: <object>` node
group reads a terrain through Object Info and instances a collection on Poisson-disc points, filtered by surface
layer, height, slope and an attribute mask, spaced by the items' sizes. Items can have their own per-instance
settings. *Merged* mode realizes the instances; *Instances* mode keeps them.
Also **Populate**, a five-layer starter ecosystem.

**`water`**: a flat, chunked, alpha-blended pixel-water plane over a terrain's footprint. Records the water level
on the terrain (`reso_water_level`, used by Populate) and moves the terrain's Sand layer to the water line.

**`assets`**: seeded procedural low-poly assets (pine, round tree, bush, rock, grass tuft, stump) with flat
shading, 16 px/m per-face UVs and generated 32 px palette tiles, into `RB Assets/<Kind>` collections that are
excluded from the view layer.

**`pan`**: scrolling textures: the material settings, their panel and the driven preview nodes. See
[Scrolling textures](#scrolling-textures).

**`lightbake`**: baked lighting: lightmap UVs and the Cycles bake. See [Baked lighting](#baked-lighting).

**`lightgroups`**: the groups of objects to bake together, their settings, operators and panel.

**`lightlayout`**: lightmap UVs in the textures' own layout (pure numpy).

**`vertexlight`**: baked light in the meshes' vertex colours (the Vertex Colours layout). See
[Baked lighting](#baked-lighting).

**`atlas`**: texture atlas groups, their settings, operators and panel, and what sync makes of them: the plan of
each group, UVs moved into the atlas, merged meshes. See [Texture atlases](#texture-atlases).

**`atlaspack`**: atlas packing and pixels (pure numpy).

**`lamps`**: Blender lamps as Resonite lights. See [Lamps](#lamps).

**`viz`**: visualisation. Per-layer snapshots from each Generate, thumbnails, and the GPU terrain overlay with a
colour-bar legend. See [Visualisation](#visualisation).

**`diagnostics`**: what the collection costs in Resonite. See [Diagnostics](#diagnostics).

**`optimize`**: suggestions from a diagnostics report, and their buttons.

**`worldview`**: the Resonite World collection, things placed in the world by hand shown in Blender, and Send Moves.
See [The Resonite World collection](#the-resonite-world-collection).

**`__init__`**: add-on registration, scene/object/material properties, the Sync / Rebuild all / Pixel-sharp
textures / Set on all materials / Add Terrain operators, the main sidebar panel (connection, sync, the last sync's
status and warnings), and the depsgraph handler that feeds change tracking, the overlay and auto-sync.

**`ui`**: the sidebar's layout. Shared helpers (`section`: a box per concern with a heading; `warn`: a red line with
ERROR for something that needs doing; `hint`: INFO; `header_icon`: an ERROR icon in a panel header when something
inside needs attention) and the sub-panels for the active object (collision, chunks, its groups), its materials,
terrain (with Surface Layers and Terrain Overlay under it) and scatter layers. Sub-panels are registered in this
order: Object, Materials, Terrain, Scatter Layer, Baked Lighting, Texture Atlases, Diagnostics, Resonite World.
Headers flag a failed sync or fetch, stale bakes (count), atlas groups with things left out (count), and the number
of diagnostics suggestions.

## Coordinate conventions

| | Blender | Resonite |
|---|---|---|
| Handedness, up axis | right-handed, Z up | left-handed, Y up (like Unity) |
| Point `(x, y, z)` | | `(-x, z, -y)` |
| Transforms | 4x4 matrix | `C @ M @ C⁻¹`, decomposed to position, rotation `(x, y, z, w)`, scale |
| Triangle winding | | reversed (the axis change is a mirror) |
| UVs | V = 0 at the bottom | unchanged |
| Ground plane for chunks | object X/Y | Resonite X/Z |

Checked in-world with an asymmetric test texture and single-sided faces. Positions and normals are converted
with the same mapping. Vertex colours are sent as sRGB floats (baked vertex light: linear), material colours are
converted from linear to sRGB, and tangents are not sent. Each object's transform is sent relative to its parent's slot; meshes stay in
object space, so chunk sizes are in object units.

## The sync model

### Slot tags

The world is the source of truth. Every slot ResoBuild owns carries a tag:

| Tag | Slot | Components |
|---|---|---|
| `rb:root` | `ResoBuild: <collection>` at the world root | |
| `rb:assets`, `rb:textures`, `rb:materials`, `rb:meshes` | `Assets` and its three folders | |
| `rb:tex:<file hash>:<P\|B>[C][Z][7]` | one per texture (P = Point, B = Bilinear, C = clamped edges: blend colour maps and small baked maps; Z = point filtered but compressed: baked maps; 7 = BC7 asked for: baked light) | `StaticTexture2D`, and `Texture2DAssetMetadata` when Resonite converts it |
| `rb:mat:<material uid>:<hash>` | one per Blender material; one per blended layer set (uid `<object uid>b<hash>`); one per atlas page (uid `<group uid>a<kind><page>`) | `PBS_Metallic`, `UnlitMaterial`, `PBS_ColorSplatMetallic` or, for a material with baked light (uid `<material uid>l<hash>`), `PBS_MultiUV_Metallic` |
| `rb:pan:<settings hash>` | `Scroll`, child of a material whose texture scrolls | `Panner2D` |
| `rb:mesh:<mesh hash>` | one per distinct mesh | `StaticMesh` |
| `rb:obj:<object uid>:<config hash>:<transform>` | one per Blender object, nested by parenting | `MeshRenderer` (`SkinnedMeshRenderer` with blendshapes), `MeshCollider` or `BoxCollider` |
| `rb:atlas:<group uid>:<hash>` | the merged objects of an atlas group with Merge Meshes, child of the root | `MeshRenderer`, `MeshCollider` |
| `rb:chunk:<i_j>:<hash>` | child of a chunked object, one per chunk | `MeshRenderer`, `MeshCollider`, `LODGroup` |
| `rb:lod:<n>` | child of a chunk, LOD level 1 or 2 | `MeshRenderer` |
| `rb:light:<settings hash>` | `Light`, child of a lamp's slot | `Light` |
| `rb:inst:<n>:<hash>` | child of a scatter object in Instances mode | `MeshRenderer`, collider |

- **Object and material uids** are 12 hex characters stored on the Blender data block (`reso_uid`, saved in the
  .blend). Duplicates copy the property, so when two blocks share a uid the one with the shortest name keeps it
  and the others get new ones.
- **The transform in an object's tag** is the position, rotation and scale sync gave the slot, relative to its
  parent's slot. See [Connecting again](#connecting-again).
- **The hash in a tag** says what the slot was built from. For objects it covers the mesh hash, the materials,
  collision-only, collider kind, box size and chunk size. A changed hash means rebuild the components; anything
  else (move, rename, hide, reparent, blendshape weights) is a slot or component update.
- **Visibility.** A slot is active when its object is enabled for render and visible in the viewport (its eye and
  monitor toggles and those of its collections, `Object.visible_get`). Collision-only objects follow render
  visibility only, so hiding a `_col` object to work doesn't take its collider away. An object that isn't in the
  view layer at all (an excluded collection picked explicitly as the Collection) follows render visibility only.
  Hiding with the eye icon sends only a scene update, so auto-sync compares a visibility signature to notice it.

### Connecting again

A sync finds what earlier ones left in the world (`reconnect`), so nothing is sent twice:

- **Root.** Looked up by name at the world root. If it isn't there, the whole slot tree is read once (no components):
  the `rb:root` with that name anywhere, else the one whose object uids are mostly this collection's (it or the
  collection was renamed; it gets the right name again). A root named after another collection in the file is left
  to that one. The ID of a root that isn't at the world root is remembered for the session.
- **Objects** are matched by uid. If one that had a uid isn't under the root, the same tree is searched for a slot
  parented elsewhere (other builds excluded); it goes back under the build at the place it had in the world. Of
  several slots with one uid (copies made in Resonite) the first that wasn't moved counts; the others are left alone.
- **Lost uids.** They are only kept when the .blend is saved, and an undo can take them away. An object or material
  whose uid isn't in the world takes over the uid of the slot with its name, if no other block has that uid and the
  name is unique. The hashes then match too, so nothing is rebuilt.
- **Moves in Resonite.** The slot's place, the one in its tag and the object's in Blender are compared
  (`Syncer.pull_moves`, before anything is converted). Only the slot moved: the object is moved in Blender. The
  object moved, or both did: Blender's place is sent. Tags without a transform (older versions) can't tell, so
  Blender's place is sent. In a file that knew none of the build's uids and wasn't synced in this session (closed
  without saving), the world's places count.

Opening a .blend drops change tracking and remembered roots (`sync.forget`).

### Blendshapes

- An object with relative shape keys that is neither chunked nor collision only is sent as its mesh with every
  key at 0 plus one blendshape per key (one frame at weight 1, position deltas only). The renderer is a
  `SkinnedMeshRenderer` (no bones) whose `BlendShapeWeights` are the key values; a muted key weighs 0.
- The deltas are measured on the evaluated mesh, through the modifiers: sync sets every key to 0, then each key to
  1 in turn, evaluates, and restores the values. Change tracking and auto-sync ignore the depsgraph updates this
  causes (`convert.measuring_shapes`). A key whose evaluation changes the topology makes the object fall back to
  baking. Corner positions in every shape are part of the vertex key, so corners that only part in a shape are
  split. Re-evaluated modifiers aren't bit-exact (Bevel's UVs differ in the last bit), so the vertex data of
  blendshape meshes is snapped to a 2^-20 grid before hashing.
- Weights are compared with the world on every sync, reused objects included (one batched read of the skinned
  slots), and set by element ID where they differ. So a value change is a component update, never a mesh import,
  and weights Resonite didn't keep while the mesh asset was loading are repaired by the next sync. Values changed
  by drivers or animation are picked up the same way.
- Chunked objects (and collision-only ones) get their shape keys baked in at the current values: chunks and
  LODs are split and decimated from the evaluated mesh. Absolute (non-relative) shape keys are baked too.
- On each sync the whole subtree under `rb:root` is read once and indexed by tag.

### Scrolling textures

**Scroll Texture** on a material (`reso_pan`, with `reso_pan_speed`, `reso_pan_repeat`, `reso_pan_ping_pong`) becomes
a `Panner2D` whose `_target` is the material's `TextureOffset`. The settings are Panner2D's own.

- A new material gets a client-assigned ID on its `TextureOffset` field (ResoniteLink accepts an `id` on any member
  it writes), so the panner can target it in the same batch. An existing material's field ID comes from the load.
- The panner has its own child slot, so one added by hand to the material's slot is never touched. When scrolling is
  turned off, the offset goes back to 0 one batch after the slot is removed: a live Panner2D takes a value written
  to its target as its own new position.
- Panner2D's ping-pong formula leaves its range for negative speeds, so `pan.panner()` sends those as a positive
  speed with `_preOffset` = Repeat and `_offset` = -Repeat.
- In Blender a Mapping node (`ResoBuild Pan`) in front of the synced image has drivers with the same formula, so
  playing the timeline previews it. They use only Blender's simple expressions, which run without script permission.
  Resonite's phase follows the world's time, so the two match in motion, not in position at a given moment.
- It needs an image, and doesn't apply to blended layers: `PBS_ColorSplatMetallic` has one `TextureOffset` for all
  its layers. Sync reports such materials.

### Baked lighting

**Bake Lighting** lights surfaces without light sources in Resonite. PBS shaders there have no lightmap slot, and their
emission is added without being multiplied by the albedo, so the bake stores texture colour x baked light and sync
sends it as the emission map of `PBS_MultiUV_Metallic`, read through UV channel 1. Baked ambient occlusion goes in
`OcclusionMap` on the same channel. Albedo stays on channel 0 and the surface still reacts to real lights.

- **Light groups** (`lightgroups`) say what is baked together. `Scene.reso_light_groups` holds each group's name, uid
  and bake settings; `Object.reso_light_group` names the group by uid, so renames, duplicates and deletions need no
  care. The state in the list (`state()`) is worked out from the objects' bakes when it is drawn. Baking a group doesn't
  depend on selection or visibility. `upgrade()` runs when a file opens and once makes a group per bake
  for files from before groups; the old `Scene.reso_light_*` settings are still read for that.
- **Lightmap UVs** are a UV map called `RB Lightmap` (`convert.LIGHTMAP_UV`), shared by all objects baked together and
  packed at one texel density. They are made on temporary meshes in world space; only the UV map is written back.
  Objects sharing a mesh get their own copies. Meshes with all 8 UV maps taken reuse an empty one (every corner on one
  point), or give an error. `rb_light_set` on an object records the set and its face and corner counts; Bake Lighting
  makes new UVs when the group's objects or their topology no longer fit, and otherwise keeps them (hand edits too).
  New UVs drop the old bake.
- **Layouts.** *Packed* is a fresh unwrap. *Same as Texture* (`lightlayout`) keeps the texture UVs' layout, so every
  light pixel covers exactly one texture pixel. Faces that share texture space (stacked, mirrored, tiled) go on further
  copies of the layout ("pages"), because each needs its own light. Each texture's first page is placed whole, the rest
  cut to what they use or as single islands, whichever needs the smaller map. If that doesn't fit, every page is cut,
  then every island is placed by itself, always on whole pixels; only then does the resolution drop, by halves. Faces without UV area (palette colours) are refused.
- **One Map per Material** (`MATERIAL` in code) lays out and bakes every material separately, so its map starts with
  the texture's own layout. `Object.reso_lightmaps` then holds the maps by material, and `reso_lightmap` the first one.
  All maps of a bake share the ID, peak and Strength. `rb_light_slots` records the materials and which faces have them;
  a change there needs new UVs. A material added later shows no baked light until the next bake. It can take more video
  memory than one shared map: a house with 15 maps of 2048 and 20 of 1024 takes about 126 MB, one shared 4096 map
  25 MB (but coarser, as that much doesn't fit in 4096).
- **The bake** runs on temporary copies: diffuse direct + indirect light without colour, at half resolution for Packed
  and at up to 4x the map's (at most 2048² in all, or the maps' own size) for Same as Texture, averaged per pixel and
  island; denoised by a compositor render in a temporary scene; the texture colour, as sync sends it, at full resolution; and the
  materials' own emission if any glows. Objects hidden in the viewport or in render and `*_col` objects cast no shadows.
  Sun lamps and the World are left out unless **Include Sun and Sky** is on, because the Resonite world has its own.
  `convert.measuring_shapes` keeps change tracking and auto-sync from seeing the temporary changes.
- **Storage.** The maps are PNGs packed in the .blend, on `Object.reso_lightmap` and `reso_lightmap_ao`. Occlusion is
  blurry by nature, so its map has half the light map's size, but at least 64 (`lightbake.occlusion_size`); both read
  the lightmap UVs, so their sizes needn't match. Bakes from before keep their full-size occlusion until baked again.
  The light map is divided by its peak (at most 1, white on screen; a higher one makes dark areas of an 8-bit map grainy), and `EmissiveColor` (linear) is peak x **Strength**, so
  Strength changes need no new bake. A re-bake keeps Strength, Filter and
  `rb_light_uid`, so materials update in place. It gets a new ID when objects outside it still show the old maps (taken out of the group), or the
  two bakes would share their materials. Maps painted on by hand are
  sent as painted; a new bake replaces them.
- **Sync** makes one `lightbake.BakedMaterial` per material and bake. They are updated before the reuse check, so
  edits to the original material reach them even when no object is rebuilt. The texture colour inside the light map only
  follows with a new bake.
- The baked maps are filtered like the material's own texture (Closest -> Point) unless the bake's **Filter** says
  otherwise; a material without a texture
  follows the first textured one on its object.
- **Formats.** Light maps below 2048 (`sync.BC7_BELOW`) go compressed as BC7 (`PreferredFormat`, 1 byte per pixel);
  larger light maps and all occlusion compressed in the format Resonite picks: BC1 (half a byte), as the maps are
  opaque. All with DirectLoad off, which would ignore the format. BC7 costs as much as BC3, twice BC1, but keeps dark
  gradients smooth where BC1 bands; on the large maps, which take most of the memory, the saving wins. A 2048 light
  map with occlusion now takes 2.8 + 0.7 MB (before: 2.8 + 2.8 MB, both BC1), a 1024 one 1.4 + 0.17 MB (before:
  5.6 + 5.6 MB, uncompressed). Maps up to 256 (`sync.RAW_MAPS`) still go uncompressed with DirectLoad: a 256 map then takes 0.35 MB
  instead of 0.09 MB, and it can't fail to load (see [Content addressing](#content-addressing-and-garbage-collection)).
  Occlusion stays BC1 rather than the one-channel BC4 (same size): the shader reads it as sRGB, and whether the
  renderer decodes a BC4 texture as sRGB isn't in Resonite's managed code, so it couldn't be checked.
- Unlit, transparent and scrolling materials keep their normal component (`PBS_MultiUV_Metallic` has no transparent
  mode). Terrain, scatter, water and instanced scatter sources show no baked light.
- **Vertex Colours** (`VERTEX` in code, `vertexlight`) keeps the light in the mesh instead of a map. Light maps hold
  texture colour x light, so they must be as fine as the texture, which is what costs video memory. Resonite's
  `PBS_VertexColorMetallic` with `VertexColorTarget` Emissive multiplies its emission by the vertex colours, so sync
  sets `EmissiveMap` to the material's own albedo texture (no new texture), `EmissiveColor` to its tint (linear) x
  **Strength**, and the vertex colours to the light. No light textures and no lightmap UVs; the mesh gets a colour per
  vertex (16 bytes each over the link, 8 on the GPU). Use it for props and finely meshed objects. Light only changes
  at corners, so big flat walls with few vertices show it coarsely: the bake warns about objects with a quarter of
  their surface in faces over 2 m across, and suggests subdividing them. It doesn't subdivide by itself.
  - **The bake** writes a corner colour attribute `RB Light` (float, linear, not clamped) with Cycles' bake to colour
    attributes, through the modifiers: diffuse direct + indirect light without colour, Live lamps in two passes, the
    sun and sky only when asked for, hidden objects and `*_col` casting no shadows, `convert.measuring_shapes` on;
    the same bake scene as the light maps. Each corner is one sample point, so it takes 4x the group's samples and
    isn't denoised; corners of one vertex with one normal are averaged, so smooth surfaces have no seams. A glowing
    material's own glow is added as glow / its colour, as sync multiplies the colour back; except glow through an
    image other than the albedo texture (`vertexlight.texture_glow`): corners on bright texels got 30-50x light that
    smeared across their faces like a highlight, so it is left out (still lighting the rest) and the bake says so.
    The user's active and
    render colour attributes stay as they were.
  - **No occlusion.** There is no second UV channel for an occlusion map, so it is left out: the light is all the
    bake gives. Resonite's ambient light still reaches corners.
  - **Colour space.** Meshes imported over ResoniteLink are in the Linear colour profile, and Resonite uploads their
    colours unconverted as half floats, so the light reaches the shader linear and may go above 1. There is no peak
    to divide by. `VertexColorInterpolationSpace` is set to Linear too.
  - **Storage.** The object holds the bake's ID (`rb_vlight_uid`), a hash of the light, what it was baked for
    (`rb_vlight_set`: set, object count, corner count) and the live lamps; `Object.reso_vlight_strength` is
    **Strength**, kept the same on every object of the bake. A re-bake keeps ID and Strength, so the materials update
    in place; the meshes are sent again. Objects sharing a mesh get their own copies.
  - **Sync** sends one `vertexlight.LitMaterial` per material and bake, updated before the reuse check like the light
    map's. On faces of materials that show baked light the light replaces the vertex colours; faces of unlit,
    transparent and scrolling materials keep the user's colours (white without them), as `UnlitMaterial` shows vertex
    colours. A light map wins over vertex light on an object that has both. Faces that an Avatars and Props lamp would
    light twice get `PBS_VertexColorSpecular` with black albedo and specular.
  - **Switching layouts.** A Vertex Colours bake drops the objects' light maps (their UVs stay); a light map bake drops
    the vertex light. Their materials have other IDs (`v`/`n` instead of `l`/`m`), so the old ones are replaced and
    collected. The group shows "bake again" while the objects don't have its layout's light.

### Texture atlases

**Atlas groups** put the textures of some objects together at sync, so Resonite has fewer textures, materials and draw
calls. Blender's meshes, UVs, materials and images are never changed: the atlas only exists in what sync sends.

- **Groups** work like light groups: `Scene.reso_atlas_groups` holds each group's name, uid and settings (Page Size,
  Padding, Merge Meshes, Merged Collider); `Object.reso_atlas_group` names the group by uid. Terrain, scatter, water and colliders can't
  join (`atlas.can_atlas`). The panel (Texture Atlases) shows what the last sync, Analyze or **Check** worked out
  (`atlas._status`, plain values per group): materials atlased, pages and their sizes, textures and estimated video
  memory before and after, what is left out and why, what is merged.
- **Kinds.** Each combination that needs its own material settings has its own atlas: lit or unlit, Closest or
  Linear, opaque, cutout or transparent. An atlas has one or more pages; each page is one material
  (`atlas.AtlasMaterial`, uid `<group uid>a<L|U><P|B><O|C|A><page>`, white colour) with one texture.
- **What goes in.** Every material of the members, as a rect: its texture at its own size with the material's colour
  multiplied in (in linear light, as the shader does: `atlaspack.tinted`), or for a material without a texture a 4 px
  swatch of its colour, whose faces get every UV in its middle. A swatch goes in the Closest atlas of its kind when
  there is one. Identical (texture content, colour) pairs share one rect. `convert.material_info` gives textured
  materials a white colour apart from the alpha, so in practice the alpha of transparent and cutout materials is what
  gets multiplied in.
- **Left out**, keeping their own texture and material (the panel says why): textures whose UVs leave 0-1 by more
  than 0.001 on any member's faces in the evaluated mesh (the texture repeats; one member is enough, so a material is
  atlased everywhere in the group or nowhere); scrolling materials; textures larger than a page. The UV bounds are
  kept per object while change tracking says it wasn't edited (`atlas.uv_bounds`).
- **Packing** (`atlaspack`, no Blender imports). Every texture keeps its size and goes on whole pixels, at a position
  that is a multiple of 4 (BC blocks), in a cell with at least Padding pixels on every side (default 4; Closest
  atlases use half, but the start rounds up to 4, so their gutter is 4 too). The whole cell is filled by stretching
  the texture's edge pixels, so bilinear filtering and the first two mipmap levels never reach a neighbour. Cells go
  in tallest first, each as low and then as far left as it fits (skyline); a few page widths are tried and the
  smallest area kept. A page is as small as its contents, in steps of 4 pixels (not a power of two); converted pages
  are sent with `PowerOfTwoAlignThreshold` 0, as Resonite otherwise resizes a texture within 5% of a power of two
  (tag letter `E`). What doesn't fit
  on one page of Page Size goes on another page: **pages, not downscaling**, so pixel art stays exact. Opaque pages get
  alpha 255 everywhere, so Resonite compresses Linear ones as BC1; Closest pages go uncompressed like any Closest
  texture.
- **At sync** `atlas.build()` makes a `Plan` per group with members in the collection. `Plan.remap()` runs on the
  converted mesh, after `lightbake.mark_baked_only`: atlased triangles get their UVs clamped to 0-1 and moved into
  their rect, `u' = (x + u * w) / W`. Blender and Resonite both have V = 0 at the bottom and pages are stored bottom
  row first like Blender images, so nothing is flipped, and a Closest texel (i, j) of a texture is texel (x + i, y + j)
  of the page. Vertices shared by faces of different rects are split. The faces' submesh code becomes
  `atlas.code(k, slot, only)` (from 2^20), which `Syncer._mats` turns into atlas material k or its baked version.
  Original materials no object shows as themselves any more aren't sent.
- **Change tracking and content addressing.** Pages are PNGs from `convert.png_file`, tagged by content like any
  texture, so an unchanged page isn't sent again. Atlas materials are addressed by uid and updated in place. The plan's
  digest (Page Size, Padding, every material's rect and page) is in each member's settings fingerprint. So joining or
  leaving, a texture's size, filter or kind, or a material starting to repeat rebuilds the members; a pixel or colour
  edit that leaves every rect in place only sends the new page and updates its material.
- **Baked light.** The atlas only happens at sync. Bakes read the original textures through the original UVs, and the
  lightmap is UV1, which the atlas doesn't touch: light maps stay valid with or without an atlas, and making or
  deleting a group needs no new bake.
  - A shared map (Packed, Same as Texture): the baked version of an atlas page is `PBS_MultiUV_Metallic` with the page
    as albedo on UV0 and the bake's maps on UV1, one per page and bake.
  - One Map per Material: each original material has its own maps, so its faces get a baked material of their own
    (uid from the page, the original material and the bake) that still shows the page: fewer textures, not fewer
    materials. The panel says so.
  - Vertex Colours: `PBS_VertexColorMetallic` uses its albedo texture as `EmissiveMap`; that is the page, so atlased
    vertex-lit materials share one material per page.
  - Faces with baked light only (`lightbake.ONLY`) get the page's `PBS_MultiUV_Specular` / `PBS_VertexColorSpecular`.
- **Merge Meshes** (on by default). The members become one slot under the root, tagged `rb:atlas:<group uid>:<hash>`
  and called `<group> (merged)`, at the root's origin: the mesh is in the root's space, the space top-level objects'
  transforms are in (each member's world transform applied, mirrored members turned round). One `MeshRenderer` with a
  submesh per material (atlas pages and left-out materials), and a `MeshCollider` when a member has a mesh collider:
  from those members only, as a mesh of its own when not every member has one. With the group's **Merged Collider**
  (off by default) every merged member collides, whatever its own Collider setting, and the collider is the render
  mesh itself, so a room needs one switch rather than a setting per object. Box-collider members stay apart either way. Members get no slots; their children go
  under the next slot up. Turning Merge off brings the members' slots back, and garbage collection removes the merged
  slot. Resonite culls the merged group as one piece and its items can't be moved one by one there, so a group is best
  one area (a room, a shelf).
  - Not merged, and reported: objects with shape keys, chunked objects, box colliders, a light map per material, and
    objects from another bake than most members (one mesh has one UV1 layout: its members share one light map, or one
    vertex-light bake, or have none). Hidden members are left out of the mesh and get no slot.
  - The merged slot has a change-tracking entry of its own: it is reused when no member was edited or moved and the
    plan is the same. Otherwise the whole mesh is sent again, since the members' transforms are in it.
- **Diagnostics.** `DrySyncer` runs the same code: pages count once each, and a merged group is one object
  (`<group> (merged)`) with one renderer.
- **Numbers** (`test_atlas.py`): 12 props, each with its own 64 px texture (6 Closest, 6 Linear): 12 textures become
  2 pages and 12 materials 2; 12 draw calls become 2 with Merge Meshes (12 without), 12 renderers 1. Video memory goes
  from 0.15 to 0.19 MB: each 64 px texture takes a 72 px cell with its padding. Smaller textures pay more (16 px takes
  24 px), so the atlas is for draw calls and materials, not memory.
- Checked against the fake world only. How it looks, bleeding at far mipmap levels (from level 3 on, neighbours mix
  whatever the padding), pages that aren't powers of two and culling of merged groups need a live world.

### Lamps

A lamp's `reso_light_mode` is *Baked Only* (default), *Live* or *Avatars and Props*. The last two create a Resonite
`Light` on a tagged child slot, turned because Blender lamps shine along -Z and Resonite's along +Z.

- **Live:** the bake is done in two passes: everything else with direct and bounce light, then the live lamps alone
  with bounce light only, so their direct light isn't counted twice. The map stores their names (`rb_light_live`), and
  the panel says when they changed.
- **Avatars and Props:** Resonite's `Light` has no culling mask, so the lamp can't skip the house. Instead
  `lightbake.mark_baked_only` gives faces turned towards such a lamp their own submesh with `PBS_MultiUV_Specular`, black
  albedo and specular, and only the baked emission. Those faces also ignore the sun, ambient light and other lights. It
  works per face because houses often use one material inside and outside; the outside faces away and keeps reacting.
  Walls don't count as blocking (lights without shadows shine through them), nor do range and cone within an object, so
  a flat wall never changes halfway. A material's **Real Lights** setting overrules it.
- **Brightness:** Blender falls off with 1/d², Unity with 1 / (1 + 25 d²/range²), so the two are matched 2 m from the
  lamp, or a third of the range when that is closer. Unity's intensity is a gamma value here
  (`m_LightsUseLinearIntensity: 0` in Renderite), hence the power of 1/2.2. **Range** is 1 m by default; at 0 it is
  automatic and ends where a white surface gets 0.02. Area lamps become 150° spots.

### Diagnostics

**Analyze** reports texture memory (textures, baked light, baked occlusion, blend maps), meshes, triangles, draw calls,
lights and colliders, for the whole collection or the selected objects. `diagnostics.DrySyncer` is the real `Syncer`
run against a pretend empty world: it converts everything like a first sync, sends nothing and records textures,
renderers and meshes. So anything sync does differently later shows up without changes here. `test_diagnostics.py`
compares it with a real sync.

- Video memory is estimated from each file's size in pixels and the format Resonite allocates (shown per texture in
  the panel and the report): 4 bytes per pixel uncompressed (RGBA32), 1 for BC7 where sync asks for it, else what
  Resonite picks from the pixels (on Windows; from the decompiled `StaticTextureProvider`): BC1 (1/2) when every
  pixel is opaque, also in a file with an alpha channel, BC3 (1) otherwise. Plus a third for mipmaps. Whether pixels
  are opaque is known for files without an alpha channel and for the PNGs the add-on writes (`convert.opaque_files`);
  for other files it is read from the Blender image, once per file content.
- Triangles and draw calls are at full detail, before LODs and culling, and leave hidden objects out. Their textures
  and meshes do count.
- Reports are kept per scene until Blender closes.

**Suggestions** (`optimize`) are worked out from the report each time the panel draws; their buttons change ordinary
settings, can be undone, and analyze again:

| Suggestion | When | What the button does |
|---|---|---|
| Linear | Closest textures of 512 pixels or more | Sets the Image Texture nodes to Linear, so they are compressed |
| Shrink | finer than 1200 pixels per metre, even where the texture is stretched the most | Switches to halved copies; the originals stay in the file |
| Shared light map | One Map per Material takes over 5 MB more than one map would | Bakes those objects again into one map |
| Maps sent twice | Closest and Linear materials share a baked map | Sets the bake's **Filter** to Linear |
| Occlusion | over 5 MB of baked occlusion | Removes it, keeps the light |
| Decimate | over 5000 triangles and under 1 m | Adds a Decimate modifier at 0.5 |
| Terrain LODs | a terrain over 20,000 triangles without them | Two levels, chunks of 16 m if it has none |
| Lamp shadows | more than 3 lamps with them | Turns them off |
| Hidden objects | they alone use over 5 MB | Only selects them |

### Content addressing and garbage collection

- **Meshes** are tagged with the first 16 hex characters of a SHA-256 over the import header and payload.
  **Textures** with a SHA-256 of the PNG file plus the filter mode. Identical meshes and textures are imported
  once and shared; a reverted edit reuses the old asset.
- **Uncompressed textures use `DirectLoad`** (pixel art, weight and height maps, baked maps up to 256). Otherwise
  Resonite converts each one to a variant first, and that failed for about 4% of imports (9 of 240, against 0 of 240
  with DirectLoad; "Could not gather asset variant" in its log). It remembers the failure for the session, also for a
  re-import of the same file. A chunk whose weight map is missing shows all its layers mixed evenly. Sync turns
  DirectLoad on for textures sent before it did this (tags ending in exactly `P`, `PC` or `BC`; compressed ones keep
  it off).
- **Converted textures that don't load are imported again.** Each converted texture (DirectLoad off: smooth textures,
  baked maps) gets a `Texture2DAssetMetadata` on its slot pointing at it. Sync reads its `ActualLoadedVariant`, which
  Resonite's `Texture2D` sets once a variant's data is loaded (`Width` and `Format` are no help: they are set from the
  variant asked for, before it loads). A texture still without one is noted with the time (`sync._unloaded`, per
  Blender session); if a sync at least `RETRY_AFTER` (120 s) later still sees none, it imports a copy of the file
  whose bytes differ (a private `rbRt` PNG chunk or a JPEG comment, `convert.changed_copy`) and sets the new URL on
  the same component. Resonite's local asset store names assets by content, so the copy is a new asset with no
  remembered failure. The tag stays the same. Each further try waits twice as long, at most `RETRIES` (2) per texture
  and session; a texture that loads is forgotten. The wait keeps textures that are still converting (BC7 is slow to
  encode, and a world that was just opened loads everything) from being imported again. If a Resonite build doesn't
  report `ActualLoadedVariant`, nothing is retried. Checked against the fake world only (`test_lightbake.py`); that
  Resonite reports the member through ResoniteLink and that a changed copy converts where the original failed still
  need a live test. DirectLoad always decodes RGB as sRGB, whatever `PreferredProfile` says, so
  weight and height maps are stored sRGB encoded (`splat.srgb_encoded`; alpha is linear either way). Plain values
  would reach the shader too low, and zero-weight layers would show through around every border.
- **Materials** are addressed by uid, not content: a colour or texture change updates the existing component in
  place. A blended layer set's uid comes from its object and its layers, so a new colour map updates it in place. A lit/unlit flip changes the component type, so the material slot is replaced and every object using it
  gets its renderers rebuilt.
- **Garbage collection** at the end of each sync removes object slots whose uid is no longer in the collection
  (with everything under them), and texture, mesh and material slots nothing used this sync.

### Batching

- New slots and components get **client-assigned IDs** (`RB<uniqueSessionId>_<random>_<counter>`), so later
  operations in the same batch can reference them (a renderer pointing at a mesh created a moment earlier).
- Each phase queues its operations and sends them as `dataModelOperationBatch` messages of up to 1000
  operations: load; materials and textures; one batched read of the current components on slots that need
  rebuilding; then the object, chunk and instance slot changes together with their new components; then garbage
  collection. Round trips stay roughly constant as the world grows.
- **Asset imports** (`importMeshRawData`, `importTexture2DFile`) can't go in a batch. They are pipelined (up to
  16 in flight) and their URLs are filled into the queued `StaticMesh` / `StaticTexture2D` members before the
  batch is sent.
- Per-operation failures in a batch raise one error naming every failed operation (removing a slot that went
  with its parent is allowed to fail).
- `MeshRenderer.Materials` is sent in the same operation as the component. This relies on Resonite 2026.11 /
  ResoniteLink 0.13 setting reference-list targets on creation; `sync.REF_LIST_TWO_PASS = True` restores a
  second pass for older builds.

### Chunks and LODs

- **Chunk Size** (`reso_chunk`) > 0 splits the evaluated mesh by triangle centre into `size × size` squares on
  the ground plane. Each chunk is a child slot with its own mesh, renderer and collider, so Resonite can cull it
  and an edit re-sends only the chunks whose content hash changed.
- **LOD Levels** (`reso_lod`, 0-2) decimate **each chunk** by vertex clustering on a world-aligned grid
  (`chunk/8` for LOD1, `chunk/4` for LOD2), flat shaded, keeping materials and corner UVs/colours
  (`convert.chunk_lods`). Vertices on the chunk's open border are **kept exactly**, so every LOD level of a chunk
  has the same border as its full-resolution mesh. Resonite picks each chunk's level on its own screen size
  (sprinting widens the FOV, which moves every threshold), so neighbours often show different levels; with
  identical borders any mix is watertight. (Decimating the whole mesh before chunking, as earlier versions did,
  gave zig-zag coarse borders at averaged heights: see-through cracks wherever a chunk met a neighbour at
  another level.) The cost is the border's vertices: LOD2 of a 16 m chunk on a 1 m grid is about 18% of LOD0's
  triangles (it was about 8%).
- Heightfield chunks (every triangle facing up, like terrain) cluster in **columns** (X/Z only). 3-D cells cut a
  column at height-band edges (terrace steps, steep slopes) into separate clusters whose averaged points fold
  triangles over: upside down, they are back-face culled and show as holes from above.
- Each chunk then gets an `LODGroup`: LOD0 → LOD1 at 30% of screen height, LOD1 → LOD2 at 10%. **Cull Below**
  (`reso_lod_cull`) is the threshold of the last level (0 = never hidden); with no LOD levels it gives a
  cull-only group.
- Mesh colliders on chunks use the **coarsest** level: much cheaper, same footprint.
- Collision-only objects (`*_col`) get no renderers and so no LODs.

### Prop LODs

Chunked objects get LODs per chunk (above). Everything else, and whatever a scatter layer places, gets them from its
own settings (`proplod`):

- **Settings** on the object: LOD Levels (`reso_lod`, 0-2, the same property chunks use), Detail per Level
  (`reso_lod_ratio`, default 0.4: LOD1 keeps that share of the triangles, LOD2 its square), LOD1 / LOD2 Mesh
  (`reso_lod1`, `reso_lod2`: the user's own mesh for that level; its object's transform is ignored) and Cull Below.
- **Generated levels** are Blender's Decimate (Collapse) on a temporary object made from the evaluated mesh, with the
  object's material slots, evaluated with `convert.measuring_shapes` on so change tracking ignores it. Collapse keeps
  silhouettes, UVs and materials, which vertex clustering on a coarse grid wipes out at prop size. Results are cached
  per (object, full mesh digest, share kept) until `sync.forget()`.
- **Own LOD meshes** are left out of `synced_objects` and of `scatter.source_items`, and their materials join the
  sync's materials. An edit to one marks the objects using it, and the scatter layers placing those (`sync._mark`).
- **A plain object** gets LOD child slots (`rb:lod:<n>`) and an `LODGroup` like a chunk, handing over at
  `proplod.SCREEN` (15% and 5% of screen height: a prop is small next to a 32 m chunk) and hidden below Cull Below.
  Not for objects with blendshapes, baked light or atlased faces: their LOD meshes couldn't show what the full mesh
  does (they'd need the blendshapes, the lightmap UVs or vertex light, the atlas UVs).
- **Instances mode:** every instance slot gets its source's LOD levels and Cull Below the same way. The LOD meshes
  are content addressed, so all instances of a source share them. LOD digests and Cull Below are in the instance tag.
- **Merged mode:** the layer's group stores, before Realize Instances, each instance's item index (`rb_lod_item`),
  transform (`rb_lod_xform`, a 4x4 matrix) and number (`rb_lod_inst`); they survive realizing as point attributes.
  `convert.mesh_arrays` reads them into `MeshArrays.instances` and a per-vertex `anchor` (the instance's origin), and
  `split()` then puts each triangle in the chunk of its instance's origin: an instance is never cut between chunks.
  `proplod.merged_lods` builds each chunk's LOD level n from the same instances with their objects' level-n meshes
  (the coarsest they have when they have fewer levels, the full mesh with none), transformed by the stored matrices;
  a collection item expands to its mesh objects where Collection Info puts them (world transform less the instance
  offset). The layer has as many levels as its most detailed source, and uses the chunk thresholds and its own Cull
  Below. Its own LOD Levels doesn't apply. Its settings fingerprint holds its sources' LOD settings.
- **Colliders** of objects and chunks with LODs use the coarsest level, as for chunks.

### Change tracking

Converting a large mesh is the expensive part of a sync, so unchanged objects are not converted again.

- With the add-on registered, the depsgraph handler records the uids of objects whose geometry, data or
  properties changed (a mesh or curve update marks every object using it), each with an increasing edit number.
  Pure transform changes don't count: transforms are compared on every sync anyway.
- After a sync, the syncer remembers per object its settings fingerprint, its tag, its chunk tags with their
  LOD-slot counts, its instance tags, the mesh assets it uses and its material uids, keyed by
  `(ResoniteLink URL, collection name)`, together with the edit number the sync started at.
- On the next sync an object is **reused without conversion** only if all of these hold:
  - tracking is on and the cache belongs to this URL and collection;
  - the root slot existed and has the same ID as last time (a root created during the previous sync had a
    client-assigned ID, so the sync after it still converts everything);
  - the object wasn't edited after this collection's last sync, and this isn't Rebuild all. Edit marks are never
    cleared, so syncing collection A doesn't hide an edit that collection B still has to send;
  - its settings fingerprint matches: object type, `_col` name, collider, chunk size, LOD levels, cull
    threshold, material slot names, scatter mode and source collection, and its atlas group's layout;
  - the world still holds exactly the object, chunk, LOD and instance tags it sent;
  - all its mesh assets and materials still exist and none of its materials was replaced.

  A reused object only gets its name, visibility, transform and parent compared and updated.
- A sync that fails records nothing, so the next try converts the edited objects again.
- Every material a renderer points at counts as used, including on reused objects, so garbage collection
  never deletes one from under an unchanged renderer (this includes the implicit `default` material for objects
  without material slots).
- Plain scripts that import the modules without registering the add-on have tracking off and convert
  everything on every sync. Results are identical either way: `tools/test_changes.py` ends with a full
  conversion that must find nothing to change.

### What is never touched in-world

- Anything outside the `ResoBuild: <collection>` root. The one exception: a slot at the world root with exactly
  that name but no `rb:root` tag is removed and replaced.
- Slots without an `rb:` tag, wherever they are (lights, grabbable props, ProtoFlux you add by hand).
- Components other than `MeshRenderer`, `SkinnedMeshRenderer`, `MeshCollider`, `BoxCollider`, `StaticMesh` and
  `LODGroup` on ResoBuild slots. Rebuilds and Rebuild all remove and recreate only those six, so a `Grabbable`
  added to an object slot stays.

Things that **do** go: deleting an object in Blender deletes its slot with everything under it, hand-made
children included. A chunk that no longer exists is removed with its children, and a rebuilt chunk replaces its
LOD slots.

The one write outside ResoBuild's roots is **Send Moves**: the position, rotation and scale of world items the user
unlocked in the Resonite World collection. See below.

## The Resonite World collection

**Fetch World** (`worldview.fetch`) shows what was placed in the world by hand, so it can be seen while building and
moved from Blender. It reads the world root's children and keeps one stand-in object per item in the collection
`Resonite World` (marked with the ID property `rb_world`, like each stand-in and its lamps).

**What counts as an item.** A direct child of the world root. `worldview.skip_reason` leaves out, each from what a live
world holds at its root:

| Rule | Why |
|---|---|
| tag `rb:root`, or a name starting `ResoBuild:` | sync's builds |
| a `UserRoot` component, or a name starting `User ` | users: avatar, dash and tools |
| `Assets`, `Roles`, `__TEMP`, `Undo Manager`, an `UndoManager` component | the world's own system slots |
| not persistent (unless **Temporary** is on) | temporary things, not saved with the world |
| inactive (unless **Inactive** is on) | switched off, not seen in the world |
| tag `Developer`, a `SceneInspector` or `WorkerInspector` | inspectors of the developer tool |
| a `Canvas` or `RectTransform` on the slot | UI panels and pieces dropped at the root |
| a ProtoFlux node component (`[ProtoFluxBindings]...`) on the slot | loose ProtoFlux nodes |
| no enabled renderer and no light in its first 4 levels | nothing to show (empty holders, particle-only effects) |

Plain containers one level down (an item that is only a folder of items) aren't looked into: the folder is the item.

**Stand-ins.** One object per item, at the item's place (`convert.from_reso_matrix`, as sync converts; a root child's
place is its world place). The item and its active slots are read 4 levels deep (`worldview.DEPTH`), with components;
meshes, materials and textures they point at elsewhere (in `Assets`) are read in two more batches.

- **Shapes.** A `MeshRenderer` or `SkinnedMeshRenderer` whose mesh is procedural becomes that shape in the stand-in's
  mesh, at the renderer slot's place in the item: `BoxMesh`, `SphereMesh` and `IcoSphereMesh`, `CylinderMesh` and
  `ConeMesh` (centred, along Y), `CapsuleMesh` (an ellipsoid), `QuadMesh`, `GridMesh` and `RingMesh` (a flat quad in
  their XY plane with their `Rotation`, facing -Z like Resonite's, UVs (0, 0) bottom left), `TorusMesh` (a box around
  it). Sizes and placement are from the decompiled generators. The first material's `TintColor` / `AlbedoColor`
  colours it.
- **Images.** A shape whose first material has a `StaticTexture2D` (`Texture`, `AlbedoTexture`, ...) is textured with
  the picture when it is found on disk (`worldview.Images`): `local://<machine>/<file>` is `<data>/Assets/<file>`;
  `resdb:///<sha256>.<ext>` names the file by its content, and Resonite keeps downloads under other names (GUIDs in
  its cache, local names in `Assets`) with the index in its own database, so files are found by hashing them. The
  hashes are kept by path, size and time in `resobuild_resonite_images.json` in the temp folder; only files with the
  URL's extension are hashed, and the first fetch that needs them takes a while (in one install: 28 s for its
  2,500 PNG files in `Assets`; 1.4 s for the whole fetch after that). The folders are add-on
  preferences, empty for the default ones (`%USERPROFILE%/AppData/LocalLow/Yellow Dog Man Studios/Resonite` and
  `%TEMP%/Yellow Dog Man Studios/Resonite/Cache`). A picture that isn't found leaves a plain plane with the quad's
  size, so the aspect is right. Resonite's converted variants (its own compressed formats) aren't read.
- **Lights.** A `Light` becomes a lamp under the stand-in (type, colour, range times the slot's world scale, spot angle,
  shadows, and a power that `lamps.live_light` turns back into the same intensity), turned like sync's lamps. It is
  in *Live* mode so the viewport shows its range. Lights of particle systems (on slots with PhotonDust components or
  tagged `AUTO_INJECTED`) are templates and left out.
- **Anything else that renders** (imported meshes, text) gets a wire box around its primitive colliders (box, sphere,
  capsule, cylinder, cone), or a small cube empty when it has none. ResoniteLink can't download assets, so imported
  meshes (`.meshx`) aren't shown; reading them from the cache is a later step.
- Each stand-in stores (`Object.reso_world`) the slot id and name, its path, the place last read (Resonite position,
  rotation, scale), a fingerprint (its own component types) and its settings. A fetch rebuilds the look each time.

**Matching.** Slot ids change between Resonite sessions. A fetch pairs each item with a stand-in by slot id when the
name is the same too, then by name and fingerprint: the nearest one within 1 m (`NEAR`), or any distance when there is
one of each. Nothing is ever written into world items to find them again.

**Ownership is unknown.** ResoniteLink gives `Reso_` ids instead of RefIDs and items carry no creator field, so who
spawned an item can't be told. Moves are opt-in: every stand-in starts locked (Blender's transform locks), and **Allow
Moves** unlocks one.

**Fetching again.**

- An item that moved in Resonite moves its stand-in. Locked stand-ins always go back to Resonite's place.
- An unlocked stand-in moved in Blender and not sent keeps its place, unless the item also moved in Resonite: then
  Resonite wins and the report names the conflict.
- An item no longer at the root (removed, or held by someone: a held item is under the user's slot) is marked
  **Gone** and locked; it is found again by id if it comes back. **Remove Gone** deletes such stand-ins from Blender.
- **Hide** hides a stand-in and its lamps in the viewport; fetches keep it hidden, and its moves aren't sent.
- Deleting a stand-in in Blender only stops tracking: the next fetch brings it back (hide it instead).

**Send Moves** (`worldview.send_moves`) takes the unlocked, visible, not gone stand-ins whose place differs from the
one last read. It reads their slots first (one batch) and skips, with a note, any that is gone, renamed, no longer at
the root, or moved in Resonite since the fetch. The rest get one `updateSlot` each with position, rotation and scale
only, in one batch, converted with `convert.transform`. After `READBACK_DELAY` (0.25 s) they are read again: a place
that didn't stick (driven by ProtoFlux, physics, held) marks the stand-in **Moves Itself**, locks it and puts it at
Resonite's place. Nothing is ever sent for locked stand-ins, and nothing is deleted, reparented or added.

**Left alone by the rest.** `sync.synced_objects` skips stand-ins and the collection (also when it is picked as the
Collection), so sync and diagnostics never send or count them and they never become ResoBuild lamps.
`lightbake.can_bake` refuses them. They are disabled for render, so the bake neither sees them nor lights with their
lamps; **In Bake** turns that on per item: its shapes cast shadows and its lamps count as Live (their bounce light is
baked, their direct light is Resonite's).

Checked against the fake world (`test_worldview.py`) and read-only against a live world (`worldview_probe.py`). That
`updateSlot` on a hand-placed item sticks, and how a driven or held item answers, needs a live write.

## Terrain pipeline

```
layer stack ──► heightfield engine ──► rb_* point attributes ──► ResoBuild Terrain ──► ResoBuild Surface ──► scatter
(obj.reso_stack)  (tiled if large)     on the base grid           modifier (GN)        modifier (GN)          objects (GN)
```

**1. Layer stack.** Layers run top to bottom on a `Field` covering the base grid's footprint in object space, so
moving the object doesn't change the terrain. Resolution (`cell`, default 0.5 m) is independent of the mesh's
grid spacing.

| Group | Types |
|---|---|
| Shapes | Noise (fBm), Ridged, Billow, Cells (Worley), Island Falloff, Heightmap Image, Offset |
| Operators | Terrace (with strata noise), Smooth, Clamp, Hydraulic Erosion, Thermal Erosion |
| Splines | Path / River (flatten or carve-only along a curve), Ridge |

Shapes blend by add, max, min, multiply or replace with an opacity. Every layer can be limited by a height band,
slope band or noise mask. Presets: Terraced Plateaus, Rolling Hills, Eroded Mountains, Island, Canyon Lands;
each also sets the modifier's terrace step and the Snow layer's snow line.

**2. Heightfield engine and tiling.** If the footprint is larger than the stack's Tile Size (default 256 m), the
stack runs through `run_tiled` with an overlap apron (default 64 m). Generators match exactly across tiles;
erosion matches closely once the apron is wider than the distance flow travels. Generation is skipped when a
hash of all layer parameters, curve points, image names and bounds is unchanged.

**3. `rb_*` attributes.** Results are written onto the base grid as float point attributes:

| Attribute | Meaning |
|---|---|
| `rb_height` | metres added on top of the base grid |
| `rb_flow` | 0..1, where water gathers and runs (log of contributing area, fixed scale so tiles agree) |
| `rb_deposit` | 0..1, where erosion laid down sediment |
| `rb_wet` | 0..1, topographic wetness |
| `rb_curv` | curvature in 1/m, positive in hollows |

**4. Terrain modifier** (`ResoBuild Terrain`, one shared node group, rebuilt whenever a terrain is added, so
add-on updates reach old files; every modifier using it gets its input values back by socket name, since the
rebuilt inputs have new identifiers):
adds its own optional noise (Height, Noise Scale, Detail, Seed; presets set Height to 0) and `rb_height`, snaps
to Terrace Step, sets flat shading, projects UVs per face (top faces from above, steeper than Cliff Angle from
the side along the dominant axis) at Tile Size metres per texture repeat, and sets material index 0/1 by slope.
UVs are stored as the `UVMap` corner attribute.

**5. Surface layers** (`ResoBuild Surface: <object>`, always kept last): replaces the mesh's material slots
with the enabled layers' materials and sets each face's material index. Layer 1 is the base; each later layer
paints over earlier ones where all its enabled rules hold: face-centre height, face slope, and an attribute
(evaluated per face, missing attributes read 0). Breakup noise jitters height by up to ±2 m, slope by ±10° and
the mask by ±0.2 at breakup 1. A non-base layer with no rules paints only through its brushes. Changing any
layer setting rebuilds the node group.

Brushes: each brush collection is read with Collection Info (relative space) and realized, then each face
centre raycasts straight down from above the terrain onto it; a hit marks the face. A layer applies where
`rules AND NOT erase`. Paint uses a second switch chain after all the rule layers, in layer order, so paint wins
over every rule and the later layer wins where paint overlaps. Brushes are separate objects, so they live
outside the generated mesh and survive regeneration; sync never sends them because `RB Brushes` is disabled for
render.

**5b. Blended surface layers** (`obj.reso_surface.blend`, on for new terrains): see
[Blended surface layers](#blended-surface-layers). The per-face material indices above stay as they are; only
what sync sends for the top faces changes.

**6. Scatter.** A scatter object has the terrain's transform and reads the terrain's evaluated mesh. Poisson
points (density per m² of ground plan, minimum distance) on faces selected by surface layer index (first 16
layers), height, maximum slope and an attribute range; density is modulated by clustering noise; each instance gets
random yaw, optional alignment to the ground normal, random scale and a sink offset. The items of the collection (its
objects and its child collections) share the density equally.

- **Per-item settings.** `reso_scatter.items` holds a `ScatterItem` for each item that has its own scale range,
  alignment, random rotation or sink. Each has a `use_` flag; without it the item follows the layer
  (`scatter.item_settings`). They belong to the layer, so two layers can treat the same object differently.
- **Item size.** `scatter.item_radius` measures the evaluated source: the radius of the vertical cylinder around its
  origin that holds it at any yaw, and at any tilt up to Align to Ground × Max Slope. Cylinders that don't overlap
  mean items that don't, so small plants also stay out from under tree crowns.
- **Size classes.** A Poisson pass knows one distance only. Each item's scale range is therefore split into classes
  of at most 1.25× (wider when a layer would need more than 48), each placed by one `ResoBuild Scatter Class` group
  node, largest first. Within a class the distance is twice its largest radius (or Min Distance); against everything
  placed before, it is the class's largest radius plus the other item's. The ground is flattened to z = 0 first, so
  distances are horizontal.
- **Between layers.** Each layer's points come from its own `ResoBuild Scatter Points: <object>` group, which nests
  the group of the layer before it. The layer with the largest items goes first. So changing a layer can move items in
  the layers after it. Min Distance only counts within a layer.
- **Staying current.** Sizes and order are baked into the groups. `scatter.refresh` compares them with the sources
  after every depsgraph update and before a sync, and rebuilds the layers that differ.

| Sync As | In Blender | In Resonite |
|---|---|---|
| Merged (default) | instances realized into one mesh | a normal chunked object (chunk = max(32 m, terrain chunk), Cull Below 0.02) with the sources' materials; each instance whole in one chunk, chunk LODs from the sources' LOD meshes ([Prop LODs](#prop-lods)) |
| Instances | instances kept | one `rb:inst` slot per instance, all sharing the source object's mesh asset, collider settings and LODs |

Populate adds five merged layers (Forest, Groves, Bushes, Rocks, Grass Tufts) from freshly generated assets,
restricted to suitable surface layers and slopes and kept 0.2 m above the recorded water level. Grass tufts cull
at 0.06. Running it again replaces the layers it made.

## Blended surface layers

Without blending every face shows one layer's material, so borders are 1-cell staircases. With **Blend Layers**
(Width, Transition) sync draws the top faces of each chunk, and the steep faces of its cliffs, with Resonite's
`PBS_ColorSplatMetallic`, which mixes 4 albedo textures by a colour map (RGBA = weights of textures 0-3) and, with
a packed height map and a small `HeightTransitionRange`, lets the brighter pixels of a layer win near a border: ragged, pixel-art borders. All of
it is built in `splat.plan()` during sync, from the converted mesh (`MeshArrays`).

- **Which faces.** Top faces are those whose UVs are the terrain modifier's top projection: `uv * Tile Size ==
  object (x, y)` at every corner (steep faces are projected along X or Y and fail this, so no face attribute or
  angle test is needed). Steep faces get side maps (below). Needs the `ResoBuild Terrain` modifier (for Tile
  Size) and two or more enabled layers; otherwise the terrain syncs as before.
- **Layer map.** One cell per base-grid cell (origin and spacing from the base mesh, like `stack.grid_cell`).
  Each top triangle's material index goes to the cell under its centre; cells with no top face (under a cliff's
  steep faces) take the nearest cell's layer.
- **Blur.** One-hot per layer, then a separable box blur of half-width `Width / 2` cells (a straight border ramps
  over Width metres; the bilinear sampling adds about one cell), over the cells holding a top face only
  (`masked_blur`: blur(w * mask) / blur(mask)), so the ground keeps its own layer up to a cliff's edge instead of
  fading into the cliff's layer. Renormalised at the terrain's edges, so weights still sum to 1. Weights are
  quantised to 8 bits with the rounding error put on the largest channel, so every texel sums to exactly 255.
- **Sets of 4.** Per chunk: blur its neighbourhood, take each present layer's peak (over its cells plus one ring,
  which bilinear sampling reaches) and total weight; layers with a peak above 0.01 count, the 4 with the most
  total weight are kept (ascending layer index = channels R, G, B, A). One layer only: the chunk keeps plain
  per-face materials (it would look the same). Chunks with the same layer tuple share one material and one colour
  map, cropped to their cells' bounding box plus one texel; in that map, cells of any other layer are first
  given to the nearest kept layer (grown ring by ring) and then blurred, so weights never sum to 0. A layer
  dropped this way shows a seam against a neighbouring chunk that keeps it.
- **Mapping.** A top face has `uv0 = (x, y) / tile`. The shader samples the colour map at
  `uv0 * ColorMapScale + ColorMapOffset` (checked in-world), so for a map whose texel (0, 0) is grid cell
  `(i0, j0)` with `w x h` texels:

  ```
  ColorMapScale  = (tile / (w * cell),           tile / (h * cell))
  ColorMapOffset = (-(x0 + i0 * cell) / (w * cell), -(y0 + j0 * cell) / (h * cell))
  map_u = (x - x0 - i0 * cell) / (w * cell)     → texel k's centre is cell i0 + k's centre
  ```

  Texel row 0 (the bottom row as Blender stores images) is low V, i.e. low Y. The map is Bilinear, Clamp, uncompressed.
  `TextureScale` is (1, 1): uv0 is already in tiles.
- **Height map.** Per layer, the stored RGB mean of its texture normalised to 0..1, then mapped to floor..1
  (`splat.height_floor`: `clamp(4 * Transition, 0.25, 0.8)`), nearest-resampled to the largest layer texture,
  packed RGBA (a layer without a texture is a flat middle value), Point, Repeat, uncompressed. The shader's height
  blend works on weight * height (in-world: zero-weight slots showed up in a pure layer's darkest texels, which
  an additive `h + w` blend can't do): where every slot's product is below `HeightTransitionRange`, all four slots
  show in about equal parts. Without the floor a layer's darkest texels (height 0; half of the 16 px grass tile)
  let the other slots through even where its weight is 1; with it, a blend of up to 4 layers never drops below
  the range at the default Transition.
- **All four slots are always set.** A set of fewer than 4 layers fills the remaining slots with layer 0 (its
  albedo texture, `AlbedoColorN` and height channel) at weight 0 in the colour map, so no channel of either
  map is empty (the height map's alpha is never 0) and nothing can show a null slot, which renders white.
  Albedo textures are the layers' own (shared with their `PBS_Metallic`); a layer with only a colour gets a 1x1
  white texture and `AlbedoColorN`. Metallic and Smoothness are 0.
- **Side maps (steep faces).** A steep face's UVs are a side projection, `(y, z) / tile` for faces facing ±X
  (`|nx| > |ny|`), `(x, z) / tile` for ±Y (`splat.side_axis` checks them like `top_triangles`), so its colour map
  lives in that side plane: along-axis `a` (y or x) by height `z`. `splat.side_field()` builds it per facing
  (+X, -X, +Y, -Y by the UV axis and the normal's sign: opposite walls would collide) and per **strip** (chunks
  with the same chunk index along the facing's axis, which don't overlap in its plane):
  - Texels: columns on the grid's cells along `a` (centres on cell centres), rows every `dz = cell / 2` with
    centres at whole multiples of `dz`, so wall edges at whole heights (terrace steps) sit on texel centres and
    bilinear sampling reproduces the fade exactly. Half-cell rows give the default 2 m fade 4 rows while keeping
    maps small. Each steep triangle marks the texels whose centre it covers.
  - Walls are connected steep faces of one facing. A wall's **top edge** / **foot** are its edges shared with
    ground above / below it (ground: top faces, and the flat half of a steep quad, which has side UVs but lies
    flat, taking the layer of the top face next to it). Per texel, the nearest top edge above in its wall and
    column gives `d_top` and the layer above, the nearest foot below gives `d_foot` and the layer below. Weights:
    `reach = min(Width, (d_top + d_foot) / 2)` (Width if only one exists), `top = 1 - d_top / reach`,
    `foot = 1 - d_foot / reach` (clamped), the wall's own layer the rest. So ground layers spread down / up the
    wall and fade into its own layer over Width, and a wall lower than twice Width still shows its own layer at
    its middle. Distances are vertical.
  - Texels off the walls (reached by bilinear sampling at a wall's border) take the mean of their covered left
    and right neighbours (the next tooth of a diagonal wall), then the texel above or below, then the nearest.
  - **Collisions**: two walls of one facing and strip at the same `a` and `z` but different depth share texels;
    their weights are averaged (texels on a wall's top edge or foot, where the next terrace's wall starts at the
    same height on the same ground, don't count). See the numbers below.
  - Per chunk and facing, the 4 layers with the most weight on its texels (peak above 0.01) form its set; a single
    layer (same layer above, below and on the wall) keeps the plain per-face materials. Chunks of a strip share one
    set, map and material while their layers together fit in 4 (unused slots cost nothing); weight of a dropped
    layer goes to the texel's strongest kept layer. Map crop: the members' texels plus one round.
  - Mapping, with `(c0, r0)` the map's first column and row: `ColorMapScale = (tile / (w * cell), tile / (h *
    dz))`, `ColorMapOffset = (-(a0 + c0 * cell) / (w * cell), -(r0 - 0.5) / h)`, `a0` the grid origin along `a`.
  - Coarse LODs move wall vertices but keep each corner's UV, so they sample the same side map (a collapsed wall
    shows the colours of where its corners came from).
  - Numbers (Terraced Plateaus, Width 2, chunk 16 m): 64 m: 2 top sets and 15 side maps (one material and one
    colour map each; height maps are shared by layer tuple), 51 of 53 chunk facings blended; 1956 wall texels,
    148 (8%) shared by separate walls, 33 (1.7%) of them with weights differing by more than 0.1 (those show the
    average). 256 m: 3 top sets, 64 side maps, 791 of 824 chunk facings; 7% shared, 1.7% differing; `plan()`
    0.43 s. 1 km Mountains (`test_scale`, chunk 64 m): 79 side maps, 32 shared texels of 47054; `plan()` 2.0 s
    (0.6 s without side maps).
- **Submeshes.** `plan()` sets the blended top triangles' `tri_mat` to `splat.SPLAT` (-1) and the side-blended
  steep triangles of each facing to `splat.side_code(f)` (-2 .. -5); `pack()` orders submeshes -1, -2, ... -5,
  then material slots ascending, so the top splat comes first, then up to 4 side splats, then per-face materials.
  Sync maps each negative code to the chunk's `SplatSet` (`{code: set}` per chunk; pseudo-materials with their own
  uids in `mat_uids`, side sets also keyed by facing and strip). `chunk_lods` decimates with the materials as
  before, so every LOD level has the same split. The mesh digest doesn't depend on which layer a top face or a
  blended steep face has, so a layer edit re-sends only colour maps (and rebuilds the renderers of chunks whose
  sets changed); it changes a mesh only when a chunk's top faces or a wall go from one layer to several (or back).
- **Sync and change tracking.** The splat material is created or updated in place for every set of a converted
  terrain, even when no renderer is rebuilt. Colour and height maps are PNGs in the temp folder, content-addressed
  like other textures. The object's settings fingerprint includes Blend, Width, Transition and the digests of its
  layer materials (their textures feed the splat materials); its cache entry remembers the splat textures, so a
  reused terrain keeps them from garbage collection.
- **Viewport preview.** Blender can't show the shader, so `splat.refresh_preview()` gives each material slot an
  **object-linked** preview material (`RB Blend: <object> <n>`, with an `rb_preview_of` pointer to the layer
  material): the mesh keeps the layer materials, face indices and scatter are untouched, and sync maps preview
  materials back (`convert.slot_material`). Each preview uses a node group mixing every layer (no limit of 4) by
  channel-packed weight images and height images (`.RB height <image>`), with the shader's height blend (weight *
  height with the same floor, transition from Transition, zero-weight layers never show). The weights come from
  `preview_fields()`, the same code as sync run on the evaluated mesh: top faces (normal within Cliff Angle of up)
  read `.RB blend <object> <n>`; steep faces read their facing's atlas `.RB side <facing> <object> <n>` (by the
  normal: `|nx| > |ny|` faces X, sign by the normal), whose strips are stacked vertically: the shader finds the
  strip from the object position (`floor(-x / chunk)` or `floor(-y / chunk)`, like `convert.chunk_index`) and
  adds its row shift. Differences from Resonite: a strip is chosen per pixel rather than per triangle (the same
  on grid-aligned chunks), all layers rather than each set's 4, and a face no map covers shows its own layer. It is
  refreshed from a timer after surface rebuilds, Blend setting changes and terrain geometry updates (the
  depsgraph handler), skipped while in Edit/Sculpt mode, and never in background mode (scripts call it). Turning
  Blend off restores data-linked slots.

## Visualisation

All visualisation is Blender-only. It never changes the mesh or its materials, so nothing of it reaches
Resonite.

- **Snapshots.** Each Generate records, per layer run, its output (height after minus before), its mask and the
  terrain after it, downsampled to at most 512 cells per side. Tiled terrains get their snapshots from an extra
  coarse untiled pass (256 cells across). They are keyed by a token stored on the object (`_rb_viz_token`), so
  a rename keeps them, and saved in the .blend in `obj["_rb_viz"]`: at most 256 cells per side, float16,
  zlib-compressed (about 450 KiB for a four-layer terrain). After a reopen they are read back lazily, so the
  layer overlay channels use that coarser copy until the next Generate. Linked (read-only) objects keep them for
  the session only.
- **Thumbnails.** 64 px images (`.RB <token> L<n> output|mask|result`, hidden from image lists, not saved) with
  preview icons: the result thumbnail in the layer list, and output / mask / result in the layer panel. A load
  handler rebuilds them from the saved snapshots, so they come back without generating again.
- **Live thumbnails.** A layer edit, undo or redo schedules `viz.refresh_live`, which runs the stack untiled at no
  more than about 128 cells across and redraws only the thumbnails. The terrain, the snapshots and the overlay stay
  those of the last Generate. The snapshots carry a hash of the settings they were made with, so going back to those
  settings shows the saved ones again and reopening a file with ungenerated edits refreshes them.
- **Preview Up To Layer.** Generates only down to the selected layer; selecting another layer regenerates.
  Meant to be turned off before syncing.
- **Overlay.** A GPU shader (`gpu` module) drawn after the scene in every 3D view, in any shading mode, with
  alpha blending and a surface lift that grows with camera distance to avoid z-fighting. It colours the terrain
  (the active object, or a chosen target) by a channel:

  | Kind | Channels | Colouring |
  |---|---|---|
  | continuous | Height, Slope, Flow, Sediment, Wetness, Layer Mask, Layer Result | six-stop ramp |
  | diverging | Curvature, Layer Output | blue / white / red, symmetric around 0 |
  | categorical | Surface Layers, Resonite Chunks | one hue per id, outlined borders |

  Options: opacity, contour lines at an interval (not for categorical), automatic (1st-99th percentile) or
  fixed range, and a colour-bar legend. The vertex buffer is rebuilt when the terrain, channel, layer or range
  changes. `channel_values()` computes the per-corner data in numpy, so it's testable headless.

## Key decisions

**Direct Python link, no helper process.** ResoniteLink can import meshes (`importMeshRawData`) and textures
directly, so Blender pushes geometry straight into a running world. A small vendored WebSocket client in
`link.py` means one button, live updates and nothing else to install or run.

**No `.resonitepackage` generation (very low priority).** The package format is a ZIP of Resonite's internal
records, which the wiki says may change at any moment, and it recommends ResoniteLink instead. To get a package,
build live and save or export it in-game. A package writer for offline export stays a very low priority.

**Stable tags, not stored IDs.** ResoniteLink has no save message and slot IDs change after a world reload, so
ResoBuild finds its slots by tag and keeps no IDs in the .blend.

**Member filtering against what Resonite reports.** Before setting members on a component type, the syncer asks
`getComponentDefinition` once per type (falling back to adding a probe component to a scratch slot and reading
it back). Unknown members are skipped and reported once as a warning, so a Resonite update that renames a field
degrades gracefully instead of failing the sync.

**Sculpt-preserving `rb_height`.** The layer stack never writes vertex positions. It writes `rb_height` (and the
masks) as attributes, and the terrain modifier adds them on top of the base grid. Sculpting edits the base grid,
so regenerating keeps it.

**Chunking and LODs at sync time.** Chunks and LOD meshes are built from the evaluated mesh during sync rather
than as Blender objects, so the Blender scene stays one object per terrain and every setting stays live.

## Measured performance

Measured on one desktop machine; treat the numbers as relative. Sources are the test scripts, their budgets,
and the commit messages that introduced each change.

| What | Result |
|---|---|
| Heightfield default stack at 512² cells (generators, 40 hydraulic + 10 thermal iterations) | about 1.7 s; `test_heightfield.py` budget: under 5 s |
| Each preset at 128 m (add terrain + generate) | `test_stack.py` budget: under 10 s |
| 128 m island with water and Populate | built in about 1 s, first sync about 1-2 s |
| First sync of a 16-chunk terrain | 7.5 s before batching, 0.4 s after |
| `test_incremental.py` run | 5.9 s before batching, 1.9 s after |
| 1 km world: generation (2 m mesh, 1 m tiled simulation) | about 11 s; `test_scale.py` budget: under 60 s |
| 1 km world: first sync (64 m chunks, 2 LOD levels, Populate at half density) | 36 s before the conversion speed-ups, 19 s after; about 14 s in later runs; budget: under 120 s |
| 1 km world: no-op resync | 13 s, then 8 s with faster conversion, then 0.2 s with change tracking; budget: under 3 s |

## Known limits and open items

### Known bugs

None known.

### Limits

- **Change-tracking cache is in memory only.** After a Blender restart or add-on reload, the first sync (and,
  if it creates the root, the second) converts everything. Results are the same, just slower.
- **Generation re-runs every tile on a layer change.** Caching per tile would only pay off for local layers
  (splines).
- **The overlay needs a GPU window.** The draw handlers are only registered when Blender isn't in background
  mode; headless runs can test the data but not the drawing.
- **ResoniteLink's port changes between sessions.** Read it from the Session dash each time. Looking it up
  with OS tools can mislead: on Windows the listening port may show as owned by the Windows HTTP service (System)
  rather than by Resonite.
- **Same machine only.** Textures are imported with `importTexture2DFile` and a local file path (the image's PNG
  or JPG on disk, or a PNG written to the system temp folder), so Resonite must be able to read Blender's files.
  The client also only speaks `ws://`, not `wss://`.
- **One texture per material.** Only the first Image Texture feeding Base Color (or an Emission / Background
  Color) is sent, as the albedo or unlit texture. Smoothness and metallic are fixed at 0.
- **Blended layers: 4 per chunk.** A chunk with more than 4 layers drops the least-weighted ones (their faces
  take the nearest kept layer), which can show a seam against a neighbour that keeps them. Thin features (a
  1-cell path) are diluted by the blur; lower Width keeps them. Layer materials are drawn lit with their albedo
  texture and colour only (unlit, cutout or transparent flags don't apply to blended top faces). The viewport
  preview blends every layer and uses an assumed height-blend formula, so it is close to, not identical with,
  Resonite.
- **Avatar lamps also light unbaked things.** Terrain, scatter and objects without baked light get a lamp's live light
  too, through walls unless **Shadows** is on.
- **Baked light is static.** It doesn't fall on avatars or other objects, and moving a lamp or a wall needs a new bake.
  Geometry copied by a modifier (Mirror, Array) shares one piece of the lightmap. Blender is blocked while baking.
- **Scatter in Instances mode isn't chunked**, and instances are matched by index, so a reseed updates many slots.
- **Prop LODs swap whole meshes.** No cross-fading between levels and no impostors (billboards) for far props.
- **Water is a flat plane.** Rivers are carved channels in the terrain; there's no river water surface.
- **Version dependency.** Sending reference lists in one pass relies on Resonite 2026.11 / ResoniteLink 0.13
  (see `REF_LIST_TWO_PASS`).
- **Resonite World stand-ins are approximate.** Imported meshes show as collider boxes or markers, only the first
  material counts, particle effects and text aren't shown, cloud pictures only when Resonite's folders hold the
  original file.
- **Atlases don't save video memory by themselves.** Each texture's padding adds pixels, the more the smaller the
  texture; they save textures, materials and draw calls. Materials whose textures repeat stay out, and a merged group
  is culled as one piece.
- **Not built (ideas from the original plan):** texel-density UV tools for props, a palette manager,
  spawn points, lights and other Resonite extras, and offline package export.
