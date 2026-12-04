# ResoBuild

Build low-poly, pixel-textured [Resonite](https://resonite.com) worlds in Blender and push them live into a
running Resonite session over [ResoniteLink](https://github.com/Yellow-Dog-Man/ResoniteLink).

## Features

- **Live sync:** one button sends a Blender collection into your open Resonite world: meshes (with modifiers
  applied), transforms, parenting, visibility, materials, textures and colliders.
- **Incremental:** later syncs send only what changed, and skip re-reading objects you haven't touched, so a
  resync of an unchanged 1 km world takes a fraction of a second. Moving an object is a single update, and an
  edited mesh or texture is re-imported once. Deleted objects are removed. Optional **auto-sync** while you edit.
- **Safe with in-world edits:** slots and components you add by hand in Resonite (grabbables, lights, ProtoFlux)
  are left alone, even through a full rebuild.
- **Pixel-art friendly:** textures set to *Closest* in Blender arrive Point-filtered and uncompressed. Flat
  shading, UV seams and per-face materials come through exactly.
- **Materials:** Principled BSDF becomes `PBS_Metallic`; Emission (or the *Unlit* toggle) becomes `UnlitMaterial`;
  *Transparent* gives alpha blending (opacity from the Principled Alpha value);
  *Cutout* gives alpha clipping.
- **Colliders:** per object, a mesh or box collider. Objects named `*_col` are collision only.
- **Chunking:** big meshes split into chunks in Resonite, so it can cull them. Edits re-send only the chunks they
  touch.
- **LODs and culling:** chunks get coarser distance versions (crack-free) and an `LODGroup`; colliders use the
  coarse mesh; scatter chunks hide when tiny on screen. Built for worlds of 1 km and more.
- **Terrain generator:** layered noises, hydraulic and thermal erosion, terraces, roads and rivers along curves,
  presets (plateaus, hills, mountains, island, canyon), tiled generation with no size limit; flat shading, pixel-consistent UVs on
  slopes and cliffs, and rule-based surface layers (grass, dirt, sand, snow, rock by height, slope and masks).
  Every parameter stays live in Blender.
- **Water:** a chunked pixel-water plane at any level; the beach follows the water line.
- **Scatter layers:** place trees, rocks or any collection over a terrain by surface layer, height, slope and
  masks, with Poisson spacing, clustering and random scale and rotation.
- **Visualisation:** per-layer thumbnails, step-by-step preview of the layer stack, and a terrain overlay
  shader (height, slope, flow, sediment, wetness, curvature, layer output/mask, surface layers, chunks) with
  contour lines.
- **Procedural assets and Populate:** seeded low-poly pixel-art pines, trees, bushes, rocks, grass tufts and
  stumps; one click scatters a starter ecosystem over a terrain.
- Shared meshes, materials and textures are imported once and reused.

## Install

Requires Blender 4.2 or newer (tested on 5.1) and Resonite.

**From a release / zip:** in Blender, *Edit › Preferences › Get Extensions › ⌄ › Install from Disk…* and pick
`resobuild-<version>.zip`. To build the zip yourself from a clone:
```sh
mkdir dist
blender --command extension build --source-dir resobuild --output-dir dist
```

**For development** (Blender loads the add-on straight from your clone): run the link script for your Blender
version, then enable **ResoBuild** in *Preferences › Add-ons*:
```powershell
tools\install_dev.ps1 -BlenderVersion 5.1      # Windows
```
```sh
tools/install_dev.sh 5.1                       # Linux / macOS
```
Restart Blender (or toggle the add-on) after pulling changes.

## Usage

1. In Resonite, open the **Session** dash and enable **ResoniteLink**. Note the port it shows.
2. In Blender, open the 3D view's sidebar (N) › **ResoBuild**:
   - **Link:** `ws://localhost:<port>`
   - **Collection:** what to send (empty means the whole scene)
   - **Sync** sends what changed. **Rebuild all** re-creates every object's components. **Auto-sync on edit**
     syncs about half a second after you stop editing; it waits while you're in Edit/Sculpt/Paint mode.
3. The build appears under a `ResoBuild: <collection>` slot at the world root.

Per object (sidebar, with the object selected):
- **Collider:** None / Mesh / Box. For complex meshes, add a simplified `*_col` object instead.
- **Chunk Size:** split the mesh into chunks of this size (0 means one mesh).
- **LOD Levels** (0-2) and **Cull Below**: coarser copies of each chunk for distance, and hiding chunks smaller
  than a fraction of the screen. Terrains default to 2 levels; scatter layers cull small chunks.
- **Pixel-sharp textures:** sets the object's image textures to *Closest*.
- Per material: **Unlit**, **Cutout** and **Transparent**.

### Terrain

**Add Terrain** (sidebar, or *Add › Mesh*) creates a terrain from a **preset**: *Terraced Plateaus*,
*Rolling Hills*, *Eroded Mountains*, *Island* or *Canyon Lands*. Each preset is a list of **terrain layers** in
the sidebar, evaluated top to bottom:

- **Shapes:** Noise (fBm), Ridged, Billow, Cells, Island Falloff, Heightmap Image, Offset. Each has a height, a
  blend mode (add / max / min / multiply / replace) and opacity; the noises also have feature size, domain warp
  and seed, and all but Cells have detail.
- **Operators:** Terrace (with wandering strata), Smooth, Clamp, **Hydraulic Erosion** (rain carves channels
  and leaves sediment), **Thermal Erosion** (slopes settle to a talus angle).
- **Splines:** *Path / River* flattens or carves along a curve object (roads, river beds); *Ridge* raises one.
- **Masks:** limit any layer to a height band, a slope band or patchy noise.

Press **Generate** (or turn on *Auto Generate*). Generation writes heights and masks onto the terrain:
`rb_flow` (where water runs), `rb_deposit` (sediment), `rb_wet` (wetness) and `rb_curv` (curvature). Surface
layers and scatter layers can use these masks. The terrain is sculptable: generated heights are added on top
of your sculpting, so regenerating keeps your edits. Terrains bigger than the generator's tile size (256 m by
default) are generated in overlapping tiles, so there's no size limit.

The *ResoBuild Terrain* modifier does the final shaping. Adjust it in the modifier panel:

| Input | Effect |
|---|---|
| Terrace Step | snaps heights to tiers; steps taller than the grid cell make rock walls (0 = smooth) |
| Tile Size | metres per texture repeat; pixels per metre = texture width / Tile Size |
| Height / Noise Scale / Detail / Seed | extra modifier noise (presets set Height to 0) |

UVs are projected per face, so pixels stay one size on slopes and walls.

### Seeing what the generator does

- **Layer thumbnails:** after *Generate*, every terrain layer in the list gets a thumbnail of the terrain after it,
  and the selected layer shows its **Output** (what it added in red or removed in blue: the noise itself, or
  where erosion carved and deposited), its **Mask** if it has one, and the **Result**.
- **Preview Up To Layer:** generate only down to the selected layer and click through the list to watch the
  terrain build up. Turn it off before syncing.
- **Terrain Overlay:** colours the terrain in the 3D view, in any shading mode, by a channel: height, slope,
  flow, sediment, wetness, curvature, the selected layer's output, mask or result, surface layers, or the chunks
  it syncs as. Contour lines, opacity, an automatic or fixed range, and a colour-bar legend. The overlay is
  drawn on top and never changes the mesh, so nothing of it reaches Resonite.

### Surface layers

Terrains get a list of **surface layers** in the sidebar: Grass (base), Dirt, Sand, Snow, Rock. Each later
layer paints its material over the earlier ones on faces that match all its rules:
- **Height** range and **Slope** range
- **Mask**: an attribute range, such as flow or wetness from the generator, or any attribute you name
- **Breakup**: noise so borders don't follow the grid

Rules are evaluated in Geometry Nodes, so they follow your sculpting live. Add, remove and reorder layers with
the list buttons. Each layer's material can be any material (keep pixel textures on *Closest*).

### Scatter

With a terrain selected, **Add Scatter Layer** creates a scatter object that places objects from a collection
over it:
- **Density** (per m²) and **Min Distance** (Poisson spacing), **Seed**
- **On surface layers** (e.g. trees on grass only), **Height** range, **Max Slope**, optional attribute **Mask**
- **Clustering** into groups, **Scale** range, **Random Rotation**, **Align to Ground**, **Sink**
- **Sync As:** *Merged* (one chunked mesh, fastest in Resonite) or *Instances* (one slot per object)

Each scatter layer is its own object, so you can stack layers (forest, rocks, grass tufts) on one terrain.

**Populate** (with a terrain selected) does it all at once: it generates low-poly pines, round trees, bushes,
rocks and grass tufts and adds a scatter layer for each, on sensible surface layers and slopes and above the
water line. **Add Procedural Assets** generates just the assets (seeded variants in `RB Assets/<Kind>`
collections), to use in your own scatter layers.

### Water

With a terrain selected, **Add Water** adds a pixel-water plane at the chosen level, chunked like the terrain,
and moves the terrain's *Sand* layer to the water line.
