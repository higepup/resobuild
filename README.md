# ResoBuild

Build low-poly, pixel-textured [Resonite](https://resonite.com) worlds in Blender and push them live into a
running Resonite session over [ResoniteLink](https://github.com/Yellow-Dog-Man/ResoniteLink).

## Features

- **Live sync:** one button sends a Blender collection into your open Resonite world: meshes (with modifiers
  applied), transforms, parenting, visibility, materials, textures and colliders.
- **Incremental:** later syncs send only what changed. Moving an object is a single update, and an edited mesh or
  texture is re-imported once. Deleted objects are removed. Optional **auto-sync** while you edit.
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
- **Terrain generator:** a sculptable terrain with noise height, terraces, flat shading, pixel-consistent UVs on
  slopes and cliffs, and rule-based surface layers (grass, dirt, sand, snow, rock by height, slope and masks).
  Every parameter stays live in Blender.
- **Water:** a chunked pixel-water plane at any level; the beach follows the water line.
- **Scatter layers:** place trees, rocks or any collection over a terrain by surface layer, height, slope and
  masks, with Poisson spacing, clustering and random scale and rotation.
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
- **Pixel-sharp textures:** sets the object's image textures to *Closest*.
- Per material: **Unlit**, **Cutout** and **Transparent**.

### Terrain

**Add Terrain** (sidebar, or *Add › Mesh*) creates a terrain with the *ResoBuild Terrain* modifier. Adjust it
in the modifier panel:

| Input | Default | Effect |
|---|---|---|
| Height | 20 m | height range of the noise |
| Noise Scale / Detail / Seed | 0.02 / 2 / 0 | shape of the hills (smaller scale = broader) |
| Terrace Step | 2 m | snaps heights to tiers; steps taller than the grid cell make rock walls (0 = smooth) |
| Tile Size | 1 m | metres per texture repeat; pixels per metre = texture width / Tile Size |
| Cliff Angle | 50° | faces steeper than this use the second material (cliff) |

Sculpt the terrain mesh freely: the modifier runs after your sculpting, so heights, terraces, UVs and
materials follow it. Replace the generated placeholder tiles on the *Terrain Ground* / *Terrain Cliff* materials
with your own pixel art, and keep the image nodes on *Closest*.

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

### Water

With a terrain selected, **Add Water** adds a pixel-water plane at the chosen level, chunked like the terrain,
and moves the terrain's *Sand* layer to the water line.
