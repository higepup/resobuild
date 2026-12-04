# Workflow: low-poly, pixel-textured worlds with ResoBuild

Blender is the hub: terrain, surface materials, props, scatter and water are all made there and synced live into
Resonite with ResoBuild. A 2D pixel editor makes the tiles. Resonite is where you walk around, light the scene and
add interactivity by hand.

```
Aseprite / Pixelorama        Blender + ResoBuild                                Resonite
 palette, tileable    ──►  terrain from a preset → tune layers (overlay)  ──►  live world, synced
 pixel tiles (PNG)         surface layers with your tiles (Closest)            lights, grabbables, ProtoFlux
                           scatter / Populate, water                           added by hand (kept by syncs)
                           Sync / Auto-sync, iterate
```

The README covers installing the add-on and what each button does. This page is about the order of work and
the choices that keep the pixel look consistent.

## 1. Pick a style rule first, then stick to it

The pixel look holds together only if a few numbers stay fixed across the world:

| Rule | Suggested value | Why |
|---|---|---|
| Texel density | 16 px per metre (chunky) or 32 px/m (finer) | Every surface gets pixels of the same size. This matters more than anything else. |
| Texture sizes | Powers of two: 16–512 | Tiles repeat cleanly; mipmaps stay clean |
| Palette | One shared palette (e.g. 32–64 colours, from Lospec) | Keeps terrain, props and sky consistent |
| Shading | Flat shading (faceted) | The low-poly look |
| Grid | Terrain cell 0.5–2 m; snap props to 0.5 m or 1 m | Edges line up with the texel grid |

**16 px/m is the easy choice:** the built-in procedural assets are made at 16 px/m, and a new terrain starts at
16 px tiles repeating every metre. On a terrain, pixels per metre = tile width in pixels / the terrain modifier's
*Tile Size*. For 32 px/m, paint 32 px tiles and keep Tile Size at 1 m, or paint 64 px tiles and set it to 2 m
(fewer visible repeats).

## 2. Set up the scene

1. Put the world in its own collection (e.g. `World`) and pick it as **Collection** in the ResoBuild sidebar.
   Syncing the whole scene can also send things you don't want in-world, such as the source objects of your
   scatter layers.
2. In Resonite, enable ResoniteLink in the **Session** dash and copy its port into **Link**
   (`ws://localhost:<port>`). The port changes every session.
3. Press **Sync** once to check the connection. Resonite must run on the same machine as Blender: textures are
   imported from files on disk.

## 3. Terrain: start from a preset, tune the layers

**Add Terrain** (sidebar, or *Add › Mesh*) and adjust the redo panel right away:

| Setting | Use |
|---|---|
| Preset | Terraced Plateaus, Rolling Hills, Eroded Mountains, Island, Canyon Lands (or modifier noise only) |
| Size, Cell | Footprint and mesh grid spacing. 1 m cells suit a 64–256 m area; use 2 m for a 1 km world. |
| Chunk Size | How the terrain is split in Resonite (see section 8). |
| Pixels per Tile, Tile Size | Resolution and repeat of the placeholder tiles; sets your texel density. |
| Seed | A different terrain from the same preset. |

Then tune the **Terrain layers** list (top to bottom):

- Change a layer's settings and press **Generate**, or turn on **Auto Generate** for small terrains.
  **Resolution** (default 0.5 m) is the simulation cell; coarser is faster while you explore.
- **Thumbnails** show what each layer did: its *Output* (red added, blue removed), its *Mask* and the *Result*.
- **Preview Up To Layer** stops the terrain at the selected layer; click down the list to watch it build up.
  Turn it off before syncing.
- **Terrain Overlay** colours the terrain in the viewport. Useful channels:
  - *Height* with contours, to set water and snow levels;
  - *Slope*, to place the rock and scatter slope limits;
  - *Flow*, *Sediment* and *Wetness*, to see where dirt paths, rivers and lush plants belong;
  - *Layer Output* / *Layer Mask*, to see what one layer does;
  - *Surface Layers* and *Resonite Chunks*, to check materials and chunking.
  The overlay is never synced.
- **Roads and rivers:** draw a curve object, add a *Path / River* layer and pick the curve. Give it a *Depth* and
  *Carve Only* for a river bed. A *Ridge* layer raises a bank or dyke.
- **Sculpt freely.** Generated heights are added on top of the base mesh, so regenerating keeps your sculpting.
- **Terrace Step** in the terrain modifier snaps heights into tiers; steps taller than the grid cell become rock
  walls. Set it to 0 for smooth slopes.

## 4. Surface layers with your own pixel tiles

Every terrain gets surface layers: Grass (base), Dirt, Sand, Snow, Rock, each with a placeholder tile. Replace
them with your own.

**Paint the tiles in 2D.** Aseprite (paid, the standard) or Pixelorama / LibreSprite (free). Make tileable
grass, dirt, sand, snow and rock tiles from your palette, at tile width = texel density × Tile Size. Paint the
grass→dirt and grass→rock transitions into the tiles themselves where you want them pixel-perfect. Save as PNG.

**Use them in Blender.**
- Open each layer's material (e.g. *Terrain Grass*) and load your PNG into its Image Texture node. Or pick any
  other material in the layer's *Material* field.
- Keep the Image Texture node on **Closest** interpolation (the **Pixel-sharp textures** button sets every image
  in the active object's materials). Closest textures arrive in Resonite Point-filtered and uncompressed, since
  block compression smears pixel art. Any other interpolation arrives Bilinear and compressed.
- ResoBuild sends one texture per material: the first Image Texture feeding the Base Color (or an Emission
  colour). Keep the shader simple: Principled BSDF for lit, Emission or the **Unlit** toggle for the pure retro
  look. Pick one style and use it everywhere.
- A saved, unchanged PNG is imported straight from disk. Repaint it in Aseprite, save, Sync: only that texture
  is re-imported.

**Tune the rules.** Each later layer paints over the earlier ones where its height, slope and mask rules all
hold. Use the overlay's *Slope* and *Height* channels to pick thresholds and *Surface Layers* to check the
result. **Breakup** jitters the borders so they don't follow the mesh grid. Masks can use the generator's
attributes (`rb_flow` for paths along runoff, `rb_wet` for lush valley floors) or any attribute you paint.

**Painting directly on a model in Blender** (props, details):
- Image Texture node on **Closest** (otherwise the viewport is blurry).
- Brush falloff **Constant**, antialiasing off, small spacing, radius about one texel. Load your palette as the
  colour palette.
- Unsaved paint is fine: ResoBuild writes the image to a temporary PNG on sync.
- Helpers for prop UVs: **Texel Density Checker** (free) keeps density consistent; **Pixel Art Studio** (paid)
  sets texel density in one click.

**Colour-only option (cheapest):** UV each face onto a single pixel of a tiny palette texture (the *Low Poly
Palette* style). Same pixel feel, almost no texture memory; works well for props and distant objects.

## 5. Scatter or Populate

- **Populate** (terrain selected) is the quick start: it generates low-poly pines, round trees, bushes, rocks and
  grass tufts and adds one scatter layer each, on suitable surface layers and slopes. Add water first (section 6):
  Populate keeps plants above the water level it finds. Running it again replaces its layers.
- Tune each scatter layer (select it): density and minimum distance, which surface layers, height, maximum slope,
  an attribute mask, clustering, scale range, alignment to the ground and sink.
- **Your own props:** model them at your texel density with the origin at the base, put them in a collection
  outside the synced one (or excluded from the view layer), then select the terrain, **Add Scatter Layer** and set
  its *Collection*. *Add Procedural Assets* gives seeded variants in `RB Assets/<Kind>` to start from or mix in.
- **Sync As:** keep *Merged* for plants and rocks (one chunked mesh, few draw calls). Use *Instances* only for
  things you'll make interactive in Resonite: each becomes its own slot sharing one mesh.

## 6. Water

**Add Water** (terrain selected) makes a flat, transparent pixel-water plane at the chosen level, chunked like the
terrain, and moves the terrain's Sand layer to the water line. Check the level with the overlay's *Height*
channel and contours. For rivers, carve a bed with a *Path / River* layer; there is no separate river surface.

## 7. Sync and iterate

- **Sync** sends what changed: moved objects are slot updates, edited meshes re-send only the chunks they touch,
  changed textures are re-imported once. **Auto-sync on edit** syncs shortly after you stop editing and waits
  while you're in Edit, Sculpt or Paint mode.
- **Rebuild all** recreates the components of every synced object. Use it if something in-world looks wrong.
- **Work in Resonite on top.** Lights, grabbables, ProtoFlux and other slots or components you add by hand stay
  through every sync and rebuild. Add them in their own slots, or on object slots (only ResoBuild's renderers,
  colliders and LOD groups are replaced there). Deleting an object in Blender deletes its slot, including
  anything you parented under it in Resonite.
- **Colliders:** the terrain gets a mesh collider (on the coarsest LOD). For props, use *Box*, or model a simple
  `*_col` object (collision only, never rendered).
- **Check performance in-world** (draw calls, triangles) as the world grows; see section 8.
- **Saving:** save the world in Resonite, or export a package in-game. ResoBuild doesn't write packages.

A good first loop:
1. Palette and 3–4 ground tiles (grass, dirt, rock, sand) at 16 px/m.
2. Add Terrain from a preset at 64–128 m, tune the layers with the overlay, sculpt a little.
3. Load your tiles into the surface layers, tune their rules.
4. Add water, then Populate.
5. Sync, walk around in VR, note what's off, fix it in Blender, sync again.

## 8. Chunks, LODs and culling

Per-object settings in the sidebar:

| Setting | What it does | Guidance |
|---|---|---|
| **Chunk Size** | Splits the mesh into squares in Resonite. Resonite can cull chunks out of view; an edit re-sends only touched chunks. | Terrain: 16 m (the default) for small worlds, 32–64 m for 512 m–1 km. Bigger chunks mean fewer slots and draw calls but coarser culling and bigger re-sends. 0 for props. |
| **LOD Levels** (0–2) | Coarser copies of each chunk for distance: a grid of chunk/8 (LOD1) and chunk/4 (LOD2). | 2 on terrains (the default). If the mesh cell is already as coarse as chunk/8, LOD1 saves little: raise Chunk Size or drop a level. |
| **Cull Below** | Hides a chunk smaller than this fraction of the screen height. | Scatter layers: 0.02 by default, 0.06 for grass tufts. Raise it for small clutter; keep 0 on terrain and water. |

Merged scatter layers chunk with the terrain (at least 32 m). For worlds of 1 km and more, a 2 m mesh cell, 1 m
simulation resolution and 64 m chunks have been tested end to end.

## Sources

- Resonite wiki: [World creation basics](https://wiki.resonite.com/World_Creation_Tools),
  [TextureFilterMode / Bilinear](https://wiki.resonite.com/Bilinear_Filtering),
  [Optimization Guidelines](https://wiki.resonite.com/Optimization_Guidelines),
  [World Optimization tutorial](https://wiki.resonite.com/Tutorial:WorldOptimization),
  [ResonitePackage](https://wiki.resonite.com/ResonitePackage)
- Community optimization notes: [hackmd guide](https://hackmd.io/YtEOOp2FQhWq3qfHOrLiiw)
- Tools: [Aseprite](https://www.aseprite.org), [Pixelorama](https://orama-interactive.itch.io/pixelorama),
  [LibreSprite](https://libresprite.github.io), [Lospec palettes](https://lospec.com/palette-list),
  [Pixel Art Studio](https://superhivemarket.com/products/pixel-art-studio),
  [Low Poly Palette](https://superhivemarket.com/products/low-poly-palette)
