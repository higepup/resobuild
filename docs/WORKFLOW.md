# Resonite world workflow: low-poly, pixel-textured terrain

Researched 2026-12-03. Things marked *(verify)* weren't confirmed in docs; check them in-game before relying on them.

## TL;DR pipeline

```
Aseprite / Pixelorama          Blender (main hub)                       Resonite
 tiles, palettes,     ──►  terrain mesh + props, UVs on a      ──►  drag-drop GLB ──► ResoniteLink
 hand-pixeled textures     fixed texel grid, paint with                             fix-up script
                           Closest filtering, export GLB                            (filters, colliders,
                           (+ optional Crocotile for tiles)                          materials)
```

Build in Blender, keep Resonite for placing things, lighting and interactivity, and let a ResoniteLink script redo the
fiddly per-import settings every time you re-import.

## 1. Pick a style rule first, then stick to it

The pixel look holds together only if a few numbers stay fixed across the world:

| Rule | Suggested value | Why |
|---|---|---|
| Texel density | 16 px per metre (chunky) or 32 px/m (finer) | Every surface gets pixels of the same size. This matters more than anything else. |
| Texture sizes | Powers of two: 64–512 | Mipmaps and atlases stay clean |
| Palette | One shared palette (e.g. 32–64 colours, from Lospec) | Keeps terrain, props and sky consistent |
| Shading | Flat shading (faceted) | The low-poly look |
| Grid snap | 0.5 m or 1 m for terrain verts and prop placement | Edges line up with the texel grid |

## 2. Terrain

Pick one of these approaches, or mix them:

**A. Sculpted grid (most flexible, recommended)**
1. Blender: add a plane, subdivide it to about 1 quad per 1–2 m, and sculpt or apply a Displace modifier with a heightmap
   (a noise texture, or a hand-painted greyscale image).
2. Keep it low poly: few subdivisions, maybe *Decimate → Planar*, then *Shade Flat*.
3. UVs: top-down *Project from View* for the ground; this gives constant texel density for free. Cliffs need
   their own UVs (see C).
4. Split the terrain into chunks (for example 32×32 m) so Resonite can cull them. One giant mesh is always drawn whole.

**B. Tile-based (fastest to make look good)**
- **Crocotile 3D** (paid on Steam, freemium): you build directly with pixel tilesets, and it exports glTF/GLB. Great for
  cliffs, paths and buildings with a "PS1 / HD-2D" feel.
- Blender alternatives: **Sprytile** forks (ReSprytile), **TileSnap**.

**C. Cliffs and rocks**
- **Cliff Maker** (paid add-on, auto-UVs layered low-poly cliffs), or hand-model them with a *Cube Projection* UV
  scaled to your texel density.

## 3. Painting pixel textures

Two ways to do it; most people use both.

**Paint in 2D (best control):** Aseprite (paid, the standard) or Pixelorama / LibreSprite (free). Make tileable
grass/dirt/rock tiles and an atlas, then assign UVs to them in Blender.

**Paint on the model in Blender:**
- Image texture node → interpolation **Closest** (otherwise the viewport is blurry).
- Brush: falloff **Constant**, antialiasing off, spacing small, radius about 1 texel. Use the palette as a colour palette.
- Add-ons that set this up for you: **Pixel Art Studio** (paid; texel density in one click, Blender 3.6–5.1),
  **Pixel Unwrapper** (free, early alpha, can crash), **Texel Density Checker** (free, keeps density consistent).

**Colour-only option (cheapest):** **Low Poly Palette**-style workflow, where each face is UV'd onto a single pixel of
a tiny palette texture. Same pixel feel, almost no texture memory; works well for props and distant terrain.

**Blending terrain layers:** for grass→dirt transitions, either paint them into the tiles (most "pixel-correct")
or paint a mask and blend between two textures. Resonite has lerp/triplanar-style PBS material variants
*(verify the exact names in the in-game material list)*. Triplanar + Point filtering gives pixel terrain without
UVs, but pixels on slopes will be skewed and unaligned.

## 4. Export from Blender

- **GLB** (glTF binary): embedded textures, and Resonite imports it well. (Resonite can also import `.blend` directly by
  running Blender in the background, but an explicit GLB is more predictable.)
- Apply transforms, use 1 unit = 1 m, and give objects names you can find in Resonite later.
- Model **separate low-poly collision meshes** (name them `*_col`). Use the visual mesh for collision only if it is already very simple.
- The Blender MCP is available here, so an assistant can generate and adjust terrain chunks, UVs and exports for you.

## 5. Into Resonite

1. Drag-and-drop the GLB (or use the File Browser). Wizard: import as *scene / multiple objects*, not as an avatar.
2. Settings Resonite won't get right by itself, which a ResoniteLink script can apply every time:
   - `StaticTexture2D.FilterMode = Point` (Resonite's name for nearest-neighbour) on every pixel texture.
   - Turn off texture compression (`Uncompressed`) *(verify field name)*: block compression smears pixel art colours.
   - Mipmaps: keep them on to avoid distant shimmer, or turn them off for crisp but noisy distance. Try both.
   - Materials: PBS with smoothness 0 (lit), **Unlit** (pure retro look, lighting baked into the texture), or a
     toon material. Pick one and use it everywhere.
   - Colliders: `MeshCollider` on the `*_col` meshes (disable or remove their renderers); box colliders where possible.
3. **Quick texture iteration:** ResoniteLink's `importTexture2DFile` can push a
   re-exported PNG straight into the existing texture, so you repaint in Aseprite and see it in-world without a
   full re-import.
4. Performance: press `~` in-world for stats (draw calls, triangles). Chunk the terrain, share materials
   (atlas!), and keep colliders simple.

## 6. Suggested starter loop

1. Make a palette and 3–4 ground tiles (grass, dirt, rock, path) at 16 px/m in Aseprite.
2. Blender: a 64×64 m terrain grid, sculpt it, flat shade, top-down UVs, 4 chunks plus collision meshes, export GLB.
3. Import into Resonite, then run the fix-up script (Point filter, uncompressed, material swap, colliders).
4. Walk around in VR, note what's off, and repeat. Add Crocotile or Blender props once the ground feels right.

## Sources

- Resonite wiki: [World creation basics](https://wiki.resonite.com/World_Creation_Tools),
  [3D Model Import](https://wiki.resonite.com/3D_Model_Import), [Import](https://wiki.resonite.com/Import),
  [Image Import](https://wiki.resonite.com/Image_Import), [TextureFilterMode / Bilinear](https://wiki.resonite.com/Bilinear_Filtering),
  [Optimization Guidelines](https://wiki.resonite.com/Optimization_Guidelines),
  [World Optimization tutorial](https://wiki.resonite.com/Tutorial:WorldOptimization)
- Community optimization notes: [hackmd guide](https://hackmd.io/YtEOOp2FQhWq3qfHOrLiiw)
- Tools: [Crocotile 3D](https://store.steampowered.com/app/1244040/Crocotile_3D),
  [Blockbench export formats](https://www.blockbench.net/wiki/guides/export-formats),
  [Pixel Art Studio](https://superhivemarket.com/products/pixel-art-studio),
  [Pixel Unwrapper](https://github.com/noio/Pixel-Unwrapper), [ReSprytile](https://github.com/BrahRah/ReSprytile),
  [TileSnap](https://superhivemarket.com/products/tilesnap), [Low Poly Palette](https://superhivemarket.com/products/low-poly-palette),
  [Cliff Maker](https://dreammixgames.itch.io/cliff-maker),
  [Low Poly Terrain Editor](https://www.blendermarket.com/products/low-poly-terrain-editor) (unmaintained, Blender ≤2.91 — skip)
