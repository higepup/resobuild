# ResoBuild

Build low-poly, pixel-textured [Resonite](https://resonite.com) worlds in Blender and push them live into a
running Resonite session over [ResoniteLink](https://github.com/Yellow-Dog-Man/ResoniteLink).

Terrain generation with erosion, rule-based surface layers, scatter, water and procedural assets, synced
incrementally with chunks and LODs. See the **[wiki](https://github.com/higepup/resobuild/wiki)** for the
full [feature list](https://github.com/higepup/resobuild/wiki/Features) and the documentation.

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
     syncs about half a second after you stop editing.
3. The build appears under a `ResoBuild: <collection>` slot at the world root.

To build a world, **Add Terrain**, then **Add Water** and **Populate** with the terrain selected. The wiki
covers [getting started](https://github.com/higepup/resobuild/wiki/Getting-Started),
[syncing](https://github.com/higepup/resobuild/wiki/Syncing), [terrain](https://github.com/higepup/resobuild/wiki/Terrain),
[surface layers](https://github.com/higepup/resobuild/wiki/Surface-Layers),
[scatter](https://github.com/higepup/resobuild/wiki/Scatter-and-Assets),
[water](https://github.com/higepup/resobuild/wiki/Water),
[visualisation](https://github.com/higepup/resobuild/wiki/Visualisation) and the
[art workflow](https://github.com/higepup/resobuild/wiki/Art-Workflow).
