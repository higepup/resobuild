"""What Fetch World would make of a running world, read only.

  blender -b --factory-startup --python tools/worldview_probe.py -- ws://localhost:<port>

Runs a fetch into an empty scene (nothing is saved) over a connection that refuses every write, then prints the
items by kind, a few of each, what was skipped and why, and which pictures were found in Resonite's folders.
"""
import collections
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import link as rlink, worldview  # noqa: E402

READS = {"getSlot", "getComponent", "requestSessionData", "getComponentDefinition"}


class ReadOnlyLink(rlink.Link):
    def request(self, msg, payload=None, check=True):
        kinds = {msg["$type"]} | {o["$type"] for o in msg.get("operations") or ()}
        kinds.discard("dataModelOperationBatch")
        if not kinds <= READS:
            raise AssertionError(f"probe: refusing to send {sorted(kinds - READS)}")
        return super().request(msg, payload, check)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    url = argv[0] if argv else "ws://localhost:23893"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    resobuild.register()
    t0 = time.perf_counter()
    with ReadOnlyLink(url) as link:
        items, skipped = worldview.read_world(link)
        t1 = time.perf_counter()
        report = worldview.fetch(bpy.context, url, print, link=link)
    t2 = time.perf_counter()
    print(f"read {len(items)} items in {t1 - t0:.2f} s; fetch {t2 - t1:.2f} s")
    print("report:", report)
    print("\nskipped:")
    for why, names in sorted(skipped.items(), key=lambda kv: -len(kv[1])):
        shown = ", ".join(worldview.clean_name(n)[:30] for n in names[:6])
        print(f"  {why:28s} {len(names):3d}  {shown}{' ...' if len(names) > 6 else ''}")
    by_kind = collections.defaultdict(list)
    for it in items:
        by_kind[it.kind].append(it)
    print("\nitems by kind:")
    for kind, its in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
        print(f"  {kind:7s} {len(its):3d}")
        for it in its[:5]:
            shapes = collections.Counter(p.shape for p in it.parts)
            pos = ", ".join(f"{v:.2f}" for v in it.pos)
            extra = f" lamps {len(it.lamps)}" if it.lamps else ""
            print(f"      {worldview.clean_name(it.name)[:40]:40s} at ({pos}) shapes {dict(shapes)} "
                  f"renderers {it.renderers}{extra}")
    finder = worldview.images(bpy.context)
    print("\npictures:", "folders", finder.folders)
    for it in items:
        for p in it.parts:
            if p.texture:
                path = finder.find(p.texture)
                print(f"  {worldview.clean_name(it.name)[:30]:30s} {p.texture[:60]:60s} -> "
                      f"{os.path.basename(path) if path else 'not found'}")
    objs = worldview.standins(bpy.context.scene)
    print(f"\nstand-ins made: {len(objs)} ({sum(o.type == 'MESH' for o in objs)} meshes, "
          f"{sum(o.type == 'EMPTY' for o in objs)} empties), lamps "
          f"{sum(1 for o in bpy.data.objects if o.get(worldview.MARKER) == 'part')}; pending moves "
          f"{sum(worldview.pending(o) for o in objs)} (should be 0)")


main()
