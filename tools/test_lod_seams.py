"""LOD seams: chunk borders stay watertight for every combination of neighbouring LOD levels.

  blender -b --factory-startup --python tools/test_lod_seams.py

Builds terraced and eroded terrains with the add-on's defaults (chunked, 2 LOD levels), splits them into chunks
and LODs exactly like a sync does (convert.chunk_lods), then checks with positions welded at 0.1 mm:
- every pair of neighbouring chunks, at every combination of their levels (0/1/2), leaves no open edge that the
  full-resolution pair doesn't have (no gap along their shared border);
- each LOD mesh on its own, and each whole level, has no open edge the full-resolution mesh doesn't have (no
  interior holes);
- no LOD level adds downward-facing (back-face culled, see-through) triangles to the heightfield.
Resonite switches each chunk's LOD on its own screen size (and sprinting widens the FOV), so any mix can show.
"""
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import resobuild  # noqa: E402
from resobuild import convert  # noqa: E402

failures = []
TOL = 1e-4


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if not cond else ""))
    if not cond:
        failures.append(label)


def welded_edges(meshes):
    """Undirected edges (as pairs of welded position keys) with their use counts, over several meshes."""
    keys = []
    for m in meshes:
        if len(m.tris):
            p = np.round(m.pos[m.tris].reshape(-1, 3).astype(np.float64) / TOL).astype(np.int64)
            keys.append(p.reshape(-1, 3, 3))
    if not keys:
        return {}
    t = np.concatenate(keys)
    out = {}
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for pa, pb in zip(map(tuple, t[:, a]), map(tuple, t[:, b])):
            if pa != pb:
                e = (pa, pb) if pa < pb else (pb, pa)
                out[e] = out.get(e, 0) + 1
    return out


def open_edges(meshes):
    return {e for e, n in welded_edges(meshes).items() if n == 1}


def gap(leaks, other):
    """Largest distance (m) from a leaking edge's midpoint to the nearest open-edge point of the other mesh."""
    if not leaks:
        return 0.0
    pts = np.array([p for e in open_edges(other) for p in (e[0], e[1], tuple((np.array(e[0]) + e[1]) / 2))],
                   np.float64) * TOL if other else np.zeros((1, 3))
    mids = np.array([(np.array(a) + b) / 2 for a, b in leaks], np.float64) * TOL
    if not len(pts):
        return float("inf")
    return float(max(np.min(np.linalg.norm(pts - m, axis=1)) for m in mids))


def down_facing(m):
    """Triangles facing down (Resonite Y up, Resonite winding as in convert.decimate)."""
    p = m.pos[m.tris].astype(np.float64)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return int(np.sum(n[:, 1] < -1e-9))


def run_case(name, **kw):
    bpy.ops.resobuild.add_terrain(**kw)
    t = bpy.context.active_object
    dg = bpy.context.evaluated_depsgraph_get()
    a = convert.mesh_arrays(t, dg)
    chunk, levels = t.reso_chunk, t.reso_lod
    t0 = time.perf_counter()
    pieces, lods = convert.chunk_lods(a, chunk, levels)
    secs = time.perf_counter() - t0
    lv = [pieces] + lods
    counts = [sum(len(m.tris) for m in L.values()) for L in lv]
    print(f"{name}: {len(pieces)} chunks of {chunk:.0f} m, {levels} LOD levels, triangles per level {counts}, "
          f"LOD build {secs:.2f} s")
    check(f"{name}: every chunk has all {levels} LOD levels", all(k in L for L in lods for k in pieces))
    # pairs of neighbours, every combination of levels
    keys = {tuple(map(int, k.split("_"))): k for k in pieces}
    pairs = [(keys[(i, j)], keys[(i + di, j + dj)]) for (i, j) in keys for di, dj in ((1, 0), (0, 1))
             if (i + di, j + dj) in keys]
    bad, worst, leak_len = {}, 0.0, 0.0
    for ka, kb in pairs:
        ref = open_edges([pieces[ka], pieces[kb]])
        for la in range(levels + 1):
            for lb in range(levels + 1):
                A, B = lv[la].get(ka), lv[lb].get(kb)
                if A is None or B is None:
                    continue
                leaks = open_edges([A, B]) - ref
                if leaks:
                    bad[(la, lb)] = bad.get((la, lb), 0) + 1
                    worst = max(worst, gap(leaks, [B]), gap(leaks, [A]))
                    leak_len += sum(np.linalg.norm((np.array(x) - y) * TOL) for x, y in leaks)
    check(f"{name}: {len(pairs)} neighbour pairs watertight at all {(levels + 1) ** 2} level combinations",
          not bad, f"pairs with gaps per (levelA, levelB): {dict(sorted(bad.items()))}, open edge length "
                   f"{leak_len:.0f} m, widest gap {worst:.2f} m")
    # each LOD mesh on its own and each whole level: no open edge the full-resolution mesh doesn't have
    holes = sum(1 for L in lods for k, m in L.items() if open_edges([m]) - open_edges([pieces[k]]))
    check(f"{name}: no LOD chunk mesh has holes or a border unlike its full-resolution chunk", holes == 0,
          f"{holes} of {sum(len(L) for L in lods)} LOD chunk meshes")
    full_open = open_edges(list(pieces.values()))
    for n, L in enumerate(lods, start=1):
        extra = open_edges(list(L.values())) - full_open
        check(f"{name}: LOD{n} as a whole has no interior holes", not extra, f"{len(extra)} open edges")
    down0 = sum(down_facing(m) for m in pieces.values())
    downs = [sum(down_facing(m) for m in L.values()) for L in lods]
    check(f"{name}: no LOD level adds downward-facing triangles", all(d <= down0 for d in downs),
          f"LOD0 {down0}, LODs {downs}")
    # each level no larger than the one before (LOD1 can equal LOD0 when chunk/8 is below the mesh's cell)
    check(f"{name}: each LOD level no larger than the one before, the last under half of full resolution",
          all(b <= a for a, b in zip(counts, counts[1:])) and counts[-1] < counts[0] / 2, counts)
    bpy.data.objects.remove(t)
    return counts


bpy.ops.wm.read_factory_settings(use_empty=True)
resobuild.register()
run_case("terraced plateaus (defaults)", preset="PLATEAUS")
run_case("eroded mountains", preset="MOUNTAINS", size=96)
run_case("canyon strata", preset="CANYON", size=96)
run_case("modifier noise, terrace 2 m", preset="NONE")
run_case("eroded, 2 m cell, 64 m chunks", preset="MOUNTAINS", size=256, cell=2.0, chunk=64.0)
run_case("off-grid chunks (1.5 m cell, 20 m chunks)", preset="PLATEAUS", size=60, cell=1.5, chunk=20.0)
run_case("round terrain", preset="PLATEAUS", shape="ROUND")

print("RESULT " + ("PASS" if not failures else f"FAIL {failures}"))
