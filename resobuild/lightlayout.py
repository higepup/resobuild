"""Lightmap UVs in the layout of the textures themselves, so every lightmap pixel covers exactly one texture pixel.

Texture UVs can't hold light as they are when faces share texture space (mirrored, stacked or tiled UVs): each of those
faces needs light of its own. So each material's layout is kept as it is, and whatever would land on a taken spot goes
on a further copy ("page") of the same layout. Pages are placed in one square map at whole-pixel positions. When they
don't fit, islands are placed one by one, still on whole pixels, before any resolution is given up. Pure numpy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ALIGN = 4   # pages start on multiples of this (texture compression works in 4x4 blocks)


@dataclass
class Faces:
    """The faces of one material on one object."""
    tex: object                # what they are textured with: faces with the same key share pages
    tile: tuple[int, int]      # pixels of the texture (width, height)
    uv: np.ndarray             # (n, 3, 2) texture UVs of the triangles
    poly: np.ndarray           # (n,) polygon of each triangle
    island: np.ndarray         # (n,) UV island of each triangle
    page: np.ndarray = None    # (n,) result: index into the pages
    shift: np.ndarray = None   # (n, 2) result: whole tiles taken off the UVs


@dataclass
class _Page:
    tex: object
    px: tuple[int, int]
    taken: np.ndarray | None
    lo: np.ndarray = field(default_factory=lambda: np.full(2, np.inf))
    hi: np.ndarray = field(default_factory=lambda: np.full(2, -np.inf))
    crop: tuple = (0, 0, 0, 0)   # x, y, width, height inside the page
    at: tuple = (0, 0)           # position in the map


def islands(poly_loops, loop_vert, loop_uv, loop_edge) -> np.ndarray:
    """Island number per polygon: polygons joined where they share an edge with the same UVs on both sides.
    poly_loops: (start, total) arrays."""
    start, total = poly_loops
    n = len(start)
    poly = np.repeat(np.arange(n), total)
    first = np.repeat(start, total)
    loops = np.arange(len(poly)) - np.repeat(np.r_[0, np.cumsum(total)[:-1]], total) + first
    nxt = np.where(loops + 1 < first + np.repeat(total, total), loops + 1, first)
    uv = np.round(loop_uv * 65536).astype(np.int64)
    flip = loop_vert[loops] > loop_vert[nxt]
    a, b = np.where(flip, nxt, loops), np.where(flip, loops, nxt)
    key = np.column_stack((loop_edge[loops], uv[a], uv[b]))
    order = np.lexsort(key.T[::-1])
    same = (key[order][1:] == key[order][:-1]).all(axis=1)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p, q in zip(poly[order][:-1][same].tolist(), poly[order][1:][same].tolist()):
        p, q = find(p), find(q)
        if p != q:
            parent[max(p, q)] = min(p, q)
    return np.array([find(x) for x in range(n)], np.int64)


def _texels(tris, w, h) -> np.ndarray:
    """Flat indices of the texels whose centres lie in these triangles (in pixels); one entry per hit."""
    out = []
    for a, b, c in tris:
        x0, x1 = max(int(min(a[0], b[0], c[0])), 0), min(int(max(a[0], b[0], c[0])) + 1, w)
        y0, y1 = max(int(min(a[1], b[1], c[1])), 0), min(int(max(a[1], b[1], c[1])) + 1, h)
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if x1 <= x0 or y1 <= y0 or abs(d) < 1e-9:
            continue
        x, y = np.arange(x0, x1)[None, :] + 0.5 - a[0], np.arange(y0, y1)[:, None] + 0.5 - a[1]
        u = (x * (c[1] - a[1]) - (c[0] - a[0]) * y) / d
        v = ((b[0] - a[0]) * y - x * (b[1] - a[1])) / d
        yy, xx = np.nonzero((u > 1e-6) & (v > 1e-6) & (u + v < 1 - 1e-6))
        out.append((yy + y0) * w + xx + x0)
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def _assign(faces: list[Faces], scale: float, limit: int, copies: int | None = None) -> list[_Page] | None:
    """Put every island on the first page where its spot is free, or past `copies` pages per
    texture on a page of its own. None when a page would exceed the limit."""
    pages: list[_Page] = []
    by_key: dict = {}
    units = []
    for f in faces:
        f.page, f.shift = np.zeros(len(f.uv), np.int64), np.zeros((len(f.uv), 2))
        tw, th = (max(int(round(t * scale)), 1) for t in f.tile)
        order = np.argsort(f.island, kind="stable")
        for tri in np.split(order, np.flatnonzero(np.diff(f.island[order])) + 1):
            units.append((f, tri, tw, th, True))
    area = lambda u: -float(np.abs(np.prod(np.ptp(u[0].uv[u[1]].reshape(-1, 2), axis=0))))  # noqa: E731
    units.sort(key=area)
    k = 0
    while k < len(units):
        f, tri, tw, th, whole = units[k]
        k += 1
        uv = f.uv[tri]
        lo = np.floor(uv.reshape(-1, 2).min(axis=0) + 1e-5)
        span = np.maximum(np.ceil(uv.reshape(-1, 2).max(axis=0) - lo - 1e-5), 1).astype(int)
        w, h = int(span[0]) * tw, int(span[1]) * th
        if max(w, h) > limit:
            polys = np.unique(f.poly[tri])
            if not whole or len(polys) == 1:
                return None  # one face repeats the texture more often than fits
            units.extend((f, tri[f.poly[tri] == p], tw, th, False) for p in polys)
            continue
        px = (uv - lo) * (tw, th)
        idx = _texels(px.tolist(), w, h)
        if whole and len(np.unique(idx)) != len(idx):  # folded onto itself (mirrored UVs): face by face
            polys = np.unique(f.poly[tri])
            if len(polys) > 1:
                units.extend((f, tri[f.poly[tri] == p], tw, th, False) for p in polys)
                continue
        own = by_key.setdefault((f.tex, w, h), [])
        n = next((n for n in own if not pages[n].taken[idx].any()), None)
        single = n is None and copies is not None and len(own) >= copies
        if n is None:
            n = len(pages)
            if not single:
                own.append(n)
            pages.append(_Page(f.tex, (w, h), None if single else np.zeros(w * h, bool)))
        pg = pages[n]
        if pg.taken is not None:
            pg.taken[idx] = True
        pg.lo, pg.hi = np.minimum(pg.lo, px.reshape(-1, 2).min(axis=0)), np.maximum(pg.hi, px.reshape(-1, 2).max(axis=0))
        f.page[tri], f.shift[tri] = n, lo
    return pages


def _place(pages: list[_Page], size: int) -> bool:
    """Pages in the map, tallest first, each as low as it goes (bottom-left skyline)."""
    if sum(p.crop[2] * p.crop[3] for p in pages) > size * size:
        return False
    line = [(0, 0, size)]  # x, height so far, width
    for pg in sorted(pages, key=lambda p: (-p.crop[3], -p.crop[2])):
        w, h = pg.crop[2:]
        best = None
        for k, (x, _, _) in enumerate(line):
            if x + w > size:
                break
            y, left, n = 0, w, k
            while left > 0:
                y, left, n = max(y, line[n][1]), left - line[n][2], n + 1
            if y + h <= size and (best is None or (y, x) < best[:2]):
                best = (y, x, k)
        if best is None:
            return False
        y, x, k = best
        pg.at = (x, y)
        end, new = x + w, [(x, y + h, w)]
        n = k
        while n < len(line) and line[n][0] + line[n][2] <= end:
            n += 1
        if n < len(line) and line[n][0] < end:
            new.append((end, line[n][1], line[n][0] + line[n][2] - end))
            n += 1
        line[k:n] = new
    return True


def _up(v: float) -> int:
    return int(np.ceil(v / ALIGN)) * ALIGN


def layout(faces: list[Faces], limit: int, smallest: int = 64):
    """Lightmap UVs (n, 3, 2) per entry of `faces`, the map's size, and the share of the textures' resolution it
    has (1, or 1/2, 1/4... when `limit` is too small for more). Each texture's first page stays whole if it can. Raises ValueError when nothing fits."""
    scale = 1.0
    while scale * max(max(f.tile) for f in faces) >= 4:
        best = None
        # Each texture's first page whole, with the rest as further pages or island by island, whichever gives the
        # smaller map. If neither fits: all pages cut to what they use, then every island by itself.
        for copies, keep_first in ((None, True), (1, True), (None, False), (0, False)):
            if best and not keep_first:
                break
            pages = _assign(faces, scale, limit, copies)
            if not pages:
                break
            whole = set()
            for pg in pages:
                if keep_first and pg.taken is not None and (pg.tex, pg.px) not in whole:
                    pg.crop = (0, 0, _up(pg.px[0]), _up(pg.px[1]))
                    whole.add((pg.tex, pg.px))
                else:
                    room = int(pg.taken is None)  # a pixel between single islands
                    x, y = (max(int(v) - room, 0) // ALIGN * ALIGN for v in pg.lo)
                    pg.crop = (x, y, _up(max(pg.hi[0] - x + room, 1)), _up(max(pg.hi[1] - y + room, 1)))
            size = smallest
            while size <= limit and not _place(pages, size):
                size *= 2
            if size <= limit and (best is None or size < best[1]):
                out = []
                for f in faces:
                    tile = np.array([max(int(round(t * scale)), 1) for t in f.tile])
                    move = np.array([(p.at[0] - p.crop[0], p.at[1] - p.crop[1]) for p in pages], np.float64)[f.page]
                    out.append(((f.uv - f.shift[:, None]) * tile + move[:, None]) / size)
                best = out, size, scale
        if best:
            return best
        scale /= 2
    raise ValueError("the texture UVs repeat too often to fit in one lightmap; raise Map Size or use the Packed layout")
