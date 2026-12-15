"""Texture atlas packing and pixels. Pure numpy, no Blender, so it also runs in plain Python.

Every source keeps its own size: it goes on whole pixels, at a position that is a multiple of ALIGN (block compression
works in 4 x 4 blocks), inside a cell with a gutter of at least `pad` pixels on every side. The whole cell around the
source is filled by stretching its edge pixels outwards, so filtering and the first mipmap levels never pull in a
neighbour. Sources that don't fit on one page of the largest size go on further pages; nothing is ever scaled, so pixel
art stays exact. A page is only as large as what is on it, in steps of ALIGN pixels.

Pixel arrays are (height, width, 4) uint8 with row 0 at the bottom (V = 0), like Blender images and convert.png_file.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ALIGN = 4     # sources start on multiples of this
SWATCH = 4    # pixels along each side of a solid colour (a material without a texture)
EPS = 1e-3    # UVs this far outside 0-1 still count as inside (they are clamped)


@dataclass
class Item:
    """One source in the atlas: a texture with its tint, or a solid colour."""
    key: object                 # equal keys are one item
    w: int
    h: int
    swatch: bool = False        # a solid colour: every UV goes to its middle
    page: int = -1              # result: which page (-1: it doesn't fit on any)
    x: int = 0                  # result: its bottom-left pixel on the page
    y: int = 0


@dataclass
class Page:
    w: int
    h: int
    items: list = field(default_factory=list)


def up(v: int) -> int:
    """v rounded up to a multiple of ALIGN."""
    return -(-int(v) // ALIGN) * ALIGN


def cell(w: int, h: int, pad: int) -> tuple[int, int, int]:
    """(offset of the source in its cell, cell width, cell height): `pad` pixels on every side at least, the source on
    a multiple of ALIGN when the cell is."""
    lead = up(pad)
    return lead, up(lead + w + pad), up(lead + h + pad)


def fits(w: int, h: int, pad: int, size: int) -> bool:
    _, cw, ch = cell(w, h, pad)
    return cw <= size and ch <= size


# ------------------------------------------------------------------------------------------- packing
def _skyline(cells, width: int, height: int) -> list:
    """Bottom-left skyline: each cell as low as it goes, then as far left. Cells in the given order; (x, y) for each,
    or None when it doesn't fit."""
    line = [[0, 0, width]]  # segments: x, height so far, width
    out = []
    for cw, ch in cells:
        best = None
        for k in range(len(line)):
            x = line[k][0]
            if x + cw > width:
                break
            y, left, n = 0, cw, k
            while left > 0:
                y, left, n = max(y, line[n][1]), left - line[n][2], n + 1
            if y + ch <= height and (best is None or (y, x) < best[:2]):
                best = (y, x, k)
        if best is None:
            out.append(None)
            continue
        y, x, k = best
        end, new, n = x + cw, [[x, y + ch, cw]], k
        while n < len(line) and line[n][0] + line[n][2] <= end:
            n += 1
        if n < len(line) and line[n][0] < end:
            new.append([end, line[n][1], line[n][0] + line[n][2] - end])
            n += 1
        line[k:n] = new
        out.append((x, y))
    return out


def pack(items: list[Item], size: int, pad: int) -> list[Page]:
    """Place the items on as few pages as it takes, each at most `size` square, and return the pages. Sets each item's
    page, x and y; one that is larger than a page keeps page -1. Deterministic: the same items in the same order give
    the same places."""
    for it in items:
        it.page = -1
    todo = sorted((it for it in items if fits(it.w, it.h, pad, size)),
                  key=lambda it: (-cell(it.w, it.h, pad)[2], -cell(it.w, it.h, pad)[1]))
    pages: list[Page] = []
    while todo:
        cells = [cell(it.w, it.h, pad)[1:] for it in todo]
        area = sum(cw * ch for cw, ch in cells)
        widest = max(cw for cw, _ in cells)
        best = None
        # the narrowest page that holds them all is usually the smallest; a few widths are tried
        for w in sorted({up(widest + (size - widest) * i / 32) for i in range(33)}):
            if w > size or w * size < area:
                continue
            at = _skyline(cells, w, size)
            if any(p is None for p in at):
                continue
            pw = max(x + cw for (x, _), (cw, _) in zip(at, cells))
            ph = max(y + ch for (_, y), (_, ch) in zip(at, cells))
            score = (pw * ph, max(pw, ph))
            if best is None or score < best[0]:
                best = score, at, pw, ph
        if best is not None:
            _, at, pw, ph = best
            done, todo = list(zip(todo, at)), []
        else:  # a full page, and the rest on the next
            at = _skyline(cells, size, size)
            done = [(it, p) for it, p in zip(todo, at) if p is not None]
            todo = [it for it, p in zip(todo, at) if p is None]
            pw = max(p[0] + cell(it.w, it.h, pad)[1] for it, p in done)
            ph = max(p[1] + cell(it.w, it.h, pad)[2] for it, p in done)
        page = Page(up(pw), up(ph))
        for it, (x, y) in done:
            lead = cell(it.w, it.h, pad)[0]
            it.page, it.x, it.y = len(pages), x + lead, y + lead
            page.items.append(it)
        pages.append(page)
    return pages


# ------------------------------------------------------------------------------------------- pixels
def compose(page: Page, pixels: dict, pad: int, opaque: bool = False) -> np.ndarray:
    """The page's pixels: each item's source (pixels[item.key], (h, w, 4) uint8) at its place, its whole cell filled by
    stretching the source's edge pixels. opaque: alpha 255 everywhere (Resonite then compresses it as BC1, half the
    memory of BC3; an opaque material ignores alpha anyway)."""
    out = np.zeros((page.h, page.w, 4), np.uint8)
    for it in page.items:
        src = pixels[it.key]
        lead, cw, ch = cell(it.w, it.h, pad)
        x0, y0 = it.x - lead, it.y - lead
        xs = np.clip(np.arange(x0, min(x0 + cw, page.w)) - it.x, 0, it.w - 1)
        ys = np.clip(np.arange(y0, min(y0 + ch, page.h)) - it.y, 0, it.h - 1)
        out[y0:y0 + len(ys), x0:x0 + len(xs)] = src[np.ix_(ys, xs)]
    if opaque:
        out[..., 3] = 255
    return out


def to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, np.float64), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def tinted(rgba8: np.ndarray, tint) -> np.ndarray:
    """Pixels times a material colour (sRGB, with alpha), multiplied in linear space like the shader does it."""
    tint = tuple(float(v) for v in tint)
    if all(abs(v - 1.0) < 1e-6 for v in tint):
        return rgba8
    out = rgba8.copy()
    if any(abs(v - 1.0) >= 1e-6 for v in tint[:3]):
        lin = to_linear(rgba8[..., :3] / 255.0) * to_linear(np.array(tint[:3]))
        out[..., :3] = (to_srgb(lin) * 255 + 0.5).astype(np.uint8)
    out[..., 3] = (rgba8[..., 3] * tint[3] + 0.5).astype(np.uint8)
    return out


def swatch(color) -> np.ndarray:
    """A SWATCH x SWATCH square of one colour (sRGB, with alpha)."""
    px = (np.clip(np.asarray(color, np.float64), 0, 1) * 255 + 0.5).astype(np.uint8)
    return np.broadcast_to(px, (SWATCH, SWATCH, 4)).copy()


def to_rgba8(px: np.ndarray, channels: int) -> np.ndarray:
    """Float pixels (h, w, channels) 0-1 as (h, w, 4) uint8 (grey and grey + alpha spread out, alpha 1 added)."""
    px = np.clip(px, 0, 1)
    if channels == 1:
        px = np.concatenate([px.repeat(3, axis=2), np.ones_like(px)], axis=2)
    elif channels == 2:
        px = np.concatenate([px[..., :1].repeat(3, axis=2), px[..., 1:2]], axis=2)
    elif channels == 3:
        px = np.concatenate([px, np.ones_like(px[..., :1])], axis=2)
    return (px[..., :4] * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------------------------------- UVs
def uv_transform(it: Item, page: Page) -> tuple[float, float, float, float]:
    """(scale u, scale v, offset u, offset v) taking the item's own UVs (0-1) to the page. A swatch takes every UV to
    its middle."""
    if it.swatch:
        return 0.0, 0.0, (it.x + it.w / 2) / page.w, (it.y + it.h / 2) / page.h
    return it.w / page.w, it.h / page.h, it.x / page.w, it.y / page.h


def inside(lo, hi, eps: float = EPS) -> bool:
    """Whether UVs from lo (u, v) to hi stay within 0-1 (so the texture doesn't repeat)."""
    return min(lo) >= -eps and max(hi) <= 1 + eps


def remap(uv: np.ndarray, xf) -> np.ndarray:
    """UVs (n, 2) clamped to 0-1 and taken to the page by uv_transform's values (n, 4) or one tuple."""
    xf = np.asarray(xf, np.float64)
    if xf.ndim == 1:
        xf = xf[None]
    return (np.clip(uv.astype(np.float64), 0, 1) * xf[:, :2] + xf[:, 2:]).astype(np.float32)


# ------------------------------------------------------------------------------------------- memory
MIPMAPS = 4 / 3


def vram(w: int, h: int, bytes_per_pixel: float) -> int:
    """Video memory of a texture with its mipmaps."""
    return int(w * h * bytes_per_pixel * MIPMAPS)
