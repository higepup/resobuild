"""Heightfield engine: procedural terrain generation in pure numpy (no bpy, no scipy).

Everything here works on a `Field`: a regular grid of heights over a rectangle of world space. Generators are
sampled by *world coordinates* (metres), so the same seed gives the same terrain wherever a field sits. That is
what makes tiles seamless and lets a world grow past a single grid: evaluate it tile by tile with `run_tiled`,
which pads every tile with an overlap apron and feathers the tiles together.

Conventions
-----------
* Grid vertices sit at ``x = origin_x + i * cell`` and ``y = origin_y + j * cell``; arrays are shaped
  ``(ny, nx)`` and indexed ``[j, i]``, so row 0 is the low-y (south) edge.
* Heights and masks are float32. Heights are in metres.
* Generators take ``xy``: a `Field`, or a pair of world-coordinate arrays ``(X, Y)`` such as the one
  `domain_warp` returns. They return a new float32 array.
* Array operators (`blend`, `remap`, `clamp`, `smooth`, `terrace`) return new arrays.
* Spatial operators (`thermal_erosion`, `hydraulic_erosion`, `carve_path`, `raise_ridge`) change ``field.h`` in
  place, may add arrays to ``field.masks``, and return the field.
* Nothing normalises by the min/max of the current grid, because that would differ from tile to tile.

A typical stack::

    f = Field(origin=(0, 0), size=(256, 256), cell=0.5)
    warped = domain_warp(f, amount=12, scale=90, seed=1)
    base = fbm(warped, scale=110, seed=0) * 14
    peaks = ridged(warped, scale=140, seed=2) * 28
    f.h = blend(base, peaks, "add", mask=band(fbm(f, 200, octaves=3, seed=3), -0.1, 0.25))
    hydraulic_erosion(f, iterations=40)
    thermal_erosion(f, talus_deg=35, iterations=10)

`default_stack` is that recipe as a function.
"""
import math

import numpy as np

__all__ = [
    "Field",
    # generators
    "fbm", "ridged", "billow", "worley", "domain_warp", "radial_gradient", "linear_gradient", "from_array",
    # operators
    "blend", "remap", "clamp", "smooth", "terrace", "thermal_erosion", "hydraulic_erosion",
    "carve_path", "raise_ridge",
    # masks
    "band", "mask_height", "slope", "curvature", "flow", "wetness", "mask_noise", "distance_to_polyline",
    # tiling and recipes
    "run_tiled", "default_stack",
]

F32 = np.float32
_SQRT2 = math.sqrt(2.0)


# --------------------------------------------------------------------------------------------------- Field


class Field:
    """A heightfield over a rectangle of world space.

    Args:
        origin: world (x, y) of the grid's first vertex (its low-x, low-y corner), in metres.
        size: (sx, sy) extent in metres. It is rounded to a whole number of cells; ``field.size`` holds the
            rounded value.
        cell: grid spacing in metres per cell. The grid has ``round(sx / cell) + 1`` vertices across, so two
            fields that share an edge share that row of vertices.
        h: optional initial heights, shaped (ny, nx). Defaults to zeros.

    Attributes:
        h: float32 heights, shaped (ny, nx).
        masks: dict of float32 arrays shaped like ``h`` (erosion writes ``flow``, ``deposit``, ``wear``,
            ``scree``; callers may add their own).
    """

    def __init__(self, origin=(0.0, 0.0), size=(256.0, 256.0), cell=0.5, h=None):
        if cell <= 0:
            raise ValueError("cell must be > 0")
        self.cell = float(cell)
        self.origin = (float(origin[0]), float(origin[1]))
        nx = max(1, int(round(float(size[0]) / self.cell))) + 1
        ny = max(1, int(round(float(size[1]) / self.cell))) + 1
        self.size = ((nx - 1) * self.cell, (ny - 1) * self.cell)
        if h is None:
            self.h = np.zeros((ny, nx), F32)
        else:
            self.h = np.ascontiguousarray(h, F32)
            if self.h.shape != (ny, nx):
                raise ValueError(f"h has shape {self.h.shape}, field needs {(ny, nx)}")
        self.masks = {}
        self._xy = None

    @property
    def shape(self):
        return self.h.shape

    @property
    def nx(self):
        return self.h.shape[1]

    @property
    def ny(self):
        return self.h.shape[0]

    @property
    def x(self):
        """World x of each column (float64, length nx)."""
        return self.origin[0] + np.arange(self.nx) * self.cell

    @property
    def y(self):
        """World y of each row (float64, length ny)."""
        return self.origin[1] + np.arange(self.ny) * self.cell

    @property
    def xy(self):
        """World coordinates of every vertex as a pair of (ny, nx) float64 arrays (cached)."""
        if self._xy is None or self._xy[0].shape != self.shape:
            self._xy = np.meshgrid(self.x, self.y)
        return self._xy

    @property
    def bounds(self):
        """(x0, y0, x1, y1) in world metres."""
        return (self.origin[0], self.origin[1], self.origin[0] + self.size[0], self.origin[1] + self.size[1])

    def copy(self):
        """A deep copy (heights and masks)."""
        f = Field(self.origin, self.size, self.cell, self.h.copy())
        f.masks = {k: v.copy() for k, v in self.masks.items()}
        return f

    def sample(self, x, y, name=None):
        """Bilinearly sample heights (or the mask called ``name``) at world coordinates.

        Args:
            x, y: world coordinates, scalars or arrays of the same shape. Points outside clamp to the edge.
            name: a key of ``masks``; None samples heights.
        """
        a = self.h if name is None else self.masks[name]
        return _bilinear(a, (np.asarray(x, np.float64) - self.origin[0]) / self.cell,
                         (np.asarray(y, np.float64) - self.origin[1]) / self.cell)

    def __repr__(self):
        return f"Field(origin={self.origin}, size={self.size}, cell={self.cell}, shape={self.shape})"


def _coords(xy):
    if isinstance(xy, Field):
        return xy.xy
    x, y = xy
    return np.asarray(x, np.float64), np.asarray(y, np.float64)


def _bilinear(a, u, v):
    """Sample array ``a`` (rows = v) at fractional indices u (column), v (row), clamped to the edges."""
    ny, nx = a.shape
    u = np.clip(u, 0, nx - 1)
    v = np.clip(v, 0, ny - 1)
    i0 = np.minimum(np.floor(u).astype(np.intp), max(nx - 2, 0))
    j0 = np.minimum(np.floor(v).astype(np.intp), max(ny - 2, 0))
    i1 = np.minimum(i0 + 1, nx - 1)
    j1 = np.minimum(j0 + 1, ny - 1)
    fu = (u - i0).astype(F32)
    fv = (v - j0).astype(F32)
    a = np.asarray(a, F32)
    top = a[j0, i0] + (a[j0, i1] - a[j0, i0]) * fu
    bot = a[j1, i0] + (a[j1, i1] - a[j1, i0]) * fu
    return (top + (bot - top) * fv).astype(F32)


# --------------------------------------------------------------------------------------------------- noise core


def _hash2(ix, iy, seed):
    """32-bit integer hash of lattice coordinates (int64 arrays) and a seed; returns uint32."""
    h = (ix & 0xFFFFFFFF).astype(np.uint32) * np.uint32(0x8DA6B343)
    h ^= (iy & 0xFFFFFFFF).astype(np.uint32) * np.uint32(0xD8163841)
    h ^= np.uint32((seed * 0x9E3779B1 + 0x632BE5AB) & 0xFFFFFFFF)
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x7FEB352D)
    h ^= h >> np.uint32(15)
    h *= np.uint32(0x846CA68B)
    h ^= h >> np.uint32(16)
    return h


_ANG = np.arange(16) * (2 * math.pi / 16) + math.pi / 16
_GX = np.cos(_ANG)
_GY = np.sin(_ANG)


def _perlin(x, y, seed):
    """2D gradient (Perlin) noise at float64 coordinates, roughly in [-1, 1], zero at lattice points."""
    xi = np.floor(x)
    yi = np.floor(y)
    fx = x - xi
    fy = y - yi
    ix = xi.astype(np.int64)
    iy = yi.astype(np.int64)

    def corner(dx, dy):
        g = _hash2(ix + dx, iy + dy, seed) >> np.uint32(28)
        return _GX[g] * (fx - dx) + _GY[g] * (fy - dy)

    n00, n10, n01, n11 = corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a = n00 + u * (n10 - n00)
    b = n01 + u * (n11 - n01)
    return (a + v * (b - a)) * 1.4142


def _octave_params(seed, octave):
    """Per-octave seed, lattice offset and rotation, so octaves don't line up on a shared lattice."""
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, octave, 0x5EED])
    ox, oy = rng.uniform(0.0, 256.0, 2)
    ang = 0.61803398875 * 2 * math.pi * (octave + 1) + rng.uniform(-0.2, 0.2)
    return int(rng.integers(0, 2 ** 31)), ox, oy, math.cos(ang), math.sin(ang)


def _octaves(xy, scale, octaves, lacunarity, gain, seed):
    """Yield (amplitude, noise) for each octave."""
    X, Y = _coords(xy)
    freq = 1.0 / float(scale)
    amp = 1.0
    for o in range(int(octaves)):
        s, ox, oy, c, sn = _octave_params(seed, o)
        px = X * freq
        py = Y * freq
        yield amp, _perlin(px * c - py * sn + ox, px * sn + py * c + oy, s)
        freq *= lacunarity
        amp *= gain


# --------------------------------------------------------------------------------------------------- generators


def fbm(xy, scale=64.0, octaves=6, lacunarity=2.0, gain=0.5, seed=0):
    """Fractal Brownian motion: summed octaves of gradient noise. Rolling hills; the usual base layer.

    Args:
        xy: a Field, or world-coordinate arrays (X, Y) (for example from `domain_warp`).
        scale: size in metres of the largest features (the first octave's wavelength).
        octaves: how many layers of detail to add. Each one is finer than the last.
        lacunarity: frequency multiplier from one octave to the next (2 = each octave half the size).
        gain: amplitude multiplier from one octave to the next (0.5 = each octave half as tall). Higher is
            rougher.
        seed: integer seed. The same seed and coordinates always give the same values.

    Returns:
        float32 array, roughly in [-1, 1] (most values within +-0.6).
    """
    out = None
    total = 0.0
    for amp, n in _octaves(xy, scale, octaves, lacunarity, gain, seed):
        out = amp * n if out is None else out + amp * n
        total += amp
    return (out / total).astype(F32)


def ridged(xy, scale=64.0, octaves=6, lacunarity=2.0, gain=0.5, seed=0, sharpness=2.0):
    """Ridged multifractal noise: sharp crests and smooth valleys, for mountain ranges.

    Args:
        xy, scale, octaves, lacunarity, gain, seed: as in `fbm`.
        sharpness: exponent on each octave's ridge profile; higher gives thinner, sharper crests.

    Returns:
        float32 array, roughly in [0, 1], with ridges near 1.
    """
    out = None
    total = 0.0
    weight = 1.0
    for amp, n in _octaves(xy, scale, octaves, lacunarity, gain, seed):
        s = (1.0 - np.abs(n)) ** sharpness
        s = s * weight
        weight = np.clip(s * 2.0, 0.0, 1.0)
        out = amp * s if out is None else out + amp * s
        total += amp
    return np.clip(out / total * 1.6, 0.0, 1.0).astype(F32)


def billow(xy, scale=64.0, octaves=6, lacunarity=2.0, gain=0.5, seed=0):
    """Billow noise: folded gradient noise with round tops and creased valleys, for dunes and puffy hills.

    Args are as in `fbm`.

    Returns:
        float32 array, roughly in [-1, 1].
    """
    out = None
    total = 0.0
    for amp, n in _octaves(xy, scale, octaves, lacunarity, gain, seed):
        b = np.abs(n) * 2.0 - 1.0
        out = amp * b if out is None else out + amp * b
        total += amp
    return (out / total).astype(F32)


def worley(xy, scale=32.0, seed=0, mode="f1", jitter=1.0):
    """Worley (cellular) noise: distance to scattered feature points, one per lattice cell.

    Args:
        xy: a Field, or world-coordinate arrays (X, Y).
        scale: average spacing between feature points, in metres.
        seed: integer seed.
        mode: ``"f1"`` distance to the nearest point (round pits, cell bumps when inverted);
            ``"f2-f1"`` second-nearest minus nearest (crack/plate lines near 0 along cell borders);
            ``"f2"`` distance to the second-nearest point.
        jitter: 0..1, how far points may stray from their cell centre (0 = regular grid).

    Returns:
        float32 distances in units of ``scale``: about 0..1.1 for f1, 0..1 for f2-f1.
    """
    X, Y = _coords(xy)
    px = X / float(scale)
    py = Y / float(scale)
    cx = np.floor(px)
    cy = np.floor(py)
    ix = cx.astype(np.int64)
    iy = cy.astype(np.int64)
    fx = px - cx
    fy = py - cy
    f1 = np.full(px.shape, np.inf)
    f2 = np.full(px.shape, np.inf)
    inv = 1.0 / 16777216.0
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            hsh = _hash2(ix + ox, iy + oy, seed)
            jx = ((hsh >> np.uint32(8)) * inv - 0.5) * jitter + 0.5
            jy = ((_hash2(ix + ox, iy + oy, seed + 0x51ED) >> np.uint32(8)) * inv - 0.5) * jitter + 0.5
            dx = ox + jx - fx
            dy = oy + jy - fy
            d = np.sqrt(dx * dx + dy * dy)
            f2 = np.where(d < f1, f1, np.minimum(f2, d))
            f1 = np.minimum(f1, d)
    if mode == "f1":
        out = f1
    elif mode == "f2":
        out = f2
    elif mode in ("f2-f1", "f2_f1"):
        out = f2 - f1
    else:
        raise ValueError(f"unknown worley mode {mode!r}")
    return out.astype(F32)


def domain_warp(xy, amount=10.0, scale=64.0, octaves=4, lacunarity=2.0, gain=0.5, seed=0):
    """Displace coordinates by fbm noise. Feed the result to any generator for swirled, organic shapes.

    Args:
        xy: a Field, or world-coordinate arrays (X, Y). Warps can be chained.
        amount: largest displacement in metres (typical displacement is about half of it).
        scale, octaves, lacunarity, gain: shape of the warping noise, as in `fbm`.
        seed: integer seed (x and y use different streams derived from it).

    Returns:
        (X, Y) float64 arrays of warped world coordinates.
    """
    X, Y = _coords(xy)
    dx = fbm((X, Y), scale, octaves, lacunarity, gain, seed * 2 + 101)
    dy = fbm((X, Y), scale, octaves, lacunarity, gain, seed * 2 + 202)
    return X + amount * dx.astype(np.float64), Y + amount * dy.astype(np.float64)


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def radial_gradient(xy, center=(0.0, 0.0), radius=128.0, inner=0.0, smooth=True):
    """1 at ``center`` falling to 0 at ``radius``: islands, craters, the edge of a playable area.

    Args:
        xy: a Field, or world-coordinate arrays (X, Y).
        center: world (x, y) of the peak.
        radius: distance in metres where the value reaches 0.
        inner: distance in metres within which the value stays 1.
        smooth: ease the falloff with smoothstep (False = a straight cone).

    Returns:
        float32 array in [0, 1].
    """
    X, Y = _coords(xy)
    d = np.hypot(X - center[0], Y - center[1])
    t = 1.0 - (d - inner) / max(radius - inner, 1e-9)
    return (_smoothstep(t) if smooth else np.clip(t, 0.0, 1.0)).astype(F32)


def linear_gradient(xy, start=(0.0, 0.0), end=(256.0, 0.0), smooth=False):
    """0 at ``start`` rising to 1 at ``end`` along the line between them; constant across it.

    Args:
        xy: a Field, or world-coordinate arrays (X, Y).
        start, end: world (x, y) points. Beyond them the value clamps to 0 or 1.
        smooth: ease with smoothstep instead of a straight ramp.

    Returns:
        float32 array in [0, 1].
    """
    X, Y = _coords(xy)
    dx, dy = end[0] - start[0], end[1] - start[1]
    t = ((X - start[0]) * dx + (Y - start[1]) * dy) / max(dx * dx + dy * dy, 1e-12)
    return (_smoothstep(t) if smooth else np.clip(t, 0.0, 1.0)).astype(F32)


def from_array(xy, array, origin=(0.0, 0.0), size=(256.0, 256.0)):
    """Place an existing heightmap (an image, a DEM) in world space and sample it bilinearly.

    Args:
        xy: a Field, or world-coordinate arrays (X, Y).
        array: 2D array of values, shaped (rows, cols). Row 0 lies at ``origin`` y (the south edge), so flip
            images whose first row is the top.
        origin: world (x, y) of the array's first sample.
        size: world (sx, sy) covered from the first to the last sample.

    Returns:
        float32 array; points outside the placed array take the nearest edge value.
    """
    a = np.asarray(array, F32)
    X, Y = _coords(xy)
    rows, cols = a.shape
    u = (X - origin[0]) / size[0] * (cols - 1)
    v = (Y - origin[1]) / size[1] * (rows - 1)
    return _bilinear(a, u, v)


# --------------------------------------------------------------------------------------------------- array operators


def blend(a, b, mode="add", mask=None, opacity=1.0):
    """Combine two layers.

    Args:
        a: the base layer (array).
        b: the layer to apply (array or scalar).
        mode: ``"add"`` a+b, ``"subtract"`` a-b, ``"max"``, ``"min"``, ``"multiply"`` a*b,
            ``"lerp"`` (replace a by b), ``"screen"`` 1-(1-a)(1-b) for 0..1 masks.
        mask: optional 0..1 array; where it is 0 the result stays ``a``.
        opacity: 0..1 overall strength of the effect.

    Returns:
        float32 array: ``a + (combined - a) * opacity * mask``.
    """
    a = np.asarray(a, F32)
    b = np.asarray(b, F32)
    if mode == "add":
        r = a + b
    elif mode == "subtract":
        r = a - b
    elif mode == "max":
        r = np.maximum(a, b)
    elif mode == "min":
        r = np.minimum(a, b)
    elif mode == "multiply":
        r = a * b
    elif mode == "lerp":
        r = np.broadcast_to(b, a.shape)
    elif mode == "screen":
        r = 1.0 - (1.0 - a) * (1.0 - b)
    else:
        raise ValueError(f"unknown blend mode {mode!r}")
    t = F32(opacity) if mask is None else np.asarray(mask, F32) * F32(opacity)
    return (a + (r - a) * t).astype(F32)


def remap(a, points):
    """Reshape values with a piecewise-linear curve (like a curves/levels node).

    Args:
        a: input array.
        points: (x, y) control points, e.g. ``[(0, 0), (10, 2), (30, 40)]`` flattens lowlands and steepens
            highlands. Inputs below the first or above the last x take the end y values.

    Returns:
        float32 array.
    """
    pts = sorted((float(x), float(y)) for x, y in points)
    xs, ys = zip(*pts)
    return np.interp(np.asarray(a, np.float64), xs, ys).astype(F32)


def clamp(a, lo=None, hi=None):
    """Limit values to [lo, hi]; either bound may be None (no limit on that side). Returns float32."""
    return np.clip(np.asarray(a, F32), lo, hi).astype(F32)


def _box1d(a, r, axis):
    """Box filter of half-width r cells along an axis, edges clamped (float64 cumulative sum)."""
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    hi = [slice(None), slice(None)]
    lo = [slice(None), slice(None)]
    hi[axis] = slice(2 * r + 1, 2 * r + 1 + n)
    lo[axis] = slice(0, n)
    return (c[tuple(hi)] - c[tuple(lo)]) / (2 * r + 1)


def smooth(a, radius, cell, passes=3):
    """Blur an array (heights or a mask), close to a Gaussian.

    Args:
        a: array shaped (ny, nx).
        radius: blur radius in metres; features narrower than about this are smoothed away.
        cell: the grid's metres per cell (``field.cell``).
        passes: box-filter passes; 3 is close to Gaussian.

    Returns:
        float32 array. Edges are clamped; inside `run_tiled`, keep the apron at least ``radius``.
    """
    r = int(round(float(radius) / float(cell) / math.sqrt(passes)))
    out = np.asarray(a, np.float64)
    if r < 1:
        return out.astype(F32)
    for _ in range(passes):
        out = _box1d(_box1d(out, r, 0), r, 1)
    return out.astype(F32)


def terrace(h, step=4.0, strata_noise=None, sharpness=4.0, amount=1.0):
    """Cut slopes into flat benches with steep risers: mesas, rice fields, layered rock.

    Args:
        h: heights in metres.
        step: height of one terrace in metres.
        strata_noise: optional array added to the terrace level (in units of ``step``), so the benches tilt
            and wander instead of lying at exact heights. Something like ``fbm(f, 80) * 0.5``.
        sharpness: >= 1. 1 leaves the slope unchanged; higher makes flatter benches and sharper risers.
        amount: 0..1 mix between the original and the terraced heights.

    Returns:
        float32 heights.
    """
    h = np.asarray(h, F32)
    s = 0.0 if strata_noise is None else np.asarray(strata_noise, F32)
    k = h / F32(step) + s
    fl = np.floor(k)
    g = (k - fl) ** F32(max(1.0, sharpness))
    t = (fl + g - s) * F32(step)
    return (h + (t - h) * F32(amount)).astype(F32)


# --------------------------------------------------------------------------------------------------- erosion


def thermal_erosion(field, talus_deg=35.0, iterations=30, strength=0.5):
    """Collapse slopes steeper than the talus (angle of repose) angle, piling the material at their feet.

    Material moves along each edge to the 8 neighbours wherever the slope between them exceeds the talus
    angle, so the terrain relaxes toward that angle. Mass is conserved inside the grid.

    Args:
        field: the Field to erode (``field.h`` is changed in place).
        talus_deg: steepest stable slope in degrees. Loose scree rests at about 30-40.
        iterations: relaxation steps. Each moves material about one cell, so tall slopes need many: a few
            (5-20) knock off spikes and crisp noise; a 50 m pile at 1 m cells needs ~2000 to reach the angle.
        strength: 0..1, fraction of the excess slope removed per step (1 = fastest; still stable).

    Writes mask ``scree`` (metres of material deposited, accumulated over calls). Returns the field.
    """
    h = field.h.astype(F32, copy=True)
    before = h.copy()
    t1 = F32(math.tan(math.radians(talus_deg)) * field.cell)
    t2 = F32(t1 * _SQRT2)
    c = F32(0.2 * min(max(strength, 0.0), 1.0))
    pairs = (
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None)), t1),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None)), t1),
        ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None)), t2),
        ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)), t2),
    )
    for _ in range(int(iterations)):
        moves = []
        for a, b, t in pairs:
            d = h[a] - h[b]
            m = np.maximum(d - t, 0) - np.maximum(-d - t, 0)
            moves.append(m * c)
        for (a, b, _t), m in zip(pairs, moves):
            h[a] -= m
            h[b] += m
    field.h = h
    _accumulate(field, "scree", np.maximum(h - before, 0))
    return field


def _accumulate(field, name, value):
    if name in field.masks and field.masks[name].shape == value.shape:
        field.masks[name] = (field.masks[name] + value).astype(F32)
    else:
        field.masks[name] = value.astype(F32)


# Neighbour offsets as (row, column), and their distances in cells.
_DIRS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
_DIST = tuple(_SQRT2 if di and dj else 1.0 for di, dj in _DIRS)


def _routes(shape):
    """For each direction, the (source, destination) slices that send cell (j, i) to (j+di, i+dj)."""
    ny, nx = shape
    out = []
    for di, dj in _DIRS:
        src = (slice(max(-di, 0), ny - max(di, 0)), slice(max(-dj, 0), nx - max(dj, 0)))
        dst = (slice(max(di, 0), ny + min(di, 0)), slice(max(dj, 0), nx + min(dj, 0)))
        out.append((src, dst))
    return out


def _mfd(h, cell, flow_exp, max_slope=None, P=None):
    """Multiple-flow-direction routing weights.

    Returns (weights per direction (8, ny, nx), steepest downhill tangent, height above the lowest neighbour
    in metres (negative in pits), pit mask). The grid edge extrapolates the terrain linearly outward, so water
    and sediment can drain off it. ``P`` is an optional padded buffer whose outer ring holds fixed edge
    heights (a base level), as erosion uses; its interior is overwritten with ``h``.
    """
    ny, nx = h.shape
    if P is None:
        P = np.pad(h, 1, mode="reflect", reflect_type="odd")
    else:
        P[1:-1, 1:-1] = h
    W = np.empty((8, ny, nx), F32)
    S = np.zeros((ny, nx), F32)
    drop = np.full((ny, nx), -np.inf, F32)
    for k, (di, dj) in enumerate(_DIRS):
        d = h - P[1 + di:1 + di + ny, 1 + dj:1 + dj + nx]
        np.maximum(drop, d, out=drop)
        s = d * F32(1.0 / (cell * _DIST[k]))
        np.maximum(S, s, out=S)
        np.maximum(s, 0, out=s)
        W[k] = s if flow_exp == 1 else s ** F32(flow_exp)
    tot = W.sum(axis=0)
    pit = tot <= 0
    W /= np.where(pit, F32(1), tot)
    if max_slope is not None:
        np.minimum(S, F32(max_slope), out=S)
    return W, S, drop, pit


def _blur3(a):
    """3x3 binomial blur ([1 2 1] / 4 each way), edges clamped."""
    P = np.pad(a, 1, mode="edge")
    r = P[:, :-2] + 2 * P[:, 1:-1] + P[:, 2:]
    return (r[:-2] + 2 * r[1:-1] + r[2:]) * F32(1.0 / 16.0)


def _push(X, W, routes):
    """Send each cell's X downhill along the routing weights; returns what every cell receives."""
    out = np.zeros_like(X)
    for k, (src, dst) in enumerate(routes):
        out[dst] += W[k][src] * X[src]
    return out


def hydraulic_erosion(field, iterations=40, rain=1.0, erodibility=0.002, deposition=0.2, evaporation=0.01,
                      capacity=0.05, sweeps=6, area_exp=1.0, flow_exp=2.0, max_cut=1.0, max_slope=2.0, blur=1.0,
                      pit_fill=0.5):
    """Rainfall erosion: carves branching channels and gullies, fills hollows and builds fans with sediment.

    A grid-based, fully vectorised model. Each iteration:

    1. routes water to all lower neighbours, split by slope (multiple flow direction), and accumulates it
       into discharge ``Q``, losing ``evaporation`` along the way;
    2. computes stream power ``P = (Q * cell^2)^area_exp * slope`` (``Q * cell^2`` is contributing area in
       m^2) and incises the bed by ``erodibility * P`` (stream-power incision);
    3. routes the eroded sediment downstream the same way; wherever the load exceeds the transport capacity
       ``capacity * P`` (where the flow slows on flats, in basins and at the foot of slopes) a fraction
       ``deposition`` of the excess settles.

    Discharge and load are kept between iterations and travel ``sweeps`` cells per iteration, so drainage
    networks grow over the run. Each step's height change is lightly blurred to keep the grid stable.

    Args:
        field: the Field to erode (``field.h`` is changed in place).
        iterations: erosion steps. 20-60 is typical; more deepens and lengthens the channels.
        rain: water added to each cell per step; scales discharge, and so all erosion, linearly.
        erodibility: incision per step per unit stream power (m^2 of area times slope). The main strength
            knob: 0.001 subtle, 0.002 clear channels, 0.005 deep gullies (at ``area_exp=1``).
        deposition: 0..1, fraction of the excess load that settles per cell; higher builds fans and fills
            basins closer to where the sediment came from.
        evaporation: fraction of water lost per metre of flow path. It sets how far flow accumulates
            (about 1/evaporation metres): lower makes longer, stronger rivers, but a tiled run then needs a
            wider apron to match an untiled one.
        capacity: transport capacity per unit stream power. Keep it well above ``erodibility`` (10-50x) so
            channels flush their sediment and only drop it where they slow down.
        sweeps: cells water and sediment travel per iteration.
        area_exp: exponent on contributing area. Higher favours big channels over hillslope wash.
        flow_exp: slope exponent of the flow split; higher concentrates flow into fewer, sharper channels.
        max_cut: limit on incision per step, as a multiple of the drop to the lowest neighbour (above 1 cells
            can dig below their outlet and start to oscillate).
        max_slope: cap on the slope (tangent) used for stream power, so cliffs don't explode.
        blur: 0..1, how much of each step's change is spread over the 3x3 neighbourhood.
        pit_fill: limit on deposition per step in a pit, as a fraction of its depth below the lowest
            neighbour (closed hollows fill gradually instead of overshooting into mounds).

    The ring just outside the grid stays at the starting terrain's height (a fixed base level), so outlets on
    the edge stop cutting once they reach it.

    Writes masks ``flow`` (contributing area in m^2 on the final terrain), ``wear`` (metres removed) and
    ``deposit`` (metres laid down). Both are gross amounts, summed over the steps, so active channels show
    up in both; ``wear - deposit`` is the net lowering. They accumulate over calls. Returns the field.
    """
    h = field.h.astype(F32, copy=True)
    cell = field.cell
    routes = _routes(h.shape)
    decay = F32((1.0 - evaporation) ** cell)
    rain = F32(rain)
    Q = np.full(h.shape, rain, F32)
    sed = np.zeros(h.shape, F32)
    wear = np.zeros(h.shape, F32)
    laid = np.zeros(h.shape, F32)
    # The ring outside the grid keeps the starting terrain's linear extrapolation: a fixed base level. (If it
    # followed the terrain, outlets on the edge would always see a drop and dig without limit.)
    P = np.pad(h, 1, mode="reflect", reflect_type="odd")
    for it in range(int(iterations)):
        W, S, drop, pit = _mfd(h, cell, flow_exp, max_slope, P)
        for _ in range(max(1, int(sweeps)) * (4 if it == 0 else 1)):
            Q = rain + decay * _push(Q, W, routes)
        power = (Q * F32(cell * cell)) ** F32(area_exp) * S
        cut = np.minimum(F32(erodibility) * power, F32(max_cut) * np.maximum(drop, 0))
        cap = F32(capacity) * power
        pit_fill = F32(pit_fill) * np.maximum(-drop, 0)
        for _ in range(max(1, int(sweeps))):
            load = _push(sed, W, routes) + cut
            dep = F32(deposition) * np.maximum(load - cap, 0)
            dep[pit] = np.minimum(load, pit_fill)[pit]
            sed = load - dep
        ero = cut
        dh = dep - ero
        if blur > 0:
            dh = dh + (_blur3(dh) - dh) * F32(blur)
        h += dh
        wear += ero
        laid += dep
    field.h = h
    if iterations > 0:
        field.masks["flow"] = (Q * F32(cell * cell)).astype(F32)
    _accumulate(field, "wear", wear)
    _accumulate(field, "deposit", laid)
    return field


# --------------------------------------------------------------------------------------------------- masks


def band(a, lo, hi, falloff=None):
    """Turn raw values into a soft 0..1 mask: 0 at or below ``lo``, 1 at or above ``hi`` (smoothstep).

    Args:
        a: any array (heights, slope degrees, distances, noise).
        lo, hi: the ramp. Swap them (lo > hi) for a mask that is 1 at low values.
        falloff: optional; when given, the mask is a band that is 1 between lo and hi and fades to 0 over
            ``falloff`` units on either side.

    Returns:
        float32 array in [0, 1].
    """
    a = np.asarray(a, np.float64)
    if falloff is None:
        if lo == hi:
            return (a >= hi).astype(F32)
        return _smoothstep((a - lo) / (hi - lo)).astype(F32)
    f = max(float(falloff), 1e-9)
    return (_smoothstep((a - lo + f) / f) * _smoothstep((hi + f - a) / f)).astype(F32)


def mask_height(field, lo, hi, falloff=2.0):
    """1 where heights lie between ``lo`` and ``hi`` metres, fading over ``falloff`` metres. float32 0..1."""
    return band(field.h, lo, hi, falloff)


def _grad(h, cell):
    P = np.pad(h, 1, mode="reflect", reflect_type="odd")
    gx = (P[1:-1, 2:] - P[1:-1, :-2]) * F32(0.5 / cell)
    gy = (P[2:, 1:-1] - P[:-2, 1:-1]) * F32(0.5 / cell)
    return gx, gy


def slope(field):
    """Slope angle in degrees (0 = flat, 90 = vertical) from central differences. float32."""
    gx, gy = _grad(field.h, field.cell)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(F32)


def curvature(field):
    """Laplacian curvature in 1/m: positive in hollows and valleys (concave), negative on crests. float32."""
    h = field.h
    P = np.pad(h, 1, mode="reflect", reflect_type="odd")
    lap = P[1:-1, 2:] + P[1:-1, :-2] + P[2:, 1:-1] + P[:-2, 1:-1] - 4 * h
    return (lap / F32(field.cell * field.cell)).astype(F32)


def flow(field, rain=1.0, evaporation=0.01, flow_exp=2.0, max_sweeps=None, tol=1e-4):
    """Flow accumulation: contributing upslope area in m^2, routed by multiple flow direction.

    Uses the same routing as `hydraulic_erosion`, iterated until it settles. High along valley floors and
    rivers, ~cell^2 on crests. Useful through `band` with a log scale, e.g. ``band(np.log10(a), 1, 3)``.

    Args:
        field: the Field to measure.
        rain: water per cell (scales the result).
        evaporation: fraction lost per metre of path; limits how far area accumulates (~1/evaporation m).
        flow_exp: slope exponent of the flow split, as in `hydraulic_erosion`.
        max_sweeps: iteration limit; default about 8/evaporation metres worth of cells.
        tol: stop when the largest relative change in a sweep is below this.

    Returns:
        float32 array in m^2.
    """
    cell = field.cell
    W, _S, _d, _p = _mfd(field.h, cell, flow_exp)
    routes = _routes(field.shape)
    decay = F32((1.0 - evaporation) ** cell)
    if max_sweeps is None:
        max_sweeps = int(min(4000, 8.0 / max(evaporation, 1e-4) / cell))
    Q = np.full(field.shape, F32(rain), F32)
    for _ in range(max_sweeps):
        nQ = F32(rain) + decay * _push(Q, W, routes)
        change = float(np.max(np.abs(nQ - Q))) / max(float(nQ.max()), 1e-12)
        Q = nQ
        if change < tol:
            break
    return (Q * F32(cell * cell)).astype(F32)


def wetness(field, area=None):
    """Topographic wetness 0..1: high where much water gathers on gentle ground (valley floors, basins).

    Based on the wetness index ln(a / tan(slope)), with ``a`` the contributing area per metre of contour.

    Args:
        field: the Field.
        area: contributing area in m^2; defaults to ``field.masks["flow"]`` (set by erosion) or `flow`.

    Returns:
        float32 array in [0, 1] on a fixed scale (index 2 -> 0, 14 -> 1), so tiles agree.
    """
    if area is None:
        area = field.masks.get("flow")
        if area is None:
            area = flow(field)
    gx, gy = _grad(field.h, field.cell)
    tan_b = np.hypot(gx, gy) + 0.01
    twi = np.log(np.maximum(area, 1e-6) / field.cell / tan_b)
    return np.clip((twi - 2.0) / 12.0, 0.0, 1.0).astype(F32)


def mask_noise(xy, scale=32.0, seed=0, octaves=4, contrast=1.0):
    """A 0..1 fbm mask for breaking up other masks (patchy grass, scattered rocks).

    Args:
        xy: a Field, or world-coordinate arrays (X, Y).
        scale, octaves, seed: as in `fbm`.
        contrast: >1 pushes values toward 0 and 1.

    Returns:
        float32 array in [0, 1].
    """
    n = fbm(xy, scale, octaves, seed=seed)
    return np.clip(0.5 + n * (0.85 * contrast), 0.0, 1.0).astype(F32)


def _polyline(points):
    p = np.asarray(points, np.float64)
    if p.ndim != 2 or p.shape[0] < 1 or p.shape[1] not in (2, 3):
        raise ValueError("polyline needs points shaped (n, 2) or (n, 3)")
    return p


def _closest(field, points, reach=None):
    """Distance (m) from every vertex to a polyline, and the path z interpolated at the closest point.

    With ``reach``, only vertices within ``reach`` metres of a segment are evaluated (others stay inf), which
    keeps long paths over big fields cheap.
    """
    p = _polyline(points)
    has_z = p.shape[1] == 3
    dist = np.full(field.shape, np.inf)
    zpath = np.zeros(field.shape) if has_z else None
    x, y = field.x, field.y
    x0, y0, cell = field.origin[0], field.origin[1], field.cell
    segs = [(p[k], p[k + 1]) for k in range(len(p) - 1)] or [(p[0], p[0])]
    for a, b in segs:
        if reach is None:
            r0, r1, c0, c1 = 0, field.ny, 0, field.nx
        else:
            c0 = max(0, int(math.floor((min(a[0], b[0]) - reach - x0) / cell)))
            c1 = min(field.nx, int(math.ceil((max(a[0], b[0]) + reach - x0) / cell)) + 1)
            r0 = max(0, int(math.floor((min(a[1], b[1]) - reach - y0) / cell)))
            r1 = min(field.ny, int(math.ceil((max(a[1], b[1]) + reach - y0) / cell)) + 1)
            if c0 >= c1 or r0 >= r1:
                continue
        X = x[None, c0:c1]
        Y = y[r0:r1, None]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L2 = dx * dx + dy * dy
        t = np.zeros((r1 - r0, c1 - c0)) if L2 == 0 else np.clip(((X - a[0]) * dx + (Y - a[1]) * dy) / L2, 0, 1)
        d = np.hypot(X - (a[0] + t * dx), Y - (a[1] + t * dy))
        sub = dist[r0:r1, c0:c1]
        better = d < sub
        sub[better] = d[better]
        if has_z:
            zsub = zpath[r0:r1, c0:c1]
            zsub[better] = (a[2] + t * (b[2] - a[2]))[better]
    return dist, zpath


def distance_to_polyline(field, points, max_distance=None):
    """Horizontal distance in metres from every vertex to a polyline (roads, rivers, walls).

    Args:
        field: the Field.
        points: polyline vertices in world space, shaped (n, 2) or (n, 3); z is ignored.
        max_distance: optional; vertices farther than this get ``max_distance`` and are skipped, which is
            much faster for long paths on big fields.

    Returns:
        float32 array of distances. Use `band` (e.g. ``band(d, 6, 2)``) to turn it into a mask.
    """
    d, _ = _closest(field, points, max_distance)
    if max_distance is not None:
        d = np.minimum(d, max_distance)
    return d.astype(F32)


def _path_weight(dist, width, falloff):
    inner = width * 0.5
    if falloff <= 0:
        return (dist <= inner).astype(np.float64)
    return _smoothstep(1.0 - (dist - inner) / falloff)


def carve_path(field, points, width=4.0, falloff=4.0, depth=0.0, mode="flatten"):
    """Cut a road, track or river bed along a polyline.

    Args:
        field: the Field to change (in place).
        points: polyline vertices, shaped (n, 3) with world (x, y, z), or (n, 2). With z the bed follows the
            path's own heights (interpolated along each segment); without it the bed follows the smoothed
            terrain under the path.
        width: full width in metres of the flat bed.
        falloff: width in metres of the bank on each side, blending smoothly back into the terrain.
        depth: how far below the path height the bed lies (0 for a road on grade, >0 for a river bed).
        mode: ``"flatten"`` moves the terrain to the bed both ways (cuts hills and fills dips, like a road);
            ``"carve"`` only lowers it (a channel that never builds an embankment).

    Writes mask ``path`` (0..1, 1 on the bed; the max over calls). Returns the field.
    """
    reach = width * 0.5 + max(falloff, 0.0)
    dist, z = _closest(field, points, reach)
    w = _path_weight(dist, width, falloff)
    if z is None:
        z = smooth(field.h, max(width, 2 * field.cell) * 2, field.cell).astype(np.float64)
    target = z - depth
    h = field.h.astype(np.float64)
    new = h + (np.where(np.isfinite(dist), target, h) - h) * w
    if mode == "carve":
        new = np.minimum(h, new)
    elif mode != "flatten":
        raise ValueError(f"unknown carve mode {mode!r}")
    field.h = new.astype(F32)
    _mask_max(field, "path", w)
    return field


def raise_ridge(field, points, width=6.0, falloff=12.0, height=8.0, mode="add"):
    """Raise a ridge, dyke or embankment along a polyline.

    Args:
        field: the Field to change (in place).
        points: polyline vertices, shaped (n, 2) or (n, 3).
        width: full width in metres of the ridge top.
        falloff: width in metres of each flank.
        height: metres to raise the crest.
        mode: ``"add"`` adds ``height`` on top of the terrain (it follows the ground);
            ``"max"`` needs z per point and raises the terrain to at least ``z + height`` (a level crest).

    Writes mask ``ridge`` (0..1; the max over calls). Returns the field.
    """
    reach = width * 0.5 + max(falloff, 0.0)
    dist, z = _closest(field, points, reach)
    w = _path_weight(dist, width, falloff)
    h = field.h.astype(np.float64)
    if mode == "add":
        new = h + height * w
    elif mode == "max":
        if z is None:
            raise ValueError('raise_ridge mode="max" needs (x, y, z) points')
        crest = np.where(np.isfinite(dist), z + height, h)
        new = np.maximum(h, h + (crest - h) * w)
    else:
        raise ValueError(f"unknown ridge mode {mode!r}")
    field.h = new.astype(F32)
    _mask_max(field, "ridge", w)
    return field


def _mask_max(field, name, w):
    w = w.astype(F32)
    if name in field.masks and field.masks[name].shape == w.shape:
        field.masks[name] = np.maximum(field.masks[name], w)
    else:
        field.masks[name] = w


# --------------------------------------------------------------------------------------------------- tiling


def _ramp(n, cut_lo, cut_hi, apron_cells):
    """Per-index feather weight along one axis of a tile: 1 inside, falling to 0 near cut (inner) edges."""
    w = np.ones(n)
    if apron_cells <= 0:
        return w
    k = np.arange(n, dtype=np.float64)
    lo, span = 0.25 * apron_cells, 0.5 * apron_cells
    if cut_lo:
        w = np.minimum(w, _smoothstep((k - lo) / span))
    if cut_hi:
        w = np.minimum(w, _smoothstep((n - 1 - k - lo) / span))
    return w


def run_tiled(build_fn, bounds, tile_size, apron, cell):
    """Evaluate a terrain recipe tile by tile and stitch the results into one Field.

    Each tile is built over its core plus an ``apron`` on every side that touches another tile (never past
    ``bounds``), so neighbourhood operators (smoothing, erosion) see the terrain around the core. Tiles are
    blended with a smooth weight that is 0 in the outer quarter of the apron and 1 from three quarters in,
    so there is no visible seam. Generators match exactly; erosion matches closely once the apron is wider
    than the distance flow travels (see `hydraulic_erosion` ``evaporation`` and ``sweeps``).

    Args:
        build_fn: callable ``build_fn(field)`` that fills ``field.h`` (and optionally ``field.masks``) and
            returns the field or None. It must only use world-coordinate generators and the operators here,
            never statistics of the whole tile such as its min or max.
        bounds: (x0, y0, sx, sy) world rectangle to cover, in metres.
        tile_size: core size of a tile in metres (rounded to whole cells).
        apron: overlap margin in metres on each inner side; at least 4 cells. Wider costs time but makes
            erosion match an untiled run more closely.
        cell: metres per cell.

    Returns:
        A Field over ``bounds`` with stitched heights and every mask the tiles produced.
    """
    x0, y0, sx, sy = (float(v) for v in bounds)
    out = Field((x0, y0), (sx, sy), cell)
    NY, NX = out.shape
    tc = max(1, int(round(tile_size / cell)))
    ac = max(0, int(round(apron / cell)))
    wsum = np.zeros(out.shape, np.float64)
    acc_h = np.zeros(out.shape, np.float64)
    acc_m = {}
    for tj in range(0, max(NY - 1, 1), tc):
        for ti in range(0, max(NX - 1, 1), tc):
            r0, r1 = max(0, tj - ac), min(NY - 1, tj + tc + ac)
            c0, c1 = max(0, ti - ac), min(NX - 1, ti + tc + ac)
            tf = Field((x0 + c0 * cell, y0 + r0 * cell), ((c1 - c0) * cell, (r1 - r0) * cell), cell)
            res = build_fn(tf)
            res = tf if res is None else res
            wy = _ramp(r1 - r0 + 1, r0 > 0, r1 < NY - 1, ac)
            wx = _ramp(c1 - c0 + 1, c0 > 0, c1 < NX - 1, ac)
            w = wy[:, None] * wx[None, :]
            sl = (slice(r0, r1 + 1), slice(c0, c1 + 1))
            wsum[sl] += w
            acc_h[sl] += w * res.h
            for name, m in res.masks.items():
                if name not in acc_m:
                    acc_m[name] = np.zeros(out.shape, np.float64)
                acc_m[name][sl] += w * m
    wsum = np.maximum(wsum, 1e-12)
    out.h = (acc_h / wsum).astype(F32)
    out.masks = {k: (v / wsum).astype(F32) for k, v in acc_m.items()}
    return out


# --------------------------------------------------------------------------------------------------- recipes


def default_stack(field, seed=0, height=1.0, erosion=True, erosion_iterations=40, thermal_iterations=10):
    """The reference recipe: warped fbm hills, ridged mountains masked in by low-frequency noise, then
    hydraulic and thermal erosion. Tuned for a ~256 m world with 30-50 m of relief.

    Args:
        field: the Field to fill (``field.h`` is replaced).
        seed: integer seed.
        height: multiplier on all heights.
        erosion: run the erosion passes.
        erosion_iterations: hydraulic erosion iterations.
        thermal_iterations: thermal erosion iterations.

    Returns:
        the field.
    """
    warped = domain_warp(field, amount=14.0, scale=90.0, octaves=4, seed=seed + 1)
    base = fbm(warped, scale=110.0, octaves=6, seed=seed) * F32(14.0 * height)
    peaks = ridged(warped, scale=140.0, octaves=5, seed=seed + 2) * F32(30.0 * height)
    mountains = band(fbm(field, scale=220.0, octaves=3, seed=seed + 3), -0.15, 0.25)
    field.h = blend(base, peaks, "add", mask=mountains)
    if erosion:
        hydraulic_erosion(field, iterations=erosion_iterations)
        thermal_erosion(field, talus_deg=38.0, iterations=thermal_iterations)
    return field
