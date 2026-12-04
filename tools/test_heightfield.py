"""Tests for resobuild/heightfield.py (the pure-numpy terrain engine). No Resonite needed.

  blender -b --factory-startup --python tools/test_heightfield.py
  blender -b --factory-startup --python tools/test_heightfield.py -- --preview [DIR]   # also write PNG previews

Run with plain `python` it relaunches itself in Blender (the BLENDER environment variable, or `blender` on
PATH); without Blender it runs in the current Python, which needs numpy. Previews go to DIR, or to a
`resobuild_heightfield` folder in the system temp directory.

Checks determinism per seed, seamless tiles, tiled vs untiled erosion, what erosion does to the terrain, the
thermal talus limit, the path/mask helpers and the time budget, then prints `RESULT PASS` or `RESULT FAIL`.
"""
import importlib.util
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]


def _relaunch_in_blender():
    try:
        import bpy  # noqa: F401
        return
    except ImportError:
        pass
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        print("Blender not found (set BLENDER or put blender on PATH); running in this Python instead")
        return
    cmd = [blender, "-b", "--factory-startup", "--python", os.path.abspath(__file__), "--", *ARGS]
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    _relaunch_in_blender()

import numpy as np  # noqa: E402

# Load the module straight from its file: it has no bpy dependency, and the package __init__ does.
_spec = importlib.util.spec_from_file_location("heightfield", os.path.join(HERE, "..", "resobuild", "heightfield.py"))
hf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hf)

failures = []
timings = []


def check(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(label)


def timed(label, fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    dt = time.perf_counter() - t
    timings.append((label, dt))
    return out, dt


# --------------------------------------------------------------------------------------------------- previews

preview_dir = None
if "--preview" in ARGS:
    i = ARGS.index("--preview")
    nxt = ARGS[i + 1] if i + 1 < len(ARGS) and not ARGS[i + 1].startswith("--") else None
    preview_dir = nxt or os.path.join(tempfile.gettempdir(), "resobuild_heightfield")
    os.makedirs(preview_dir, exist_ok=True)


def write_png(path, rgb):
    """Minimal RGB8 PNG writer (stdlib only). Row 0 of ``rgb`` is the south edge, so it is flipped."""
    rgb = np.ascontiguousarray(np.flipud(np.clip(rgb, 0, 255)).astype(np.uint8))
    h, w = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def hillshade(field, flow_area=None):
    h = field.h.astype(np.float64)
    gy, gx = np.gradient(h, field.cell)
    n = np.dstack([-gx, -gy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    light = np.array([-0.5, 0.5, 0.7])
    s = np.clip(n @ (light / np.linalg.norm(light)), 0, 1)[..., None]
    t = ((h - h.min()) / (np.ptp(h) + 1e-9))[..., None]
    base = np.concatenate([0.35 + 0.5 * t, 0.5 + 0.35 * t, 0.3 + 0.5 * t], axis=2)
    if flow_area is not None:
        w = np.clip((np.log10(flow_area + 1e-6) - 1.5) / 2.0, 0, 1)[..., None]
        base = base * (1 - w) + np.array([0.2, 0.4, 0.9]) * w
    return base * (0.25 + 0.85 * s) * 255


def preview(name, field, flow_area=None):
    if preview_dir:
        path = os.path.join(preview_dir, name + ".png")
        write_png(path, hillshade(field, flow_area))
        print("       preview", path)


# --------------------------------------------------------------------------------------------------- helpers


def max_edge_slope_deg(h, cell):
    """Steepest slope between any two 8-neighbours, in degrees."""
    s = max(np.abs(np.diff(h, axis=1)).max(), np.abs(np.diff(h, axis=0)).max()) / cell
    d = max(np.abs(h[1:, 1:] - h[:-1, :-1]).max(), np.abs(h[1:, :-1] - h[:-1, 1:]).max()) / (cell * math.sqrt(2))
    return math.degrees(math.atan(max(s, d)))


def raw_stack(f, seed=7):
    return hf.default_stack(f, seed=seed, erosion=False)


def eroded_stack(f, seed=7):
    return hf.default_stack(f, seed=seed, erosion=True)


# --------------------------------------------------------------------------------------------------- tests


def test_determinism():
    print("determinism per seed")
    f = hf.Field(origin=(-64.0, 1000.0), size=(128.0, 128.0), cell=1.0)
    gens = {
        "fbm": lambda s: hf.fbm(f, 40, seed=s),
        "ridged": lambda s: hf.ridged(f, 40, seed=s),
        "billow": lambda s: hf.billow(f, 40, seed=s),
        "worley f1": lambda s: hf.worley(f, 16, seed=s),
        "worley f2-f1": lambda s: hf.worley(f, 16, seed=s, mode="f2-f1"),
        "warped fbm": lambda s: hf.fbm(hf.domain_warp(f, 10, 50, seed=s), 40, seed=s),
    }
    for name, g in gens.items():
        a, b, c = g(3), g(3), g(4)
        check(f"{name}: same seed identical, other seed differs",
              np.array_equal(a, b) and float(np.mean(np.abs(a - c))) > 0.02 and np.isfinite(a).all(),
              f"mean |seed3-seed4| {float(np.mean(np.abs(a - c))):.3f}, range {a.min():.2f}..{a.max():.2f}")
    e1 = eroded_stack(hf.Field((0, 0), (96, 96), 1.0), seed=11)
    e2 = eroded_stack(hf.Field((0, 0), (96, 96), 1.0), seed=11)
    check("full stack with erosion is deterministic",
          np.array_equal(e1.h, e2.h) and all(np.array_equal(e1.masks[k], e2.masks[k]) for k in e1.masks))
    far = hf.fbm(hf.Field((50000.0, -80000.0), (64, 64), 0.5), 30, seed=1)
    check("generators stay well-behaved 80 km from the origin", np.isfinite(far).all() and float(far.std()) > 0.05,
          f"std {float(far.std()):.3f}")


def test_generator_seams():
    print("generator seam continuity")
    full = raw_stack(hf.Field((0, 0), (256, 128), 1.0))
    left = raw_stack(hf.Field((0, 0), (128, 128), 1.0))
    right = raw_stack(hf.Field((128, 0), (128, 128), 1.0))
    edge = float(np.abs(left.h[:, -1] - right.h[:, 0]).max())
    match = max(float(np.abs(left.h - full.h[:, :129]).max()), float(np.abs(right.h - full.h[:, 128:]).max()))
    check("adjacent tiles share their edge exactly", edge < 1e-4, f"max edge diff {edge:.2e} m")
    check("tiles equal the matching crop of one big field", match < 1e-4, f"max diff {match:.2e} m")
    bounds = (0, 0, 256, 256)
    untiled = raw_stack(hf.Field((0, 0), (256, 256), 1.0))
    tiled = hf.run_tiled(raw_stack, bounds, tile_size=96, apron=16, cell=1.0)
    d = float(np.abs(tiled.h - untiled.h).max())
    check("run_tiled of generators matches untiled (uneven 96 m tiles)", d < 1e-4, f"max diff {d:.2e} m")


def seam_jump_ratio(h, seams, axis):
    """Mean |second difference| across seam lines over the median of all lines (1 = like anywhere else)."""
    d2 = np.abs(np.diff(h.astype(np.float64), n=2, axis=axis))
    per_line = d2.mean(axis=1 - axis)  # one value per line between line k and k+2 (centred on k+1)
    at_seams = np.mean([per_line[k - 1] for k in seams])
    return at_seams / np.median(per_line)


def test_tiled_erosion():
    print("tiled vs untiled erosion")
    bounds, cell = (0, 0, 256, 256), 1.0
    raw = raw_stack(hf.Field((0, 0), (256, 256), cell))
    untiled, t_un = timed("untiled stack 257^2 (cell 1 m)", eroded_stack, hf.Field((0, 0), (256, 256), cell))
    tiled, t_ti = timed("tiled stack 2x2 tiles of 128 m + 64 m apron", hf.run_tiled, eroded_stack, bounds,
                        tile_size=128, apron=64, cell=cell)
    change = float(np.abs(untiled.h - raw.h).max())
    relief = float(np.ptp(untiled.h))
    d = np.abs(tiled.h - untiled.h)
    rms = float(np.sqrt(np.mean(d ** 2)))
    print(f"       erosion moved up to {change:.2f} m; relief {relief:.1f} m; "
          f"tiled-untiled max {d.max():.3f} m, rms {rms:.4f} m; {t_un:.2f} s vs {t_ti:.2f} s")
    check("tiled vs untiled rms difference < 2% of the erosion depth", rms < 0.02 * change, f"rms {rms:.4f} m")
    check("tiled vs untiled max difference < 20% of the erosion depth", d.max() < 0.2 * change,
          f"max {d.max():.3f} m")
    seam = 128
    rx = seam_jump_ratio(tiled.h, [seam], axis=1)
    ry = seam_jump_ratio(tiled.h, [seam], axis=0)
    check("no visible seam after erosion (curvature at the seam like elsewhere)", max(rx, ry) < 1.5,
          f"seam/median curvature x {rx:.2f}, y {ry:.2f}")
    for k in ("flow", "wear", "deposit", "scree"):
        check(f"tiled run stitches mask '{k}'", k in tiled.masks and tiled.masks[k].shape == tiled.h.shape)
    preview("tiled_eroded", tiled, tiled.masks.get("flow"))
    preview("untiled_eroded", untiled, untiled.masks.get("flow"))


def test_erosion_effects():
    print("erosion effects")
    f = raw_stack(hf.Field((0, 0), (256, 256), 1.0), seed=3)
    before = f.copy()
    flow_before = hf.flow(before)
    hf.hydraulic_erosion(f, iterations=40)
    hf.thermal_erosion(f, talus_deg=38, iterations=10)
    flow_after = hf.flow(f)
    wear, dep = f.masks["wear"], f.masks["deposit"]
    check("erosion lowers the highest peak", f.h.max() < before.h.max(),
          f"{before.h.max():.3f} -> {f.h.max():.3f} m")
    check("erosion raises the flow-mask maximum", flow_after.max() > flow_before.max(),
          f"{flow_before.max():.0f} -> {flow_after.max():.0f} m^2")
    top = f.masks["flow"] > np.percentile(f.masks["flow"], 99)
    ratio = float(wear[top].mean() / max(wear.mean(), 1e-9))
    check("wear concentrates in high-flow cells (channels)", ratio > 3, f"{ratio:.1f}x the mean")
    cb = float(hf.curvature(before)[top].mean())
    ca = float(hf.curvature(f)[top].mean())
    check("high-flow cells become concave channels", ca > cb and ca > 0, f"curvature {cb:.4f} -> {ca:.4f} 1/m")
    flat = hf.slope(f) < 8
    check("sediment settles more on gentle ground than steep", dep[flat].mean() > dep[~flat].mean(),
          f"{dep[flat].mean():.3f} vs {dep[~flat].mean():.3f} m")
    w = hf.wetness(f)
    check("wetness mask is 0..1 and wetter along channels", 0 <= w.min() and w.max() <= 1
          and w[top].mean() > w.mean() + 0.1, f"{w[top].mean():.2f} vs {w.mean():.2f}")
    check("erosion masks are finite", all(np.isfinite(m).all() for m in f.masks.values()))
    preview("erosion_before", before, flow_before)
    preview("erosion_after", f, flow_after)


def test_thermal():
    print("thermal erosion")
    f = hf.Field((0, 0), (64, 64), 1.0)
    X, Y = f.xy
    cone = 50.0 - 1.6 * np.hypot(X - 32, Y - 32)  # ~58 degree flanks
    cliff = np.where(X > 48, 12.0, 0.0)  # vertical step
    f.h = np.maximum(cone, cliff).astype(np.float32)
    s0 = max_edge_slope_deg(f.h, f.cell)
    mass0 = float(f.h.astype(np.float64).sum())
    _, dt = timed("65^2 thermal erosion x2000 (cone + cliff)", hf.thermal_erosion, f, talus_deg=35,
                  iterations=2000, strength=1.0)
    s1 = max_edge_slope_deg(f.h, f.cell)
    mass1 = float(f.h.astype(np.float64).sum())
    check("thermal erosion caps slope near the talus angle", s0 > 80 and s1 < 35 + 1.0, f"{s0:.1f} -> {s1:.1f} deg")
    check("thermal erosion conserves material", abs(mass1 - mass0) / mass0 < 1e-4, f"{mass0:.1f} -> {mass1:.1f}")
    check("scree mask marks the talus piles", f.masks["scree"].max() > 1.0, f"max {f.masks['scree'].max():.2f} m")
    preview("thermal", f)


def test_operators_and_masks():
    print("operators and masks")
    f = hf.Field((0, 0), (64, 64), 0.5)
    X, Y = f.xy
    plane = hf.Field((0, 0), (16, 16), 1.0, h=(np.meshgrid(np.arange(17.0), np.arange(17.0))[0]))
    s = hf.slope(plane)
    check("slope of a 45 degree plane", abs(float(s.mean()) - 45) < 0.01, f"{float(s.mean()):.3f}")
    bowl = hf.Field((0, 0), (16, 16), 1.0, h=0.1 * ((plane.xy[0] - 8) ** 2 + (plane.xy[1] - 8) ** 2))
    check("curvature is positive in a bowl", float(hf.curvature(bowl)[2:-2, 2:-2].min()) > 0)
    img = np.arange(12, dtype=np.float32).reshape(3, 4)
    s = hf.from_array((np.array([0.0, 30.0, 15.0]), np.array([0.0, 20.0, 5.0])), img, (0, 0), (30, 20))
    check("from_array hits sample points and interpolates", np.allclose(s, [0.0, 11.0, 3.5]), str(s))
    pts = [(8.0, 32.0, 3.0), (56.0, 32.0, 3.0)]
    d = hf.distance_to_polyline(f, pts)
    check("distance_to_polyline", abs(float(d[f.y.searchsorted(40.0), 64]) - 8.0) < 1e-6
          and float(d[64, 0]) == 8.0)
    f.h = (hf.fbm(f, 20, seed=2) * 6 + 6).astype(np.float32)
    road = f.copy()
    hf.carve_path(road, pts, width=6, falloff=4, mode="flatten")
    on = np.abs(d) <= 2.9
    check("carve_path flattens the bed to the path height", float(np.abs(road.h[on] - 3.0).max()) < 1e-3)
    off = d > 7.01  # half width 3 + falloff 4
    check("carve_path leaves terrain beyond the bank alone", np.array_equal(road.h[off], f.h[off]))
    river = f.copy()
    hf.carve_path(river, pts, width=4, falloff=6, depth=1.0, mode="carve")
    check("carve mode only lowers",
          float((river.h - f.h).max()) <= 1e-6 and float(river.h[d <= 1.9].max()) <= 2.0 + 1e-3)
    ridge = f.copy()
    hf.raise_ridge(ridge, pts, width=4, falloff=6, height=5.0)
    check("raise_ridge raises the crest by its height", abs(float((ridge.h - f.h).max()) - 5.0) < 1e-3
          and "ridge" in ridge.masks)
    a = np.array([0.0, 1.0, 2.0], np.float32)
    check("blend modes", np.allclose(hf.blend(a, 1, "add"), [1, 2, 3]) and np.allclose(hf.blend(a, 1, "max"), [1, 1, 2])
          and np.allclose(hf.blend(a, 1, "lerp", mask=np.array([0, 0.5, 1])), [0, 1, 1])
          and np.allclose(hf.blend(a, 2, "multiply", opacity=0.5), [0, 1.5, 3]))
    check("remap and clamp", np.allclose(hf.remap(a, [(0, 0), (2, 10)]), [0, 5, 10])
          and np.allclose(hf.clamp(a, 0.5, 1.5), [0.5, 1, 1.5]))
    t = hf.terrace(np.linspace(0, 10, 101, dtype=np.float32), step=2.0, sharpness=6)
    check("terrace makes flat benches", np.mean(np.abs(np.diff(t)) < 0.01) > 0.4 and abs(float(t[-1]) - 10) < 1e-4)
    sm = hf.smooth(np.where(X > 32, 1.0, 0.0), 4, f.cell)
    check("smooth blurs a step and keeps the mean", 0 < sm[64, 60] < 1 and abs(sm.mean() - (X > 32).mean()) < 0.02)
    g = hf.radial_gradient(f, (32, 32), 20)
    lg = hf.linear_gradient(f, (0, 0), (64, 0))
    check("gradients", g.max() == 1 and g.min() == 0 and abs(float(lg[0, 64]) - 0.5) < 1e-6)
    n = hf.mask_noise(f, 16, seed=1)
    b = hf.band(f.h, 4, 8)
    check("mask_noise and band are 0..1", 0 <= n.min() and n.max() <= 1 and 0 <= b.min() and b.max() <= 1)
    m = hf.mask_height(plane, 4, 8, 1)  # plane heights are 0..16 along x
    check("mask_height", float(m[:, 4:9].min()) == 1.0 and float(m[:, :4].max()) < 1 and float(m[:, :3].max()) == 0
          and float(m[:, 10:].max()) == 0)


def test_budget():
    print("time budget: default stack at 512^2")
    f = hf.Field((0, 0), (255.5, 255.5), 0.5)
    _, tg = timed("512^2 generators (fbm + warp + ridged blend)", hf.default_stack, f, 0, erosion=False)
    _, th = timed("512^2 hydraulic erosion x40", hf.hydraulic_erosion, f, iterations=40)
    _, tt = timed("512^2 thermal erosion x10", hf.thermal_erosion, f, talus_deg=38, iterations=10)
    total = tg + th + tt
    timings.append(("512^2 default stack total", total))
    check("default stack at 512^2 runs in under 5 s", total < 5.0, f"{total:.2f} s ({f.shape[1]}x{f.shape[0]})")
    preview("default_stack_512", f, f.masks["flow"])


if __name__ == "__main__":
    t0 = time.perf_counter()
    for test in (test_determinism, test_generator_seams, test_operators_and_masks, test_thermal,
                 test_erosion_effects, test_tiled_erosion, test_budget):
        try:
            test()
        except Exception as exc:  # report and keep going, so one crash doesn't hide other results
            import traceback
            traceback.print_exc()
            check(f"{test.__name__} raised {type(exc).__name__}", False, str(exc))
    print("timings")
    for label, dt in timings:
        print(f"  {dt:7.2f} s  {label}")
    print(f"  {time.perf_counter() - t0:7.2f} s  whole test run")
    print("RESULT " + ("PASS" if not failures else f"FAIL ({len(failures)}: {'; '.join(failures)})"))
    sys.stdout.flush()
    sys.exit(0 if not failures else 1)
