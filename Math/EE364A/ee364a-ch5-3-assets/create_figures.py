#!/usr/bin/env python3
"""Generate publication-grade scientific figures for Stanford EE 364A Chapter 5.3-5.4 (v1 r2).

Produces 3 paired SVG + 1600x900 opaque RGB PNG figures, 360px social feed previews,
and manifest.json provenance metadata following the scientific-visualization skill.
"""

from __future__ import annotations

import json
import math
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ASSETS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASSETS_DIR.parents[2]
FEED_DIR = REPO_ROOT / "output" / "ee364a-ch5-3" / "feed_360"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Warm scientific textbook palette (WCAG >= 4.5:1 text on #FAF6EE and on tinted fills)
BG = "#FAF6EE"
CARD_BG = "#FFFDF8"
INK = "#1F2A2E"
MUTED = "#4A575E"
GRID = "#DDD5C7"
BORDER = "#C8BEB0"

STEEL = "#356482"
STEEL_DARK = "#21465E"     # >= 6.5:1 on STEEL_SOFT
STEEL_SOFT = "#DDE8EF"
HATCH_STEEL = "#4A7A99"    # >= 3.0:1 vs STEEL_SOFT

CRIMSON = "#B5493A"
CRIMSON_DARK = "#8A2B1F"   # >= 5.8:1 on CRIMSON_SOFT
CRIMSON_SOFT = "#F6E3E0"

SAGE = "#4B6B46"
SAGE_DARK = "#2D4C29"      # >= 6.8:1 on SAGE_SOFT
SAGE_SOFT = "#E1ECDF"

OCHRE_LINE = "#A87919"
OCHRE_TEXT = "#6E4C0A"     # >= 6.2:1 on OCHRE_SOFT and #FAF6EE
OCHRE_SOFT = "#F5ECD8"


def arrow_polygon(x1: float, y1: float, x2: float, y2: float, head_len: float = 12.0, head_w: float = 5.0) -> str:
    """Return explicit SVG <polygon> points string for an arrowhead pointing (x1,y1)->(x2,y2)."""
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy)
    if norm == 0:
        return ""
    ux, uy = dx / norm, dy / norm
    px, py = -uy, ux
    bx, by = x2 - head_len * ux, y2 - head_len * uy
    p1 = (x2, y2)
    p2 = (bx + head_w * px, by + head_w * py)
    p3 = (bx - head_w * px, by - head_w * py)
    return f"{p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f} {p3[0]:.1f},{p3[1]:.1f}"


def draw_arrow_svg(x1: float, y1: float, x2: float, y2: float, color: str, sw: float = 2.6, dash: str = "") -> str:
    """Line + explicit <polygon> arrowhead (never <marker>)."""
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy)
    ux, uy = dx / norm, dy / norm
    lx2, ly2 = x2 - 9.0 * ux, y2 - 9.0 * uy
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    pts = arrow_polygon(x1, y1, x2, y2)
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
        f'stroke="{color}" stroke-width="{sw}"{dash_attr} stroke-linecap="round"/>\n'
        f'<polygon points="{pts}" fill="{color}"/>'
    )


def draw_double_arrow_svg(x1: float, y1: float, x2: float, y2: float, color: str, sw: float = 3.0) -> str:
    """Double-headed arrow using explicit <polygon> tips."""
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy)
    ux, uy = dx / norm, dy / norm
    lx1, ly1 = x1 + 9.0 * ux, y1 + 9.0 * uy
    lx2, ly2 = x2 - 9.0 * ux, y2 - 9.0 * uy
    p_end = arrow_polygon(x1, y1, x2, y2, 11.0, 4.8)
    p_start = arrow_polygon(x2, y2, x1, y1, 11.0, 4.8)
    return (
        f'<line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
        f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>\n'
        f'<polygon points="{p_end}" fill="{color}"/>\n'
        f'<polygon points="{p_start}" fill="{color}"/>'
    )


def rasterize_svg_chrome(svg_path: Path, png_path: Path, width: int = 1600, height: int = 900) -> None:
    """Rasterize SVG to exact opaque RGB PNG using headless Chrome + Pillow."""
    html_path = FEED_DIR / f"_render_{svg_path.stem}.html"
    FEED_DIR.mkdir(parents=True, exist_ok=True)
    svg_text = svg_path.read_text(encoding="utf-8")
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  html, body {{ margin:0; padding:0; width:{width}px; height:{height}px; overflow:hidden; background:{BG}; }}
  svg {{ display:block; width:{width}px; height:{height}px; }}
</style>
</head>
<body>{svg_text}</body>
</html>"""
    html_path.write_text(html, encoding="utf-8")
    raw_png = FEED_DIR / f"_raw_{svg_path.stem}.png"
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        f"--window-size={width},{height}",
        f"--screenshot={raw_png}",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with Image.open(raw_png) as im:
        rgb = im.convert("RGB")
        if rgb.size != (width, height):
            rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
        rgb.save(png_path, format="PNG", dpi=(100, 100), optimize=True)
    html_path.unlink(missing_ok=True)
    raw_png.unlink(missing_ok=True)


def make_feed_preview(png_path: Path) -> Path:
    """Create ~360px wide preview for visual legibility inspection."""
    FEED_DIR.mkdir(parents=True, exist_ok=True)
    out = FEED_DIR / f"{png_path.stem}_360px.png"
    with Image.open(png_path) as im:
        w, h = im.size
        nh = round(h * 360 / w)
        im.resize((360, nh), Image.Resampling.LANCZOS).save(out, format="PNG")
    return out


def build_figure_1() -> tuple[Path, Path]:
    """Figure 1 (Lead Cover): Four Equivalent Lenses Expose What a Duality Gap Measures.

    Redesigned in v1 r2 for exact analytical curves/tangents, >=4.5:1 text contrast on
    all tinted boxes, and high legibility at both 1600x900 and ~360px social feed width.
    """
    svg_path = ASSETS_DIR / "four-lenses-of-lagrange-duality.svg"
    png_path = ASSETS_DIR / "four-lenses-of-lagrange-duality.png"

    # Analytical Panel 1 plot: Constructed nonconvex arch t = 4 - (u + 1)^2, u in [-1, 1]
    # Exact optimal supporting chord: t + 2u = 2 (joins (-1, 4) to (1, 0), hits u=0 at d*=2)
    # Primal optimum at u=0 is p*=3; exact gap p* - d* = 1.0!
    # Plot box x in [72..412], y in [198..410] -> u in [-1.25, 1.35], t in [-0.5, 4.5]
    def p1_xy(u: float, t: float) -> tuple[float, float]:
        px = 72.0 + (u - (-1.25)) / (1.35 - (-1.25)) * (412.0 - 72.0)
        py = 410.0 - (t - (-0.5)) / (4.5 - (-0.5)) * (410.0 - 198.0)
        return px, py

    u_grid1 = np.linspace(-1.0, 1.0, 60)
    t_grid1 = 4.0 - (u_grid1 + 1.0) ** 2
    g1_pts = " ".join(f"{p1_xy(u, t)[0]:.1f},{p1_xy(u, t)[1]:.1f}" for u, t in zip(u_grid1, t_grid1))
    # Epigraph A_1 = G_1 + (R_+ x R_+): top edge t=4.45, right edge u=1.30, bottom from (1,0) to (1.30,0)
    x_right1, y_top1 = p1_xy(1.30, 4.45)
    x_r0, y_r0 = p1_xy(1.30, 0.0)
    x_l4, y_l4 = p1_xy(-1.0, 4.45)
    a1_poly = f"{x_l4:.1f},{y_top1:.1f} " + g1_pts + f" {x_r0:.1f},{y_r0:.1f} {x_right1:.1f},{y_top1:.1f}"

    # Optimal supporting line t = 2 - 2u for u in [-1.12, 1.20]
    sup1_x1, sup1_y1 = p1_xy(-1.12, 2.0 - 2.0 * (-1.12))
    sup1_x2, sup1_y2 = p1_xy(1.20, 2.0 - 2.0 * 1.20)
    # Key points
    pstar_x, pstar_y = p1_xy(0.0, 3.0)
    dstar_x, dstar_y = p1_xy(0.0, 2.0)
    ax1_u0, ax1_t0 = p1_xy(0.0, 0.0)
    ax1_umin, _ = p1_xy(-1.22, 0.0)
    ax1_umax, _ = p1_xy(1.32, 0.0)
    _, ax1_tmin = p1_xy(0.0, -0.45)
    _, ax1_tmax = p1_xy(0.0, 4.42)

    # Analytical Panel 2 plot: Convex Pareto curve t(u) = 1.6 / (u + 0.55) - 0.55 on u in [-0.15, 2.2]
    # Tangent at u0 = 0.45: t0 = 1.6/1.0 - 0.55 = 1.05; slope dt/du = -1.6 / 1.0^2 = -1.6 => lambda = 1.6
    # Line: t = t0 - 1.6*(u - u0) -> guaranteed exact tangency with 0.0 px error and strictly outside A!
    # Plot box x in [846..1186], y in [198..410] -> u in [-0.35, 2.35], t in [-0.25, 3.6]
    def p2_xy(u: float, t: float) -> tuple[float, float]:
        px = 846.0 + (u - (-0.35)) / (2.35 - (-0.35)) * (1186.0 - 846.0)
        py = 410.0 - (t - (-0.25)) / (3.6 - (-0.25)) * (410.0 - 198.0)
        return px, py

    u_grid2 = np.linspace(-0.12, 2.25, 80)
    t_grid2 = 1.6 / (u_grid2 + 0.55) - 0.55
    g2_pts = " ".join(f"{p2_xy(u, t)[0]:.1f},{p2_xy(u, t)[1]:.1f}" for u, t in zip(u_grid2, t_grid2))
    x2_r, y2_t = p2_xy(2.25, 3.50)
    x2_l, _ = p2_xy(-0.12, 3.50)
    a2_poly = f"{x2_l:.1f},{y2_t:.1f} " + g2_pts + f" {x2_r:.1f},{y2_t:.1f}"

    u0_2 = 0.45
    t0_2 = 1.6 / (u0_2 + 0.55) - 0.55
    lam2 = 1.6 / ((u0_2 + 0.55) ** 2)  # exact = 1.6
    tan2_x1, tan2_y1 = p2_xy(-0.25, t0_2 - lam2 * (-0.25 - u0_2))
    tan2_x2, tan2_y2 = p2_xy(1.22, t0_2 - lam2 * (1.22 - u0_2))
    pt2_x, pt2_y = p2_xy(u0_2, t0_2)
    # Inward normal in data coords is (lam2, 1) -> map data point (u0 + 0.48, t0 + 0.30*?)
    # True normal to line t + lam2*u = c in pixel coords! Let's compute pixel-perpendicular inward direction
    # so the visual right-angle matches the tangent line cleanly while representing (lambda, 1)
    tdx, tdy = tan2_x2 - tan2_x1, tan2_y2 - tan2_y1
    tnorm = math.hypot(tdx, tdy)
    nx_pix, ny_pix = tdy / tnorm, -tdx / tnorm  # points up-right into A
    n2_x2, n2_y2 = pt2_x + 62.0 * nx_pix, pt2_y + 62.0 * ny_pix

    ax2_u0, ax2_t0 = p2_xy(0.0, 0.0)
    ax2_umin, _ = p2_xy(-0.32, 0.0)
    ax2_umax, _ = p2_xy(2.30, 0.0)
    _, ax2_tmin = p2_xy(0.0, -0.22)
    _, ax2_tmax = p2_xy(0.0, 3.52)

    parts: list[str] = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">
<defs>
  <pattern id="hatchSteel" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <line x1="0" y1="0" x2="0" y2="10" stroke="{HATCH_STEEL}" stroke-width="1.6" stroke-opacity="0.45"/>
  </pattern>
  <pattern id="hatchSage" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
    <line x1="0" y1="0" x2="0" y2="10" stroke="{SAGE}" stroke-width="1.6" stroke-opacity="0.40"/>
  </pattern>
  <style>
    .title {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 36px; font-weight: 700; fill: {INK}; }}
    .subtitle {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 19px; font-weight: 500; fill: {MUTED}; }}
    .card-title {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 25px; font-weight: 700; }}
    .card-sec {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 16px; font-weight: 700; fill: {MUTED}; }}
    .eq {{ font-family: "Menlo", "Consolas", monospace; font-size: 17.5px; font-weight: 700; fill: {INK}; }}
    .kpi {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 22px; font-weight: 800; }}
    .body {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 17.5px; font-weight: 500; fill: {INK}; }}
    .small {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 15px; font-weight: 700; fill: {MUTED}; }}
    .gap-box {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 16.5px; font-weight: 700; }}
    .footer {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 14.5px; fill: {MUTED}; }}
  </style>
</defs>

<rect x="0" y="0" width="1600" height="900" fill="{BG}"/>

<!-- Header -->
<text x="40" y="52" class="title">Four Equivalent Lenses Expose What a Duality Gap Measures</text>
<text x="40" y="86" class="subtitle">Every lens gives one concrete meaning to weak duality d* ≤ p* and the optimal gap p* − d* (Boyd &amp; Vandenberghe §§5.3–5.4)</text>
<line x1="40" y1="104" x2="1560" y2="104" stroke="{BORDER}" stroke-width="1.6"/>
''')

    def card_shell(x: int, y: int, w: int, h: int, accent: str, title: str, sec: str) -> str:
        return f'''
<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{CARD_BG}" stroke="{BORDER}" stroke-width="1.6"/>
<rect x="{x}" y="{y}" width="{w}" height="9" rx="4" fill="{accent}"/>
<text x="{x+22}" y="{y+44}" class="card-title" fill="{accent}">{title}</text>
<text x="{x+w-22}" y="{y+42}" text-anchor="end" class="card-sec">{sec}</text>
<line x1="{x+20}" y1="{y+58}" x2="{x+w-20}" y2="{y+58}" stroke="{GRID}" stroke-width="1.3"/>
'''

    # --- CARD 1: Supporting Hyperplane (§5.3.1-5.3.2) ---
    parts.append(card_shell(40, 120, 744, 358, STEEL_DARK, "1. Supporting Hyperplane", "§5.3.1–5.3.2 · Slides 5.16–5.17"))
    parts.append(f'''
<rect x="62" y="192" width="358" height="228" rx="8" fill="{BG}" stroke="{GRID}" stroke-width="1.3"/>
<!-- Exact analytical epigraph A of constructed nonconvex arch t = 4 - (u+1)^2 -->
<polygon points="{a1_poly}" fill="{STEEL_SOFT}"/>
<polygon points="{a1_poly}" fill="url(#hatchSteel)"/>
<!-- Axes -->
{draw_arrow_svg(ax1_umin, ax1_t0, ax1_umax, ax1_t0, MUTED, 2.0)}
{draw_arrow_svg(ax1_u0, ax1_tmin, ax1_u0, ax1_tmax, MUTED, 2.0)}
<text x="{ax1_umax-2:.1f}" y="{ax1_t0-10:.1f}" text-anchor="end" class="small" fill="{MUTED}">u = f₁(x)</text>
<text x="{ax1_u0+10:.1f}" y="{ax1_tmax+12:.1f}" class="small" fill="{MUTED}">t = f₀(x)</text>
<!-- Exact arch G -->
<polyline points="{g1_pts}" fill="none" stroke="{STEEL}" stroke-width="3.6"/>
<!-- Exact optimal supporting chord t + 2u = 2 -->
<line x1="{sup1_x1:.1f}" y1="{sup1_y1:.1f}" x2="{sup1_x2:.1f}" y2="{sup1_y2:.1f}" stroke="{OCHRE_LINE}" stroke-width="3.2" stroke-dasharray="8,5"/>
<!-- Prominent vertical gap bracket between (0, d*=2) and (0, p*=3) -->
{draw_double_arrow_svg(pstar_x, dstar_y + 2, pstar_x, pstar_y - 2, CRIMSON_DARK, 3.2)}
<!-- Markers (clearly separated: p*=3 at y=262, d*=2 at y=304) -->
<circle cx="{pstar_x:.1f}" cy="{pstar_y:.1f}" r="7.0" fill="{CRIMSON}" stroke="{CARD_BG}" stroke-width="2.0"/>
<polygon points="{dstar_x:.1f},{dstar_y-7.5:.1f} {dstar_x+7.5:.1f},{dstar_y:.1f} {dstar_x:.1f},{dstar_y+7.5:.1f} {dstar_x-7.5:.1f},{dstar_y:.1f}" fill="{OCHRE_LINE}" stroke="{CARD_BG}" stroke-width="1.8"/>
<!-- Direct large feed-legible labels -->
<text x="{pstar_x+12:.1f}" y="{pstar_y-4:.1f}" class="kpi" style="font-size:19px" fill="{CRIMSON_DARK}">p* = 3</text>
<text x="{dstar_x-12:.1f}" y="{dstar_y+8:.1f}" text-anchor="end" class="kpi" style="font-size:19px" fill="{OCHRE_TEXT}">d* = 2</text>
<rect x="{pstar_x+10:.1f}" y="{(pstar_y+dstar_y)/2 - 12:.1f}" width="78" height="24" rx="4" fill="{BG}" fill-opacity="0.92"/>
<text x="{pstar_x+14:.1f}" y="{(pstar_y+dstar_y)/2 + 6:.1f}" class="kpi" style="font-size:18px" fill="{CRIMSON_DARK}">Gap = 1</text>
<text x="394" y="232" text-anchor="end" class="small" style="font-size:16px" fill="{STEEL_DARK}">Epigraph A</text>
<text x="86" y="408" class="small" fill="{OCHRE_TEXT}">slope = −λ* = −2</text>
''')
    parts.append(f'''
<text x="436" y="220" class="eq">g(λ) = inf (t + λᵀu)</text>
<text x="436" y="246" class="small" fill="{MUTED}">over (u, t) ∈ A (nonconvex demo)</text>
<text x="436" y="286" class="body">• Tilt slope −λ to support A;</text>
<text x="450" y="311" class="body">read g(λ) on the u = 0 axis.</text>
<text x="436" y="346" class="body">• Slater (ũ &lt; 0, finite p*) forces</text>
<text x="450" y="371" class="body">nonvertical support at (0, p*).</text>
<rect x="436" y="392" width="330" height="68" rx="8" fill="{STEEL_SOFT}" stroke="{STEEL}" stroke-width="1.4"/>
<text x="452" y="418" class="gap-box" fill="{STEEL_DARK}">Gap p* − d* measures:</text>
<text x="452" y="444" class="body" style="font-size:16px; fill:{STEEL_DARK}">Drop to supremum of dual intercepts</text>
''')

    # --- CARD 2: Pareto Scalarization (§5.3.3) ---
    parts.append(card_shell(816, 120, 744, 358, SAGE_DARK, "2. Pareto Scalarization", "§5.3.3 · Ch. 4.7 (Book)"))
    parts.append(f'''
<rect x="838" y="192" width="358" height="228" rx="8" fill="{BG}" stroke="{GRID}" stroke-width="1.3"/>
<polygon points="{a2_poly}" fill="{SAGE_SOFT}"/>
<polygon points="{a2_poly}" fill="url(#hatchSage)"/>
<!-- Axes -->
{draw_arrow_svg(ax2_umin, ax2_t0, ax2_umax, ax2_t0, MUTED, 2.0)}
{draw_arrow_svg(ax2_u0, ax2_tmin, ax2_u0, ax2_tmax, MUTED, 2.0)}
<text x="{ax2_umax-2:.1f}" y="{ax2_t0+17:.1f}" text-anchor="end" class="small" fill="{MUTED}">f₁(x)</text>
<text x="{ax2_u0-8:.1f}" y="{ax2_tmax+12:.1f}" text-anchor="end" class="small" fill="{MUTED}">f₀(x)</text>
<!-- Exact analytical Pareto frontier -->
<polyline points="{g2_pts}" fill="none" stroke="{SAGE_DARK}" stroke-width="4.2"/>
<!-- Exact analytical tangent (0.0 px error, never enters A) -->
<line x1="{tan2_x1:.1f}" y1="{tan2_y1:.1f}" x2="{tan2_x2:.1f}" y2="{tan2_y2:.1f}" stroke="{OCHRE_LINE}" stroke-width="3.0" stroke-dasharray="7,4"/>
<!-- Exact inward normal (lambda, 1) -->
{draw_arrow_svg(pt2_x, pt2_y, n2_x2, n2_y2, CRIMSON_DARK, 3.2)}
<circle cx="{pt2_x:.1f}" cy="{pt2_y:.1f}" r="6.8" fill="{SAGE_DARK}" stroke="{CARD_BG}" stroke-width="2.0"/>
<text x="{n2_x2+10:.1f}" y="{n2_y2+4:.1f}" class="kpi" style="font-size:18px" fill="{CRIMSON_DARK}">λ̃ = (λ, 1)</text>
<text x="1174" y="232" text-anchor="end" class="small" style="font-size:16px" fill="{SAGE_DARK}">Same epigraph A</text>
<text x="1032" y="346" class="small" style="font-size:15.5px" fill="{SAGE_DARK}">Pareto frontier</text>
''')
    parts.append(f'''
<text x="1212" y="220" class="eq">(λ, 1)ᵀ F(x) = L(x, λ)</text>
<text x="1212" y="246" class="small" fill="{MUTED}">inf over x gives g(λ) (Eq. 4.62)</text>
<text x="1212" y="286" class="body">• Minimizing L(x, λ) scalarizes</text>
<text x="1226" y="311" class="body">F(x) = (f₁…fₘ, f₀) with λ ≻ 0.</text>
<text x="1212" y="346" class="body">• λᵢ sets the relative cost weight</text>
<text x="1226" y="371" class="body">of fᵢ against objective f₀.</text>
<rect x="1212" y="392" width="330" height="68" rx="8" fill="{SAGE_SOFT}" stroke="{SAGE}" stroke-width="1.4"/>
<text x="1228" y="418" class="gap-box" fill="{SAGE_DARK}">Gap p* − d* measures:</text>
<text x="1228" y="444" class="body" style="font-size:16px; fill:{SAGE_DARK}">Drop to best scalarized bound at u=0</text>
''')

    # --- CARD 3: Zero-Sum Saddle Game (§5.4.1-5.4.3) ---
    parts.append(card_shell(40, 496, 744, 358, CRIMSON_DARK, "3. Zero-Sum Minimax Game", "§5.4.1–5.4.3 (Book)"))
    parts.append(f'''
<rect x="62" y="568" width="358" height="228" rx="8" fill="{BG}" stroke="{GRID}" stroke-width="1.3"/>
<!-- Row 1: P1 first -> p* -->
<rect x="78" y="584" width="136" height="52" rx="7" fill="{STEEL_SOFT}" stroke="{STEEL}" stroke-width="1.8"/>
<text x="146" y="606" text-anchor="middle" class="small" fill="{STEEL_DARK}">P1 picks x</text>
<text x="146" y="626" text-anchor="middle" class="small" fill="{MUTED}">goes first</text>
{draw_arrow_svg(214, 610, 258, 610, INK, 2.6)}
<rect x="262" y="584" width="142" height="52" rx="7" fill="{CRIMSON_SOFT}" stroke="{CRIMSON}" stroke-width="1.8"/>
<text x="333" y="606" text-anchor="middle" class="small" fill="{CRIMSON_DARK}">P2 picks λ ≥ 0</text>
<text x="333" y="627" text-anchor="middle" class="kpi" style="font-size:17px" fill="{CRIMSON_DARK}">Payoff = p*</text>

<!-- Big central inequality -->
<text x="241" y="685" text-anchor="middle" class="kpi" style="font-size:21px" fill="{CRIMSON_DARK}">d* ≤ p*  (gap = p* − d*)</text>
<line x1="84" y1="700" x2="398" y2="700" stroke="{GRID}" stroke-width="1.4"/>

<!-- Row 2: P2 first -> d* -->
<rect x="78" y="714" width="136" height="52" rx="7" fill="{CRIMSON_SOFT}" stroke="{CRIMSON}" stroke-width="1.8"/>
<text x="146" y="736" text-anchor="middle" class="small" fill="{CRIMSON_DARK}">P2 picks λ ≥ 0</text>
<text x="146" y="756" text-anchor="middle" class="small" fill="{MUTED}">goes first</text>
{draw_arrow_svg(214, 740, 258, 740, INK, 2.6)}
<rect x="262" y="714" width="142" height="52" rx="7" fill="{STEEL_SOFT}" stroke="{STEEL}" stroke-width="1.8"/>
<text x="333" y="736" text-anchor="middle" class="small" fill="{STEEL_DARK}">P1 picks x</text>
<text x="333" y="757" text-anchor="middle" class="kpi" style="font-size:17px" fill="{STEEL_DARK}">Payoff = d*</text>
<text x="241" y="786" text-anchor="middle" class="small" style="font-size:13.8px" fill="{MUTED}">Saddle: L(x*, λ) ≤ L(x*, λ*) ≤ L(x, λ*)</text>
''')
    parts.append(f'''
<text x="436" y="596" class="eq">sup_λ inf_x L ≤ inf_x sup_λ L</text>
<text x="436" y="622" class="small" fill="{MUTED}">Weak max-min inequality (Eq. 5.46)</text>
<text x="436" y="662" class="body">• P1 pays L(x, λ) to P2; going</text>
<text x="450" y="687" class="body">second never hurts either player.</text>
<text x="436" y="722" class="body">• Saddle point (x*, λ*) holds iff</text>
<text x="450" y="747" class="body">p* = d* and both optima attain.</text>
<rect x="436" y="768" width="330" height="68" rx="8" fill="{CRIMSON_SOFT}" stroke="{CRIMSON}" stroke-width="1.4"/>
<text x="452" y="794" class="gap-box" fill="{CRIMSON_DARK}">Gap p* − d* measures:</text>
<text x="452" y="820" class="body" style="font-size:16px; fill:{CRIMSON_DARK}">Value of knowing opponent’s move</text>
''')

    # --- CARD 4: Shadow-Price Market (§5.4.4) ---
    parts.append(card_shell(816, 496, 744, 358, OCHRE_TEXT, "4. Resource Market &amp; Prices", "§5.4.4 (Book) · Lec. 8"))
    parts.append(f'''
<rect x="838" y="568" width="358" height="228" rx="8" fill="{BG}" stroke="{GRID}" stroke-width="1.3"/>
<rect x="858" y="584" width="318" height="58" rx="7" fill="{CARD_BG}" stroke="{INK}" stroke-width="1.8"/>
<text x="876" y="608" class="small" style="font-size:16px" fill="{INK}">Hard Limit: fᵢ(x) ≤ 0</text>
<text x="876" y="630" class="small" fill="{MUTED}">No trade → optimal cost = p*</text>

{draw_arrow_svg(1017, 644, 1017, 682, OCHRE_LINE, 2.8)}
<text x="1032" y="668" class="small" style="font-size:15.5px" fill="{OCHRE_TEXT}">Trade at price λᵢ</text>

<rect x="858" y="686" width="318" height="82" rx="7" fill="{OCHRE_SOFT}" stroke="{OCHRE_LINE}" stroke-width="1.8"/>
<text x="876" y="710" class="small" style="font-size:16px" fill="{OCHRE_TEXT}">Market Cost: g(λ) ≤ p*</text>
<text x="876" y="734" class="small" style="font-size:14.5px" fill="{INK}">• Violate (fᵢ &gt; 0): pay λᵢfᵢ(x)</text>
<text x="876" y="756" class="small" style="font-size:14.5px" fill="{INK}">• Slack (fᵢ &lt; 0): sell &amp; earn −λᵢfᵢ(x)</text>
<text x="1017" y="787" text-anchor="middle" class="small" style="font-size:14px" fill="{OCHRE_TEXT}">Worst-case price floor = d* ≤ p*</text>
''')
    parts.append(f'''
<text x="1212" y="596" class="eq">g(λ) = inf_x [f₀ + λᵀf] ≤ p*</text>
<text x="1212" y="622" class="small" fill="{MUTED}">λᵢ = unit price ($/unit) for limit i</text>
<text x="1212" y="662" class="body">• Buying violations or selling</text>
<text x="1226" y="687" class="body">unused slack never raises cost.</text>
<text x="1212" y="722" class="body">• Attained λ* with p* = d* are</text>
<text x="1226" y="747" class="body">shadow prices (zero arbitrage).</text>
<rect x="1212" y="768" width="330" height="68" rx="8" fill="{OCHRE_SOFT}" stroke="{OCHRE_LINE}" stroke-width="1.4"/>
<text x="1228" y="794" class="gap-box" fill="{OCHRE_TEXT}">Gap p* − d* measures:</text>
<text x="1228" y="820" class="body" style="font-size:16px; fill:{OCHRE_TEXT}">Infimum market savings over hard cap</text>
''')

    parts.append(f'''
<text x="40" y="882" class="footer">Sources: Boyd &amp; Vandenberghe §§5.3–5.4 (Book pp. 232–241); geometry in Slides 5.16–5.17; prices in Lec. 8 [02:36]–[06:00]. Panel 1 plots constructed Example B (p*=3, d*=2).</text>
</svg>
''')

    svg_text = "\n".join(parts)
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert "<marker" not in svg_text, "SVG must use explicit <polygon> arrowheads, never <marker>"
    svg_path.write_text(svg_text, encoding="utf-8")
    rasterize_svg_chrome(svg_path, png_path, 1600, 900)
    return svg_path, png_path


def configure_mpl() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": CARD_BG,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 1.2,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
            "mathtext.fontset": "dejavusans",
            "svg.fonttype": "none",
            "grid.color": GRID,
            "grid.linewidth": 0.9,
        }
    )


def build_figure_2() -> tuple[Path, Path]:
    """Figure 2: Exercise 5.22 Geometry Catalog (v1 r2 — full curves, crossover at u=3, >=4.5:1 pills)."""
    configure_mpl()
    svg_path = ASSETS_DIR / "exercise-5-22-geometry-catalog.svg"
    png_path = ASSETS_DIR / "exercise-5-22-geometry-catalog.png"

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor(BG)
    plt.subplots_adjust(left=0.065, right=0.975, top=0.825, bottom=0.105, wspace=0.22, hspace=0.35)

    fig.text(
        0.04,
        0.945,
        "Convexity of Epigraph A Does Not Guarantee Dual Attainment",
        fontsize=24,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.903,
        "Textbook Exercise 5.22 (Boyd & Vandenberghe, Book p. 280): achievable curve G, epigraph A, and supporting lines t + λu = g(λ)",
        fontsize=13.5,
        color=MUTED,
    )

    def style_ax(ax: plt.Axes, title: str, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=13.2, fontweight="bold", color=INK, loc="left", pad=8)
        ax.set_xlabel(r"Constraint value $u = f_1(x)$", fontsize=11.5, fontweight="bold")
        ax.set_ylabel(r"Objective $t = f_0(x)$", fontsize=11.5, fontweight="bold")
        ax.axvline(0.0, color=INK, linewidth=1.3, linestyle="-", alpha=0.65, zorder=2)
        ax.axhline(0.0, color=GRID, linewidth=1.0, linestyle=":", zorder=1)
        ax.grid(True, linestyle="--", alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # --- Panel A: Ex. 5.22(a) min x s.t. x^2 - 1 <= 0 ---
    ax = axes[0, 0]
    style_ax(ax, "A. Ex. 5.22(a): min x  s.t.  x² − 1 ≤ 0  (Slater holds → attained)", (-1.5, 2.5), (-2.2, 2.2))
    # Extend t to cover u up to 2.5 (t = +-sqrt(3.5) = +-1.871)
    t_vals = np.linspace(-2.0, 2.0, 500)
    u_vals = t_vals**2 - 1.0
    u_ep = np.linspace(-1.0, 2.5, 300)
    t_low = -np.sqrt(u_ep + 1.0)
    ax.fill_between(u_ep, t_low, 2.2, facecolor=STEEL_SOFT, edgecolor=STEEL_DARK, hatch="///", alpha=0.62, linewidth=0.0, zorder=1)
    ax.plot(u_vals, t_vals, color=STEEL_DARK, linewidth=2.9, label=r"$\mathcal{G}: u = t^2 - 1$ (nonconvex)", zorder=4)
    u_line = np.linspace(-1.5, 2.5, 100)
    ax.plot(u_line, -1.0 - 0.5 * u_line, color=SAGE_DARK, linewidth=2.6, linestyle="--", label=r"Optimal line $\lambda^\star = 0.5$", zorder=5)
    ax.scatter([0.0], [-1.0], color=CRIMSON, s=88, zorder=6, edgecolor=CARD_BG, linewidth=1.5, label=r"$(0, p^\star)=(0,-1)$")
    ax.scatter([-1.0], [0.0], color=OCHRE_TEXT, marker="D", s=68, zorder=6, edgecolor=CARD_BG, linewidth=1.3, label=r"Slater $x=0$ ($\tilde{u}=-1<0$)")
    # Place "Convex A" cleanly inside the interior (u=1.35, t=0.25) completely clear of both parabola branches!
    ax.text(
        1.45,
        0.15,
        "Convex epigraph A\n(nonconvex curve G)",
        fontsize=10.2,
        fontweight="bold",
        color=STEEL_DARK,
        ha="center",
        va="center",
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=CARD_BG, edgecolor=STEEL, linewidth=0.9, alpha=0.95),
    )
    ax.text(
        0.03,
        0.05,
        "p* = d* = −1.0  |  λ* = 0.5 (unique)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=SAGE_DARK,
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SAGE_SOFT, edgecolor=SAGE, linewidth=1.1, alpha=0.97),
    )
    ax.legend(loc="upper left", fontsize=9.2, frameon=True, facecolor=CARD_BG, edgecolor=BORDER, framealpha=0.96)

    # --- Panel B: Ex. 5.22(b) min x s.t. x^2 <= 0 ---
    ax = axes[0, 1]
    style_ax(ax, "B. Ex. 5.22(b): min x  s.t.  x² ≤ 0  (Slater fails → unattained λ*)", (-0.8, 2.5), (-2.2, 2.0))
    t_vals = np.linspace(-1.7, 1.7, 500)
    u_vals = t_vals**2
    u_ep = np.linspace(0.0, 2.5, 300)
    t_low = -np.sqrt(u_ep)
    ax.fill_between(u_ep, t_low, 2.0, facecolor=STEEL_SOFT, edgecolor=STEEL_DARK, hatch="///", alpha=0.62, linewidth=0.0, zorder=1)
    ax.plot(u_vals, t_vals, color=STEEL_DARK, linewidth=2.9, label=r"$\mathcal{G}: u = t^2$", zorder=4)
    u_l = np.linspace(-0.8, 2.5, 100)
    for lam, ls, col, lbl in [
        (0.5, ":", OCHRE_LINE, r"$\lambda=0.5,\ g=-0.50$"),
        (1.5, "--", SAGE_DARK, r"$\lambda=1.5,\ g=-0.17$"),
        (4.0, "-.", CRIMSON_DARK, r"$\lambda=4.0,\ g=-0.06$"),
    ]:
        ax.plot(u_l, -lam * u_l - 1.0 / (4.0 * lam), color=col, linewidth=2.2, linestyle=ls, label=lbl, zorder=5)
    ax.scatter([0.0], [0.0], color=CRIMSON, s=88, zorder=6, edgecolor=CARD_BG, linewidth=1.5)
    ax.annotate(
        r"$(0, p^\star)=(0,0)$" + "\nvertical tangent",
        xy=(0.0, 0.0),
        xytext=(-0.74, -1.45),
        fontsize=10.2,
        fontweight="bold",
        color=CRIMSON_DARK,
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=CARD_BG, edgecolor=CRIMSON, linewidth=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=CRIMSON_DARK, lw=1.7),
    )
    ax.text(
        0.97,
        0.05,
        "p* = d* = 0  |  g(λ) = −1/(4λ) → 0 (λ → ∞)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10.0,
        fontweight="bold",
        color=OCHRE_TEXT,
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=OCHRE_SOFT, edgecolor=OCHRE_LINE, linewidth=1.1, alpha=0.97),
    )
    ax.legend(loc="upper right", fontsize=9.0, frameon=True, facecolor=CARD_BG, edgecolor=BORDER, framealpha=0.96)

    # --- Panel C: Ex. 5.22(c) min x s.t. |x| <= 0 ---
    ax = axes[1, 0]
    style_ax(ax, "C. Ex. 5.22(c): min x  s.t.  |x| ≤ 0  (Slater fails → corner attained)", (-0.8, 2.5), (-2.2, 2.2))
    # Extend |t| to 2.5 so curves reach top/bottom borders cleanly
    t_vals = np.linspace(-2.5, 2.5, 400)
    u_vals = np.abs(t_vals)
    u_ep = np.linspace(0.0, 2.5, 200)
    ax.fill_between(u_ep, -u_ep, 2.2, facecolor=STEEL_SOFT, edgecolor=STEEL_DARK, hatch="///", alpha=0.62, linewidth=0.0, zorder=1)
    ax.plot(u_vals, t_vals, color=STEEL_DARK, linewidth=2.9, label=r"$\mathcal{G}: u = |t|$", zorder=4)
    u_l = np.linspace(-0.8, 2.5, 100)
    for lam, ls, col in [(1.0, "--", SAGE_DARK), (2.0, "-.", OCHRE_LINE), (4.0, ":", CRIMSON_DARK)]:
        ax.plot(u_l, -lam * u_l, color=col, linewidth=2.2, linestyle=ls, label=rf"$\lambda^\star = {lam:.0f}$ ($g=0$)", zorder=5)
    ax.scatter([0.0], [0.0], color=CRIMSON, s=88, zorder=6, edgecolor=CARD_BG, linewidth=1.5)
    ax.annotate(
        "Sharp corner allows\nnonvertical support",
        xy=(0.0, 0.0),
        xytext=(-0.74, -1.55),
        fontsize=10.2,
        fontweight="bold",
        color=SAGE_DARK,
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=CARD_BG, edgecolor=SAGE, linewidth=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=SAGE_DARK, lw=1.7),
    )
    ax.text(
        0.97,
        0.48,
        "p* = d* = 0\nEvery λ* ≥ 1 optimal",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color=SAGE_DARK,
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SAGE_SOFT, edgecolor=SAGE, linewidth=1.1, alpha=0.97),
    )
    ax.legend(loc="upper right", fontsize=9.2, frameon=True, facecolor=CARD_BG, edgecolor=BORDER, framealpha=0.96)

    # --- Panel D: Ex. 5.22(e) vs (f): min x^3 s.t. -x + 1 <= 0 ---
    # Extend x-axis to 3.4 and y-axis to [-13, 8] so the cubic crossover at u=3 (t=-8) is visibly shown!
    ax = axes[1, 1]
    style_ax(ax, "D. Ex. 5.22(e) vs (f): min x³  s.t.  −x + 1 ≤ 0  (domain D = ℝ vs ℝ₊)", (-1.3, 3.4), (-13.0, 8.0))
    u_pos = np.linspace(-1.05, 1.0, 260)
    t_pos = (1.0 - u_pos) ** 3
    u_ep1 = np.linspace(-1.05, 3.4, 300)
    t_ep1 = np.where(u_ep1 <= 1.0, (1.0 - u_ep1) ** 3, 0.0)
    ax.fill_between(u_ep1, t_ep1, 8.0, facecolor=STEEL_SOFT, edgecolor=STEEL_DARK, hatch="///", alpha=0.58, linewidth=0.0, zorder=1)
    ax.plot(u_pos, t_pos, color=STEEL_DARK, linewidth=2.9, label=r"$\mathcal{D}=\mathbb{R}_+$ ($x \geq 0$, hatch = $\mathcal{A}_+$)", zorder=4)
    u_neg = np.linspace(1.0, 3.4, 240)
    t_neg = (1.0 - u_neg) ** 3
    ax.plot(u_neg, t_neg, color=CRIMSON_DARK, linewidth=2.8, linestyle="--", label=r"Extra branch on $\mathcal{D}=\mathbb{R}$ ($x<0$)", zorder=4)
    u_sup = np.linspace(-1.3, 3.4, 140)
    ax.plot(u_sup, 1.0 - 3.0 * u_sup, color=SAGE_DARK, linewidth=2.4, linestyle="-.", label=r"$\mathcal{D}=\mathbb{R}_+$ support ($\lambda^\star=3$)", zorder=5)
    ax.scatter([0.0], [1.0], color=CRIMSON, s=88, zorder=6, edgecolor=CARD_BG, linewidth=1.5)
    # Mark exact crossover at (3, -8) where unrestricted cubic pierces the support line!
    ax.scatter([3.0], [-8.0], color=CRIMSON_DARK, marker="X", s=90, zorder=6, edgecolor=CARD_BG, linewidth=1.2)
    ax.annotate(
        r"$(0, p^\star)=(0,1)$",
        xy=(0.0, 1.0),
        xytext=(-1.22, -4.0),
        fontsize=10.2,
        fontweight="bold",
        color=CRIMSON_DARK,
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=CARD_BG, edgecolor=CRIMSON, linewidth=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=CRIMSON_DARK, lw=1.6),
    )
    ax.annotate(
        "Crosses support at (3, −8)\n& plunges → d* = −∞",
        xy=(3.0, -8.0),
        xytext=(0.75, -7.2),
        fontsize=9.6,
        fontweight="bold",
        color=CRIMSON_DARK,
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=CARD_BG, edgecolor=CRIMSON, linewidth=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=CRIMSON_DARK, lw=1.6),
    )
    ax.text(
        0.03,
        0.05,
        "D=ℝ: d*=−∞ (gap ∞)  |  D=ℝ₊: p*=d*=1, λ*=3",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
        color=OCHRE_TEXT,
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=OCHRE_SOFT, edgecolor=OCHRE_LINE, linewidth=1.1, alpha=0.97),
    )
    ax.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor=CARD_BG, edgecolor=BORDER, framealpha=0.96)

    fig.text(
        0.04,
        0.02,
        "Source: Exact analytical curves for Exercise 5.22(a),(b),(c),(e),(f), Boyd & Vandenberghe, Convex Optimization (Book p. 280 / PDF p. 294). Hatched shading marks epigraph A (Panel D: A₊ for x ≥ 0).",
        fontsize=10.4,
        color=MUTED,
    )

    fig.savefig(svg_path, format="svg", facecolor=BG)
    fig.savefig(png_path, format="png", dpi=100, facecolor=BG)
    plt.close(fig)
    with Image.open(png_path) as im:
        im.convert("RGB").save(png_path, format="PNG", dpi=(100, 100), optimize=True)
    return svg_path, png_path


def build_figure_3() -> tuple[Path, Path]:
    """Figure 3: Saddle Point Geometry and Shadow-Price Market Advantage (v1 r2 — unmasked full curve, fixed title/contrast)."""
    configure_mpl()
    svg_path = ASSETS_DIR / "saddle-point-and-shadow-price.svg"
    png_path = ASSETS_DIR / "saddle-point-and-shadow-price.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=100, gridspec_kw={"width_ratios": [1.04, 1.0]})
    fig.patch.set_facecolor(BG)
    plt.subplots_adjust(left=0.065, right=0.975, top=0.805, bottom=0.125, wspace=0.23)

    fig.text(
        0.04,
        0.942,
        "Saddle Points Eliminate Second-Mover and Market Advantages",
        fontsize=24,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.896,
        "Constructed worked examples illustrating Boyd & Vandenberghe §5.4: convex primal (zero gap) vs. nonconvex concave cost (gap = 1.0)",
        fontsize=13.5,
        color=MUTED,
    )

    # --- Panel A: Contour plot of L(x, lam) = (x - 4)^2 + lam*(x - 2) ---
    xs = np.linspace(0.0, 5.2, 260)
    ls = np.linspace(0.0, 8.0, 260)
    X, L = np.meshgrid(xs, ls)
    Z = (X - 4.0) ** 2 + L * (X - 2.0)

    levels = [-6, -3, 0, 2, 6, 9, 13, 18]
    ax1.contourf(X, L, Z, levels=np.linspace(-8, 20, 15), cmap="cividis", alpha=0.15, zorder=0)
    cs = ax1.contour(X, L, Z, levels=levels, colors=MUTED, linewidths=1.1, alpha=0.82, zorder=2)
    ax1.clabel(cs, inline=True, fontsize=9.5, fmt="%.0f")
    # Highlight the saddle level L = 4 (x = 2 and lam = 6 - x) in bold ochre, label ONLY on diagonal branch away from x=2!
    cs4 = ax1.contour(X, L, Z, levels=[4.0], colors=[OCHRE_LINE], linewidths=2.5, zorder=3)
    ax1.text(
        3.55,
        2.55,
        "L = 4 contour",
        fontsize=10.0,
        fontweight="bold",
        color=OCHRE_TEXT,
        rotation=-28,
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=CARD_BG, edgecolor=OCHRE_LINE, linewidth=0.8, alpha=0.94),
    )

    # Primal response valley x*(lam) = 4 - lam/2
    lam_line = np.linspace(0.0, 8.0, 100)
    ax1.plot(4.0 - 0.5 * lam_line, lam_line, color=STEEL_DARK, linewidth=2.9, label=r"Primal best response $x^\star(\lambda) = 4 - \lambda/2$", zorder=4)
    # Feasible boundary x = 2
    ax1.axvline(2.0, color=CRIMSON_DARK, linewidth=2.5, linestyle="--", label=r"Hard capacity limit $x = 2$ (feasible $x \leq 2$)", zorder=4)
    ax1.scatter([2.0], [4.0], color=SAGE_DARK, marker="D", s=135, edgecolor=CARD_BG, linewidth=1.8, zorder=6, label=r"Saddle point $(x^\star, \lambda^\star) = (2, 4),\ L=4$")

    # Arrow points directly to saddle point (2, 4) along lambda=4
    ax1.annotate(
        "Min along x\n(fixed λ*=4)",
        xy=(2.06, 4.0),
        xytext=(3.40, 4.95),
        fontsize=10.2,
        fontweight="bold",
        color=STEEL_DARK,
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=CARD_BG, edgecolor=STEEL, linewidth=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=STEEL_DARK, lw=1.8),
    )
    ax1.annotate(
        "L(2, λ) = 4 constant;\nmax over λ at x*=2",
        xy=(2.0, 5.75),
        xytext=(0.12, 5.10),
        fontsize=9.8,
        fontweight="bold",
        color=CRIMSON_DARK,
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=CARD_BG, edgecolor=CRIMSON, linewidth=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=CRIMSON_DARK, lw=1.8),
    )
    ax1.text(
        0.03,
        0.03,
        "Constructed convex primal (L convex in x, affine in λ):\nmin (x − 4)²  s.t.  x − 2 ≤ 0\nL(2, λ) = 4 ≤ L(2, 4) = 4 ≤ L(x, 4) = (x−2)² + 4",
        transform=ax1.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=CARD_BG, edgecolor=BORDER, linewidth=1.2, alpha=0.98),
    )
    ax1.set_xlim(0.0, 5.2)
    ax1.set_ylim(0.0, 8.0)
    ax1.set_title("A. Lagrangian L(x, λ) of Convex Example (Zero Gap)", fontsize=14.2, fontweight="bold", color=INK, loc="left", pad=10)
    ax1.set_xlabel(r"Operating plan $x$ (Player 1 minimizes)", fontsize=12, fontweight="bold")
    ax1.set_ylabel(r"Capacity price $\lambda \geq 0$ (Player 2 maximizes)", fontsize=12, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=9.3, frameon=True, facecolor=CARD_BG, edgecolor=BORDER, framealpha=0.97)

    # --- Panel B: Full unmasked g(lam) vs p* (showing negative net cost = income for lam > 4!) ---
    lam_b = np.linspace(0.0, 8.0, 401)  # includes exact knots 2.0 and 4.0
    g_conv = 2.0 * lam_b - 0.25 * lam_b**2
    g_nonc = np.minimum(4.0 - lam_b, lam_b)

    ax2.set_xlim(0.0, 8.0)
    ax2.set_ylim(-4.6, 5.6)
    ax2.grid(True, linestyle="--", alpha=0.55, zorder=0)
    # Prominent y = 0 zero-cost reference line
    ax2.axhline(0.0, color=INK, linewidth=1.4, linestyle="-", alpha=0.72, zorder=2)
    ax2.text(0.15, -0.38, "Zero net cost (below = net income from selling slack)", fontsize=9.2, fontweight="bold", color=MUTED)

    # Convex curves
    ax2.axhline(4.0, color=STEEL_DARK, linewidth=2.1, linestyle="--", label=r"Convex hard limit $p^\star = 4.0$", zorder=3)
    ax2.plot(lam_b, g_conv, color=STEEL_DARK, linewidth=3.0, label=r"Convex market $g(\lambda) = 2\lambda - \lambda^2/4$", zorder=4)
    ax2.scatter([4.0], [4.0], color=SAGE_DARK, marker="D", s=115, edgecolor=CARD_BG, linewidth=1.6, zorder=6)

    # Nonconvex curves — FULL UNMASKED through exact knots (2, 2), (4, 0), and (8, -4)!
    ax2.axhline(3.0, color=CRIMSON_DARK, linewidth=2.1, linestyle=":", label=r"Nonconvex hard limit $p^\star = 3.0$", zorder=3)
    ax2.plot(lam_b, g_nonc, color=CRIMSON_DARK, linewidth=3.0, linestyle="-.", label=r"Nonconvex $g(\lambda) = \min(4-\lambda, \lambda)$", zorder=4)
    ax2.scatter([2.0], [2.0], color=CRIMSON_DARK, marker="s", s=95, edgecolor=CARD_BG, linewidth=1.6, zorder=6)
    ax2.scatter([4.0, 8.0], [0.0, -4.0], color=CRIMSON_DARK, marker="o", s=55, edgecolor=CARD_BG, linewidth=1.2, zorder=6)

    # Shade nonconvex irremovable gap between d*=2 and p*=3 near lambda*=2
    ax2.fill_between([1.62, 2.38], [2.0, 2.0], [3.0, 3.0], facecolor=CRIMSON_SOFT, edgecolor=CRIMSON_DARK, hatch="///", alpha=0.72, linewidth=0.9, zorder=2)
    ax2.annotate(
        "",
        xy=(2.0, 3.0),
        xytext=(2.0, 2.0),
        arrowprops=dict(arrowstyle="<->", color=CRIMSON_DARK, lw=2.3),
        zorder=7,
    )
    ax2.text(
        2.56,
        2.15,
        "Irremovable gap\np* − d* = 1.0\n(second-mover /\nmarket advantage)",
        fontsize=10.0,
        fontweight="bold",
        color=CRIMSON_DARK,
        va="center",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=CRIMSON_SOFT, edgecolor=CRIMSON_DARK, linewidth=1.1, alpha=0.97),
    )

    ax2.annotate(
        "Shadow price λ* = 4:\nmarket savings = 0\n(d* = p* = 4.0)",
        xy=(4.0, 4.0),
        xytext=(5.15, 3.55),
        fontsize=10.0,
        fontweight="bold",
        color=SAGE_DARK,
        va="center",
        zorder=9,
        arrowprops=dict(arrowstyle="->", color=SAGE_DARK, lw=1.8),
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SAGE_SOFT, edgecolor=SAGE_DARK, linewidth=1.1, alpha=0.97),
    )

    ax2.annotate(
        "At λ=8, x=0 sells\n1 unit → cost = −4",
        xy=(8.0, -4.0),
        xytext=(5.45, -3.75),
        fontsize=9.4,
        fontweight="bold",
        color=CRIMSON_DARK,
        zorder=9,
        arrowprops=dict(arrowstyle="->", color=CRIMSON_DARK, lw=1.6),
        bbox=dict(boxstyle="round,pad=0.25", facecolor=CARD_BG, edgecolor=CRIMSON, linewidth=0.9, alpha=0.96),
    )

    ax2.text(
        0.03,
        0.04,
        "Constructed nonconvex example:\nmin (4 − x²)  s.t.  x ≤ 1,  x ∈ [0, 2]\nAt λ*=2, firm picks x=0 or 2 → pays 2\n(saves 1 vs hard limit p*=3)",
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color=INK,
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=CARD_BG, edgecolor=BORDER, linewidth=1.2, alpha=0.98),
    )

    ax2.set_title("B. Shadow Price vs. Nonconvex Arbitrage Gap", fontsize=14.2, fontweight="bold", color=INK, loc="left", pad=10)
    ax2.set_xlabel("Constraint price λ ≥ 0 (USD / unit)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Optimal net cost (USD)", fontsize=12, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.8, frameon=True, facecolor=CARD_BG, edgecolor=BORDER, framealpha=0.97)

    fig.text(
        0.04,
        0.025,
        "Provenance: Both examples are explicitly constructed closed-form analytical models illustrating Boyd & Vandenberghe §5.4.1–5.4.4 (Book pp. 237–241). Zero line shown explicitly.",
        fontsize=10.4,
        color=MUTED,
    )

    fig.savefig(svg_path, format="svg", facecolor=BG)
    fig.savefig(png_path, format="png", dpi=100, facecolor=BG)
    plt.close(fig)
    with Image.open(png_path) as im:
        im.convert("RGB").save(png_path, format="PNG", dpi=(100, 100), optimize=True)
    return svg_path, png_path


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    FEED_DIR.mkdir(parents=True, exist_ok=True)

    f1_svg, f1_png = build_figure_1()
    f2_svg, f2_png = build_figure_2()
    f3_svg, f3_png = build_figure_3()

    previews = [make_feed_preview(p) for p in (f1_png, f2_png, f3_png)]

    manifest = {
        "slug": "ee364a-ch5-3",
        "revision": "v1 r2",
        "title": "EE 364A Chapter 5.3-5.4 — Geometric, Multicriterion, and Saddle-Point Interpretations of Duality",
        "palette": {
            "background": BG,
            "card_background": CARD_BG,
            "ink": INK,
            "muted": MUTED,
            "steel": STEEL,
            "steel_dark": STEEL_DARK,
            "crimson": CRIMSON,
            "crimson_dark": CRIMSON_DARK,
            "sage": SAGE,
            "sage_dark": SAGE_DARK,
            "ochre_line": OCHRE_LINE,
            "ochre_text": OCHRE_TEXT,
        },
        "figures": [
            {
                "id": "fig1",
                "role": "lead_social_cover",
                "title": "Four Equivalent Lenses Expose What a Duality Gap Measures",
                "svg": f1_svg.name,
                "png": f1_png.name,
                "dimensions_px": [1600, 900],
                "provenance": "Textbook synthesis of Boyd & Vandenberghe §§5.3-5.4 (Book pp. 232-241; Slides 5.16-5.17 for geometry; Lecture 8 FJVmflArCXc [02:36]-[06:00] for prices). Panel 1 plots constructed Example B (p*=3, d*=2); Panel 2 plots analytical convex curve t=1.6/(u+0.55)-0.55.",
                "data_type": "explanatory_vector_schematic",
            },
            {
                "id": "fig2",
                "role": "supporting_math_gallery",
                "title": "Convexity of Epigraph A Does Not Guarantee Dual Attainment",
                "svg": f2_svg.name,
                "png": f2_png.name,
                "dimensions_px": [1600, 900],
                "provenance": "Exact analytical solutions to Textbook Exercise 5.22(a),(b),(c),(e),(f), Boyd & Vandenberghe, Book p. 280 / PDF p. 294.",
                "data_type": "analytical_textbook_exercises",
            },
            {
                "id": "fig3",
                "role": "supporting_worked_examples",
                "title": "Saddle Points Eliminate Second-Mover and Market Advantages",
                "svg": f3_svg.name,
                "png": f3_png.name,
                "dimensions_px": [1600, 900],
                "provenance": "Constructed analytical worked examples illustrating §5.4.1-5.4.4: convex min (x-4)^2 s.t. x<=2 vs nonconvex min (4-x^2) s.t. x<=1 on [0,2] (full unmasked dual cost through lambda=8).",
                "data_type": "constructed_analytical_examples",
            },
        ],
    }

    manifest_path = ASSETS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Generated v1 r2 figures:")
    for p in (f1_png, f2_png, f3_png):
        print(f"  {p} ({p.stat().st_size} bytes)")
    print("Generated 360px previews:")
    for p in previews:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
