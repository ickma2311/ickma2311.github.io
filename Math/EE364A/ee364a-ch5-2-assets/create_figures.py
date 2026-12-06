#!/usr/bin/env python3
"""
Generate 3 publication-grade 1600x900 explanatory figures (PNG + SVG)
and manifest.json for Stanford EE 364A Chapter 5.2: The Lagrange Dual Problem.

Follows ~/.gemini/config/skills/scientific-visualization/SKILL.md and AGENTS.md:
- Warm scientific textbook palette (#FAF6EE cream, #1F2A2E dark ink,
  #356482 slate blue, #B5493A rust red, #4B6B46 sage green,
  #7A560E dark ochre text / #A87919 ochre accents).
- Pure vector SVG with explicit <polygon> arrowheads for Figure 1 (lead cover),
  rendered cleanly via headless Chrome to 1600x900 PNG.
- Exact mathematical computations with explicit solver/KKT/duality assertions
  for Figures 2 and 3.
"""

from __future__ import annotations

import json
import math
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image
from scipy.optimize import brentq, minimize

# Paths
ASSET_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASSET_DIR.parents[2]
OUT_DIR = REPO_ROOT / "output" / "ee364a-ch5-2"
FEED_DIR = OUT_DIR / "feed_360"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Warm scientific textbook palette (WCAG 2.2 audited against #FAF6EE)
BG = "#FAF6EE"
CARD_BG = "#F3ECE0"
INK = "#1F2A2E"
MUTED = "#4F4A44"
BORDER = "#C8BFB0"
BLUE = "#356482"
BLUE_LIGHT = "#DCE7EE"
RED = "#B5493A"
RED_DARK = "#8E2E22"
RED_LIGHT = "#F2DDD9"
GREEN = "#4B6B46"
GREEN_DARK = "#365132"
GREEN_LIGHT = "#DFE9DD"
OCHRE = "#A87919"
OCHRE_TEXT = "#7A560E"
OCHRE_LIGHT = "#F5EAD2"


def set_mpl_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": INK,
        "axes.linewidth": 1.1,
        "axes.labelcolor": INK,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "text.color": INK,
        "font.family": "DejaVu Sans",
        "legend.frameon": True,
        "legend.facecolor": BG,
        "legend.edgecolor": BORDER,
        "legend.fontsize": 10.5,
        "grid.color": "#DDD4C4",
        "grid.linewidth": 0.8,
        "grid.linestyle": "--",
        "svg.fonttype": "none",
    })


def render_svg_to_png(svg_path: Path, png_path: Path, width: int = 1600, height: int = 900) -> None:
    """Render an SVG file to a crisp PNG using headless Chrome."""
    html_path = svg_path.with_suffix(".render.html")
    svg_text = svg_path.read_text(encoding="utf-8")
    html_content = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin: 0; padding: 0; width: {width}px; height: {height}px; overflow: hidden; background: {BG}; }}
  svg {{ display: block; width: {width}px; height: {height}px; }}
</style>
</head>
<body>{svg_text}</body>
</html>"""
    html_path.write_text(html_content, encoding="utf-8")
    try:
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            f"--window-size={width},{height}",
            f"--screenshot={png_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        if html_path.exists():
            html_path.unlink()

    with Image.open(png_path) as im:
        assert im.size == (width, height), f"Expected {(width, height)}, got {im.size}"


def make_figure_1_svg() -> dict:
    """
    Figure 1 (Lead Cover): Pure vector SVG with explicit <polygon> arrowheads.
    Large 22-38 px typography on 1600x900 canvas so central insight survives ~360 px feed width.
    """
    svg_path = ASSET_DIR / "lagrange-duality-weak-strong-slater.svg"
    png_path = ASSET_DIR / "lagrange-duality-weak-strong-slater.png"

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" width="1600" height="900">
  <rect x="0" y="0" width="1600" height="900" fill="{BG}" />

  <!-- Header -->
  <text x="800" y="64" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="36" font-weight="700" fill="{INK}">
    The Lagrange Dual Is Always Convex—Slater&#39;s Condition Closes the Gap
  </text>
  <text x="800" y="104" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="22" fill="{MUTED}">
    Any primal yields a concave dual d* &#8804; p*; for convex primals, strict feasibility certifies d* = p*
  </text>
  <line x1="60" y1="128" x2="1540" y2="128" stroke="{BORDER}" stroke-width="1.5" />

  <!-- Stage 1: Primal Problem (Left) -->
  <rect x="60" y="210" width="380" height="470" rx="14" fill="{BLUE_LIGHT}" stroke="{BLUE}" stroke-width="3" />
  <rect x="60" y="210" width="380" height="62" rx="14" fill="{BLUE}" />
  <rect x="60" y="248" width="380" height="24" fill="{BLUE}" />
  <text x="250" y="250" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="26" font-weight="700" fill="#FFFFFF">
    1. Primal Problem (p*)
  </text>

  <text x="250" y="322" text-anchor="middle" font-family="Georgia, serif" font-size="26" font-weight="700" fill="{INK}">
    min  f&#8320;(x)
  </text>
  <text x="250" y="366" text-anchor="middle" font-family="Georgia, serif" font-size="23" fill="{INK}">
    s.t.  f&#7522;(x) &#8804; 0,  h&#8321;..&#8346;(x) = 0
  </text>
  <line x1="92" y1="398" x2="408" y2="398" stroke="{BLUE}" stroke-width="1.5" stroke-dasharray="6,5" />

  <rect x="92" y="424" width="316" height="58" rx="8" fill="{BG}" stroke="{BLUE}" stroke-width="2" />
  <text x="250" y="461" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="22" font-weight="700" fill="{BLUE}">
    Convex OR Nonconvex
  </text>

  <text x="92" y="528" font-family="Helvetica Neue, Arial, sans-serif" font-size="20" fill="{INK}">
    &#8226; Domain D = &#8745; dom f&#7522; &#8745; &#8745; dom h&#8346;
  </text>
  <text x="92" y="566" font-family="Helvetica Neue, Arial, sans-serif" font-size="20" fill="{INK}">
    &#8226; May be hard / NP-hard
  </text>
  <text x="92" y="604" font-family="Helvetica Neue, Arial, sans-serif" font-size="20" fill="{INK}">
    &#8226; Optimal value p* &#8712; [&#8722;&#8734;, +&#8734;]
  </text>
  <text x="92" y="646" font-family="Helvetica Neue, Arial, sans-serif" font-size="19" font-style="italic" fill="{MUTED}">
    Ex: LP, QCQP, 2-way partitioning
  </text>

  <!-- Arrow 1 -> 2 (Explicit polygon arrowhead) -->
  <line x1="444" y1="445" x2="536" y2="445" stroke="{INK}" stroke-width="4" />
  <polygon points="556,445 530,432 530,458" fill="{INK}" />
  <text x="498" y="410" text-anchor="middle" font-family="Georgia, serif" font-size="20" font-weight="700" fill="{INK}">
    g(&#955;,&#957;)
  </text>
  <text x="498" y="434" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="17" fill="{MUTED}">
    = inf&#8339; L
  </text>

  <!-- Stage 2: Lagrange Dual Problem (Center) -->
  <rect x="560" y="210" width="420" height="470" rx="14" fill="{OCHRE_LIGHT}" stroke="{OCHRE_TEXT}" stroke-width="3" />
  <rect x="560" y="210" width="420" height="62" rx="14" fill="{OCHRE_TEXT}" />
  <rect x="560" y="248" width="420" height="24" fill="{OCHRE_TEXT}" />
  <text x="770" y="250" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="27" font-weight="700" fill="#FFFFFF">
    2. Lagrange Dual (d*)
  </text>

  <text x="770" y="322" text-anchor="middle" font-family="Georgia, serif" font-size="28" font-weight="700" fill="{INK}">
    max  g(&#955;, &#957;)
  </text>
  <text x="770" y="366" text-anchor="middle" font-family="Georgia, serif" font-size="24" fill="{INK}">
    s.t.  &#955; &#8829; 0   (&#955;, &#957;) &#8712; dom g
  </text>
  <line x1="592" y1="398" x2="948" y2="398" stroke="{OCHRE_TEXT}" stroke-width="1.5" stroke-dasharray="6,5" />

  <rect x="586" y="420" width="368" height="62" rx="8" fill="{BG}" stroke="{OCHRE_TEXT}" stroke-width="2.2" />
  <text x="770" y="460" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="26" font-weight="700" fill="{OCHRE_TEXT}">
    ALWAYS Convex Problem
  </text>

  <text x="592" y="524" font-family="Helvetica Neue, Arial, sans-serif" font-size="20" fill="{INK}">
    &#8226; g(&#955;, &#957;) is concave (inf of affine)
  </text>
  <text x="592" y="558" font-family="Helvetica Neue, Arial, sans-serif" font-size="20" fill="{INK}">
    &#8226; Weak duality ALWAYS holds:
  </text>
  <rect x="610" y="578" width="320" height="52" rx="6" fill="{BG}" stroke="{INK}" stroke-width="2" />
  <text x="770" y="613" text-anchor="middle" font-family="Georgia, serif" font-size="28" font-weight="700" fill="{INK}">
    d* &#8804; p*
  </text>
  <text x="770" y="660" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="18" font-style="italic" fill="{MUTED}">
    Holds even at &#177;&#8734; (finite gap: p* &#8722; d* &#8805; 0)
  </text>

  <!-- Split Arrows 2 -> 3A (Top) and 2 -> 3B (Bottom) -->
  <path d="M 984 370 L 1030 370 L 1030 315 L 1076 315" fill="none" stroke="{GREEN}" stroke-width="4" />
  <polygon points="1096,315 1070,302 1070,328" fill="{GREEN}" />

  <path d="M 984 520 L 1030 520 L 1030 575 L 1076 575" fill="none" stroke="{RED}" stroke-width="4" />
  <polygon points="1096,575 1070,562 1070,588" fill="{RED}" />

  <!-- Stage 3A: Strong Duality (Top Right) -->
  <rect x="1100" y="180" width="440" height="240" rx="14" fill="{GREEN_LIGHT}" stroke="{GREEN_DARK}" stroke-width="3" />
  <rect x="1100" y="180" width="440" height="56" rx="14" fill="{GREEN_DARK}" />
  <rect x="1100" y="214" width="440" height="22" fill="{GREEN_DARK}" />
  <text x="1320" y="218" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="27" font-weight="700" fill="#FFFFFF">
    Strong Duality: d* = p*
  </text>
  <text x="1124" y="274" font-family="Helvetica Neue, Arial, sans-serif" font-size="21" font-weight="700" fill="{GREEN_DARK}">
    Slater&#39;s Condition (Convex Primal):
  </text>
  <text x="1124" y="308" font-family="Georgia, serif" font-size="20" fill="{INK}">
    &#8707; x &#8712; relint D :  f&#7522;(x) &lt; 0,  Ax = b
  </text>
  <text x="1124" y="346" font-family="Helvetica Neue, Arial, sans-serif" font-size="19" fill="{INK}">
    &#8226; Affine inequalities need only f&#7522;(x) &#8804; 0
  </text>
  <text x="1124" y="378" font-family="Helvetica Neue, Arial, sans-serif" font-size="19" fill="{INK}">
    &#8226; Separate theorem: Trust-Region (&#167;B.1)
  </text>
  <text x="1124" y="408" font-family="Helvetica Neue, Arial, sans-serif" font-size="18" fill="{MUTED}">
    &#8226; Dual optimum attained if d* &gt; &#8722;&#8734;
  </text>

  <!-- Stage 3B: Positive Duality Gap (Bottom Right) -->
  <rect x="1100" y="460" width="440" height="240" rx="14" fill="{RED_LIGHT}" stroke="{RED_DARK}" stroke-width="3" />
  <rect x="1100" y="460" width="440" height="56" rx="14" fill="{RED_DARK}" />
  <rect x="1100" y="494" width="440" height="22" fill="{RED_DARK}" />
  <text x="1320" y="498" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="27" font-weight="700" fill="#FFFFFF">
    Positive Gap Possible
  </text>
  <text x="1124" y="554" font-family="Helvetica Neue, Arial, sans-serif" font-size="21" font-weight="700" fill="{RED_DARK}">
    Two Cases Permitting p* &#8722; d* &gt; 0:
  </text>
  <text x="1124" y="590" font-family="Helvetica Neue, Arial, sans-serif" font-size="19" fill="{INK}">
    1. Nonconvex primal (e.g., 2-way partitioning)
  </text>
  <text x="1124" y="626" font-family="Helvetica Neue, Arial, sans-serif" font-size="19" fill="{INK}">
    2. Convex without Slater (Ex. 5.21):
  </text>
  <text x="1146" y="660" font-family="Georgia, serif" font-size="19" fill="{INK}">
    min e&#8315;&#739; s.t. x&#178;/y &#8804; 0, y &gt; 0  &#8658;  p*=1, d*=0
  </text>
  <text x="1124" y="688" font-family="Helvetica Neue, Arial, sans-serif" font-size="18" fill="{MUTED}">
    (Vertical separating hyperplane &#956; = 0)
  </text>

  <!-- Bottom Summary Strip -->
  <rect x="60" y="742" width="1480" height="96" rx="12" fill="{CARD_BG}" stroke="{BORDER}" stroke-width="2" />
  <text x="310" y="782" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="21" font-weight="700" fill="{BLUE}">
    LP Duality (&#167;5.2.1 &amp; Ex. 5.23)
  </text>
  <text x="310" y="814" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="18" fill="{INK}">
    Strong duality unless both infeasible
  </text>

  <line x1="560" y1="760" x2="560" y2="820" stroke="{BORDER}" stroke-width="1.5" />
  <text x="805" y="782" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="21" font-weight="700" fill="{OCHRE_TEXT}">
    SDP Lower Bound (&#167;5.2.2)
  </text>
  <text x="805" y="814" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="18" fill="{INK}">
    Matches or improves spectral bound n&#955;&#8344;&#7522;&#8345;(W)
  </text>

  <line x1="1050" y1="760" x2="1050" y2="820" stroke="{BORDER}" stroke-width="1.5" />
  <text x="1295" y="782" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="21" font-weight="700" fill="{GREEN_DARK}">
    Matrix Games (&#167;5.2.5)
  </text>
  <text x="1295" y="814" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="18" fill="{INK}">
    LP duality proves minimax p&#8321;* = p&#8322;*
  </text>

  <!-- Provenance Footer -->
  <text x="800" y="878" text-anchor="middle" font-family="Helvetica Neue, Arial, sans-serif" font-size="16" fill="{MUTED}">
    Source: Boyd &amp; Vandenberghe, Convex Optimization, &#167;5.2&#8211;5.3 &amp; Ex. 5.21, 5.23 (bv_cvxbook.pdf, pp. 237&#8211;250, 294).
  </text>
</svg>'''

    svg_path.write_text(svg, encoding="utf-8")
    # Strict XML validation
    ET.parse(svg_path)
    render_svg_to_png(svg_path, png_path, 1600, 900)

    return {
        "file": png_path.name,
        "svg": svg_path.name,
        "role": "lead_cover",
        "title": "The Lagrange Dual Is Always Convex—Slater's Condition Closes the Gap",
        "source_type": "textbook_synthesis",
        "dimensions": "1600x900",
    }


def make_figure_2_geometry_and_counterexample() -> dict:
    """
    Figure 2: Two-panel Matplotlib figure (1600x900):
    Panel A: Geometric interpretation of strong duality & Slater's condition
             on constructed convex problem min (x-2)^2 + 0.5 s.t. x^2 - 1 <= 0.
    Panel B: Textbook Exercise 5.21 (bv_cvxbook.pdf p. 294) convex problem
             min e^{-x} s.t. x^2/y <= 0, y > 0 where Slater fails and p* - d* = 1.
    """
    set_mpl_style()
    png_path = ASSET_DIR / "slater-geometry-and-duality-gap-counterexample.png"
    svg_path = ASSET_DIR / "slater-geometry-and-duality-gap-counterexample.svg"

    # --- Verify Panel A exact math ---
    # Problem: min f0(x) = (x - 2)^2 + 0.5  s.t. f1(x) = x^2 - 1 <= 0
    # Feasible: x in [-1, 1], x* = 1, p* = (1 - 2)^2 + 0.5 = 1.5
    # Dual: L(x, lam) = (1 + lam) x^2 - 4x + 4.5 - lam
    # g(lam) = 4.5 - lam - 4 / (1 + lam), maximized at lam* = 1 -> g(1) = 1.5 = p*
    p_star_a = 1.5
    lam_star_a = 1.0
    g_star_a = 4.5 - lam_star_a - 4.0 / (1.0 + lam_star_a)
    assert abs(g_star_a - p_star_a) < 1e-12

    lam_sub = 0.25
    g_sub = 4.5 - lam_sub - 4.0 / (1.0 + lam_sub)  # 1.05
    assert abs(g_sub - 1.05) < 1e-12

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=100, layout="constrained")
    fig.get_layout_engine().set(rect=(0.015, 0.06, 0.985, 0.87), wspace=0.07)

    fig.suptitle(
        "Geometry of Strong Duality: Nonvertical Hyperplanes vs. a Convex Gap Counterexample",
        fontsize=20,
        fontweight="bold",
        color=INK,
        y=0.962,
    )

    # ---- Panel A ----
    u_curve = np.linspace(-1.0, 3.6, 400)
    # Lower boundary p*(u) = (sqrt(u+1) - 2)^2 + 0.5 for u in [-1, 3], else 0.5
    p_u = np.where(u_curve <= 3.0, (np.sqrt(np.maximum(u_curve + 1.0, 0.0)) - 2.0) ** 2 + 0.5, 0.5)
    t_top = 5.4

    # Shaded epigraph set A
    ax1.fill_between(u_curve, p_u, t_top, color=BLUE_LIGHT, alpha=0.85, label=r"Epigraph set $\mathcal{A}$ (convex)")
    ax1.plot(u_curve, p_u, color=BLUE, lw=2.6, label=r"Optimal value curve $p^\star(u)$")

    # Open ray B = {(0, s) | s < p*}
    ax1.plot([0, 0], [-0.4, p_star_a], color=RED, lw=3.2, ls=":", label=r"Open ray $\mathcal{B} = \{(0, s) \mid s < p^\star\}$")
    ax1.axvline(0, color=MUTED, lw=1.0, alpha=0.5)

    # Optimal supporting hyperplane t = p* - lam* u = 1.5 - u
    u_line = np.linspace(-1.6, 2.2, 100)
    ax1.plot(
        u_line,
        p_star_a - lam_star_a * u_line,
        color=GREEN,
        lw=2.6,
        ls="-",
        label=r"Optimal hyperplane: $t + \lambda^\star u = p^\star$ ($\lambda^\star=1$)",
    )

    # Suboptimal supporting hyperplane lam = 0.25 -> t = 1.05 - 0.25 u
    u_sub = np.linspace(-1.6, 3.5, 100)
    ax1.plot(
        u_sub,
        g_sub - lam_sub * u_sub,
        color=OCHRE,
        lw=2.0,
        ls="--",
        label=r"Suboptimal hyperplane: $\lambda=0.25$, $g(0.25)=1.05$",
    )

    # Key markers (redundant shapes for grayscale)
    ax1.scatter([0], [p_star_a], s=110, color=GREEN, edgecolor=INK, linewidth=1.4, zorder=6, marker="o")
    ax1.scatter([0], [g_sub], s=95, color=OCHRE, edgecolor=INK, linewidth=1.3, zorder=6, marker="s")
    ax1.scatter([-1.0], [4.5], s=110, color=BLUE, edgecolor=INK, linewidth=1.4, zorder=6, marker="^")

    # Annotations
    ax1.annotate(
        r"$(0, p^\star) = (0, d^\star) = (0, 1.5)$" + "\nZero gap: $d^\\star = p^\\star$",
        xy=(0.0, p_star_a),
        xytext=(0.85, 2.35),
        fontsize=11,
        fontweight="bold",
        color=GREEN,
        bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=GREEN, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.6, connectionstyle="arc3,rad=-0.12"),
    )
    ax1.annotate(
        r"Strict Slater point ($x=0$):" + "\n" + r"$u = f_1(0) = -1 < 0$" + "\n" + r"Forces nonvertical line ($\mu > 0$)",
        xy=(-1.0, 4.5),
        xytext=(-0.25, 3.35),
        fontsize=10.5,
        color=BLUE,
        bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=BLUE, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6, connectionstyle="arc3,rad=0.14"),
    )
    ax1.annotate(
        r"$g(0.25) = 1.05 < p^\star$",
        xy=(0.0, g_sub),
        xytext=(0.95, 0.25),
        fontsize=10.5,
        color=OCHRE_TEXT,
        bbox=dict(boxstyle="round,pad=0.3", fc=BG, ec=OCHRE, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=OCHRE_TEXT, lw=1.4),
    )

    ax1.set_title("A. Constructed Convex Problem (Slater Holds): Strong Duality", pad=12, color=INK)
    ax1.set_xlabel(r"Constraint perturbation $u$  ($f_1(x) = x^2 - 1 \leq u$)")
    ax1.set_ylabel(r"Objective level $t$  ($f_0(x) = (x - 2)^2 + 0.5 \leq t$)")
    ax1.set_xlim(-1.7, 3.6)
    ax1.set_ylim(-0.35, 5.4)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.95)

    # ---- Panel B: Textbook Exercise 5.21 ----
    # Problem: min e^{-x} s.t. x^2/y <= 0, D = {(x, y) | y > 0}
    # For u < 0: infeasible. For u = 0: x = 0 => t >= 1, so p*(0) = 1.
    # For u > 0: any x in R feasible with y >= x^2/u => inf e^{-x} = 0 => A includes {(u, t) | u > 0, t > 0}.
    u_pos = np.linspace(0.0, 3.2, 200)
    ax2.fill_between(u_pos, 0.0, 2.4, color=BLUE_LIGHT, alpha=0.85, label=r"Epigraph $\mathcal{A}$: $\{u > 0, t > 0\} \cup \{u=0, t \geq 1\}$")
    ax2.plot([0.0, 0.0], [1.0, 2.4], color=BLUE, lw=3.2, label=r"Included boundary at $u = 0$ ($t \geq 1$)")
    ax2.plot([0.0, 3.2], [0.0, 0.0], color=GREEN, lw=2.6, ls="--", label=r"Supporting line $\lambda=0$: $t=0$ (all $\lambda\geq 0$ have intercept $0$)")
    ax2.axvline(0.0, color=RED, lw=2.4, ls="-.", label=r"Vertical separating line $u = 0$ ($\mu = 0$)")

    # Points at (0, 1) and open circle at (0, 0)
    ax2.scatter([0.0], [1.0], s=120, color=RED, edgecolor=INK, linewidth=1.5, zorder=7, marker="o")
    ax2.scatter([0.0], [0.0], s=120, color=BG, edgecolor=GREEN, linewidth=2.2, zorder=7, marker="o")

    # Duality gap double-headed arrow at u = -0.18
    ax2.annotate(
        "",
        xy=(-0.18, 1.0),
        xytext=(-0.18, 0.0),
        arrowprops=dict(arrowstyle="<->", color=RED, lw=2.4),
    )
    ax2.text(
        -0.25,
        0.5,
        "Optimal Duality Gap\n$p^\\star - d^\\star = 1 - 0 = 1$",
        ha="right",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=RED_DARK,
        bbox=dict(boxstyle="round,pad=0.35", fc=RED_LIGHT, ec=RED_DARK, lw=1.2),
    )

    ax2.annotate(
        r"Primal optimum: $p^\star(0) = 1$" + "\n(only $x = 0$ feasible)",
        xy=(0.0, 1.0),
        xytext=(0.75, 1.48),
        fontsize=11,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=RED, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.6, connectionstyle="arc3,rad=0.12"),
    )
    ax2.annotate(
        r"Dual optimum: $d^\star = 0$" + "\n" + r"($p^\star(u) = 0$ for all $u > 0$)",
        xy=(0.04, 0.02),
        xytext=(0.75, 0.42),
        fontsize=11,
        fontweight="bold",
        color=GREEN,
        bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=GREEN, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.6, connectionstyle="arc3,rad=-0.12"),
    )
    ax2.text(
        -0.85,
        1.85,
        "Infeasible region\n($u < 0$)\nSlater fails:\nno $x^2/y < 0$",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.38", fc=CARD_BG, ec=BORDER, lw=1.2),
    )

    ax2.set_title(r"B. Convex Problem Without Slater (Ex. 5.21): $p^\star - d^\star = 1$", pad=12, color=INK)
    ax2.set_xlabel(r"Constraint perturbation $u$  ($x^2/y \leq u,\ y > 0$)")
    ax2.set_ylabel(r"Objective level $t$  ($e^{-x} \leq t$)")
    ax2.set_xlim(-1.55, 3.15)
    ax2.set_ylim(-0.28, 2.38)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.95)

    fig.text(
        0.5,
        0.02,
        "Panel A: constructed convex example illustrating Boyd & Vandenberghe §5.3.1–5.3.2 (bv_cvxbook.pdf, pp. 246–250).\n"
        "Panel B: exact textbook counterexample, Exercise 5.21 (bv_cvxbook.pdf, p. 294).",
        ha="center",
        va="center",
        fontsize=10.2,
        color=MUTED,
    )

    fig.savefig(png_path, dpi=100, facecolor=BG)
    fig.savefig(svg_path, facecolor=BG)
    plt.close(fig)

    ET.parse(svg_path)
    return {
        "file": png_path.name,
        "svg": svg_path.name,
        "role": "supporting_figure",
        "title": "Geometry of Strong Duality: Nonvertical Hyperplanes vs. a Convex Gap Counterexample",
        "source_type": "constructed_and_textbook_exercise_5_21",
        "dimensions": "1600x900",
        "verified_values": {
            "panel_a_p_star": p_star_a,
            "panel_a_d_star": g_star_a,
            "panel_a_lam_star": lam_star_a,
            "panel_a_g_0_25": g_sub,
            "panel_b_p_star": 1.0,
            "panel_b_d_star": 0.0,
            "panel_b_gap": 1.0,
        },
    }


def solve_partitioning_sdp_dual(W: np.ndarray) -> tuple[float, np.ndarray, float]:
    """
    Solve the two-way partitioning Lagrange dual SDP:
        maximize  -1^T nu   subject to  W + diag(nu) >= 0
    via log-barrier Newton method, certified against the primal SDP
        minimize  tr(W X)   subject to  X >= 0, diag(X) = 1.
    Returns (d_star, nu_opt, certified_sdp_gap).
    """
    n = W.shape[0]
    W = 0.5 * (W + W.T)
    min_eig = float(np.linalg.eigvalsh(W)[0])
    # Strictly feasible starting point: W + diag(nu) >> 0
    nu = np.full(n, max(-min_eig + 2.0, 2.0), dtype=float)

    for mu in [1.0, 0.2, 0.04, 0.008, 1.6e-3, 3e-4, 5e-5, 1e-5, 1e-6, 1e-7, 1e-8]:
        for _ in range(30):
            S = W + np.diag(nu)
            S_inv = np.linalg.inv(S)
            grad = np.ones(n) - mu * np.diag(S_inv)
            H = mu * (S_inv * S_inv) + 1e-12 * np.eye(n)
            step = -np.linalg.solve(H, grad)
            # Backtracking line search to keep W + diag(nu) > 0 and decrease barrier
            alpha = 1.0
            sign0, logdet0 = np.linalg.slogdet(S)
            assert sign0 > 0
            f0 = float(np.sum(nu) - mu * logdet0)
            while alpha > 1e-12:
                nu_new = nu + alpha * step
                S_new = W + np.diag(nu_new)
                eigs = np.linalg.eigvalsh(S_new)
                if eigs[0] > 1e-12:
                    _, logdet_new = np.linalg.slogdet(S_new)
                    f_new = float(np.sum(nu_new) - mu * logdet_new)
                    if f_new <= f0 + 1e-4 * alpha * float(grad @ step):
                        nu = nu_new
                        break
                alpha *= 0.5
            if np.linalg.norm(grad) < 1e-10:
                break

    # Enforce exact dual feasibility W + diag(nu) >= 0
    S = W + np.diag(nu)
    min_eig_S = float(np.linalg.eigvalsh(S)[0])
    if min_eig_S < 0:
        nu = nu + (-min_eig_S + 1e-12)
        S = W + np.diag(nu)
    d_star = float(-np.sum(nu))

    # Construct primal SDP certificate X = mu * S^{-1} normalized to diag(X) = 1
    S_inv = np.linalg.inv(S)
    d_diag = np.sqrt(np.diag(S_inv))
    X = S_inv / np.outer(d_diag, d_diag)
    X = 0.5 * (X + X.T)
    assert np.linalg.eigvalsh(X)[0] >= -1e-10, "Primal SDP certificate not PSD"
    assert np.allclose(np.diag(X), 1.0, atol=1e-10), "Primal SDP diag != 1"
    primal_sdp_val = float(np.sum(W * X))
    sdp_gap = abs(primal_sdp_val - d_star)
    assert sdp_gap < 1e-5, f"SDP primal-dual gap too large: {sdp_gap}"
    return d_star, nu, sdp_gap


def exact_partitioning_primal(W: np.ndarray) -> float:
    """Exact brute-force optimum min x^T W x over x in {-1, +1}^n (fix x_0 = 1 by symmetry)."""
    n = W.shape[0]
    best = float("inf")
    for mask in range(1 << (n - 1)):
        x = np.ones(n, dtype=float)
        for j in range(1, n):
            if (mask >> (j - 1)) & 1:
                x[j] = -1.0
        val = float(x @ W @ x)
        if val < best:
            best = val
    return best


def make_figure_3_nonconvex_duality() -> dict:
    """
    Figure 3: Two-panel Matplotlib figure (1600x900):
    Panel A: Two-way partitioning (Boyd & Vandenberghe §5.2.2, PDF p. 240) across
             4 constructed n=8 weighted graphs comparing spectral bound n*lambda_min(W),
             certified SDP dual d*, and exact brute-force primal p*.
    Panel B: Nonconvex trust-region problem (Boyd & Vandenberghe §5.2.4, Eq. 5.32-5.33)
             for indefinite A = diag(-2.0, 1.5), b = [0.6, 0.8]^T proving d* = p*.
    """
    set_mpl_style()
    png_path = ASSET_DIR / "nonconvex-partitioning-and-trust-region-duality.png"
    svg_path = ASSET_DIR / "nonconvex-partitioning-and-trust-region-duality.svg"

    # ---- Panel A Data: 4 constructed n=8 symmetric matrices W (W_ii = 0) ----
    rng = np.random.default_rng(364)

    # 1. Weighted 8-cycle with one heavy odd chord (frustrated)
    W_cycle = np.zeros((8, 8))
    for i in range(8):
        j = (i + 1) % 8
        W_cycle[i, j] = W_cycle[j, i] = 1.0 + 0.25 * (i % 3)
    W_cycle[0, 3] = W_cycle[3, 0] = 2.0
    W_cycle[2, 5] = W_cycle[5, 2] = 1.5

    # 2. Asymmetric hub-and-ring (spectral bound loose, SDP tight!)
    W_hub = np.zeros((8, 8))
    for i in range(1, 8):
        W_hub[0, i] = W_hub[i, 0] = 2.2
    for i in range(1, 8):
        j = 1 + (i % 7)
        W_hub[i, j] = W_hub[j, i] = 0.8
    W_hub[1, 4] = W_hub[4, 1] = 1.2

    # 3. Signed frustrated 2-cluster graph
    W_signed = np.zeros((8, 8))
    for i in range(8):
        for j in range(i + 1, 8):
            if (i < 4 and j < 4) or (i >= 4 and j >= 4):
                W_signed[i, j] = W_signed[j, i] = -0.9
            else:
                W_signed[i, j] = W_signed[j, i] = 1.1 if (i + j) % 2 == 0 else -0.4
    W_signed[0, 5] = W_signed[5, 0] = 2.8

    # 4. Random dense weighted graph
    R = rng.uniform(-1.0, 2.0, size=(8, 8))
    W_rand = 0.5 * (R + R.T)
    np.fill_diagonal(W_rand, 0.0)

    graphs = [
        ("Asymmetric\nHub + Ring", W_hub),
        ("Chorded\n8-Cycle", W_cycle),
        ("Signed\n2-Cluster", W_signed),
        ("Random\nWeighted", W_rand),
    ]

    panel_a_records = []
    for name, W in graphs:
        n = W.shape[0]
        spec_bound = float(n * np.linalg.eigvalsh(W)[0])
        d_star, _, sdp_gap = solve_partitioning_sdp_dual(W)
        p_star = exact_partitioning_primal(W)
        assert spec_bound <= d_star + 1e-6, f"Spectral bound > d*: {spec_bound} vs {d_star}"
        assert d_star <= p_star + 1e-6, f"d* > p*: {d_star} vs {p_star}"
        panel_a_records.append({
            "name": name.replace("\n", " "),
            "label": name,
            "spectral": round(spec_bound, 4),
            "sdp_dual": round(d_star, 4),
            "primal": round(p_star, 4),
            "sdp_gap_cert": float(sdp_gap),
            "duality_gap": round(p_star - d_star, 4),
            "spectral_gap": round(p_star - spec_bound, 4),
        })

    # ---- Panel B Data: Nonconvex Trust-Region Problem (Eq. 5.32-5.33) ----
    # min x^T A x + 2 b^T x  s.t.  x^T x <= 1
    # A = diag(-2.0, 1.5), b = [0.6, 0.8]
    a_eigs = np.array([-2.0, 1.5])
    b_vec = np.array([0.6, 0.8])
    lam_min_A = float(np.min(a_eigs))
    lam_asymp = -lam_min_A  # 2.0

    def g_tr(lam: float) -> float:
        return float(-np.sum((b_vec ** 2) / (a_eigs + lam)) - lam)

    def g_tr_prime(lam: float) -> float:
        return float(np.sum((b_vec ** 2) / ((a_eigs + lam) ** 2)) - 1.0)

    lam_star_tr = float(brentq(g_tr_prime, lam_asymp + 1e-6, 100.0, xtol=1e-13))
    d_star_tr = g_tr(lam_star_tr)
    x_star_tr = -b_vec / (a_eigs + lam_star_tr)
    assert abs(float(np.dot(x_star_tr, x_star_tr)) - 1.0) < 1e-11
    p_star_from_x = float(x_star_tr @ (a_eigs * x_star_tr) + 2.0 * (b_vec @ x_star_tr))

    # Independent global primal check over polar boundary + interior
    thetas = np.linspace(0, 2 * np.pi, 4000)
    xs_b = np.column_stack([np.cos(thetas), np.sin(thetas)])
    vals_b = np.sum((xs_b ** 2) * a_eigs, axis=1) + 2.0 * (xs_b @ b_vec)
    theta0 = thetas[int(np.argmin(vals_b))]
    res_p = minimize(
        lambda th: float(a_eigs[0] * math.cos(th[0]) ** 2 + a_eigs[1] * math.sin(th[0]) ** 2 + 2.0 * (b_vec[0] * math.cos(th[0]) + b_vec[1] * math.sin(th[0]))),
        x0=[theta0],
        method="BFGS",
    )
    assert res_p.success
    p_star_tr = float(res_p.fun)
    assert abs(p_star_tr - p_star_from_x) < 1e-10
    assert abs(p_star_tr - d_star_tr) < 1e-10

    # ---- Plot ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=100, layout="constrained")
    fig.get_layout_engine().set(rect=(0.015, 0.06, 0.985, 0.87), wspace=0.07)

    fig.suptitle(
        "Beyond Convexity: Tight SDP Bounds for Partitioning vs. Exact Nonconvex Trust-Region Duality",
        fontsize=19.5,
        fontweight="bold",
        color=INK,
        y=0.962,
    )

    # Panel A: Horizontal dot-and-interval plot (clean for negative objectives!)
    y_pos = np.arange(len(panel_a_records))[::-1]
    for idx, rec in enumerate(panel_a_records):
        y = y_pos[idx]
        # Interval from spectral bound to primal
        ax1.plot([rec["spectral"], rec["sdp_dual"]], [y, y], color=OCHRE, lw=3.0, alpha=0.85, zorder=2)
        ax1.plot([rec["sdp_dual"], rec["primal"]], [y, y], color=GREEN, lw=4.0, alpha=0.9, zorder=3)

        ax1.scatter(
            [rec["spectral"]], [y], s=115, color=OCHRE, edgecolor=INK, lw=1.3, marker="s", zorder=5,
            label=r"Spectral bound $n\lambda_{\min}(W)$" if idx == 0 else None,
        )
        ax1.scatter(
            [rec["sdp_dual"]], [y], s=130, color=BLUE, edgecolor=INK, lw=1.3, marker="D", zorder=6,
            label=r"SDP dual $d^\star = \max -\mathbf{1}^\top \nu$" if idx == 0 else None,
        )
        ax1.scatter(
            [rec["primal"]], [y], s=135, color=RED, edgecolor=INK, lw=1.3, marker="o", zorder=7,
            label=r"Exact primal $p^\star$ (brute force)" if idx == 0 else None,
        )

        # Direct numeric labels (offset vertically to avoid collision)
        ax1.text(rec["spectral"], y - 0.27, f"{rec['spectral']:.2f}", ha="center", va="top", fontsize=9.8, color=OCHRE_TEXT, fontweight="bold")
        ax1.text(rec["sdp_dual"], y + 0.24, f"{rec['sdp_dual']:.2f}", ha="center", va="bottom", fontsize=9.8, color=BLUE, fontweight="bold")
        ax1.text(rec["primal"] + 0.45, y, f"{rec['primal']:.2f}\n(gap {rec['duality_gap']:.2f})", ha="left", va="center", fontsize=9.8, color=RED, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r["label"] for r in panel_a_records], fontsize=11.5, fontweight="bold")
    ax1.set_xlabel(r"Objective value $x^\top W x$  (higher lower bound is tighter; $n\lambda_{\min}(W) \leq d^\star \leq p^\star$)")
    ax1.set_title(r"A. Two-Way Partitioning ($n=8$, Constructed): SDP vs. Spectral Bound", pad=12, color=INK)
    min_x = min(r["spectral"] for r in panel_a_records) - 4.0
    max_x = max(r["primal"] for r in panel_a_records) + 11.5
    ax1.set_xlim(min_x, max_x)
    ax1.set_ylim(-0.7, 3.7)
    ax1.grid(True, axis="x", alpha=0.6)
    ax1.legend(loc="lower left", framealpha=0.95)

    # Panel B: Trust-region concave dual g(lam) vs lam (finite domain lam > 2.0)
    lam_grid = np.linspace(lam_asymp + 0.04, 6.2, 600)
    g_vals = np.array([g_tr(l) for l in lam_grid])

    ax2.axvline(lam_asymp, color=RED, lw=2.2, ls="--", label=r"Asymptote $\lambda = -\lambda_{\min}(A) = 2.0$ ($g(2)=-\infty$)")
    ax2.axhline(p_star_tr, color=GREEN, lw=2.3, ls="-.", label=rf"Exact nonconvex primal $p^\star = {p_star_tr:.4f}$")
    ax2.plot(lam_grid, g_vals, color=BLUE, lw=2.8, label=r"Concave dual $g(\lambda) = -\sum \frac{(q_i^\top b)^2}{\lambda_i + \lambda} - \lambda$ ($\lambda > 2$)")
    ax2.scatter([lam_star_tr], [d_star_tr], s=140, color=GREEN, edgecolor=INK, lw=1.5, marker="o", zorder=7)

    # Shade infeasible region lam <= 2.0
    ax2.axvspan(0.85, lam_asymp, color=RED_LIGHT, alpha=0.55)
    ax2.text(
        1.42,
        -5.6,
        "Outside dom $g$\n" + r"($\lambda \leq 2$)" + "\n" + r"$g(\lambda) = -\infty$",
        ha="center",
        va="center",
        fontsize=10.5,
        color=RED_DARK,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=RED_DARK, lw=1.1),
    )

    ax2.annotate(
        rf"Dual optimum: $\lambda^\star = {lam_star_tr:.4f}$"
        + "\n"
        + rf"$d^\star = {d_star_tr:.4f} = p^\star$ (gap $= 0.0000$)"
        + "\n"
        + rf"$x^\star = [{x_star_tr[0]:.3f},\ {x_star_tr[1]:.3f}]^\top,\ \|x^\star\|_2 = 1$",
        xy=(lam_star_tr, d_star_tr),
        xytext=(3.75, -3.95),
        fontsize=10.8,
        fontweight="bold",
        color=GREEN_DARK,
        bbox=dict(boxstyle="round,pad=0.38", fc=BG, ec=GREEN_DARK, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=GREEN_DARK, lw=1.7, connectionstyle="arc3,rad=-0.10"),
    )

    ax2.set_title(r"B. Nonconvex Trust-Region (Indefinite $A$): $d^\star = p^\star$", pad=12, color=INK)
    ax2.set_xlabel(r"Dual multiplier $\lambda$  (finite domain $\lambda > -\lambda_{\min}(A) = 2.0$)")
    ax2.set_ylabel(r"Dual objective $g(\lambda)$")
    ax2.set_xlim(0.85, 6.2)
    ax2.set_ylim(-7.8, -2.5)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="lower right", framealpha=0.95)

    fig.text(
        0.5,
        0.02,
        "Constructed numerical illustrations of Boyd & Vandenberghe §5.2.2 (two-way partitioning SDP, bv_cvxbook.pdf p. 240)\n"
        "and §5.2.4 (nonconvex trust-region problem, Eq. 5.32–5.33, p. 243). All SDP bounds certified to primal-dual gap < 1e-5.",
        ha="center",
        va="center",
        fontsize=10.2,
        color=MUTED,
    )

    fig.savefig(png_path, dpi=100, facecolor=BG)
    fig.savefig(svg_path, facecolor=BG)
    plt.close(fig)

    ET.parse(svg_path)
    return {
        "file": png_path.name,
        "svg": svg_path.name,
        "role": "supporting_figure",
        "title": "Beyond Convexity: Tight SDP Bounds for Partitioning vs. Exact Nonconvex Trust-Region Duality",
        "source_type": "constructed_numerical_verification",
        "dimensions": "1600x900",
        "verified_values": {
            "panel_a_graphs": panel_a_records,
            "panel_b_trust_region": {
                "A_diag": a_eigs.tolist(),
                "b": b_vec.tolist(),
                "lam_star": round(lam_star_tr, 6),
                "d_star": round(d_star_tr, 6),
                "p_star": round(p_star_tr, 6),
                "gap": round(abs(p_star_tr - d_star_tr), 12),
                "x_star": [round(float(v), 6) for v in x_star_tr],
            },
        },
    }


def make_feed_previews(png_files: list[Path]) -> None:
    FEED_DIR.mkdir(parents=True, exist_ok=True)
    for p in png_files:
        with Image.open(p) as im:
            w, h = im.size
            new_h = int(round(h * 360 / w))
            thumb = im.resize((360, new_h), Image.Resampling.LANCZOS)
            thumb.save(FEED_DIR / f"{p.stem}_360.png")


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    f1 = make_figure_1_svg()
    f2 = make_figure_2_geometry_and_counterexample()
    f3 = make_figure_3_nonconvex_duality()

    pngs = [ASSET_DIR / f["file"] for f in (f1, f2, f3)]
    make_feed_previews(pngs)

    manifest = {
        "slug": "ee364a-ch5-2",
        "course": "Stanford EE 364A: Convex Optimization",
        "topic": "Chapter 5.2 — The Lagrange Dual Problem",
        "palette": {
            "background": BG,
            "ink": INK,
            "muted": MUTED,
            "blue": BLUE,
            "red": RED,
            "green": GREEN,
            "ochre": OCHRE,
            "ochre_text": OCHRE_TEXT,
        },
        "figures": [f1, f2, f3],
    }
    manifest_path = ASSET_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["figures"][2]["verified_values"], indent=2))
    print("Generated 3 figures (PNG+SVG), 360px feed previews, and manifest.json.")


if __name__ == "__main__":
    main()
