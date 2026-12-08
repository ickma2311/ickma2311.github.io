#!/usr/bin/env python3
"""Generate 1600x900 SVG/PNG explanatory figures and verify math for CMU ANLP Lecture 18 (v1 r2)."""

from __future__ import annotations

from pathlib import Path
import html as html_lib
import json
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ASSETS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASSETS_DIR.parents[2]
FEED_DIR = REPO_ROOT / "output" / "anlp18" / "feed_360"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

PALETTE = {
    "background": "#FAF6EE",
    "ink": "#1F2A2E",
    "muted": "#4A453F",
    "blue": "#356482",
    "blue_soft": "#E8EFF4",
    "terracotta": "#9E382B",
    "terracotta_fill": "#B5493A",
    "terracotta_soft": "#F6EAE7",
    "sage": "#354D32",
    "sage_fill": "#4B6B46",
    "sage_soft": "#EAF0E8",
    "ochre": "#7C580F",
    "ochre_fill": "#7C580F",
    "ochre_soft": "#F7F0DE",
    "grid": "#DDD5C7",
    "card": "#F3ECE0",
}

STYLE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "svg.fonttype": "none",
    "axes.edgecolor": PALETTE["muted"],
    "axes.linewidth": 1.1,
    "text.color": PALETTE["ink"],
    "axes.labelcolor": PALETTE["ink"],
    "xtick.color": PALETTE["muted"],
    "ytick.color": PALETTE["muted"],
}


def rel_luminance(rgb: tuple[float, float, float]) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = rgb[:3]
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
    l1, l2 = rel_luminance(c1), rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def pick_text_color(bg_rgba: tuple[float, float, float, float]) -> str:
    white = (1.0, 1.0, 1.0)
    ink = (31 / 255.0, 42 / 255.0, 46 / 255.0)
    cw = contrast_ratio(bg_rgba[:3], white)
    ci = contrast_ratio(bg_rgba[:3], ink)
    return "#FFFFFF" if cw >= 4.5 and cw >= ci else PALETTE["ink"]


def compute_verified_math() -> dict:
    """Compute exact arithmetic with separate provenance for slide transcriptions, chart reads, and calculated values."""
    # 1. Slide 12 & Slide 14 static memory (decimal GB = 1e9 bytes)
    model_sizes_b = [1, 7, 70, 405]
    slide14_rows = [
        {
            "params_B": p_b,
            "fp32_or_bf16_no_fp32_grad_acc_16P_GB": 16 * p_b,
            "slide12_mixed_formula_18P_GB": 18 * p_b,
            "bf16_with_fp32_grad_acc_20P_GB": 20 * p_b,
        }
        for p_b in model_sizes_b
    ]

    # 2. Canonical 16-byte mixed-precision ZeRO per-DP-rank persistent state (N=4 check)
    # 16P = 2P (BF16 weights) + 2P (BF16 grads) + 12P (FP32 master + Adam m, v)
    zero_n4 = {
        "N": 4,
        "formula_regime": "16P = 2P (BF16 weights) + 2P (BF16 grads) + 12P (FP32 master + Adam m, v)",
        "stages": [
            {"stage": "DP (ZeRO-0)", "formula": "16P", "at_N1_P": 16.0, "at_N4_P": 16.0},
            {"stage": "ZeRO-1 (Opt)", "formula": "4P + 12P/N", "at_N1_P": 16.0, "at_N4_P": 7.0},
            {"stage": "ZeRO-2 (Opt+Grad)", "formula": "2P + 14P/N", "at_N1_P": 16.0, "at_N4_P": 5.5},
            {"stage": "ZeRO-3 (Opt+Grad+Param)", "formula": "16P/N", "at_N1_P": 16.0, "at_N4_P": 4.0},
        ],
    }

    # 3. Slide 16 activation formula (constructed 70B evaluation: L=80, h=8192, n_heads=64, bs=1)
    L, h, n_heads, bs = 80, 8192, 64, 1
    seqs = [1024, 2048, 4096, 8192, 16384]
    act_rows = []
    for seq in seqs:
        linear_bytes = L * seq * bs * h * 34
        quad_bytes = L * seq * bs * h * (5 * n_heads * seq / h)
        total_bytes = linear_bytes + quad_bytes
        act_rows.append(
            {
                "seq": seq,
                "linear_GB": round(linear_bytes / 1e9, 2),
                "quadratic_attn_GB": round(quad_bytes / 1e9, 2),
                "total_GB": round(total_bytes / 1e9, 2),
                "attn_share_pct": round(100.0 * quad_bytes / total_bytes, 1),
            }
        )

    # 4. Slide 31 batch-size decomposition + worked quiz
    batch_calc = {
        "slide31_rounded_target_seqs": 1024,
        "slide31_seq_len": 4000,
        "exact_4M_at_4000_seqs": 4_000_000 // 4000,
        "rounded_1024_at_4000_tokens": 1024 * 4000,
        "mbs": 2,
        "dp_128_grad_acc": 1024 // (2 * 128),
        "quiz_dp_512_grad_acc": 1024 // (2 * 512),
    }

    # 5. Slide 43 AllReduce medians (GB/s) across 1..64 nodes (256 MB)
    nodes_bw = [1, 2, 4, 8, 16, 32, 64]
    allreduce_medians_gbps = [436.0, 361.7, 160.1, 99.6, 84.7, 64.9, 31.9]
    drop_1_to_4_pct = round(100.0 * (1.0 - allreduce_medians_gbps[2] / allreduce_medians_gbps[0]), 1)
    drop_1_to_64_pct = round(100.0 * (1.0 - allreduce_medians_gbps[-1] / allreduce_medians_gbps[0]), 1)

    # 6. Slide 56 Best Configuration Experiment (GBS=1M, seq=4096, 1..64 8xH100 nodes)
    mfu_grid = [
        [44.32, 46.68, 45.22, None],
        [41.59, 43.77, 43.94, None],
        [38.38, 40.39, 43.31, 14.76],
        [32.47, 35.53, 39.50, 30.65],
        [29.46, 34.59, 36.33, 34.29],
        [23.20, 26.77, 32.71, 30.75],
        [5.25, 10.49, 18.69, 17.79],
    ]
    mem_grid = [
        [41.76, 56.87, 63.07, None],
        [19.45, 54.31, 58.34, None],
        [16.39, 53.33, 61.10, 65.97],
        [16.27, 36.73, 59.09, 63.07],
        [38.84, 66.20, 66.88, 61.18],
        [19.57, 38.98, 63.39, 64.21],
        [8.40, 16.42, 57.76, 53.46],
    ]
    cfg_grid = [
        ["DP4 TP1 PP2\nGAS16 MBS4 Z1", "DP4 TP1 PP2\nGAS32 MBS2 Z1", "DP2 TP1 PP4\nGAS128 MBS1 Z1", "No config\nreported"],
        ["DP8 TP1 PP2\nGAS32 MBS1 Z1", "DP8 TP1 PP2\nGAS16 MBS2 Z1", "DP4 TP4 PP1\nGAS16 MBS4 Z1", "No config\nreported"],
        ["DP16 TP1 PP2\nGAS16 MBS1 Z1", "DP16 TP1 PP2\nGAS8 MBS2 Z1", "DP16 TP1 PP2\nGAS16 MBS1 Z1", "DP1 TP8 PP4\nGAS256 MBS1 Z0"],
        ["DP32 TP1 PP2\nGAS8 MBS1 Z1", "DP32 TP1 PP2\nGAS8 MBS1 Z1", "DP32 TP1 PP2\nGAS8 MBS1 Z1", "DP1 TP4 PP16\nGAS256 MBS1 Z0"],
        ["DP64 TP2 PP1\nGAS1 MBS4 Z0", "DP32 TP4 PP1\nGAS1 MBS8 Z0", "DP16 TP8 PP1\nGAS2 MBS8 Z0", "DP1 TP4 PP32\nGAS256 MBS1 Z0"],
        ["DP64 TP4 PP1\nGAS1 MBS4 Z0", "DP64 TP4 PP1\nGAS1 MBS4 Z0", "DP32 TP8 PP1\nGAS1 MBS8 Z0", "DP4 TP4 PP16\nGAS64 MBS1 Z1"],
        ["DP128 TP2 PP2\nGAS1 MBS2 Z1", "DP128 TP4 PP1\nGAS1 MBS2 Z1", "DP128 TP4 PP1\nGAS1 MBS2 Z0", "DP32 TP16 PP1\nGAS4 MBS2 Z1"],
    ]

    # Verify 1F1B schedule causality across 12 slots (4 stages x 4 microbatches)
    # Forward F_k at stage r starts at slot s = (k - 1) + r (for k=1..4, r=0..3)
    # Wait: let's build an explicit causal 4-stage, 4-microbatch 1F1B schedule:
    # F1: (0,0),(1,1),(2,2),(3,3)
    # F2: (1,0),(2,1),(3,2),(5,3)  [stage 3 runs B1 at slot 4!]
    # B1: (4,3),(5,2),(6,1),(7,0)
    # F3: (2,0),(3,1),(4,2),(7,3)  [stage 2 runs F3 at 4, B1 at 5; stage 3 runs B1 at 4, F2 at 5, B2 at 6, F3 at 7!]
    # Wait: let's verify every cell (slot, stage) is unique AND strictly causal!
    events = {
        # (stage, slot): (label, kind)
        # Microbatch 1
        (0, 0): ("F1", "F"), (1, 1): ("F1", "F"), (2, 2): ("F1", "F"), (3, 3): ("F1", "F"),
        (3, 4): ("B1", "B"), (2, 5): ("B1", "B"), (1, 6): ("B1", "B"), (0, 7): ("B1", "B"),
        # Microbatch 2
        (0, 1): ("F2", "F"), (1, 2): ("F2", "F"), (2, 3): ("F2", "F"), (3, 5): ("F2", "F"),
        (3, 6): ("B2", "B"), (2, 7): ("B2", "B"), (1, 8): ("B2", "B"), (0, 9): ("B2", "B"),
        # Microbatch 3
        (0, 2): ("F3", "F"), (1, 3): ("F3", "F"), (2, 4): ("F3", "F"), (3, 7): ("F3", "F"),
        (3, 8): ("B3", "B"), (2, 9): ("B3", "B"), (1, 10): ("B3", "B"), (0, 11): ("B3", "B"),
        # Microbatch 4
        (0, 3): ("F4", "F"), (1, 4): ("F4", "F"), (2, 6): ("F4", "F"), (3, 9): ("F4", "F"),
        (3, 10): ("B4", "B"), (2, 11): ("B4", "B"), (1, 12): ("B4", "B"), (0, 13): ("B4", "B"),
    }
    assert len(events) == 32, "Expected 32 unique (stage, slot) cells for 4 stages x 4 microbatches"
    for k in range(1, 5):
        f_slots = [next(sl for (st, sl), (lbl, _) in events.items() if st == r and lbl == f"F{k}") for r in range(4)]
        b_slots = [next(sl for (st, sl), (lbl, _) in events.items() if st == r and lbl == f"B{k}") for r in [3, 2, 1, 0]]
        assert f_slots == sorted(f_slots) and len(set(f_slots)) == 4
        assert b_slots == sorted(b_slots) and len(set(b_slots)) == 4
        assert f_slots[-1] < b_slots[0]

    return {
        "slide_transcriptions": {
            "static_memory_slide12_14": slide14_rows,
            "allreduce_medians_slide43": {
                "nodes": nodes_bw,
                "medians_gbps": allreduce_medians_gbps,
            },
            "slide56_best_configs": {
                "nodes": [1, 2, 4, 8, 16, 32, 64],
                "models_B": ["1.34B", "3.57B", "8.86B", "80.0B"],
                "mfu_pct": mfu_grid,
                "mem_GB": mem_grid,
                "configs": cfg_grid,
            },
        },
        "chart_read_approximations": {
            "slide32_dp_scaling": "DP=8 (~40k tok/s/GPU), DP=16 (-6.3%), DP=32 (-6.0%), DP=64 (-12.0%), DP=128 (-15.0%), DP=256 (-40.6% -> ~15.5k tok/s/GPU); memory ~36.7 GB/GPU",
            "slide48_1f1b_approx": "m=PP-1: ~7.4k..8.0k (PP=2..8) vs m=32: ~15.3k (PP=2), ~13.9k (PP=4, -9.5%), ~11.6k (PP=8, -16.1%); gains ~2.1x, ~1.7x, ~1.5x",
        },
        "calculated_values": {
            "zero_canonical_16B": zero_n4,
            "activation_formula_70b_constructed": {
                "L": L,
                "h": h,
                "n_heads": n_heads,
                "bs": bs,
                "rows": act_rows,
            },
            "batch_decomposition_slide31": batch_calc,
            "allreduce_drop_1_to_4_pct": drop_1_to_4_pct,
            "allreduce_drop_1_to_64_pct": drop_1_to_64_pct,
            "constructed_1f1b_4x4_slots": 14,
            "constructed_1f1b_events": {f"{st},{sl}": lbl for (st, sl), (lbl, _) in events.items()},
        },
    }


def rasterize_svg_via_chrome(svg_text: str, stem: str) -> None:
    """Validate strict XML, save SVG, and rasterize to opaque RGB 1600x900 + 360px feed PNG."""
    ET.fromstring(svg_text)
    svg_path = ASSETS_DIR / f"{stem}.svg"
    png_path = ASSETS_DIR / f"{stem}.png"
    svg_path.write_text(svg_text, encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_png = Path(tmpdir) / "raw.png"
        html_file = Path(tmpdir) / "render.html"
        html_file.write_text(
            f'<!DOCTYPE html><html><body style="margin:0;padding:0;background:{PALETTE["background"]};">'
            f'<img src="file://{svg_path.resolve()}" style="width:1600px;height:900px;display:block;"/>'
            f"</body></html>",
            encoding="utf-8",
        )
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--window-size=1600,900",
                "--force-device-scale-factor=1",
                "--hide-scrollbars",
                f"--screenshot={raw_png}",
                f"file://{html_file}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with Image.open(raw_png) as im:
            rgb = im.convert("RGB")
            assert rgb.size == (1600, 900), f"Expected 1600x900, got {rgb.size}"
            rgb.save(png_path, format="PNG", dpi=(200, 200))
            FEED_DIR.mkdir(parents=True, exist_ok=True)
            feed = rgb.resize((360, 203), Image.Resampling.LANCZOS)
            feed.save(FEED_DIR / f"{stem}-360px.png", format="PNG")


def save_mpl_outputs(fig: plt.Figure, stem: str) -> None:
    """Save crisp SVG and opaque RGB 1600x900 PNG + 360px feed PNG from Matplotlib figure."""
    svg_path = ASSETS_DIR / f"{stem}.svg"
    png_path = ASSETS_DIR / f"{stem}.png"
    fig.savefig(svg_path, format="svg", facecolor=PALETTE["background"], edgecolor="none")
    fig.savefig(png_path, format="png", dpi=200, facecolor=PALETTE["background"], edgecolor="none")
    plt.close(fig)

    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        assert rgb.size == (1600, 900), f"Expected 1600x900, got {rgb.size}"
        rgb.save(png_path, format="PNG", dpi=(200, 200))
        FEED_DIR.mkdir(parents=True, exist_ok=True)
        feed = rgb.resize((360, 203), Image.Resampling.LANCZOS)
        feed.save(FEED_DIR / f"{stem}-360px.png", format="PNG")


def svg_helpers():
    def esc(s: str) -> str:
        return html_lib.escape(s, quote=True)

    def txt(
        x: float,
        y: float,
        s: str,
        size: int = 18,
        weight: str = "400",
        col: str = PALETTE["ink"],
        anchor: str = "start",
        family: str = FONT,
    ) -> str:
        return (
            f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{col}" text-anchor="{anchor}">{esc(s)}</text>'
        )

    def box(
        x: float,
        y: float,
        bw: float,
        bh: float,
        fill: str,
        stroke: str,
        sw: float = 2.0,
        rx: int = 12,
        dash: str = "",
    ) -> str:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return (
            f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash_attr}/>'
        )

    def arrow(x1: float, y1: float, x2: float, y2: float, col: str, sw: float = 2.8, dashed: bool = False) -> str:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return ""
        ux, uy = dx / L, dy / L
        ah, aw = 11.0, 5.5
        px, py = -uy, ux
        bx, by = x2 - ah * ux, y2 - ah * uy
        p1 = f"{x2:.1f},{y2:.1f}"
        p2 = f"{bx + aw * px:.1f},{by + aw * py:.1f}"
        p3 = f"{bx - aw * px:.1f},{by - aw * py:.1f}"
        dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
        return (
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" y2="{by:.1f}" '
            f'stroke="{col}" stroke-width="{sw}"{dash_attr}/>'
            f'<polygon points="{p1} {p2} {p3}" fill="{col}"/>'
        )

    return txt, box, arrow


def figure_1_parallelism_axes(verified: dict) -> None:
    """Figure 1 (Lead Cover): Feed-legible 4-axis overview with causal 1F1B and exact 16P ZeRO bars."""
    txt, box, arrow = svg_helpers()
    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
        f'<rect width="1600" height="900" fill="{PALETTE["background"]}"/>',
        txt(44, 58, "Parallelism Splits Batch, Hidden Width, Layers, or State", size=38, weight="700"),
        txt(
            44,
            94,
            "Four axes trade per-GPU memory, collective traffic, and pipeline bubbles (Slides 23-53)",
            size=22,
            col=PALETTE["muted"],
        ),
    ]

    cards = [
        (44, 118, 742, 336, PALETTE["blue"], PALETTE["blue_soft"], "1. Data Parallelism (DP): Split Batch"),
        (814, 118, 742, 336, PALETTE["terracotta"], PALETTE["terracotta_soft"], "2. Tensor Parallelism (TP): Split Hidden Width"),
        (44, 474, 742, 336, PALETTE["sage"], PALETTE["sage_soft"], "3. Pipeline Parallelism (PP): Split Layers"),
        (814, 474, 742, 336, PALETTE["ochre"], PALETTE["ochre_soft"], "4. ZeRO Sharding: Partition DP State (16P, N=4)"),
    ]
    for x, y, w, h, border, soft, title in cards:
        p.append(box(x, y, w, h, PALETTE["card"], PALETTE["grid"], sw=2.0, rx=16))
        p.append(box(x, y, w, 52, soft, border, sw=2.0, rx=12))
        p.append(txt(x + 18, y + 34, title, size=24, weight="700", col=border))

    # --- Panel 1: DP ---
    x0, y0 = 44, 118
    for idx, gy in enumerate([y0 + 72, y0 + 144]):
        p.append(box(x0 + 20, gy, 186, 56, "#FFFFFF", PALETTE["blue"], sw=2.0, rx=10))
        p.append(txt(x0 + 113, gy + 26, f"GPU {idx}: Full Model", size=19, weight="700", col=PALETTE["blue"], anchor="middle"))
        p.append(txt(x0 + 113, gy + 47, f"micro-batch {idx}", size=16, col=PALETTE["muted"], anchor="middle"))
        p.append(arrow(x0 + 208, gy + 28, x0 + 262, gy + 28, PALETTE["blue"]))
        p.append(box(x0 + 266, gy, 152, 56, PALETTE["blue_soft"], PALETTE["blue"], sw=1.8, rx=10))
        p.append(txt(x0 + 342, gy + 26, "FWD / BWD", size=18, weight="700", col=PALETTE["ink"], anchor="middle"))
        p.append(txt(x0 + 342, gy + 47, "grad buckets", size=16, col=PALETTE["muted"], anchor="middle"))
        p.append(arrow(x0 + 420, gy + 28, x0 + 478, y0 + 136, PALETTE["terracotta"]))

    p.append(box(x0 + 482, y0 + 84, 150, 104, "#FFFFFF", PALETTE["terracotta"], sw=2.2, rx=12))
    p.append(txt(x0 + 557, y0 + 122, "All-Reduce", size=22, weight="700", col=PALETTE["terracotta"], anchor="middle"))
    p.append(txt(x0 + 557, y0 + 148, "SUM / dp", size=18, weight="700", col=PALETTE["ink"], anchor="middle"))
    p.append(txt(x0 + 557, y0 + 172, "overlap", size=16, col=PALETTE["muted"], anchor="middle"))
    p.append(arrow(x0 + 634, y0 + 136, x0 + 668, y0 + 136, PALETTE["sage"]))
    p.append(box(x0 + 670, y0 + 96, 56, 80, PALETTE["sage_soft"], PALETTE["sage"], sw=2.0, rx=10))
    p.append(txt(x0 + 698, y0 + 143, "Step", size=18, weight="700", col=PALETTE["sage"], anchor="middle"))

    p.append(box(x0 + 20, y0 + 220, 702, 96, "#FFFFFF", PALETTE["grid"], sw=1.6, rx=10))
    p.append(txt(x0 + 36, y0 + 250, "gbs = mbs x grad_acc x dp   (Slide 31: 2 x 4 x 128 = 1,024 seqs)", size=19, weight="700", col=PALETTE["ink"]))
    p.append(txt(x0 + 36, y0 + 278, "Pro: Constant ~36.7 GB/GPU across DP 8-256 (Slide 32)", size=18, weight="600", col=PALETTE["sage"]))
    p.append(txt(x0 + 36, y0 + 304, "Limit: Full model must fit 1 GPU; DP 8->256 drops ~61% tok/s", size=18, weight="600", col=PALETTE["terracotta"]))

    # --- Panel 2: TP ---
    x1, y1 = 814, 118
    p.append(box(x1 + 20, y1 + 102, 54, 68, "#FFFFFF", PALETTE["ink"], sw=2.0, rx=10))
    p.append(txt(x1 + 47, y1 + 144, "X", size=24, weight="700", anchor="middle"))
    p.append(arrow(x1 + 76, y1 + 136, x1 + 110, y1 + 136, PALETTE["blue"]))
    p.append(box(x1 + 114, y1 + 74, 68, 124, PALETTE["blue_soft"], PALETTE["blue"], sw=2.0, rx=10))
    p.append(txt(x1 + 148, y1 + 128, "f", size=24, weight="700", col=PALETTE["blue"], anchor="middle"))
    p.append(txt(x1 + 148, y1 + 156, "ID/AR", size=15, weight="700", col=PALETTE["blue"], anchor="middle"))

    for idx, gy in enumerate([y1 + 72, y1 + 144]):
        p.append(arrow(x1 + 184, y1 + 136, x1 + 216, gy + 28, PALETTE["blue"]))
        p.append(box(x1 + 220, gy, 166, 56, "#FFFFFF", PALETTE["terracotta"], sw=1.8, rx=10))
        p.append(txt(x1 + 303, gy + 26, f"GeLU(X A_{idx+1})", size=19, weight="700", col=PALETTE["terracotta"], anchor="middle"))
        p.append(txt(x1 + 303, gy + 47, "Col parallel", size=16, col=PALETTE["muted"], anchor="middle"))
        p.append(arrow(x1 + 388, gy + 28, x1 + 418, gy + 28, PALETTE["muted"]))
        p.append(box(x1 + 422, gy, 134, 56, "#FFFFFF", PALETTE["ochre"], sw=1.8, rx=10))
        p.append(txt(x1 + 489, gy + 26, f"Y_{idx+1} B_{idx+1}", size=19, weight="700", col=PALETTE["ochre"], anchor="middle"))
        p.append(txt(x1 + 489, gy + 47, "Row parallel", size=16, col=PALETTE["muted"], anchor="middle"))
        p.append(arrow(x1 + 558, gy + 28, x1 + 588, y1 + 136, PALETTE["terracotta"]))

    p.append(box(x1 + 592, y1 + 74, 68, 124, PALETTE["terracotta_soft"], PALETTE["terracotta"], sw=2.0, rx=10))
    p.append(txt(x1 + 626, y1 + 128, "g", size=24, weight="700", col=PALETTE["terracotta"], anchor="middle"))
    p.append(txt(x1 + 626, y1 + 156, "AR/ID", size=15, weight="700", col=PALETTE["terracotta"], anchor="middle"))
    p.append(arrow(x1 + 662, y1 + 136, x1 + 686, y1 + 136, PALETTE["sage"]))
    p.append(box(x1 + 688, y1 + 102, 42, 68, "#FFFFFF", PALETTE["ink"], sw=2.0, rx=10))
    p.append(txt(x1 + 709, y1 + 144, "Z", size=24, weight="700", anchor="middle"))

    p.append(box(x1 + 20, y1 + 220, 702, 96, "#FFFFFF", PALETTE["grid"], sw=1.6, rx=10))
    p.append(txt(x1 + 36, y1 + 250, "2 All-Reduces per MLP + 2 per Attn = 4 per Transformer layer", size=19, weight="700", col=PALETTE["ink"]))
    p.append(txt(x1 + 36, y1 + 278, "Pro: Cuts 70B static state to ~50 GB at TP=16 (Slide 40)", size=18, weight="600", col=PALETTE["sage"]))
    p.append(txt(x1 + 36, y1 + 304, "Limit: Cross-node drop TP=8->16 (-42.7%), TP=16->32 (-65.6%)", size=18, weight="600", col=PALETTE["terracotta"]))

    # --- Panel 3: PP (Strictly causal 4x4 1F1B across 14 equal slots) ---
    x2, y2 = 44, 474
    events_raw = verified["calculated_values"]["constructed_1f1b_events"]
    events = {(int(k.split(",")[0]), int(k.split(",")[1])): v for k, v in events_raw.items()}

    gx, gy0 = x2 + 86, y2 + 70
    cw, ch = 36, 30
    stage_names = ["G0", "G1", "G2", "G3"]
    for r in range(4):
        ry = gy0 + r * (ch + 5)
        p.append(txt(x2 + 22, ry + 21, stage_names[r], size=18, weight="700", col=PALETTE["sage"]))
        for sl in range(14):
            cx = gx + sl * (cw + 2)
            lbl = events.get((r, sl), "")
            if lbl.startswith("F"):
                fill, tc = PALETTE["blue"], "#FFFFFF"
            elif lbl.startswith("B"):
                fill, tc = PALETTE["terracotta"], "#FFFFFF"
            else:
                fill, tc = "#E7E0D3", PALETTE["muted"]
            p.append(box(cx, ry, cw, ch, fill, PALETTE["background"], sw=1.2, rx=4))
            if lbl:
                p.append(txt(cx + cw / 2, ry + 21, lbl, size=14, weight="700", col=tc, anchor="middle"))

    # Legend pills cleanly below right or next to grid
    p.append(box(x2 + 626, y2 + 74, 96, 34, PALETTE["blue"], PALETTE["blue"], sw=1, rx=6))
    p.append(txt(x2 + 674, y2 + 97, "Forward", size=16, weight="700", col="#FFFFFF", anchor="middle"))
    p.append(box(x2 + 626, y2 + 116, 96, 34, PALETTE["terracotta"], PALETTE["terracotta"], sw=1, rx=6))
    p.append(txt(x2 + 674, y2 + 139, "Backward", size=16, weight="700", col="#FFFFFF", anchor="middle"))
    p.append(box(x2 + 626, y2 + 158, 96, 34, "#E7E0D3", PALETTE["muted"], sw=1, rx=6))
    p.append(txt(x2 + 674, y2 + 181, "Bubble", size=16, weight="700", col=PALETTE["ink"], anchor="middle"))

    p.append(box(x2 + 20, y2 + 220, 702, 96, "#FFFFFF", PALETTE["grid"], sw=1.6, rx=10))
    p.append(txt(x2 + 36, y2 + 250, "Constructed 4-stage 1F1B: Send/Recv activations & grads at boundaries", size=18, weight="700", col=PALETTE["ink"]))
    p.append(txt(x2 + 36, y2 + 278, "Pro: Cross-node friendly; m=32 raises PP=2..8 by ~1.5-2.1x (Slide 48)", size=18, weight="600", col=PALETTE["sage"]))
    p.append(txt(x2 + 36, y2 + 304, "Limit: Ideal bubble (p-1)/(m+p-1) dominates if microbatches m small", size=18, weight="600", col=PALETTE["terracotta"]))

    # --- Panel 4: ZeRO (Canonical 16P = 2P + 2P + 12P, N=4 exact 1/N bar widths) ---
    x3, y3 = 814, 474
    # Full bar widths proportional to 2P : 2P : 12P -> 40px : 40px : 240px (total 320px for 16P; 1P = 20px)
    # Wait: let's use 1P = 14px -> P=28px, G=28px, Opt=168px (total 224px)
    zero_rows = [
        ("DP (ZeRO-0)", 1.0, 1.0, 1.0, "16P", "Low (Grad AR)"),
        ("ZeRO-1", 1.0, 1.0, 0.25, "4P + 12P/N", "Low (Opt + AR)"),
        ("ZeRO-2", 1.0, 0.25, 0.25, "2P + 14P/N", "Med (RS + AG)"),
        ("ZeRO-3", 0.25, 0.25, 0.25, "16P / N", "High (Layer AG)"),
    ]
    zy0 = y3 + 68
    for r, (stage, fp, fg, fo, mem_txt, comm_txt) in enumerate(zero_rows):
        ry = zy0 + r * 36
        p.append(txt(x3 + 20, ry + 21, stage, size=17, weight="700", col=PALETTE["ink"]))
        bx = x3 + 152
        pw, gw, ow = 44, 44, 156
        # Parameters (2P)
        p.append(box(bx, ry + 2, pw, 26, "#EAE3D5", PALETTE["grid"], sw=1, rx=4))
        p.append(box(bx, ry + 2, pw * fp, 26, PALETTE["blue"], PALETTE["blue"], sw=1, rx=4))
        p.append(txt(bx + pw / 2, ry + 21, "2P" if fp == 1.0 else "P/N", size=13, weight="700", col="#FFFFFF" if fp == 1.0 else PALETTE["ink"], anchor="middle"))
        # Gradients (2P)
        gx_bar = bx + pw + 6
        p.append(box(gx_bar, ry + 2, gw, 26, "#EAE3D5", PALETTE["grid"], sw=1, rx=4))
        p.append(box(gx_bar, ry + 2, gw * fg, 26, PALETTE["terracotta"], PALETTE["terracotta"], sw=1, rx=4))
        p.append(txt(gx_bar + gw / 2, ry + 21, "2P" if fg == 1.0 else "G/N", size=13, weight="700", col="#FFFFFF" if fg == 1.0 else PALETTE["ink"], anchor="middle"))
        # Optimizer + master (12P)
        ox_bar = gx_bar + gw + 6
        p.append(box(ox_bar, ry + 2, ow, 26, "#EAE3D5", PALETTE["grid"], sw=1, rx=4))
        p.append(box(ox_bar, ry + 2, ow * fo, 26, PALETTE["ochre"], PALETTE["ochre"], sw=1, rx=4))
        p.append(txt(ox_bar + ow / 2, ry + 21, "Opt 12P" if fo == 1.0 else "Opt/N", size=14, weight="700", col="#FFFFFF" if fo == 1.0 else PALETTE["ink"], anchor="middle"))

        p.append(txt(x3 + 422, ry + 21, mem_txt, size=17, weight="700", col=PALETTE["sage"]))
        p.append(txt(x3 + 558, ry + 21, comm_txt, size=17, weight="600", col=PALETTE["terracotta"] if "High" in comm_txt else PALETTE["muted"]))

    p.append(box(x3 + 20, y3 + 220, 702, 96, "#FFFFFF", PALETTE["grid"], sw=1.6, rx=10))
    p.append(txt(x3 + 36, y3 + 250, "Derived 16P mixed-precision totals over N DP ranks (N=1 -> 16P)", size=18, weight="700", col=PALETTE["ink"]))
    p.append(txt(x3 + 36, y3 + 278, "Pro: Shards DP state without rewriting model layers (Slides 50-52)", size=18, weight="600", col=PALETTE["sage"]))
    p.append(txt(x3 + 36, y3 + 304, "Limit: Shards memory, not FLOPs; ZeRO-3 All-Gather slows steps", size=18, weight="600", col=PALETTE["terracotta"]))

    # Bottom footer strip
    p.append(box(44, 826, 1512, 52, PALETTE["card"], PALETTE["grid"], sw=1.6, rx=10))
    p.append(
        txt(
            64,
            859,
            "3D + ZeRO Placement (Slides 53-56): Prefer intra-node TP (<=8 GPUs) · PP across nodes · DP + ZeRO over cluster (DPxTPxPP GPUs)",
            size=19,
            weight="700",
            col=PALETTE["ink"],
        )
    )
    p.append("</svg>")
    rasterize_svg_via_chrome("\n".join(p), "parallelism-axes-and-memory-contracts")


def figure_2_memory_wall(verified: dict) -> None:
    """Figure 2: Unambiguous precision regimes (Slides 12 & 14) + log2-spaced seq activation formula (Slide 16)."""
    with mpl.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(8.0, 4.5), gridspec_kw={"width_ratios": [1.02, 1.16]}
        )
        fig.patch.set_facecolor(PALETTE["background"])
        fig.subplots_adjust(left=0.075, right=0.975, top=0.77, bottom=0.19, wspace=0.28)

        fig.text(
            0.035,
            0.935,
            "Optimizer States Dominate Weights; Long Sequences Explode Activations",
            fontsize=13.2,
            fontweight="bold",
            color=PALETTE["ink"],
        )
        fig.text(
            0.035,
            0.880,
            "Left: Static memory regimes (Slides 12 & 14). Right: Constructed 70B evaluation of Slide 16 m_act formula.",
            fontsize=8.7,
            color=PALETTE["muted"],
        )

        # Panel A: Unambiguous regimes (FP32 16B/P, Slide 12 18B/P, Slide 14 BF16+FP32 acc 20B/P)
        regimes = [
            "FP32 Example\n(Slide 14: 16 B/P)",
            "Slide 12 Mixed\n(2+4+4+8 = 18 B/P)",
            "BF16 + FP32 Acc\n(Slide 14: 20 B/P)",
        ]
        # Bar 1 (FP32): 4B weights + 0B master + 4B grads + 8B Adam = 16B
        # Bar 2 (Slide 12): 2B BF16 + 4B FP32 master + 4B FP32 grads + 8B Adam = 18B
        # Bar 3 (Slide 14 20B): 2B BF16 + 4B FP32 master + 6B grads (2B BF16 + 4B FP32 acc) + 8B Adam = 20B
        w_active = np.array([4.0, 2.0, 2.0])
        w_master = np.array([0.0, 4.0, 4.0])
        grads_all = np.array([4.0, 4.0, 6.0])
        adam_opt = np.array([8.0, 8.0, 8.0])
        x = np.arange(len(regimes))
        bw = 0.50

        ax1.set_facecolor(PALETTE["background"])
        ax1.bar(x, w_active, width=bw, color=PALETTE["blue"], edgecolor=PALETTE["ink"], lw=0.7, label="Weights (4B FP32 / 2B BF16)", zorder=3)
        ax1.bar(x, w_master, width=bw, bottom=w_active, color=PALETTE["sage_fill"], edgecolor=PALETTE["ink"], lw=0.7, label="FP32 Master Weights (4B)", zorder=3)
        ax1.bar(x, grads_all, width=bw, bottom=w_active + w_master, color=PALETTE["terracotta_fill"], edgecolor=PALETTE["ink"], lw=0.7, hatch="///", label="Grads + FP32 Acc (4-6B)", zorder=3)
        ax1.bar(x, adam_opt, width=bw, bottom=w_active + w_master + grads_all, color=PALETTE["ochre"], edgecolor=PALETTE["ink"], lw=0.7, label="Adam m + v FP32 (8B)", zorder=3)

        totals = w_active + w_master + grads_all + adam_opt
        scale_notes = ["1B: 16 GB\n7B: 112 GB", "1B: 18 GB\n7B: 126 GB", "1B: 20 GB\n7B: 140 GB\n70B: 1.4 TB"]
        for xi, tot, note in zip(x, totals, scale_notes):
            ax1.text(xi, tot + 0.55, f"{int(tot)} B/param\n{note}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["ink"])

        ax1.set_title("A. Static Memory per Parameter (Zero Baseline)", loc="left", fontsize=9.8, fontweight="bold", pad=8)
        ax1.set_ylabel("Bytes per parameter (B)", fontsize=8.8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(regimes, fontsize=7.4)
        ax1.set_ylim(0.0, 33.5)
        ax1.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, zorder=0)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.tick_params(axis="y", labelsize=8.2)
        ax1.legend(loc="upper left", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=6.9, ncol=1)

        # Panel B: Log2 sequence axis + Log10 memory axis
        act_rows = verified["calculated_values"]["activation_formula_70b_constructed"]["rows"]
        seqs = np.array([r["seq"] for r in act_rows], dtype=float)
        lin_gb = np.array([r["linear_GB"] for r in act_rows])
        quad_gb = np.array([r["quadratic_attn_GB"] for r in act_rows])
        tot_gb = np.array([r["total_GB"] for r in act_rows])

        ax2.set_facecolor(PALETTE["background"])
        ax2.plot(seqs, tot_gb, marker="o", markersize=6.4, linewidth=2.3, color=PALETTE["blue"], label="Total m_act (linear + attn)", zorder=4)
        ax2.plot(seqs, quad_gb, marker="s", markersize=5.4, linewidth=1.8, linestyle="--", color=PALETTE["terracotta_fill"], label="Quadratic attn (5·L·seq^2·bs·n_heads)", zorder=4)
        ax2.plot(seqs, lin_gb, marker="^", markersize=5.4, linewidth=1.8, linestyle=":", color=PALETTE["ochre"], label="Linear token (34·L·seq·bs·h)", zorder=4)
        ax2.axhline(80.0, color=PALETTE["sage"], linestyle="-.", linewidth=1.5, zorder=3)
        ax2.text(4600.0, 56.0, "80 GB H100 HBM limit", fontsize=7.8, fontweight="bold", color=PALETTE["sage"])

        tot_offsets = [(2, 32), (-4, 9), (-6, 9), (-8, 9), (-18, 8)]
        for seq_val, tot, r, (ox, oy) in zip(seqs, tot_gb, act_rows, tot_offsets):
            lbl = f"{tot:.1f} GB" if tot < 1000 else f"{tot:,.0f} GB"
            ha = "left" if seq_val == 1024 else "center"
            kw = dict(arrowprops=dict(arrowstyle="-", color=PALETTE["blue"], lw=0.9)) if seq_val == 1024 else {}
            ax2.annotate(
                f"{lbl}\n({r['attn_share_pct']}% attn)",
                xy=(seq_val, tot),
                xytext=(ox, oy),
                textcoords="offset points",
                ha=ha,
                fontsize=7.0,
                fontweight="bold",
                color=PALETTE["ink"],
                **kw,
            )

        ax2.set_xscale("log", base=2)
        ax2.set_yscale("log", base=10)
        ax2.set_title("B. 70B Activation Memory vs. Seq (Constructed)", loc="left", fontsize=9.8, fontweight="bold", pad=8)
        ax2.set_xlabel("Sequence length seq (tokens, log2 axis; L=80, h=8192, n_heads=64, bs=1)", fontsize=7.8, labelpad=6)
        ax2.set_ylabel("Activation memory m_act (GB, log10 scale)", fontsize=8.6)
        ax2.set_xticks(seqs)
        ax2.set_xticklabels([str(int(s)) for s in seqs], fontsize=8.2)
        ax2.minorticks_off()
        ax2.set_xlim(840.0, 20000.0)
        ax2.set_ylim(15.0, 23000.0)
        ax2.grid(True, which="major", color=PALETTE["grid"], linewidth=0.7, zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.tick_params(axis="y", labelsize=8.2)
        ax2.legend(loc="upper left", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=7.1)

        fig.text(
            0.035,
            0.025,
            "Sources: Left from Slides 12 & 14 (BF16 w/o FP32 acc also totals 16 B/P as 2+4+2+8); Right evaluates Slide 16 formula (constructed 70B, no recomputation).",
            fontsize=6.9,
            color=PALETTE["muted"],
        )
        save_mpl_outputs(fig, "memory-wall-and-activation-scaling")


def figure_3_cluster_scaling(verified: dict) -> None:
    """Figure 3: Slide 43 AllReduce medians + Slide 56 MFU heatmap with luminance-checked cell labels."""
    with mpl.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(8.0, 4.5), gridspec_kw={"width_ratios": [0.95, 1.35]}
        )
        fig.patch.set_facecolor(PALETTE["background"])
        fig.subplots_adjust(left=0.072, right=0.925, top=0.77, bottom=0.19, wspace=0.22)

        fig.text(
            0.035,
            0.935,
            "Cross-Node Bandwidth Drops 92.7%, Shifting Optimal Parallelism by Scale",
            fontsize=13.0,
            fontweight="bold",
            color=PALETTE["ink"],
        )
        fig.text(
            0.035,
            0.880,
            "Left: Measured 256 MB AllReduce medians (Slide 43). Right: Best MFU (%) & config across 1-64 8xH100 nodes (Slide 56).",
            fontsize=8.6,
            color=PALETTE["muted"],
        )

        # Panel A: Slide 43 AllReduce medians across log2 node counts
        bw_t = verified["slide_transcriptions"]["allreduce_medians_slide43"]
        nodes = bw_t["nodes"]
        ar_bw = bw_t["medians_gbps"]
        x_idx = np.arange(len(nodes))

        ax1.set_facecolor(PALETTE["background"])
        ax1.plot(x_idx, ar_bw, marker="o", markersize=6.5, linewidth=2.3, color=PALETTE["blue"], label="AllReduce medians (256 MB)", zorder=4)
        ax1.axvspan(-0.3, 0.45, color=PALETTE["sage_soft"], alpha=0.85, zorder=1)
        ax1.text(0.08, 120.0, "Intra-node\nNVLink", fontsize=7.4, fontweight="bold", color=PALETTE["sage"], ha="center")

        offsets = [(0, 14), (8, 12), (-16, -15), (6, 14), (4, 14), (0, 14), (-6, 14)]
        for xi, val, (ox, oy) in zip(x_idx, ar_bw, offsets):
            ax1.annotate(
                f"{val:.1f}",
                xy=(xi, val),
                xytext=(ox, oy),
                textcoords="offset points",
                ha="center",
                fontsize=7.4,
                fontweight="bold",
                color=PALETTE["ink"],
            )

        d4 = verified["calculated_values"]["allreduce_drop_1_to_4_pct"]
        d64 = verified["calculated_values"]["allreduce_drop_1_to_64_pct"]
        ax1.annotate(
            f"1 -> 4 nodes: -{d4}%\n1 -> 64 nodes: -{d64}%",
            xy=(2, 160.1),
            xytext=(2.35, 315.0),
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["terracotta"],
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["terracotta_fill"], lw=1.2),
            bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["card"], ec=PALETTE["terracotta_fill"], lw=0.8),
            zorder=5,
        )

        ax1.set_title("A. AllReduce Medians vs. Nodes (Slide 43)", loc="left", fontsize=9.8, fontweight="bold", pad=8)
        ax1.set_xlabel("8xH100 Nodes (log2 spacing; 8-512 GPUs)", fontsize=8.2, labelpad=6)
        ax1.set_ylabel("Effective bandwidth median (GB/s)", fontsize=8.6)
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels([str(n) for n in nodes], fontsize=8.2)
        ax1.set_ylim(0.0, 505.0)
        ax1.grid(True, color=PALETTE["grid"], linewidth=0.7, zorder=0)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.tick_params(axis="y", labelsize=8.2)
        ax1.legend(loc="upper right", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=7.4)

        # Panel B: Slide 56 Heatmap with WCAG contrast-checked cell label colors
        s56 = verified["slide_transcriptions"]["slide56_best_configs"]
        mfu_raw = s56["mfu_pct"]
        mat = np.full((7, 4), np.nan)
        cfg_labels = []
        mfu_flipped = list(reversed(mfu_raw))
        cfg_flipped = list(reversed(s56["configs"]))
        nodes_flipped = list(reversed(s56["nodes"]))

        for r in range(7):
            row_lbl = []
            for c in range(4):
                v = mfu_flipped[r][c]
                if v is not None:
                    mat[r, c] = v
                row_lbl.append((v, cfg_flipped[r][c]))
            cfg_labels.append(row_lbl)

        cmap = mpl.colormaps["YlGnBu"].with_extremes(bad=PALETTE["card"])
        norm = mpl.colors.Normalize(vmin=5.0, vmax=47.0)
        im = ax2.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

        for r in range(7):
            for c in range(4):
                v, cfg = cfg_labels[r][c]
                if v is None:
                    ax2.text(c, r, "No config\nreported", ha="center", va="center", fontsize=6.7, fontweight="bold", color=PALETTE["terracotta"])
                else:
                    rgba = cmap(norm(v))
                    txt_col = pick_text_color(rgba)
                    line1 = f"{v:.2f}% MFU"
                    line2 = cfg.split("\n")[0]
                    ax2.text(c, r - 0.14, line1, ha="center", va="center", fontsize=6.9, fontweight="bold", color=txt_col)
                    ax2.text(c, r + 0.19, line2, ha="center", va="center", fontsize=6.1, fontweight="bold" if txt_col == "#FFFFFF" else "normal", color=txt_col)

        ax2.set_title("B. Best MFU (%) & DP/TP/PP Config (Slide 56)", loc="left", fontsize=9.8, fontweight="bold", pad=8)
        ax2.set_xticks(np.arange(4))
        ax2.set_xticklabels(s56["models_B"], fontsize=8.4, fontweight="bold")
        ax2.set_xlabel("Model size (parameters; GBS=1M tokens, seq=4096)", fontsize=8.1, labelpad=6)
        ax2.set_yticks(np.arange(7))
        ax2.set_yticklabels([f"{n}" for n in nodes_flipped], fontsize=8.2)
        ax2.set_ylabel("8xH100 Nodes", fontsize=8.6)

        cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
        cbar.set_label("MFU (%)", fontsize=8.2)
        cbar.ax.tick_params(labelsize=7.6)

        fig.text(
            0.035,
            0.025,
            "Source: Slides 43 (medians only; Playbook omits 5th-95th bands here) & 56. Blank 80B cells (1-2 nodes): lecturer notes 1-node fit failure (74:36-74:45).",
            fontsize=6.9,
            color=PALETTE["muted"],
        )
        save_mpl_outputs(fig, "cluster-scaling-and-best-mfu")


def main() -> None:
    verified = compute_verified_math()
    figure_1_parallelism_axes(verified)
    figure_2_memory_wall(verified)
    figure_3_cluster_scaling(verified)

    manifest = {
        "lecture": "CMU CS11-711 Advanced NLP (Fall 2025) — Lecture 18: Parallelism and Distributed Training",
        "version": "v1 r2",
        "figures": [
            {
                "png": "parallelism-axes-and-memory-contracts.png",
                "svg": "parallelism-axes-and-memory-contracts.svg",
                "generator": "explicit SVG + Chrome headless raster (1600x900)",
                "role": "lead_cover",
                "sources": [
                    "Author synthesis of Slides 23-56",
                    "Constructed causal 4x4 1F1B schedule schematic (14 slots) and canonical 16P ZeRO N=4 totals",
                    "Official 18_parallelism code: basic_comm.py, dist_sgd.py",
                ],
            },
            {
                "png": "memory-wall-and-activation-scaling.png",
                "svg": "memory-wall-and-activation-scaling.svg",
                "generator": "matplotlib 200dpi (8x4.5 in) -> opaque RGB 1600x900 PNG",
                "role": "memory_wall_and_activations",
                "sources": [
                    "Left: Lecture Slides 12 & 14 static memory equations and 1B-405B table",
                    "Right: Constructed 70B evaluation (L=80, h=8192, n_heads=64, bs=1) of Slide 16 m_act formula",
                ],
            },
            {
                "png": "cluster-scaling-and-best-mfu.png",
                "svg": "cluster-scaling-and-best-mfu.svg",
                "generator": "matplotlib 200dpi (8x4.5 in) -> opaque RGB 1600x900 PNG",
                "role": "cluster_bandwidth_and_best_mfu",
                "sources": [
                    "Left: Measured 256 MB AllReduce medians across 1-64 nodes (Slide 43)",
                    "Right: Best 3D+ZeRO MFU and parallelism configurations across 1-64 8xH100 nodes (Slide 56)",
                ],
            },
        ],
        "verified_math": verified,
    }
    (ASSETS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Generated v1 r2 figures + manifest.json successfully.")


if __name__ == "__main__":
    main()
