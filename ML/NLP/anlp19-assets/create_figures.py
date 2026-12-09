#!/usr/bin/env python3
"""Generate 1600x900 SVG/PNG explanatory figures and verify math for CMU ANLP Lecture 19 (v1 r2)."""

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
FEED_DIR = REPO_ROOT / "output" / "anlp19" / "feed_360"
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
    "ochre_fill": "#8F6714",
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


def compute_verified_math() -> dict:
    """Reproduce basics.ipynb demos with exact notebook dtypes, author-run controlled MatMul, and Slide 27 FP16 check."""

    def absmax_nb(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        max_abs = np.max(np.abs(arr))
        s = 127.0 / max_abs if max_abs != 0 else 1.0
        q = np.round(arr * s).astype(np.int8)
        dq = q.astype(np.float32) / s
        mse = float(np.mean((arr - dq) ** 2))
        return q, dq, float(s), mse

    def zeropoint_nb(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int, float]:
        xmin, xmax = np.min(arr), np.max(arr)
        qmin, qmax = -128, 127
        s = (qmax - qmin) / (xmax - xmin) if (xmax - xmin) != 0 else 1.0
        zp = np.clip(np.round(qmin - xmin * s), qmin, qmax).astype(np.int8)
        q = np.clip(np.round(arr * s + zp), qmin, qmax).astype(np.int8)
        dq = (q.astype(np.float32) - zp) / s
        mse = float(np.mean((arr - dq) ** 2))
        return q, dq, float(s), int(zp), mse

    x1 = np.array([-3.0, 1.0, 2.0, 4.0])
    q_a1, _, s_a1, mse_a1 = absmax_nb(x1)
    q_z1, _, s_z1, zp_z1, mse_z1 = zeropoint_nb(x1)

    x_clean = np.array([-0.3, 0.1, 0.2, 0.4] * 3)
    x_out = np.array([-0.3, 0.1, 0.2, 0.4, -0.3, 0.1, 0.2, 0.4, -0.3, 0.1, 0.2, 100.0])
    q_ac, _, s_ac, mse_ac = absmax_nb(x_clean)
    q_ao, _, s_ao, mse_ao = absmax_nb(x_out)
    q_zc, _, s_zc, zp_zc, mse_zc = zeropoint_nb(x_clean)
    q_zo, _, s_zo, zp_zo, mse_zo = zeropoint_nb(x_out)

    # Author-run controlled MatMul using exact Slide 26 / basics.ipynb W and X (fixed W, same base X)
    W26 = np.array(
        [
            [1.05, 0.746, 0.05606],
            [0.5435, -0.7725, 0.8413],
            [1.889, 0.2646, 2.355],
            [-0.1483, -1.635, 0.542],
        ],
        dtype=np.float16,
    )
    X26_out = np.array(
        [
            [-2.084e00, -2.498e01, -1.690e00, -7.336e-02],
            [-1.869e-01, -3.581e01, -1.252e00, -5.234e-01],
            [-4.277e-01, 2.052e01, -6.880e-01, 3.694e-01],
            [1.839e00, 1.438e02, 1.112e00, -1.826e00],
            [1.476e00, -2.453e01, 1.535e00, -6.396e-01],
            [-1.732e00, -6.819e01, 1.178e00, -2.742e-01],
            [1.381e00, -6.009e01, 3.245e-01, 9.492e-01],
            [1.128e00, -7.227e-01, 1.777e00, -1.615e00],
        ],
        dtype=np.float16,
    )
    X26_clean = X26_out.copy()
    X26_clean[:, 1] = (X26_out[:, 1].astype(np.float32) / 100.0).astype(np.float16)

    def matmul_absmax_mse(X_mat: np.ndarray, W_mat: np.ndarray) -> float:
        Wq, _, Ws, _ = absmax_nb(W_mat)
        Xq, _, Xs, _ = absmax_nb(X_mat)
        Y_q = (Xq.astype(np.int32) @ Wq.astype(np.int32)).astype(np.float32) / (Ws * Xs)
        Y_fp16 = np.matmul(X_mat.astype(np.float16), W_mat.astype(np.float16))
        return float(np.mean((Y_fp16 - Y_q) ** 2))

    ctrl_mm_clean = matmul_absmax_mse(X26_clean, W26)
    ctrl_mm_out = matmul_absmax_mse(X26_out, W26)

    # Author-computed Slide 27 3x5 X and 5x2 W verification (FP64 pre-cast AND FP16 output cast)
    X27 = np.array([[2, 45, -1, -17, -1], [0, 12, 3, -63, 2], [-1, 37, -1, -83, 0]], dtype=np.float64)
    W27 = np.array([[-1, 0], [2, 0], [0, -2], [3, -2], [-1, 2]], dtype=np.float64)
    Y27_ref = (X27.astype(np.float16) @ W27.astype(np.float16)).astype(np.float16)

    sx_n = 127.0 / float(np.max(np.abs(X27)))
    sw_n = 127.0 / float(np.max(np.abs(W27)))
    Xq_n = np.round(X27 * sx_n).astype(np.int8)
    Wq_n = np.round(W27 * sw_n).astype(np.int8)
    Y27_naive_fp64 = (Xq_n.astype(np.int32) @ Wq_n.astype(np.int32)) / (sx_n * sw_n)
    Y27_naive_fp16 = Y27_naive_fp64.astype(np.float16)

    X_reg, W_reg = X27[:, [0, 2, 4]], W27[[0, 2, 4], :]
    X_out27, W_out27 = X27[:, [1, 3]], W27[[1, 3], :]
    Cx = np.where(np.max(np.abs(X_reg), axis=1, keepdims=True) > 0, np.max(np.abs(X_reg), axis=1, keepdims=True), 1.0)
    Cw = np.where(np.max(np.abs(W_reg), axis=0, keepdims=True) > 0, np.max(np.abs(W_reg), axis=0, keepdims=True), 1.0)
    X_i8 = np.round(X_reg * (127.0 / Cx)).astype(np.int8)
    W_i8 = np.round(W_reg * (127.0 / Cw)).astype(np.int8)
    Out_reg_fp64 = (X_i8.astype(np.int32) @ W_i8.astype(np.int32)) * (Cx @ Cw) / (127.0 * 127.0)
    Out_llm_fp64 = Out_reg_fp64 + (X_out27 @ W_out27)
    Out_llm_fp16 = (Out_reg_fp64.astype(np.float16) + (X_out27.astype(np.float16) @ W_out27.astype(np.float16))).astype(np.float16)

    mse_naive_fp64 = float(np.mean((Y27_ref.astype(np.float64) - Y27_naive_fp64) ** 2))
    mse_naive_fp16 = float(np.mean((Y27_ref.astype(np.float64) - Y27_naive_fp16.astype(np.float64)) ** 2))
    mse_llm_fp64 = float(np.mean((Y27_ref.astype(np.float64) - Out_llm_fp64) ** 2))
    mse_llm_fp16 = float(np.mean((Y27_ref.astype(np.float64) - Out_llm_fp16.astype(np.float64)) ** 2))

    # Slide 29 exact published C4 validation perplexity (Dettmers et al., 2022, Table 1, fairseq dense Transformers)
    slide29 = {
        "model_family": "fairseq-pretrained dense Transformers (C4 validation perplexity)",
        "models": ["125M", "1.3B", "2.7B", "6.7B", "13B"],
        "fp32": [25.65, 15.91, 14.43, 13.30, 12.45],
        "int8_absmax": [87.76, 16.55, 15.11, 14.59, 19.08],
        "int8_zeropoint": [56.66, 16.24, 14.76, 13.49, 13.94],
        "int8_absmax_vectorwise": [35.84, 16.82, 14.98, 14.13, 16.48],
        "llm_int8_zeropoint": [25.69, 15.92, 14.43, 13.24, 12.45],
        "llm_int8_absmax": [25.83, 15.93, 14.44, 13.24, 12.45],
    }

    # Slides 3, 4, 32 Qwen3-8B storage sizes (GB)
    qwen_sizes = [
        {"label": "BF16 est.\n(8B × 2B)", "gb": 16.0, "kind": "baseline"},
        {"label": "Q8_0 GGUF\n(8-bit)", "gb": 8.71, "kind": "gguf"},
        {"label": "Q6_K GGUF\n(6-bit)", "gb": 6.73, "kind": "gguf"},
        {"label": "unsloth 4-bit\n(bnb file)", "gb": 6.07, "kind": "bnb"},
        {"label": "Q5_K_M GGUF\n(5-bit)", "gb": 5.85, "kind": "gguf"},
        {"label": "Q5_0 GGUF\n(5-bit)", "gb": 5.72, "kind": "gguf"},
        {"label": "Q4_K_M GGUF\n(4-bit)", "gb": 5.03, "kind": "gguf_best"},
    ]

    # Slide 38 NVIDIA Llama Nemotron Super accuracy (%)
    nemotron = {
        "benchmarks": ["GPQA\nDiamond", "LiveCode\nBench", "Math-500", "AIME\n2024"],
        "bf16": [64.0, 28.0, 96.0, 58.0],
        "ptq": [60.0, 28.0, 90.0, 36.0],
        "qad": [64.0, 28.0, 96.0, 58.0],
    }

    return {
        "asymmetric_demo_x1": {
            "absmax": {"scale": s_a1, "q": q_a1.tolist(), "mse": mse_a1},
            "zeropoint": {"scale": s_z1, "zp": zp_z1, "q": q_z1.tolist(), "mse": mse_z1},
            "mse_reduction_pct": round((1.0 - mse_z1 / mse_a1) * 100.0, 2),
        },
        "outlier_demo_12elem": {
            "absmax_clean_mse": mse_ac,
            "absmax_outlier_mse": mse_ao,
            "absmax_ratio": round(mse_ao / mse_ac, 2),
            "absmax_clean_scale": s_ac,
            "absmax_outlier_scale": s_ao,
            "absmax_clean_q": q_ac.tolist(),
            "absmax_outlier_q": q_ao.tolist(),
            "zp_clean_mse": mse_zc,
            "zp_outlier_mse": mse_zo,
            "zp_ratio": round(mse_zo / mse_zc, 2),
        },
        "matmul_demos": {
            "slide20_separate_run_clean_mse": 0.00018763145,
            "slide26_separate_run_outlier_mse": 0.6285514,
            "author_run_controlled_fixed_W_clean_mse": ctrl_mm_clean,
            "author_run_controlled_fixed_W_outlier_mse": ctrl_mm_out,
            "author_run_controlled_ratio": round(ctrl_mm_out / ctrl_mm_clean, 1),
        },
        "slide27_worked_check": {
            "Y_exact_fp16": Y27_ref.astype(int).tolist(),
            "naive_absmax_mse_fp64_precast": mse_naive_fp64,
            "naive_absmax_mse_fp16_output": mse_naive_fp16,
            "llm_int8_mse_fp64_precast": mse_llm_fp64,
            "llm_int8_mse_fp16_output": mse_llm_fp16,
            "fp64_precast_reduction_ratio": round(mse_naive_fp64 / mse_llm_fp64, 1),
        },
        "q4k_effective_bits": {
            "weights_bytes": 128,
            "scales_mins_bytes": 12,
            "superblock_fp16_bytes": 4,
            "total_bytes_per_256": 144,
            "bits_per_weight": 144 * 8 / 256,
        },
        "nvfp4_effective_bits": {
            "e2m1_bits_per_16": 64,
            "fp8_scale_bits_per_16": 8,
            "formula_complete_blocks": "4.5 + 32/N bits/weight before padding",
        },
        "slide29_perplexity": slide29,
        "qwen3_8b_sizes_gb": qwen_sizes,
        "slide38_nemotron_pct": nemotron,
    }


def make_feed_preview(png_path: Path) -> Path:
    FEED_DIR.mkdir(parents=True, exist_ok=True)
    out = FEED_DIR / f"{png_path.stem}-360px.png"
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        nh = int(round(h * (360.0 / w)))
        rgb.resize((360, nh), Image.Resampling.LANCZOS).save(out, format="PNG", optimize=True)
    return out


def render_svg_to_png(svg_text: str, stem: str) -> None:
    ET.fromstring(svg_text)
    svg_path = ASSETS_DIR / f"{stem}.svg"
    png_path = ASSETS_DIR / f"{stem}.png"
    svg_path.write_text(svg_text, encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "render.html"
        html_doc = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<style>html,body{{margin:0;padding:0;width:1600px;height:900px;overflow:hidden;background:{PALETTE['background']};}}"
            "svg{display:block;width:1600px;height:900px;}</style></head>"
            f"<body>{svg_text}</body></html>"
        )
        html_path.write_text(html_doc, encoding="utf-8")
        raw_png = Path(tmp) / "shot.png"
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                "--window-size=1600,900",
                f"--screenshot={raw_png}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with Image.open(raw_png) as im:
            rgb = im.convert("RGB")
            if rgb.size != (1600, 900):
                rgb = rgb.crop((0, 0, 1600, 900))
            rgb.save(png_path, format="PNG", dpi=(200, 200), optimize=True)
    make_feed_preview(png_path)


def save_mpl_outputs(fig: plt.Figure, stem: str) -> None:
    svg_path = ASSETS_DIR / f"{stem}.svg"
    png_path = ASSETS_DIR / f"{stem}.png"
    fig.savefig(svg_path, format="svg", facecolor=PALETTE["background"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp_png = Path(tmp) / f"{stem}.png"
        fig.savefig(tmp_png, format="png", dpi=200, facecolor=PALETTE["background"])
        with Image.open(tmp_png) as im:
            rgb = im.convert("RGB")
            if rgb.size != (1600, 900):
                rgb = rgb.resize((1600, 900), Image.Resampling.LANCZOS)
            rgb.save(png_path, format="PNG", dpi=(200, 200), optimize=True)
    plt.close(fig)
    make_feed_preview(png_path)


def arrow_right(x1: float, y: float, x2: float, color: str, sw: float = 2.8, head: float = 11.5) -> str:
    pts = f"{x2:.1f},{y:.1f} {x2 - head:.1f},{y - head * 0.55:.1f} {x2 - head:.1f},{y + head * 0.55:.1f}"
    return (
        f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2 - head + 1:.1f}" y2="{y:.1f}" '
        f'stroke="{color}" stroke-width="{sw:.1f}"/>'
        f'<polygon points="{pts}" fill="{color}"/>'
    )


def arrow_down(x: float, y1: float, y2: float, color: str, sw: float = 2.8, head: float = 11.5) -> str:
    pts = f"{x:.1f},{y2:.1f} {x - head * 0.55:.1f},{y2 - head:.1f} {x + head * 0.55:.1f},{y2 - head:.1f}"
    return (
        f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2 - head + 1:.1f}" '
        f'stroke="{color}" stroke-width="{sw:.1f}"/>'
        f'<polygon points="{pts}" fill="{color}"/>'
    )


def arrow_up(x: float, y1: float, y2: float, color: str, sw: float = 2.8, head: float = 11.5) -> str:
    pts = f"{x:.1f},{y2:.1f} {x - head * 0.55:.1f},{y2 + head:.1f} {x + head * 0.55:.1f},{y2 + head:.1f}"
    return (
        f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2 + head - 1:.1f}" '
        f'stroke="{color}" stroke-width="{sw:.1f}"/>'
        f'<polygon points="{pts}" fill="{color}"/>'
    )


def esc(text: str) -> str:
    return html_lib.escape(text, quote=True)


def figure_1_precision_and_outlier_split(v: dict) -> None:
    """Pure SVG architectural cover figure (1600x900) with high feed-size legibility and clean non-overlapping arrows."""
    bg = PALETTE["background"]
    ink = PALETTE["ink"]
    muted = PALETTE["muted"]
    blue = PALETTE["blue"]
    blue_s = PALETTE["blue_soft"]
    red = PALETTE["terracotta"]
    red_f = PALETTE["terracotta_fill"]
    red_s = PALETTE["terracotta_soft"]
    sage = PALETTE["sage"]
    sage_f = PALETTE["sage_fill"]
    sage_s = PALETTE["sage_soft"]
    ochre = PALETTE["ochre"]
    ochre_f = PALETTE["ochre_fill"]
    ochre_s = PALETTE["ochre_soft"]
    card = PALETTE["card"]
    grid = PALETTE["grid"]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
        f'<rect x="0" y="0" width="1600" height="900" fill="{bg}"/>',
        # Enlarged Header for ~360px feed readability
        f'<text x="44" y="62" font-family="{FONT}" font-size="37" font-weight="800" fill="{ink}">'
        'Quantization Shrinks Weights Until Outliers Break the Scale</text>',
        f'<text x="44" y="96" font-family="{FONT}" font-size="20" fill="{muted}">'
        'Fewer bits cut 8B weights from 16 GB to 5.03 GB; isolating outlier columns restores precision</text>',
        f'<line x1="44" y1="112" x2="1556" y2="112" stroke="{grid}" stroke-width="2"/>',
    ]

    # === LEFT PANEL: BIT LAYOUTS + QWEN3-8B FOOTPRINT ===
    parts.append(f'<rect x="44" y="130" width="664" height="714" rx="14" fill="{card}" stroke="{grid}" stroke-width="2"/>')
    parts.append(
        f'<text x="72" y="174" font-family="{FONT}" font-size="26" font-weight="800" fill="{blue}">'
        '1. Bit Layouts: Range vs. Precision</text>'
    )
    parts.append(
        f'<text x="72" y="202" font-family="{FONT}" font-size="16.5" fill="{muted}">'
        'Sign · Exponent (range) · Stored fraction · Two\'s comp · Block scales</text>'
    )

    bit_w = 18.6
    x0 = 74

    def draw_bit_row(y: float, label: str, sub: str, segs: list[tuple[int, str, str]]) -> None:
        parts.append(f'<text x="{x0}" y="{y}" font-family="{FONT}" font-size="20" font-weight="700" fill="{ink}">{esc(label)}</text>')
        parts.append(f'<text x="{x0 + 602}" y="{y}" text-anchor="end" font-family="{FONT}" font-size="16" font-weight="600" fill="{muted}">{esc(sub)}</text>')
        cx = x0
        by = y + 10
        bh = 38
        for nbits, col, txt in segs:
            w = nbits * bit_w
            parts.append(f'<rect x="{cx:.1f}" y="{by:.1f}" width="{w:.1f}" height="{bh}" rx="4" fill="{col}" stroke="{bg}" stroke-width="1.5"/>')
            if w >= 15:
                fs = 13.0 if w < 30 else 15.5
                parts.append(
                    f'<text x="{cx + w/2:.1f}" y="{by + 25:.1f}" text-anchor="middle" '
                    f'font-family="{FONT}" font-size="{fs}" font-weight="700" fill="#FFFFFF">{esc(txt)}</text>'
                )
            cx += w

    draw_bit_row(242, "Float32 (32b)", "bias 127 · 4 B/param", [(1, blue, "S"), (8, sage_f, "8b Exp"), (23, red_f, "23b Fraction")])
    draw_bit_row(326, "Float16 (16b)", "max 65,504 · 2 B/param", [(1, blue, "S"), (5, sage_f, "5b E"), (10, red_f, "10b Frac")])
    draw_bit_row(410, "BFloat16 (16b)", "FP32 range · 2 B/param", [(1, blue, "S"), (8, sage_f, "8b Exp"), (7, red_f, "7b Frac")])
    draw_bit_row(494, "INT8 (two's comp)", "[-128, 127] · 1 B/param", [(2, blue, "-128"), (6, ochre_f, "+64..+1")])
    # Note: INT8 is 8 bits total: 1 bit (-128 weight) + 7 bits (+64..+1). Keep visually 8*bit_w wide, label clearly!
    # Replace INT8 bar cleanly so width stays strictly 1 + 7 bits (exact proportions!)
    parts = parts[:-6]
    parts.append(f'<text x="{x0}" y="494" font-family="{FONT}" font-size="20" font-weight="700" fill="{ink}">INT8 (two\'s comp)</text>')
    parts.append(f'<text x="{x0 + 602}" y="494" text-anchor="end" font-family="{FONT}" font-size="16" font-weight="600" fill="{muted}">weights -128, +64..+1 · 1 B</text>')
    parts.append(f'<rect x="{x0:.1f}" y="504" width="{1 * bit_w:.1f}" height="38" rx="4" fill="{blue}" stroke="{bg}" stroke-width="1.5"/>')
    parts.append(f'<text x="{x0 + 0.5 * bit_w:.1f}" y="529" text-anchor="middle" font-family="{FONT}" font-size="13" font-weight="700" fill="#FFFFFF">-</text>')
    parts.append(f'<rect x="{x0 + bit_w:.1f}" y="504" width="{7 * bit_w:.1f}" height="38" rx="4" fill="{ochre_f}" stroke="{bg}" stroke-width="1.5"/>')
    parts.append(f'<text x="{x0 + 4.5 * bit_w:.1f}" y="529" text-anchor="middle" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#FFFFFF">+64..+1 (7b)</text>')
    parts.append(f'<text x="{x0 + 8 * bit_w + 14:.1f}" y="529" font-family="{FONT}" font-size="15" font-weight="600" fill="{muted}">MSB weight = -128 (range [-128, 127])</text>')

    draw_bit_row(578, "NVFP4 (4b + scales)", "4.5 + 32/N b/param", [(1, blue, "S"), (2, sage_f, "2E"), (1, red_f, "M")])
    parts.append(f'<rect x="{x0 + 4*bit_w + 16:.1f}" y="588" width="184" height="38" rx="6" fill="{ochre_s}" stroke="{ochre}" stroke-width="1.8"/>')
    parts.append(f'<text x="{x0 + 4*bit_w + 108:.1f}" y="613" text-anchor="middle" font-family="{FONT}" font-size="15.5" font-weight="700" fill="{ochre}">+ FP8 E4M3 / 16 vals</text>')
    parts.append(f'<rect x="{x0 + 4*bit_w + 212:.1f}" y="588" width="154" height="38" rx="6" fill="{blue_s}" stroke="{blue}" stroke-width="1.8"/>')
    parts.append(f'<text x="{x0 + 4*bit_w + 289:.1f}" y="613" text-anchor="middle" font-family="{FONT}" font-size="15.5" font-weight="700" fill="{blue}">+ FP32 / tensor</text>')

    # Worked FP32 + Qwen3-8B Hero Callout
    parts.append(f'<rect x="72" y="646" width="606" height="74" rx="10" fill="{bg}" stroke="{grid}" stroke-width="1.6"/>')
    parts.append(f'<text x="90" y="675" font-family="{FONT}" font-size="17" font-weight="700" fill="{ink}">FP32 Example: 0 | 10000001 | 0110...0</text>')
    parts.append(f'<text x="90" y="704" font-family="{FONT}" font-size="16.5" fill="{muted}">(1 + 0.25 + 0.125) × 2^(129-127) = 1.375 × 4 = 5.5</text>')

    parts.append(f'<rect x="72" y="734" width="606" height="90" rx="10" fill="{blue_s}" stroke="{blue}" stroke-width="2.2"/>')
    parts.append(f'<text x="90" y="766" font-family="{FONT}" font-size="19" font-weight="800" fill="{blue}">Qwen3-8B Storage Shrinks 3.2×</text>')
    parts.append(f'<text x="90" y="803" font-family="{FONT}" font-size="22" font-weight="800" fill="{ink}">BF16 ~16 GB  →  Q4_K_M 5.03 GB</text>')

    # === TOP-RIGHT PANEL: OUTLIER COLLAPSE (HERO FEED-LEGIBLE CALLOUT) ===
    parts.append(f'<rect x="732" y="130" width="824" height="316" rx="14" fill="{card}" stroke="{grid}" stroke-width="2"/>')
    parts.append(
        f'<text x="760" y="174" font-family="{FONT}" font-size="26" font-weight="800" fill="{red}">'
        '2. One 100.0 Outlier Inflates Absmax MSE ≈64.5k×</text>'
    )
    parts.append(
        f'<text x="760" y="201" font-family="{FONT}" font-size="16" fill="{muted}">'
        'basics.ipynb 12-element vector: [-0.3, 0.1, 0.2, 0.4] × 3 vs. final entry = 100.0</text>'
    )

    # Clean box
    parts.append(f'<rect x="760" y="218" width="360" height="206" rx="10" fill="{sage_s}" stroke="{sage_f}" stroke-width="2.2"/>')
    parts.append(f'<text x="780" y="250" font-family="{FONT}" font-size="21" font-weight="800" fill="{sage}">Clean: max |x| = 0.4</text>')
    parts.append(f'<text x="780" y="283" font-family="{FONT}" font-size="18" font-weight="700" fill="{ink}">Scale s = 317.5</text>')
    parts.append(f'<text x="780" y="313" font-family="{FONT}" font-size="16.5" font-weight="600" fill="{ink}">INT8: [-95, 32, 64, 127, ...]</text>')
    parts.append(f'<text x="780" y="341" font-family="{FONT}" font-size="15.5" fill="{muted}">4 codes span 222 intervals</text>')
    parts.append(f'<rect x="780" y="358" width="320" height="48" rx="8" fill="{sage_f}"/>')
    parts.append(f'<text x="940" y="390" text-anchor="middle" font-family="{FONT}" font-size="22" font-weight="800" fill="#FFFFFF">MSE = 9.30 × 10⁻⁷</text>')

    parts.append(arrow_right(1126, 320, 1166, red, sw=3.8, head=13))

    # Outlier box
    parts.append(f'<rect x="1170" y="218" width="362" height="206" rx="10" fill="{red_s}" stroke="{red_f}" stroke-width="2.2"/>')
    parts.append(f'<text x="1190" y="250" font-family="{FONT}" font-size="21" font-weight="800" fill="{red}">Outlier: max |x| = 100</text>')
    parts.append(f'<text x="1190" y="283" font-family="{FONT}" font-size="18" font-weight="700" fill="{ink}">Scale s = 1.27</text>')
    parts.append(f'<text x="1190" y="313" font-family="{FONT}" font-size="16.5" font-weight="600" fill="{ink}">INT8: [0, 0, 0, 1, ..., 127]</text>')
    parts.append(f'<text x="1190" y="341" font-family="{FONT}" font-size="15.5" fill="{muted}">11 normal values crushed to {{0, 1}}</text>')
    parts.append(f'<rect x="1190" y="358" width="322" height="48" rx="8" fill="{red_f}"/>')
    parts.append(f'<text x="1351" y="390" text-anchor="middle" font-family="{FONT}" font-size="21.5" font-weight="800" fill="#FFFFFF">MSE = 0.0600 (≈64.5k×)</text>')

    # === BOTTOM-RIGHT PANEL: LLM.INT8() MIXED-PRECISION DECOMPOSITION ===
    parts.append(f'<rect x="732" y="464" width="824" height="380" rx="14" fill="{card}" stroke="{grid}" stroke-width="2"/>')
    parts.append(
        f'<text x="760" y="506" font-family="{FONT}" font-size="26" font-weight="800" fill="{sage}">'
        '3. LLM.int8(): Split Outlier Columns into FP16</text>'
    )
    parts.append(
        f'<text x="760" y="534" font-family="{FONT}" font-size="15.5" fill="{muted}">'
        'Toy 3×5 X · 5×2 W (2/5 outlier cols): naive FP16 MSE 0.7176 → split FP16 MSE 0.0 (study scale: ~0.1% dims)</text>'
    )

    # Input X (3x5 matrix with highlighted outlier columns 1 & 3)
    mx, my, cw, ch = 760, 568, 34, 34
    X_vals = [[2, 45, -1, -17, -1], [0, 12, 3, -63, 2], [-1, 37, -1, -83, 0]]
    parts.append(f'<text x="{mx + 85}" y="{my - 10}" text-anchor="middle" font-family="{FONT}" font-size="16.5" font-weight="700" fill="{ink}">X (3×5, FP16)</text>')
    for r in range(3):
        for c in range(5):
            is_out = c in (1, 3)
            fill = ochre_s if is_out else blue_s
            stroke = ochre if is_out else blue
            tcol = ochre if is_out else ink
            rx, ry = mx + c * cw, my + r * ch
            parts.append(f'<rect x="{rx}" y="{ry}" width="{cw}" height="{ch}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
            parts.append(f'<text x="{rx + cw/2:.1f}" y="{ry + 22:.1f}" text-anchor="middle" font-family="{FONT}" font-size="14" font-weight="700" fill="{tcol}">{X_vals[r][c]}</text>')

    # Legend under X
    parts.append(f'<rect x="760" y="684" width="16" height="16" fill="{blue_s}" stroke="{blue}" stroke-width="1.4"/>')
    parts.append(f'<text x="782" y="698" font-family="{FONT}" font-size="14.5" fill="{ink}">Regular (3 cols)</text>')
    parts.append(f'<rect x="760" y="708" width="16" height="16" fill="{ochre_s}" stroke="{ochre}" stroke-width="1.4"/>')
    parts.append(f'<text x="782" y="722" font-family="{FONT}" font-size="14.5" font-weight="700" fill="{ochre}">Outlier (2 cols)</text>')
    parts.append(f'<text x="760" y="756" font-family="{FONT}" font-size="14.5" fill="{muted}">W (5×2) splits on</text>')
    parts.append(f'<text x="760" y="776" font-family="{FONT}" font-size="14.5" fill="{muted}">matching rows</text>')
    parts.append(f'<text x="760" y="814" font-family="{FONT}" font-size="14.5" font-weight="700" fill="{sage}">In ≥6.7B LMs: ~0.1%</text>')

    # Split paths into 8-bit and 16-bit branches
    parts.append(f'<line x1="934" y1="619" x2="962" y2="619" stroke="{ink}" stroke-width="2.6"/>')
    parts.append(f'<line x1="962" y1="604" x2="962" y2="750" stroke="{ink}" stroke-width="2.6"/>')
    parts.append(arrow_right(962, 604, 996, blue, sw=2.8, head=10))
    parts.append(arrow_right(962, 750, 996, ochre, sw=2.8, head=10))

    # Top branch: 8-bit Vector-Wise Quantization
    parts.append(f'<rect x="998" y="552" width="332" height="122" rx="10" fill="{blue_s}" stroke="{blue}" stroke-width="2"/>')
    parts.append(f'<text x="1014" y="582" font-family="{FONT}" font-size="18" font-weight="800" fill="{blue}">8-bit Vector-Wise Path</text>')
    parts.append(f'<text x="1014" y="609" font-family="{FONT}" font-size="15" fill="{ink}">C_x=[2,3,1], C_w=[1,2]</text>')
    parts.append(f'<text x="1014" y="634" font-family="{FONT}" font-size="15" fill="{ink}">INT8 × INT8 → INT32 accum</text>')
    parts.append(f'<text x="1014" y="659" font-family="{FONT}" font-size="15" font-weight="700" fill="{blue}">Out_i32 ⊙ (C_x ⊗ C_w) / 127²</text>')

    # Bottom branch: 16-bit Outlier Decomposition
    parts.append(f'<rect x="998" y="694" width="332" height="114" rx="10" fill="{ochre_s}" stroke="{ochre}" stroke-width="2"/>')
    parts.append(f'<text x="1014" y="724" font-family="{FONT}" font-size="18" font-weight="800" fill="{ochre}">16-bit Outlier Path</text>')
    parts.append(f'<text x="1014" y="753" font-family="{FONT}" font-size="15" fill="{ink}">X_out (3×2) · W_out (2×2)</text>')
    parts.append(f'<text x="1014" y="782" font-family="{FONT}" font-size="15.5" font-weight="700" fill="{ochre}">Exact FP16 MatMul</text>')

    # Separate non-overlapping shafts into + circle, then horizontal arrow right into Out_FP16 (3x2)
    plus_x, plus_y = 1384, 684
    parts.append(f'<line x1="1330" y1="613" x2="{plus_x}" y2="613" stroke="{blue}" stroke-width="2.8"/>')
    parts.append(arrow_down(plus_x, 613, plus_y - 23, blue, sw=2.8, head=10))
    parts.append(f'<line x1="1330" y1="751" x2="{plus_x}" y2="751" stroke="{ochre}" stroke-width="2.8"/>')
    parts.append(arrow_up(plus_x, 751, plus_y + 23, ochre, sw=2.8, head=10))

    parts.append(f'<circle cx="{plus_x}" cy="{plus_y}" r="22" fill="{bg}" stroke="{ink}" stroke-width="2.8"/>')
    parts.append(f'<text x="{plus_x}" y="{plus_y + 8}" text-anchor="middle" font-family="{FONT}" font-size="28" font-weight="800" fill="{ink}">+</text>')

    parts.append(arrow_right(plus_x + 22, plus_y, 1434, sage, sw=3.0, head=11))
    parts.append(f'<rect x="1436" y="646" width="106" height="76" rx="10" fill="{sage_f}"/>')
    parts.append(f'<text x="1489" y="678" text-anchor="middle" font-family="{FONT}" font-size="18" font-weight="800" fill="#FFFFFF">Out_FP16</text>')
    parts.append(f'<text x="1489" y="704" text-anchor="middle" font-family="{FONT}" font-size="14.5" font-weight="700" fill="#FFFFFF">3×2 · MSE=0</text>')

    # Footer provenance
    parts.append(
        f'<text x="44" y="876" font-family="{FONT}" font-size="14" fill="{muted}">'
        'Sources: CMU ANLP Fall 2025 Lecture 19 (Qwen3-8B, basics.ipynb, NVFP4); Dettmers et al. (2022) LLM.int8(); author-computed FP16 check on toy 3×5 · 5×2 matrix.</text>'
    )
    parts.append("</svg>")
    render_svg_to_png("\n".join(parts), "quantization-precision-and-outlier-split")


def figure_2_outlier_and_perplexity(v: dict) -> None:
    """Matplotlib 2-panel data chart (1600x900): base-10 log MSE markers + Slide 29 fairseq C4 perplexity."""
    with mpl.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(8.0, 4.5), dpi=200, facecolor=PALETTE["background"],
            gridspec_kw={"width_ratios": [1.02, 1.15], "wspace": 0.27},
        )
        fig.subplots_adjust(left=0.095, right=0.975, top=0.80, bottom=0.185)

        fig.text(
            0.032, 0.935,
            "Outliers Inflate INT8 Error by ≈64.5k×; Decomposition Matches FP32 at 13B",
            fontsize=11.6, fontweight="bold", color=PALETTE["ink"],
        )
        fig.text(
            0.032, 0.880,
            "Left: basics.ipynb + author-run controlled MatMul (base-10 log markers)  ·  Right: fairseq LMs C4 validation perplexity (Dettmers et al., 2022)",
            fontsize=7.6, color=PALETTE["muted"],
        )

        # --- LEFT PANEL: Log-scale dumbbell markers (NO bars on log scale) ---
        ax1.set_facecolor(PALETTE["background"])
        o12 = v["outlier_demo_12elem"]
        mm = v["matmul_demos"]
        cats = ["12-elem Absmax\n(basics.ipynb)", "12-elem Zero-pt\n(basics.ipynb)", "8×4×3 MatMul\n(author-run, fixed W)"]
        clean_vals = [o12["absmax_clean_mse"], o12["zp_clean_mse"], mm["author_run_controlled_fixed_W_clean_mse"]]
        out_vals = [o12["absmax_outlier_mse"], o12["zp_outlier_mse"], mm["author_run_controlled_fixed_W_outlier_mse"]]
        ratios = ["≈64.5k×", "≈21.3k×", f"{int(round(mm['author_run_controlled_ratio'])):,}×"]
        xs = np.arange(len(cats))

        for i in range(len(cats)):
            ax1.annotate(
                "", xy=(xs[i], out_vals[i] * 0.66), xytext=(xs[i], clean_vals[i] * 1.55),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["muted"], lw=1.5, mutation_scale=10),
                zorder=2,
            )
            geo_mid = math.sqrt(clean_vals[i] * out_vals[i])
            ax1.text(
                xs[i] + 0.08, geo_mid, ratios[i],
                fontsize=7.8, fontweight="bold", color=PALETTE["terracotta"], va="center",
            )

        ax1.scatter(xs, clean_vals, s=78, marker="o", color=PALETTE["blue"], edgecolor=PALETTE["ink"], linewidth=0.95, zorder=4, label="Clean (no outlier)")
        ax1.scatter(xs, out_vals, s=90, marker="D", color=PALETTE["terracotta_fill"], edgecolor=PALETTE["ink"], linewidth=0.95, zorder=4, label="With 100× / 100.0 outlier")

        for i, (cv, ov) in enumerate(zip(clean_vals, out_vals)):
            c_txt = f"{cv:.2e}" if cv < 1e-4 else f"{cv:.6f}"
            o_txt = f"{ov:.4f}"
            ax1.text(xs[i], cv * 0.42, c_txt, ha="center", va="top", fontsize=7.1, color=PALETTE["blue"], fontweight="bold")
            ax1.text(xs[i], ov * 1.60, o_txt, ha="center", va="bottom", fontsize=7.3, color=PALETTE["terracotta"], fontweight="bold")

        ax1.set_yscale("log", base=10)
        ax1.set_ylim(1.1e-7, 26.0)
        ax1.set_xlim(-0.46, 2.70)
        ax1.set_xticks(xs)
        ax1.set_xticklabels(cats, fontsize=7.3, fontweight="bold")
        ax1.set_ylabel("Mean Squared Error (base-10 log scale)", fontsize=8.4, fontweight="bold")
        ax1.set_title("Vector & Controlled MatMul Error Jump", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax1.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="upper left", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=7.3)

        # --- RIGHT PANEL: Slide 29 C4 Validation Perplexity (fairseq dense Transformers) ---
        ax2.set_facecolor(PALETTE["background"])
        s29 = v["slide29_perplexity"]
        mx = np.arange(len(s29["models"]))

        ax2.plot(mx, s29["int8_absmax"], color=PALETTE["terracotta_fill"], linestyle="--", marker="s", markersize=6.0, lw=2.0, label="Int8 absmax (per-tensor)")
        ax2.plot(mx, s29["int8_absmax_vectorwise"], color=PALETTE["ochre_fill"], linestyle="-.", marker="^", markersize=6.2, lw=1.9, label="Int8 absmax vector-wise")
        ax2.plot(mx, s29["fp32"], color=PALETTE["blue"], linestyle="-", marker="o", markersize=7.0, lw=2.4, label="32-bit Float (baseline)")
        ax2.plot(mx, s29["llm_int8_zeropoint"], color=PALETTE["sage_fill"], linestyle=":", marker="D", markersize=4.8, lw=2.0, label="Zeropoint LLM.int8()")

        ax2.axvline(3.0, color=PALETTE["muted"], linestyle="--", linewidth=1.1, alpha=0.8)
        ax2.text(2.90, 62, "≥6.7B (studied LMs):\noutliers in 100% layers", ha="right", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["muted"])

        ax2.text(0.12, 87.76, "87.76", fontsize=7.4, fontweight="bold", color=PALETTE["terracotta"], va="center")
        ax2.text(0.12, 38.0, "35.84", fontsize=7.1, fontweight="bold", color=PALETTE["ochre"], va="bottom")
        ax2.annotate(
            "125M FP32: 25.65\nLLM.int8(): 25.69",
            xy=(0.0, 24.8), xytext=(0.05, 4.2),
            fontsize=6.8, fontweight="bold", color=PALETTE["blue"],
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue"], lw=1.0),
        )
        ax2.annotate(
            "13B rebound:\n19.08 (vec: 16.48)",
            xy=(4.0, 19.6), xytext=(3.10, 41.0),
            fontsize=7.0, fontweight="bold", color=PALETTE["terracotta"],
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["terracotta"], lw=1.1),
        )
        ax2.annotate(
            "13B FP32 & LLM.int8():\n12.45 (matched)",
            xy=(4.0, 11.9), xytext=(2.85, 3.0), ha="right",
            fontsize=6.9, fontweight="bold", color=PALETTE["sage"],
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["sage"], lw=1.1),
        )

        ax2.set_ylim(0, 96)
        ax2.set_xlim(-0.25, 4.48)
        ax2.set_xticks(mx)
        ax2.set_xticklabels(s29["models"], fontsize=8.2, fontweight="bold")
        ax2.set_xlabel("Model Size (fairseq dense Transformer parameters)", fontsize=8.2, fontweight="bold")
        ax2.set_ylabel("C4 Validation Perplexity (lower is better)", fontsize=8.3, fontweight="bold")
        ax2.set_title("Published C4 Perplexity (Dettmers et al., Table 1)", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax2.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="upper right", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=7.2)

        fig.text(
            0.032, 0.025,
            "Sources: Left from basics.ipynb (12-elem) & author-run controlled MatMul (Slide 26 W, base X vs X[:,1]×100); Right from Dettmers et al. (2022) Table 1 (Slide 29).",
            fontsize=6.7, color=PALETTE["muted"],
        )
        save_mpl_outputs(fig, "outlier-mse-and-perplexity-recovery")


def figure_3_gguf_and_qat(v: dict) -> None:
    """Matplotlib 2-panel measured bar chart (1600x900) with zero baselines, redundant hatching, and clear callout."""
    with mpl.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(8.0, 4.5), dpi=200, facecolor=PALETTE["background"],
            gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.25},
        )
        fig.subplots_adjust(left=0.145, right=0.975, top=0.80, bottom=0.175)

        fig.text(
            0.032, 0.935,
            "Qwen3-8B Q4_K_M Uses 5.03 GB; QAD Restores Nemotron AIME 2024 from 36% to 58%",
            fontsize=11.0, fontweight="bold", color=PALETTE["ink"],
        )
        fig.text(
            0.032, 0.880,
            "Left: Qwen3-8B file sizes vs. 16 GB estimate (zero baseline)  ·  Right: Llama Nemotron Super BF16, PTQ, and QAD (zero baseline)",
            fontsize=7.8, color=PALETTE["muted"],
        )

        # --- LEFT PANEL: Qwen3-8B Storage (Horizontal bars, zero baseline) ---
        ax1.set_facecolor(PALETTE["background"])
        rows = v["qwen3_8b_sizes_gb"]
        ys = np.arange(len(rows))[::-1]
        vals = [r["gb"] for r in rows]
        labels = [r["label"] for r in rows]
        color_map = {
            "baseline": PALETTE["terracotta_fill"],
            "gguf": PALETTE["blue"],
            "bnb": PALETTE["ochre_fill"],
            "gguf_best": PALETTE["sage_fill"],
        }
        hatch_map = {"baseline": "//", "gguf": "", "bnb": "..", "gguf_best": ""}
        colors = [color_map[r["kind"]] for r in rows]
        hatches = [hatch_map[r["kind"]] for r in rows]

        bars = ax1.barh(ys, vals, height=0.62, color=colors, edgecolor=PALETTE["ink"], linewidth=0.85)
        for b, h in zip(bars, hatches):
            if h:
                b.set_hatch(h)

        for y, val in zip(ys, vals):
            lbl = "16.0 GB (~24 GB assumed)" if val == 16.0 else f"{val:.2f} GB"
            ax1.text(val + 0.35, y, lbl, va="center", fontsize=7.2, fontweight="bold", color=PALETTE["ink"])

        ax1.axvline(16.0, color=PALETTE["terracotta"], linestyle="--", linewidth=1.2)
        ax1.text(15.6, 0.15, "16 GB RAM\n(Air / T4)", ha="right", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["terracotta"])

        ax1.set_xlim(0, 24.8)
        ax1.set_yticks(ys)
        ax1.set_yticklabels(labels, fontsize=7.3, fontweight="bold")
        ax1.set_xlabel("Model Storage Size (GB, zero baseline)", fontsize=8.3, fontweight="bold")
        ax1.set_title("Qwen3-8B Footprint Across Formats", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax1.grid(axis="x", color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # --- RIGHT PANEL: Slide 38 NVIDIA Llama Nemotron Super (Grouped bars, zero baseline) ---
        ax2.set_facecolor(PALETTE["background"])
        nem = v["slide38_nemotron_pct"]
        x = np.arange(len(nem["benchmarks"]))
        w = 0.27

        b1 = ax2.bar(x - w, nem["bf16"], width=w, color=PALETTE["blue"], edgecolor=PALETTE["ink"], linewidth=0.85, label="BF16 Baseline")
        b2 = ax2.bar(x, nem["ptq"], width=w, color=PALETTE["terracotta_fill"], edgecolor=PALETTE["ink"], linewidth=0.85, hatch="//", label="PTQ (post-training)")
        b3 = ax2.bar(x + w, nem["qad"], width=w, color=PALETTE["sage_fill"], edgecolor=PALETTE["ink"], linewidth=0.85, hatch="..", label="QAD (quant-aware)")

        for bars_grp in (b1, b2, b3):
            for rect in bars_grp:
                h = rect.get_height()
                ax2.text(rect.get_x() + rect.get_width() / 2.0, h + 1.8, f"{int(round(h))}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=PALETTE["ink"])

        # Shortened callout well clear of Math-500 bars
        ax2.annotate(
            "-22 pp PTQ;\nQAD: 36% to 58%",
            xy=(3.0, 41.5), xytext=(3.12, 82.0), ha="center",
            fontsize=7.0, fontweight="bold", color=PALETTE["terracotta"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["terracotta_soft"], edgecolor=PALETTE["terracotta_fill"], lw=0.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["terracotta"], lw=1.2),
        )

        ax2.set_ylim(0, 114)
        ax2.set_xlim(-0.55, 3.78)
        ax2.set_xticks(x)
        ax2.set_xticklabels(nem["benchmarks"], fontsize=7.9, fontweight="bold")
        ax2.set_ylabel("Evaluation Accuracy (%, zero baseline)", fontsize=8.3, fontweight="bold")
        ax2.set_title("Llama Nemotron Super: PTQ vs. QAD", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax2.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="upper left", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=7.2)

        fig.text(
            0.032, 0.025,
            "Sources: Left from Lecture 19 Slides 3, 4 (unsloth/Qwen3-8B-bnb-4bit), & 32 (Qwen3-8B-GGUF); Right from NVIDIA QAT/QAD chart on Slide 38.",
            fontsize=6.7, color=PALETTE["muted"],
        )
        save_mpl_outputs(fig, "gguf-qat-and-qlora-tradeoffs")


def main() -> None:
    verified = compute_verified_math()
    figure_1_precision_and_outlier_split(verified)
    figure_2_outlier_and_perplexity(verified)
    figure_3_gguf_and_qat(verified)

    manifest = {
        "lecture": "CMU CS11-711 Advanced NLP (Fall 2025) — Lecture 19: Efficiency and Quantization",
        "version": "v1 r2",
        "figures": [
            {
                "png": "quantization-precision-and-outlier-split.png",
                "svg": "quantization-precision-and-outlier-split.svg",
                "generator": "explicit SVG + Chrome headless raster (1600x900)",
                "role": "lead_cover",
                "sources": [
                    "Author synthesis of Lecture 19 Slides 3-4, 9, 11-12, 24-29, 32, 34",
                    "Exact basics.ipynb 12-element absmax outlier demo (≈64.5k× MSE jump)",
                    "Author-computed FP16 output check on Slide 27 3x5 X and 5x2 W (naive 0.7176 vs split 0.0)",
                ],
            },
            {
                "png": "outlier-mse-and-perplexity-recovery.png",
                "svg": "outlier-mse-and-perplexity-recovery.svg",
                "generator": "matplotlib 200dpi (8x4.5 in) -> opaque RGB 1600x900 PNG",
                "role": "outlier_mse_and_perplexity",
                "sources": [
                    "Left: basics.ipynb 12-element vector demos + author-run controlled 8x4x3 MatMul (fixed Slide 26 W, same base X vs X[:,1]*100) on base-10 log markers",
                    "Right: Published Dettmers et al. (2022) Table 1 C4 validation perplexity on fairseq dense Transformers (Slide 29)",
                ],
            },
            {
                "png": "gguf-qat-and-qlora-tradeoffs.png",
                "svg": "gguf-qat-and-qlora-tradeoffs.svg",
                "generator": "matplotlib 200dpi (8x4.5 in) -> opaque RGB 1600x900 PNG",
                "role": "gguf_and_qad_recovery",
                "sources": [
                    "Left: Qwen3-8B storage sizes from Slides 3, 4, and 32 (zero baseline)",
                    "Right: NVIDIA Llama Nemotron Super BF16 vs PTQ vs QAD accuracy from Slide 38 (zero baseline)",
                ],
            },
        ],
        "verified_math": verified,
    }
    (ASSETS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Generated Lecture 19 v1 r2 figures + manifest.json successfully.")


if __name__ == "__main__":
    main()
