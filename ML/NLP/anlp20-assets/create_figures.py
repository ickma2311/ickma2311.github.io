#!/usr/bin/env python3
"""Generate v1 r2 figures and manifest.json for CMU ANLP Lecture 20 (Long Sequence Models).

Outputs in ML/NLP/anlp20-assets/:
1. long-sequence-architectures-and-tradeoffs.{svg,png}  (Lead cover: explicit SVG -> 1600x900 RGB PNG)
2. online-attention-memory-and-time.{svg,png}           (Rabe & Staats 2021 Table 2 TPUv3 benchmarks)
3. rope-scaling-and-ssm-selectivity.{svg,png}           (Constructed RoPE ABF/PI + Selective SSM ZOH demos)
4. manifest.json                                        (Provenance & verified numerical outputs)

Also saves 360px feed-width inspection previews under output/anlp20/feed_360/.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path("/Users/chaoma/projects/ickma2311.github.io")
ASSETS_DIR = REPO / "ML/NLP/anlp20-assets"
FEED_DIR = REPO / "output/anlp20/feed_360"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

PALETTE = {
    "background": "#FAF6EE",
    "card": "#F3EDE1",
    "card_light": "#FBF8F2",
    "ink": "#1F2A2E",
    "muted": "#4E5D64",
    "grid": "#D8D0C1",
    "blue": "#356482",
    "blue_soft": "#E3ECF2",
    "terracotta": "#9F3B2E",
    "terracotta_fill": "#B5493A",
    "terracotta_soft": "#F6E4E1",
    "sage": "#3D5A39",
    "sage_fill": "#4B6B46",
    "sage_soft": "#E5EFE3",
    "ochre": "#82580C",
    "ochre_fill": "#9A6C14",
    "ochre_soft": "#F7EEDB",
    "slate_dark": "#6B6258",
    "white": "#FFFFFF",
}

STYLE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": PALETTE["ink"],
    "axes.linewidth": 0.9,
    "axes.labelcolor": PALETTE["ink"],
    "xtick.color": PALETTE["ink"],
    "ytick.color": PALETTE["ink"],
    "text.color": PALETTE["ink"],
    "figure.facecolor": PALETTE["background"],
    "axes.facecolor": PALETTE["background"],
    "savefig.facecolor": PALETTE["background"],
    "svg.fonttype": "none",
}


def compute_verified_math() -> dict:
    """Recompute every numerical check, lecture benchmark table, and constructed demo."""
    rng = np.random.default_rng(2026)

    # 1. Online softmax exactness verification (Rabe & Staats 2021 / FlashAttention)
    Q = rng.standard_normal((8, 16))
    K = rng.standard_normal((64, 16))
    V = rng.standard_normal((64, 16))
    scale = 1.0 / math.sqrt(16.0)
    scores = (Q @ K.T) * scale
    scores_shift = scores - np.max(scores, axis=1, keepdims=True)
    exact_out = (np.exp(scores_shift) / np.sum(np.exp(scores_shift), axis=1, keepdims=True)) @ V

    m = np.full((8, 1), -np.inf)
    v_star = np.zeros((8, 16))
    s_star = np.zeros((8, 1))
    for i in range(0, 64, 16):
        w_blk = (Q @ K[i : i + 16].T) * scale
        m_new = np.maximum(m, np.max(w_blk, axis=1, keepdims=True))
        exp_prev = np.exp(m - m_new)
        exp_blk = np.exp(w_blk - m_new)
        v_star = exp_prev * v_star + exp_blk @ V[i : i + 16]
        s_star = exp_prev * s_star + np.sum(exp_blk, axis=1, keepdims=True)
        m = m_new
    online_err = float(np.max(np.abs(v_star / s_star - exact_out)))

    # 2. Rabe & Staats (2021) Table 2 (Slide 18) verbatim TPUv3 single-head inference benchmarks
    rabe = {
        "n_exponents": [8, 10, 12, 14, 16, 18, 20],
        "n_values": [2 ** p for p in [8, 10, 12, 14, 16, 18, 20]],
        "n_labels": ["2⁸\n(256)", "2¹⁰\n(1K)", "2¹²\n(4K)", "2¹⁴\n(16K)", "2¹⁶\n(64K)", "2¹⁸\n(256K)", "2²⁰\n(1M)"],
        "io_mb": [0.160, 0.640, 2.5, 10.0, 40.0, 160.0, 640.0],
        "std_mb": [0.270, 4.0, 64.0, 1000.0, None, None, None],  # 1 GB decimal = 1,000 MB; None = OOM
        "mem_eff_mb": [0.270, 4.0, 16.0, 17.0, 21.0, 64.0, 256.0],
        "time_ms": [0.06, 0.11, 0.7, 11.3, 177.0, 2820.0, 45200.0],
        "ratio_16k_decimal_gb": round(1000.0 / 17.0, 2),
        "ratio_16k_binary_gib": round(1024.0 / 17.0, 2),
        "quad_ratios_from_4k": [round(11.3 / 0.7, 2), round(177.0 / 11.3, 2), round(2820.0 / 177.0, 2), round(45200.0 / 2820.0, 2)],
        "early_ratios_256_to_4k": [round(0.11 / 0.06, 2), round(0.7 / 0.11, 2)],
    }

    # 3. Discrete ZOH SSM recurrence vs. global convolution equivalence check
    A = np.array([[-0.5, 0.0], [0.0, -1.2]])
    B = np.array([[1.0], [0.8]])
    C = np.array([[0.7, -0.4]])
    delta = 0.2
    A_bar = np.diag(np.exp(np.diag(A) * delta))
    B_bar = np.linalg.inv(delta * A) @ (A_bar - np.eye(2)) @ (delta * B)
    x_seq = np.array([1.0, -0.5, 2.0, 0.3, -1.2, 0.8])
    h = np.zeros((2, 1))
    y_rec = []
    for xk in x_seq:
        h = A_bar @ h + B_bar * xk
        y_rec.append(float((C @ h)[0, 0]))
    K_bar = [float((C @ np.linalg.matrix_power(A_bar, j) @ B_bar)[0, 0]) for j in range(len(x_seq))]
    y_conv = np.convolve(x_seq, K_bar)[: len(x_seq)]
    ssm_eq_err = float(np.max(np.abs(np.array(y_rec) - y_conv)))

    # 4. Constructed RoPE equal-weight unit-vector alignment envelope (d_k = 128)
    # 64 contiguous 512-token bins covering s in [0, 32768), sampled every 8 tokens inside each bin
    dk = 128
    j = np.arange(dk // 2)
    theta_vanilla = 10000.0 ** (-2.0 * j / dk)
    theta_abf = 500000.0 ** (-2.0 * j / dk)

    def rope_binned_stats(theta: np.ndarray, scale: float = 1.0) -> dict:
        bin_centers, means, p10s, p90s = [], [], [], []
        for b in range(64):
            s_bin = np.arange(b * 512, (b + 1) * 512, 8, dtype=float)
            vals = np.mean(np.cos(np.outer(s_bin / scale, theta)), axis=1)
            bin_centers.append(float((b + 0.5) * 512.0))
            means.append(float(np.mean(vals)))
            p10s.append(float(np.percentile(vals, 10)))
            p90s.append(float(np.percentile(vals, 90)))
        return {"s": bin_centers, "mean": means, "p10": p10s, "p90": p90s}

    rope_van = rope_binned_stats(theta_vanilla, scale=1.0)
    rope_pi = rope_binned_stats(theta_vanilla, scale=4.0)
    rope_abf = rope_binned_stats(theta_abf, scale=1.0)

    # 5. Constructed scalar ZOH SSM selective retention/overwrite demo (24 steps, A=-1, B=1, C=1)
    # Hand-set threshold rule: Delta=2.0 when |x_k| >= 0.5 (target), else Delta=0.02 (filler)
    T = 24
    steps = np.arange(T)
    x_sig = np.array(
        [0.0, 1.0, 0.05, -0.08, 0.06, -0.05, 0.04, -0.06, 0.05,
         -1.0, 0.07, -0.05, 0.06, -0.07, 0.04, -0.05, 0.06,
         0.85, -0.06, 0.05, -0.04, 0.06, -0.05, 0.04]
    )
    is_target = np.abs(x_sig) >= 0.5

    h_lti = np.zeros(T)
    cur = 0.0
    a_lti = math.exp(-0.25)
    b_lti = 1.0 - a_lti
    for k in range(T):
        cur = a_lti * cur + b_lti * x_sig[k]
        h_lti[k] = cur

    h_sel = np.zeros(T)
    cur = 0.0
    for k in range(T):
        d_k = 2.0 if is_target[k] else 0.02
        a_k = math.exp(-d_k)
        b_k = 1.0 - a_k
        cur = a_k * cur + b_k * x_sig[k]
        h_sel[k] = cur

    return {
        "online_softmax_max_abs_err": online_err,
        "rabe_staats_table2": rabe,
        "ssm_rec_vs_conv_max_abs_err": ssm_eq_err,
        "rope_demo": {
            "dk": dk,
            "bin_width_tokens": 512,
            "num_bins": len(rope_van["s"]),
            "at_32k_bin_mean_vanilla": round(rope_van["mean"][-1], 4),
            "at_32k_bin_mean_pi_4x": round(rope_pi["mean"][-1], 4),
            "at_32k_bin_mean_abf_500k": round(rope_abf["mean"][-1], 4),
            "min_p10_vanilla": round(min(rope_van["p10"]), 4),
            "s_grid": rope_van["s"],
            "vanilla": rope_van,
            "pi_4x": rope_pi,
            "abf_500k": rope_abf,
        },
        "ssm_selectivity_demo": {
            "T": T,
            "rule": "Delta=2.0 if |x_k|>=0.5 else 0.02 (A=-1, B=1, C=1); at Delta=2.0, exp(-2)=13.5% old state remains",
            "steps": steps.tolist(),
            "x_sig": x_sig.tolist(),
            "h_lti": [round(float(z), 4) for z in h_lti],
            "h_sel": [round(float(z), 4) for z in h_sel],
            "lti_after_gap_step8": round(float(h_lti[8]), 4),
            "sel_after_gap_step8": round(float(h_sel[8]), 4),
            "sel_after_target2_step9": round(float(h_sel[9]), 4),
        },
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
            "<style>html,body{margin:0;padding:0;width:1600px;height:900px;overflow:hidden;background:#FAF6EE;}"
            "svg{display:block;width:1600px;height:900px;}</style></head><body>"
            f"{svg_text}</body></html>"
        )
        html_path.write_text(html_doc, encoding="utf-8")
        raw_png = Path(tmp) / "shot.png"
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--window-size=1600,900",
            "--force-device-scale-factor=1",
            f"--screenshot={raw_png}",
            f"file://{html_path}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with Image.open(raw_png) as im:
            rgb = im.convert("RGB").crop((0, 0, 1600, 900))
            rgb.save(png_path, format="PNG", dpi=(200, 200), optimize=True)
    make_feed_preview(png_path)


def save_mpl_outputs(fig: mpl.figure.Figure, stem: str) -> None:
    svg_path = ASSETS_DIR / f"{stem}.svg"
    png_path = ASSETS_DIR / f"{stem}.png"
    fig.savefig(svg_path, format="svg", facecolor=PALETTE["background"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp_png = Path(tmp) / "tmp.png"
        fig.savefig(tmp_png, format="png", dpi=200, facecolor=PALETTE["background"])
        with Image.open(tmp_png) as im:
            rgb = im.convert("RGB")
            if rgb.size != (1600, 900):
                rgb = rgb.resize((1600, 900), Image.Resampling.LANCZOS)
            rgb.save(png_path, format="PNG", dpi=(200, 200), optimize=True)
    plt.close(fig)
    make_feed_preview(png_path)


def arrow_poly(x1: float, y1: float, x2: float, y2: float, color: str, stroke: float = 2.6, head: float = 10.0) -> str:
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return ""
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    bx, by = x2 - ux * head, y2 - uy * head
    p1 = f"{x2:.1f},{y2:.1f}"
    p2 = f"{bx + px * head * 0.55:.1f},{by + py * head * 0.55:.1f}"
    p3 = f"{bx - px * head * 0.55:.1f},{by - py * head * 0.55:.1f}"
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" y2="{by:.1f}" '
        f'stroke="{color}" stroke-width="{stroke}" stroke-linecap="round"/>'
        f'<polygon points="{p1} {p2} {p3}" fill="{color}"/>'
    )


def figure_1_long_sequence_cover() -> None:
    """Explicit SVG cover (1600x900) engineered for both full article clarity and ~360px feed legibility."""
    bg = PALETTE["background"]
    card = PALETTE["card"]
    card_l = PALETTE["card_light"]
    ink = PALETTE["ink"]
    muted = PALETTE["muted"]
    grid = PALETTE["grid"]
    blue = PALETTE["blue"]
    blue_s = PALETTE["blue_soft"]
    terra = PALETTE["terracotta"]
    terra_f = PALETTE["terracotta_fill"]
    terra_s = PALETTE["terracotta_soft"]
    sage = PALETTE["sage"]
    sage_f = PALETTE["sage_fill"]
    sage_s = PALETTE["sage_soft"]
    ochre = PALETTE["ochre"]
    ochre_f = PALETTE["ochre_fill"]
    ochre_s = PALETTE["ochre_soft"]
    white = PALETTE["white"]
    FONT = "'Helvetica Neue', Arial, sans-serif"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
        f'<rect width="1600" height="900" fill="{bg}"/>',
        # Feed-legible hero title & subtitle
        f'<text x="44" y="66" font-family="{FONT}" font-size="43" font-weight="800" fill="{ink}">Online Softmax Cuts O(s²) Memory; Mamba Cuts O(s²) Compute</text>',
        f'<text x="44" y="102" font-family="{FONT}" font-size="21" font-weight="500" fill="{muted}">Exact tiled attention evaluates all s² query-key pairs; selective state spaces update a fixed-size state in O(L)</text>',
        f'<line x1="44" y1="118" x2="1556" y2="118" stroke="{grid}" stroke-width="1.6"/>',
    ]

    # --- COLUMN 1: STANDARD ATTENTION WALL ---
    parts.append(f'<rect x="44" y="138" width="486" height="702" rx="14" fill="{card}" stroke="{grid}" stroke-width="1.6"/>')
    parts.append(f'<text x="68" y="182" font-family="{FONT}" font-size="30" font-weight="800" fill="{terra}">1. Standard Attention</text>')
    # Prominent hero badge legible at 360px
    parts.append(f'<rect x="68" y="200" width="438" height="62" rx="10" fill="{terra_f}"/>')
    parts.append(f'<text x="287" y="239" text-anchor="middle" font-family="{FONT}" font-size="25" font-weight="800" fill="{white}">O(bs²h) RAM  ·  O(bs²d) FLOPs</text>')

    # TPUv3 single-head overhead card (explicitly attributed to Rabe & Staats)
    parts.append(f'<rect x="68" y="282" width="438" height="176" rx="10" fill="{terra_s}" stroke="{terra_f}" stroke-width="1.6"/>')
    parts.append(f'<text x="86" y="314" font-family="{FONT}" font-size="20" font-weight="800" fill="{terra}">Single-Head TPUv3 Overhead (Flax)</text>')
    parts.append(f'<text x="86" y="346" font-family="{FONT}" font-size="20" font-weight="700" fill="{ink}">16K tokens: 1,000 MB (1 GB)</text>')
    parts.append(f'<text x="86" y="378" font-family="{FONT}" font-size="21" font-weight="800" fill="{terra}">64K–1M tokens: Out of Memory</text>')
    parts.append(f'<text x="86" y="410" font-family="{FONT}" font-size="16.5" fill="{muted}">Peak overhead above Q, K, V, O tensors</text>')
    parts.append(f'<text x="86" y="436" font-family="{FONT}" font-size="16.5" fill="{muted}">(Rabe &amp; Staats 2021, Table 2 · 1 TPUv3)</text>')

    # A100 Memory Hierarchy (explicitly attributed to FlashAttention)
    parts.append(f'<text x="68" y="492" font-family="{FONT}" font-size="20" font-weight="800" fill="{ink}">GPU Bandwidth Wall (A100, Dao et al.)</text>')
    parts.append(f'<rect x="106" y="508" width="362" height="52" rx="8" fill="{ochre_f}"/>')
    parts.append(f'<text x="287" y="541" text-anchor="middle" font-family="{FONT}" font-size="20" font-weight="800" fill="{white}">SRAM · 19 TB/s (20 MB)</text>')
    parts.append(f'<rect x="68" y="570" width="438" height="54" rx="8" fill="{sage_f}"/>')
    parts.append(f'<text x="287" y="604" text-anchor="middle" font-family="{FONT}" font-size="20" font-weight="800" fill="{white}">HBM · 1.5 TB/s (40 GB · 12.7× slower)</text>')

    # Length extrapolation card (explicit two-checkpoint comparison)
    parts.append(f'<rect x="68" y="644" width="438" height="174" rx="10" fill="{card_l}" stroke="{grid}" stroke-width="1.5"/>')
    parts.append(f'<text x="86" y="676" font-family="{FONT}" font-size="20" font-weight="800" fill="{ink}">1K–128K Retrieval (Fu et al. 2024)</text>')
    parts.append(f'<text x="86" y="712" font-family="{FONT}" font-size="19.5" font-weight="700" fill="{terra}">32K checkpoint (Together): 27.9%</text>')
    parts.append(f'<text x="86" y="746" font-family="{FONT}" font-size="19.5" font-weight="800" fill="{sage}">80K checkpoint (Fu et al.): 88.0%</text>')
    parts.append(f'<text x="86" y="778" font-family="{FONT}" font-size="16" fill="{muted}">Domain-balanced upsampling + RoPE ABF</text>')
    parts.append(f'<text x="86" y="802" font-family="{FONT}" font-size="16" fill="{muted}">(two separate 7B checkpoints on same grid)</text>')

    # --- COLUMN 2: ONLINE SOFTMAX + FLASHATTENTION + RING ---
    parts.append(f'<rect x="557" y="138" width="486" height="702" rx="14" fill="{card}" stroke="{grid}" stroke-width="1.6"/>')
    parts.append(f'<text x="581" y="182" font-family="{FONT}" font-size="30" font-weight="800" fill="{blue}">2. Online Softmax &amp; Ring</text>')
    # Prominent hero badge legible at 360px
    parts.append(f'<rect x="581" y="200" width="438" height="62" rx="10" fill="{blue}"/>')
    parts.append(f'<text x="800" y="239" text-anchor="middle" font-family="{FONT}" font-size="25" font-weight="800" fill="{white}">O(bsd) RAM  ·  O(bs²d) FLOPs</text>')

    # Tiled Online Softmax card
    parts.append(f'<rect x="581" y="282" width="438" height="248" rx="10" fill="{blue_s}" stroke="{blue}" stroke-width="1.6"/>')
    parts.append(f'<text x="599" y="314" font-family="{FONT}" font-size="20" font-weight="800" fill="{blue}">Tiled Running-Max Softmax</text>')
    parts.append(f'<text x="599" y="346" font-family="{FONT}" font-size="18.5" font-weight="700" fill="{ink}">Stream KV blocks; never store s × s</text>')
    parts.append(f'<text x="599" y="378" font-family="{FONT}" font-size="18" font-weight="700" fill="{ink}">Update (m_t, v*_t, s*_t) → Out = v*_T / s*_T</text>')
    parts.append(f'<line x1="599" y1="396" x2="1001" y2="396" stroke="{blue}" stroke-width="1" opacity="0.35"/>')
    parts.append(f'<text x="599" y="424" font-family="{FONT}" font-size="17.5" font-weight="800" fill="{sage}">TPUv3 1-Head Overhead (Rabe &amp; Staats):</text>')
    parts.append(f'<text x="599" y="454" font-family="{FONT}" font-size="20" font-weight="800" fill="{ink}">16K: 17 MB (59× less) · 1M: 256 MB</text>')
    parts.append(f'<text x="599" y="484" font-family="{FONT}" font-size="16.5" fill="{muted}">(below 640 MB I/O at 1M; FlashAttention</text>')
    parts.append(f'<text x="599" y="508" font-family="{FONT}" font-size="16.5" fill="{muted}">fuses this tiled loop inside GPU SRAM)</text>')

    # Ring Attention box
    parts.append(f'<rect x="581" y="548" width="438" height="270" rx="10" fill="{card_l}" stroke="{grid}" stroke-width="1.5"/>')
    parts.append(f'<text x="599" y="580" font-family="{FONT}" font-size="20" font-weight="800" fill="{blue}">Ring Attention (Context Parallelism)</text>')
    parts.append(f'<text x="599" y="608" font-family="{FONT}" font-size="17" fill="{muted}">Pin local Q_r; circulate KV blocks around ring</text>')

    # 4-GPU KV Ring diagram with crisp fonts
    gpu_boxes = [
        (736, 622, 128, 44, "GPU 2 (Q₂)", blue_s, blue),
        (874, 682, 128, 44, "GPU 3 (Q₃)", sage_s, sage_f),
        (736, 738, 128, 44, "GPU 4 (Q₄)", ochre_s, ochre_f),
        (598, 682, 128, 44, "GPU 1 (Q₁)", terra_s, terra_f),
    ]
    for gx, gy, gw, gh, glabel, gfill, gstroke in gpu_boxes:
        parts.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" rx="8" fill="{gfill}" stroke="{gstroke}" stroke-width="1.8"/>')
        parts.append(f'<text x="{gx + gw/2:.1f}" y="{gy + 28}" text-anchor="middle" font-family="{FONT}" font-size="17" font-weight="800" fill="{ink}">{glabel}</text>')

    # Clean ring arrows with explicit polygon heads
    parts.append(f'<polyline points="662,682 662,644 736,644" fill="none" stroke="{ink}" stroke-width="2.2"/>')
    parts.append('<polygon points="736,644 725,638 725,650" fill="#1F2A2E"/>')
    parts.append(f'<polyline points="864,644 938,644 938,682" fill="none" stroke="{ink}" stroke-width="2.2"/>')
    parts.append('<polygon points="938,682 932,671 944,671" fill="#1F2A2E"/>')
    parts.append(f'<polyline points="938,726 938,760 864,760" fill="none" stroke="{ink}" stroke-width="2.2"/>')
    parts.append('<polygon points="864,760 875,754 875,766" fill="#1F2A2E"/>')
    parts.append(f'<polyline points="736,760 662,760 662,726" fill="none" stroke="{ink}" stroke-width="2.2"/>')
    parts.append('<polygon points="662,726 656,737 668,737" fill="#1F2A2E"/>')
    parts.append(f'<text x="800" y="710" text-anchor="middle" font-family="{FONT}" font-size="17" font-weight="800" fill="{muted}">KV Ring</text>')
    parts.append(f'<text x="800" y="806" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="800" fill="{terra}">Caveat: Exact compute stays quadratic O(s²)</text>')

    # --- COLUMN 3: S4 -> MAMBA (SELECTIVE SSMs) ---
    parts.append(f'<rect x="1070" y="138" width="486" height="702" rx="14" fill="{card}" stroke="{grid}" stroke-width="1.6"/>')
    parts.append(f'<text x="1094" y="182" font-family="{FONT}" font-size="30" font-weight="800" fill="{sage}">3. S4 → Mamba (SSMs)</text>')
    # Prominent hero badge legible at 360px
    parts.append(f'<rect x="1094" y="200" width="438" height="62" rx="10" fill="{sage_f}"/>')
    parts.append(f'<text x="1313" y="239" text-anchor="middle" font-family="{FONT}" font-size="25" font-weight="800" fill="{white}">O(L) Compute  ·  O(1) State</text>')

    # ZOH Recurrence card
    parts.append(f'<rect x="1094" y="282" width="438" height="122" rx="10" fill="{card_l}" stroke="{grid}" stroke-width="1.5"/>')
    parts.append(f'<text x="1112" y="314" font-family="{FONT}" font-size="20" font-weight="800" fill="{ink}">Discrete ZOH State Recurrence</text>')
    parts.append(f'<text x="1112" y="348" font-family="{FONT}" font-size="20" font-weight="800" fill="{sage}">h_k = Ā h_(k-1) + B̄ x_k,   y_k = C h_k</text>')
    parts.append(f'<text x="1112" y="382" font-family="{FONT}" font-size="17" font-weight="700" fill="{blue}">Ā = exp(ΔA)  ·  fixed state DN per layer</text>')

    # S4 card
    parts.append(f'<rect x="1094" y="422" width="438" height="132" rx="10" fill="{blue_s}" stroke="{blue}" stroke-width="1.6"/>')
    parts.append(f'<text x="1112" y="454" font-family="{FONT}" font-size="20" font-weight="800" fill="{blue}">S4 (Time-Invariant + HiPPO A)</text>')
    parts.append(f'<text x="1112" y="486" font-family="{FONT}" font-size="18.5" font-weight="700" fill="{ink}">Train: O(L log L) FFT global conv</text>')
    parts.append(f'<text x="1112" y="514" font-family="{FONT}" font-size="18.5" font-weight="700" fill="{ink}">Infer: O(1)-state RNN step</text>')
    parts.append(f'<text x="1112" y="542" font-family="{FONT}" font-size="17" font-weight="700" fill="{terra}">Limit: static kernel cannot filter content</text>')

    # Arrow from S4 to Mamba
    parts.append(arrow_poly(1313, 554, 1313, 588, sage, stroke=2.8, head=11.0))

    # Mamba / S6 card
    parts.append(f'<rect x="1094" y="588" width="438" height="230" rx="10" fill="{sage_s}" stroke="{sage_f}" stroke-width="1.8"/>')
    parts.append(f'<text x="1112" y="620" font-family="{FONT}" font-size="21" font-weight="800" fill="{sage}">Mamba / S6 (Selective SSM)</text>')
    parts.append(f'<text x="1112" y="652" font-family="{FONT}" font-size="19.5" font-weight="800" fill="{ink}">Input-dependent B(x), C(x), Δ(x)</text>')
    parts.append(f'<text x="1112" y="684" font-family="{FONT}" font-size="18" fill="{ink}">• Large Δ(x): write target into state</text>')
    parts.append(f'<text x="1112" y="712" font-family="{FONT}" font-size="18" fill="{ink}">• Small Δ(x): Ā → I, ignore filler</text>')
    parts.append(f'<text x="1112" y="744" font-family="{FONT}" font-size="18.5" font-weight="800" fill="{ochre}">Train: O(L) parallel associative scan</text>')
    parts.append(f'<text x="1112" y="776" font-family="{FONT}" font-size="17.5" font-weight="700" fill="{sage}">DNA (HG38) &amp; Audio: scales to ~10⁶ tokens</text>')
    parts.append(f'<text x="1112" y="802" font-family="{FONT}" font-size="16" fill="{muted}">Inside gated Conv → SiLU → S6 block</text>')

    # Footer
    parts.append(
        f'<text x="44" y="874" font-family="{FONT}" font-size="15.5" fill="{muted}">'
        'Sources: CMU ANLP Fall 2025 Lecture 20 — Rabe &amp; Staats (2021, 1-head TPUv3), Dao et al. (2022, A100), Liu et al. (2023), Fu et al. (2024), Gu et al. (2021), Gu &amp; Dao (2023).'
        '</text>'
    )
    parts.append("</svg>")
    render_svg_to_png("\n".join(parts), "long-sequence-architectures-and-tradeoffs")


def figure_2_rabe_staats_benchmarks(v: dict) -> None:
    """Matplotlib 2-panel measured TPUv3 benchmark (Rabe & Staats 2021 Table 2, Slide 18)."""
    with mpl.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(8.0, 4.5), dpi=200, facecolor=PALETTE["background"],
            gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.27},
        )
        fig.subplots_adjust(left=0.095, right=0.975, top=0.79, bottom=0.185)

        fig.text(
            0.032, 0.935,
            "Online Softmax Cuts 16K Attention Overhead 59× and Scales Exact Attention to 1M Tokens",
            fontsize=11.0, fontweight="bold", color=PALETTE["ink"],
        )
        fig.text(
            0.032, 0.880,
            "Published single-head TPUv3 inference benchmarks (Rabe & Staats 2021, Table 2)  ·  Log scales with markers (no bars)",
            fontsize=7.6, color=PALETTE["muted"],
        )

        rs = v["rabe_staats_table2"]
        xs = np.arange(len(rs["n_exponents"]))

        # --- LEFT PANEL: Memory overhead (base-10 log, markers & lines, separate top OOM status strip) ---
        ax1.set_facecolor(PALETTE["background"])
        std_x = [i for i, val in enumerate(rs["std_mb"]) if val is not None]
        std_y = [val for val in rs["std_mb"] if val is not None]
        oom_x = [i for i, val in enumerate(rs["std_mb"]) if val is None]

        # Separate categorical OOM status strip above 1,800 MB divider so crosses are not misread as numeric values
        ax1.axhspan(2200.0, 9500.0, facecolor=PALETTE["terracotta_soft"], alpha=0.75, zorder=1)
        ax1.axhline(2200.0, color=PALETTE["terracotta_fill"], linestyle=":", linewidth=1.0, zorder=2)
        ax1.text(-0.26, 4600.0, "Status:\nOOM (Flax)", ha="left", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["terracotta"], zorder=4)

        ax1.plot(std_x, std_y, color=PALETTE["terracotta_fill"], linestyle="--", marker="s", markersize=6.2, lw=2.1, label="Standard attention overhead (Flax)", zorder=3)
        ax1.plot(xs, rs["mem_eff_mb"], color=PALETTE["sage_fill"], linestyle="-", marker="o", markersize=6.4, lw=2.3, label="Memory-efficient attention", zorder=3)
        ax1.plot(xs, rs["io_mb"], color=PALETTE["blue"], linestyle=":", marker="^", markersize=5.5, lw=1.8, label="Inputs & outputs (Q, K, V, O)", zorder=3)

        for ox in oom_x:
            ax1.scatter([ox], [4600.0], marker="X", s=62, color=PALETTE["terracotta"], zorder=5)

        # Place 16K callout cleanly in open upper-left whitespace without covering the dashed standard line
        ax1.annotate(
            "16K: 1,000 MB vs 17 MB\n(58.8× lower overhead)",
            xy=(3.0, 17.0), xytext=(-0.22, 310.0),
            fontsize=6.9, fontweight="bold", color=PALETTE["sage"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["sage_soft"], edgecolor=PALETTE["sage_fill"], lw=0.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["sage"], lw=1.2, connectionstyle="arc3,rad=0.18"),
            zorder=6,
        )
        ax1.text(3.0, 1180.0, "1 GB", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["terracotta"])
        ax1.text(6.0, 145.0, "256 MB", ha="center", va="top", fontsize=7.0, fontweight="bold", color=PALETTE["sage"])
        ax1.text(6.0, 760.0, "640 MB", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["blue"])

        ax1.set_yscale("log", base=10)
        ax1.set_ylim(0.10, 9500.0)
        ax1.set_yticks([0.1, 1.0, 10.0, 100.0, 1000.0])
        ax1.set_xlim(-0.35, 6.45)
        ax1.set_xticks(xs)
        ax1.set_xticklabels(rs["n_labels"], fontsize=7.0, fontweight="bold")
        ax1.set_xlabel("Sequence Length n (tokens)", fontsize=8.3, fontweight="bold")
        ax1.set_ylabel("Memory Footprint (MB, base-10 log)", fontsize=8.2, fontweight="bold")
        ax1.set_title("Peak Memory Overhead (Above I/O)", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax1.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="lower right", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=6.7)

        # --- RIGHT PANEL: TPUv3 Compute Time (base-2 log x, base-10 log y, 2.4x offset O(n^2) slope guide) ---
        ax2.set_facecolor(PALETTE["background"])
        n_vals = np.array(rs["n_values"], dtype=float)
        t_ms = np.array(rs["time_ms"], dtype=float)

        ref_n = n_vals[2:]
        ref_t = 2.4 * 11.3 * (ref_n / (2 ** 14)) ** 2
        ax2.plot(ref_n, ref_t, color=PALETTE["ochre_fill"], linestyle="--", lw=1.7, label="O(n²) slope guide (2.4× offset)")
        ax2.plot(n_vals, t_ms, color=PALETTE["blue"], linestyle="-", marker="D", markersize=6.0, lw=2.3, label="TPUv3 runtime (memory-eff.)")

        ann_pts = [
            (0, "0.06 ms", (12, 10)),
            (2, "0.7 ms", (-20, 8)),
            (3, "11.3 ms", (22, -11)),
            (4, "177 ms", (22, -10)),
            (5, "2.82 s", (20, -10)),
            (6, "45.2 s", (-30, 4)),
        ]
        for idx, txt, off in ann_pts:
            ax2.annotate(
                txt, xy=(n_vals[idx], t_ms[idx]), xytext=off, textcoords="offset points",
                fontsize=6.9, fontweight="bold", color=PALETTE["blue"], ha="center",
            )

        ax2.text(
            2 ** 20.5, 0.075,
            "4K to 1M: 4× length yields 15.7–16.1× time\n(quadratic regime; 256 to 4K is 1.8–6.4×)",
            ha="right", va="bottom",
            fontsize=6.6, fontweight="bold", color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["ochre_soft"], edgecolor=PALETTE["ochre_fill"], lw=0.9),
        )

        ax2.set_xscale("log", base=2)
        ax2.set_yscale("log", base=10)
        ax2.set_xlim(2 ** 7.2, 2 ** 21.0)
        ax2.set_ylim(0.025, 140000.0)
        ax2.set_xticks(n_vals)
        ax2.set_xticklabels(["2⁸", "2¹⁰", "2¹²", "2¹⁴", "2¹⁶", "2¹⁸", "2²⁰"], fontsize=7.6, fontweight="bold")
        ax2.set_xlabel("Sequence Length n (base-2 log)", fontsize=8.3, fontweight="bold")
        ax2.set_ylabel("TPUv3 Compute Time (ms, base-10 log)", fontsize=8.2, fontweight="bold")
        ax2.set_title("Exact Attention Runtime Still Scales O(n²)", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax2.grid(True, which="major", color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="upper left", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=6.9)

        fig.text(
            0.032, 0.025,
            "Source: Rabe & Staats (2021) Table 2 (CMU ANLP Lecture 20, Slide 18; 1 attention head on 1 TPUv3). Top shaded strip marks categorical OOM failures (not measured MB).",
            fontsize=6.4, color=PALETTE["muted"],
        )
        save_mpl_outputs(fig, "online-attention-memory-and-time")


def figure_3_rope_and_ssm_demo(v: dict) -> None:
    """Matplotlib 2-panel constructed mathematical demonstration (RoPE ABF/PI + Selective SSM ZOH)."""
    with mpl.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(8.0, 4.5), dpi=200, facecolor=PALETTE["background"],
            gridspec_kw={"width_ratios": [1.0, 1.05], "wspace": 0.26},
        )
        fig.subplots_adjust(left=0.09, right=0.975, top=0.79, bottom=0.185)

        fig.text(
            0.032, 0.935,
            "Higher RoPE Base Slows Average Decay; Input-Dependent Δ Gives Selective Memory",
            fontsize=10.8, fontweight="bold", color=PALETTE["ink"],
        )
        fig.text(
            0.032, 0.880,
            "Constructed demos  ·  Left: Equal-weight RoPE alignment (d_k=128)  ·  Right: Scalar ZOH SSM (A=-1, B=1, C=1; Δ=2.0 if |x_k|>=0.5 else 0.02)",
            fontsize=7.3, color=PALETTE["muted"],
        )

        # --- LEFT PANEL: Constructed RoPE decay curves (512-token bin mean + 10th-90th band) ---
        ax1.set_facecolor(PALETTE["background"])
        rp = v["rope_demo"]
        s_k = np.array(rp["s_grid"]) / 1000.0
        ax1.axhline(0.0, color=PALETTE["muted"], linewidth=0.9, linestyle="-", alpha=0.6)

        ax1.fill_between(s_k, rp["abf_500k"]["p10"], rp["abf_500k"]["p90"], color=PALETTE["sage_fill"], alpha=0.14)
        ax1.fill_between(s_k, rp["pi_4x"]["p10"], rp["pi_4x"]["p90"], color=PALETTE["ochre_fill"], alpha=0.14)
        ax1.fill_between(s_k, rp["vanilla"]["p10"], rp["vanilla"]["p90"], color=PALETTE["blue"], alpha=0.14)

        ax1.plot(s_k, rp["abf_500k"]["mean"], color=PALETTE["sage_fill"], linestyle="-", lw=2.3, label="RoPE ABF (b = 500,000)")
        ax1.plot(s_k, rp["pi_4x"]["mean"], color=PALETTE["ochre_fill"], linestyle="-.", lw=2.0, label="Position Interp. (4× period)")
        ax1.plot(s_k, rp["vanilla"]["mean"], color=PALETTE["blue"], linestyle="--", lw=1.9, label="Vanilla RoPE (b = 10,000)")

        ax1.annotate(
            f"32K last-bin mean: ABF {rp['at_32k_bin_mean_abf_500k']:.2f}\nvs Vanilla {rp['at_32k_bin_mean_vanilla']:.2f}, PI {rp['at_32k_bin_mean_pi_4x']:.2f}",
            xy=(s_k[-1], rp["at_32k_bin_mean_abf_500k"]), xytext=(13.5, 0.56),
            fontsize=6.7, fontweight="bold", color=PALETTE["sage"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["sage_soft"], edgecolor=PALETTE["sage_fill"], lw=0.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["sage"], lw=1.1),
        )

        ax1.set_xlim(0, 33.5)
        ax1.set_ylim(-0.23, 0.96)  # Extends below min p10 (-0.1919) so zero data is clipped
        ax1.set_xlabel("Relative Token Distance s (thousands)", fontsize=8.3, fontweight="bold")
        ax1.set_ylabel("Equal-Weight Mean (512-tok bin, 10–90% band)", fontsize=7.4, fontweight="bold")
        ax1.set_title("Constructed RoPE Alignment Envelope", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax1.grid(True, color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="upper right", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=6.9)

        # --- RIGHT PANEL: Constructed Selective SSM vs Fixed-Delta S4 ---
        ax2.set_facecolor(PALETTE["background"])
        sd = v["ssm_selectivity_demo"]
        steps = np.array(sd["steps"])
        x_sig = np.array(sd["x_sig"])
        h_lti = np.array(sd["h_lti"])
        h_sel = np.array(sd["h_sel"])

        for idx in [1, 9, 17]:
            ax2.axvline(idx, color=PALETTE["ochre_fill"], linestyle=":", linewidth=1.2, alpha=0.75)

        ax2.axhline(0.0, color=PALETTE["muted"], linewidth=0.9, alpha=0.55)
        markerline, stemlines, _ = ax2.stem(
            steps, x_sig, linefmt=PALETTE["slate_dark"], markerfmt="o", basefmt=" ",
            label="Input x_k (targets |x_k|>=0.5 + filler)",
        )
        plt.setp(markerline, color=PALETTE["slate_dark"], markersize=4.6)
        plt.setp(stemlines, color=PALETTE["slate_dark"], linewidth=1.1, alpha=0.75)

        ax2.plot(steps, h_lti, color=PALETTE["terracotta_fill"], linestyle="--", marker="s", markersize=4.4, lw=1.9, label="Fixed Δ=0.25 (LTI / S4-style)")
        ax2.plot(steps, h_sel, color=PALETTE["sage_fill"], linestyle="-", marker="D", markersize=4.6, lw=2.3, label="Rule Δ(x_k) (Selective / S6-style)")

        ax2.annotate(
            f"Held across gap:\nS6={sd['sel_after_gap_step8']:.2f} vs LTI={sd['lti_after_gap_step8']:.2f}",
            xy=(8, sd["sel_after_gap_step8"]), xytext=(2.2, 0.96),
            fontsize=6.8, fontweight="bold", color=PALETTE["sage"],
            bbox=dict(boxstyle="round,pad=0.24", facecolor=PALETTE["sage_soft"], edgecolor=PALETTE["sage_fill"], lw=0.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["sage"], lw=1.1),
        )
        ax2.annotate(
            "Target 2 (-1.0)\nstrongly updates state",
            xy=(9.0, h_sel[9]), xytext=(10.2, -0.44),
            fontsize=6.5, fontweight="bold", color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["ochre_soft"], edgecolor=PALETTE["ochre_fill"], lw=0.8),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ochre"], lw=1.0),
        )

        ax2.set_xlim(-0.6, 23.6)
        ax2.set_ylim(-1.25, 1.32)
        ax2.set_xlabel("Discrete Token Step k", fontsize=8.3, fontweight="bold")
        ax2.set_ylabel("Input x_k & Latent State h_k", fontsize=8.3, fontweight="bold")
        ax2.set_title("Constructed ZOH SSM: Fixed vs. Selective Δ", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax2.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="lower right", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=6.5)

        fig.text(
            0.032, 0.025,
            "Note: Constructed mathematical demonstrations (Slides 26–27 RoPE θ_j=b^(-2j/d_k), θ_0=1 fixed; Slides 41 & 49 ZOH scalar target-overwrite rule, not multi-token copying).",
            fontsize=6.3, color=PALETTE["muted"],
        )
        save_mpl_outputs(fig, "rope-scaling-and-ssm-selectivity")


def main() -> None:
    verified = compute_verified_math()
    figure_1_long_sequence_cover()
    figure_2_rabe_staats_benchmarks(verified)
    figure_3_rope_and_ssm_demo(verified)

    compact = dict(verified)
    compact["rope_demo"] = {
        k: v for k, v in verified["rope_demo"].items()
        if k not in ("s_grid", "vanilla", "pi_4x", "abf_500k")
    }

    manifest = {
        "lecture": "CMU CS11-711 Advanced NLP (Fall 2025) — Lecture 20: Long Sequence Models",
        "version": "v1 r2",
        "figures": [
            {
                "png": "long-sequence-architectures-and-tradeoffs.png",
                "svg": "long-sequence-architectures-and-tradeoffs.svg",
                "generator": "explicit SVG + Chrome headless raster (1600x900)",
                "role": "lead_cover",
                "sources": [
                    "Author synthesis of Lecture 20 Slides 12-27, 38-54",
                    "Single-head TPUv3 overhead (Rabe & Staats 2021, Table 2, Slide 18) separated from A100 SRAM/HBM hierarchy (FlashAttention, Dao et al. 2022, Slides 14 & 19)",
                    "Two-checkpoint retrieval comparison (Fu et al. 2024, Slide 25); S4 & Mamba S6 algorithms (Slides 46, 49, 51)",
                ],
            },
            {
                "png": "online-attention-memory-and-time.png",
                "svg": "online-attention-memory-and-time.svg",
                "generator": "matplotlib 200dpi (8x4.5 in) -> opaque RGB 1600x900 PNG",
                "role": "rabe_staats_tpu_benchmarks",
                "sources": [
                    "Published single-head TPUv3 inference benchmarks transcribed verbatim from Rabe & Staats (2021) Table 2 (Slide 18)",
                    "Categorical OOM strip separates unmeasured failures from numeric base-10 log memory axis",
                ],
            },
            {
                "png": "rope-scaling-and-ssm-selectivity.png",
                "svg": "rope-scaling-and-ssm-selectivity.svg",
                "generator": "matplotlib 200dpi (8x4.5 in) -> opaque RGB 1600x900 PNG",
                "role": "constructed_rope_and_ssm_demo",
                "sources": [
                    "Constructed equal-weight RoPE alignment demo (Slides 26-27 equations, d_k=128, 512-token bins, 10th-90th percentile bands)",
                    "Constructed scalar ZOH SSM retention/overwrite demo (Slides 41 & 49 equations, A=-1, B=1, C=1, hand-set rule Delta=2.0 if |x_k|>=0.5 else 0.02)",
                ],
            },
        ],
        "verified_math": compact,
    }
    (ASSETS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Generated Lecture 20 v1 r2 figures + manifest.json successfully.")


if __name__ == "__main__":
    main()
