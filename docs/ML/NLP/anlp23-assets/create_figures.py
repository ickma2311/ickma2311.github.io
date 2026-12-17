#!/usr/bin/env python3
"""Generate publication-ready figures (v1 r2) for CMU Advanced NLP Lecture 23 (Class #27):
Advanced Modeling — Diffusion Language Models (Sahoo et al. 2024 MDLM; Gong et al. 2024 DiffuLLaMA).

Outputs (1600x900 opaque RGB PNG + editable SVG + manifest.json):
1. masked-diffusion-and-ar-adaptation.{svg,png}           (Lead social cover diagram)
2. mdlm-perplexity-and-schedule-ablation.{svg,png}        (Sahoo et al. Tables 1, 8, 9, 11)
3. diffullama-adaptation-and-decoding-crossover.{svg,png} (Gong et al. Tables 3, 10)
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
FEED_DIR = REPO_ROOT / "output" / "anlp23" / "feed_360"
FEED_DIR.mkdir(parents=True, exist_ok=True)

# Warm scientific textbook palette (audited for WCAG >= 4.5:1 normal-text on #FAF6EE)
BG = "#FAF6EE"
CARD_BG = "#FFFDF8"
SOFT_BLUE = "#EAF1F6"
SOFT_RED = "#F8ECEA"
SOFT_GREEN = "#EDF3EC"
SOFT_GOLD = "#FBF3E1"
INK = "#1F2A2E"
MUTED = "#4D5B61"
BORDER = "#D4CBB8"
STEEL = "#2B5975"
TERRACOTTA = "#A63D2F"
SAGE = "#3D5E38"
OCHRE = "#8B620F"
SLATE = "#526067"

FONT_FAMILY = "Helvetica Neue, Helvetica, Arial, sans-serif"
MPL_FONT = "DejaVu Sans"


def render_svg_to_png(svg_path: pathlib.Path, png_path: pathlib.Path, width: int = 1600, height: int = 900) -> None:
    """Rasterize SVG to opaque RGB PNG via headless Chrome and enforce exact 1600x900 RGB mode."""
    svg_text = svg_path.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        html_path = pathlib.Path(tmp) / "render.html"
        html_doc = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<style>html,body{{margin:0;padding:0;width:{width}px;height:{height}px;overflow:hidden;background:{BG};}}"
            f"svg{{display:block;width:{width}px;height:{height}px;}}</style></head><body>"
            f"{svg_text}</body></html>"
        )
        html_path.write_text(html_doc, encoding="utf-8")
        raw_png = pathlib.Path(tmp) / "shot.png"
        subprocess.run(
            [
                CHROME_BIN, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                f"--window-size={width},{height}", "--force-device-scale-factor=1",
                f"--screenshot={raw_png}", f"file://{html_path}",
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        with Image.open(raw_png) as im:
            im.convert("RGB").crop((0, 0, width, height)).save(png_path, format="PNG", dpi=(200, 200), optimize=True)


def make_feed_preview(png_path: pathlib.Path, target_w: int = 360) -> pathlib.Path:
    im = Image.open(png_path).convert("RGB")
    target_h = round(im.height * target_w / im.width)
    small = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    out = FEED_DIR / f"{png_path.stem}_360.png"
    small.save(out, format="PNG")
    return out


def build_figure_1_cover() -> dict:
    """Figure 1 (Lead Cover): Simplified, high-legibility MDLM + AR Adaptation diagram (crisp at 1600x900 & 360px)."""
    svg_path = OUT_DIR / "masked-diffusion-and-ar-adaptation.svg"
    png_path = OUT_DIR / "masked-diffusion-and-ar-adaptation.png"

    def arrow_right(x1: float, y: float, x2: float, color: str = INK, sw: float = 2.8) -> str:
        ax = x2 - 12
        return (
            f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{ax:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="{sw}"/>'
            f'<polygon points="{x2:.1f},{y:.1f} {ax:.1f},{y-6:.1f} {ax:.1f},{y+6:.1f}" fill="{color}"/>'
        )

    def arrow_down(x: float, y1: float, y2: float, color: str = INK, sw: float = 2.8) -> str:
        ay = y2 - 11
        return (
            f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{ay:.1f}" stroke="{color}" stroke-width="{sw}"/>'
            f'<polygon points="{x:.1f},{y2:.1f} {x-6:.1f},{ay:.1f} {x+6:.1f},{ay:.1f}" fill="{color}"/>'
        )

    def token_row(x0: float, y0: float, toks: list[tuple[str, bool]], label: str) -> str:
        parts = [
            f'<text x="{x0}" y="{y0+30}" font-family="{FONT_FAMILY}" font-size="20" font-weight="700" fill="{INK}">{label}</text>',
        ]
        bx = x0 + 96
        for tok, is_mask in toks:
            fill = SOFT_RED if is_mask else CARD_BG
            stroke = TERRACOTTA if is_mask else STEEL
            tcol = TERRACOTTA if is_mask else INK
            parts.append(
                f'<rect x="{bx}" y="{y0}" width="108" height="46" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2.2"/>'
                f'<text x="{bx+54}" y="{y0+30}" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="20" font-weight="700" fill="{tcol}">{tok}</text>'
            )
            bx += 118
        return "\n".join(parts)

    def attn_matrix(x0: float, y0: float, title: str, mode: str, accent: str) -> str:
        cell = 30
        parts = [
            f'<text x="{x0 + 2*cell}" y="{y0 - 11}" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="18" font-weight="700" fill="{accent}">{title}</text>'
        ]
        for r in range(4):
            for c in range(4):
                if mode == "causal":
                    fill = STEEL if c <= r else "#EDE8DC"
                elif mode == "anneal":
                    if c <= r:
                        fill = STEEL
                    elif (r, c) in {(0, 1), (1, 2), (2, 3), (0, 2)}:
                        fill = OCHRE
                    else:
                        fill = "#EDE8DC"
                else:
                    fill = SAGE
                parts.append(
                    f'<rect x="{x0 + c*cell}" y="{y0 + r*cell}" width="{cell-3}" height="{cell-3}" rx="3" fill="{fill}" stroke="{BG}" stroke-width="1"/>'
                )
        return "\n".join(parts)

    # Shifted logits diagram inside Right panel: [s, x1, [M], x3] -> [h0, h1, h2, h3] -> [x1, x2(CE), x3, x4(CE)]
    # All 4 positions have explicit clean/mask status on the 4-token sequence (x1, x2=[M], x3, x4=[M])!
    shift_parts = []
    sx0 = 860
    sy_in = 426
    sy_h = 508
    sy_tgt = 590
    in_labels = ["&lt;s&gt;", "x₁", "[M]", "x₃"]
    h_labels = ["h₀", "h₁", "h₂", "h₃"]
    tgt_labels = ["x₁ (skip)", "x₂ (CE)", "x₃ (skip)", "x₄ (CE)"]
    for i in range(4):
        cx = sx0 + i * 166
        is_m = in_labels[i] == "[M]"
        is_bos = i == 0
        in_fill = SOFT_RED if is_m else ("#F1ECE0" if is_bos else CARD_BG)
        in_stroke = TERRACOTTA if is_m else (SLATE if is_bos else STEEL)
        in_col = TERRACOTTA if is_m else INK
        shift_parts.append(
            f'<rect x="{cx}" y="{sy_in}" width="134" height="42" rx="7" fill="{in_fill}" stroke="{in_stroke}" stroke-width="2.2"/>'
            f'<text x="{cx+67}" y="{sy_in+28}" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="19" font-weight="700" fill="{in_col}">{in_labels[i]}</text>'
        )
        shift_parts.append(arrow_down(cx + 67, sy_in + 44, sy_h - 3, STEEL, 2.4))
        shift_parts.append(
            f'<rect x="{cx}" y="{sy_h}" width="134" height="42" rx="7" fill="{SOFT_BLUE}" stroke="{STEEL}" stroke-width="2.2"/>'
            f'<text x="{cx+67}" y="{sy_h+28}" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="19" font-weight="700" fill="{STEEL}">{h_labels[i]}</text>'
        )
        active_loss = i in (1, 3)  # h1 predicts masked x2; h3 predicts masked x4
        col = TERRACOTTA if active_loss else MUTED
        shift_parts.append(arrow_down(cx + 67, sy_h + 44, sy_tgt - 3, col, 2.6 if active_loss else 1.8))
        shift_parts.append(
            f'<rect x="{cx}" y="{sy_tgt}" width="134" height="42" rx="7" fill="{SOFT_GOLD if active_loss else "#F1ECE0"}" stroke="{OCHRE if active_loss else BORDER}" stroke-width="{2.4 if active_loss else 1.6}"/>'
            f'<text x="{cx+67}" y="{sy_tgt+28}" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="18" font-weight="700" fill="{OCHRE if active_loss else MUTED}">{tgt_labels[i]}</text>'
        )

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">
  <rect x="0" y="0" width="1600" height="900" fill="{BG}"/>

  <!-- Header -->
  <text x="48" y="60" font-family="{FONT_FAMILY}" font-size="37" font-weight="700" fill="{INK}">Masked Diffusion Unifies BERT, Absorbing ELBOs, and AR Adaptation</text>
  <text x="48" y="95" font-family="{FONT_FAMILY}" font-size="19" fill="{MUTED}">Two paths to discrete diffusion LMs: Rao-Blackwellized SUBS (MDLM) and AR continual pretraining (DiffuGPT / DiffuLLaMA)</text>
  <line x1="48" y1="112" x2="1552" y2="112" stroke="{BORDER}" stroke-width="2"/>

  <!-- LEFT PANEL: MDLM -->
  <rect x="48" y="130" width="736" height="712" rx="14" fill="{CARD_BG}" stroke="{STEEL}" stroke-width="2.6"/>
  <rect x="48" y="130" width="736" height="56" rx="14" fill="{STEEL}"/>
  <rect x="48" y="160" width="736" height="26" fill="{STEEL}"/>
  <text x="72" y="167" font-family="{FONT_FAMILY}" font-size="24" font-weight="700" fill="#FFFFFF">1. MDLM: Absorbing Masking + SUBS (Sahoo et al., 2024)</text>

  <!-- Forward masking chain -->
  <text x="72" y="217" font-family="{FONT_FAMILY}" font-size="19" font-weight="700" fill="{STEEL}">Forward marginal: q(z_t | x) = Cat(z_t; α_t x + (1 − α_t)[M])</text>
  {token_row(72, 232, [("The", False), ("cat", False), ("sat", False), ("on", False), ("mat", False)], "t = 0")}
  {arrow_down(464, 282, 308, TERRACOTTA, 2.5)}
  {token_row(72, 312, [("The", False), ("[M]", True), ("sat", False), ("[M]", True), ("mat", False)], "t = 0.5")}
  {arrow_down(464, 362, 388, TERRACOTTA, 2.5)}
  {token_row(72, 392, [("[M]", True), ("[M]", True), ("[M]", True), ("[M]", True), ("[M]", True)], "t = 1")}

  <!-- SUBS Constraints -->
  <rect x="72" y="456" width="688" height="118" rx="10" fill="{SOFT_BLUE}" stroke="{STEEL}" stroke-width="2"/>
  <text x="92" y="487" font-family="{FONT_FAMILY}" font-size="20" font-weight="700" fill="{STEEL}">SUBS Reverse Constraints (2 Hard Substitutions)</text>
  <text x="92" y="520" font-family="{FONT_FAMILY}" font-size="17.5" font-weight="700" fill="{INK}">• Zero Masking:</text>
  <text x="240" y="520" font-family="{FONT_FAMILY}" font-size="17.5" fill="{INK}">logit([M]) = −∞  ⇒  ⟨x_θ(z_t, t), m⟩ = 0</text>
  <text x="92" y="553" font-family="{FONT_FAMILY}" font-size="17.5" font-weight="700" fill="{INK}">• Carry-Over:</text>
  <text x="220" y="553" font-family="{FONT_FAMILY}" font-size="17.5" fill="{INK}">z_t ≠ [M]  ⇒  copy x_θ = z_t  (unmasked loss = 0)</text>

  <!-- Continuous-Time NELBO -->
  <rect x="72" y="590" width="688" height="114" rx="10" fill="{SOFT_GOLD}" stroke="{OCHRE}" stroke-width="2"/>
  <text x="92" y="621" font-family="{FONT_FAMILY}" font-size="20" font-weight="700" fill="{OCHRE}">Continuous-Time NELBO (Weighted MLM Objective)</text>
  <text x="92" y="657" font-family="{FONT_FAMILY}" font-size="18" font-weight="700" fill="{INK}">L_∞ = E_q [ ∫₀¹ (−α′_t / (1 − α_t)) Σ_l 1[z_t^l = M] (−log p_θ) dt ]</text>
  <text x="92" y="688" font-family="{FONT_FAMILY}" font-size="16" fill="{MUTED}">Fixed noise-level predictor: 3.30 BPD mean; log-linear σ cuts variance 4.2× vs linear σ</text>

  <!-- MDLM Bottom Metric Badges -->
  <rect x="72" y="722" width="218" height="98" rx="10" fill="{SOFT_GREEN}" stroke="{SAGE}" stroke-width="2.2"/>
  <text x="181" y="756" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="27" font-weight="700" fill="{SAGE}">≤ 27.04 PPL</text>
  <text x="181" y="784" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="16" font-weight="700" fill="{INK}">LM1B Bound (33B)</text>
  <text x="181" y="807" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="14.5" fill="{MUTED}">−17.5% vs SEDD ≤32.79</text>

  <rect x="307" y="722" width="218" height="98" rx="10" fill="{SOFT_GREEN}" stroke="{SAGE}" stroke-width="2.2"/>
  <text x="416" y="756" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="27" font-weight="700" fill="{SAGE}">2.1× Faster</text>
  <text x="416" y="784" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="16" font-weight="700" fill="{INK}">Cached Sampling</text>
  <text x="416" y="807" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="14.5" fill="{MUTED}">60.4 vs 127.9m (T=10k)</text>

  <rect x="542" y="722" width="218" height="98" rx="10" fill="{SOFT_GREEN}" stroke="{SAGE}" stroke-width="2.2"/>
  <text x="651" y="756" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="27" font-weight="700" fill="{SAGE}">27.7× Faster</text>
  <text x="651" y="784" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="16" font-weight="700" fill="{INK}">Semi-AR (L′=512)</text>
  <text x="651" y="807" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="14.5" fill="{MUTED}">vs SSD-LM (block 25)</text>

  <!-- RIGHT PANEL: DiffuGPT / DiffuLLaMA -->
  <rect x="816" y="130" width="736" height="712" rx="14" fill="{CARD_BG}" stroke="{TERRACOTTA}" stroke-width="2.6"/>
  <rect x="816" y="130" width="736" height="56" rx="14" fill="{TERRACOTTA}"/>
  <rect x="816" y="160" width="736" height="26" fill="{TERRACOTTA}"/>
  <text x="840" y="167" font-family="{FONT_FAMILY}" font-size="24" font-weight="700" fill="#FFFFFF">2. AR-to-Diffusion Adaptation (Gong et al., 2024)</text>

  <!-- Attention Mask Annealing -->
  <text x="840" y="217" font-family="{FONT_FAMILY}" font-size="19" font-weight="700" fill="{TERRACOTTA}">Bridge 1: Causal → Bidirectional (DiffuGPT: 10K anneal; 7B: direct)</text>
  {attn_matrix(858, 250, "AR Causal", "causal", STEEL)}
  {arrow_right(996, 308, 1086, INK, 2.8)}
  <text x="1041" y="294" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="14.5" font-weight="700" fill="{MUTED}">DiffuGPT</text>
  {attn_matrix(1104, 250, "Annealed", "anneal", OCHRE)}
  {arrow_right(1242, 308, 1332, INK, 2.8)}
  <text x="1287" y="294" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="14.5" font-weight="700" fill="{MUTED}">full attn</text>
  {attn_matrix(1350, 250, "Bidirectional", "full", SAGE)}

  <!-- Shift Operation -->
  <line x1="840" y1="380" x2="1528" y2="380" stroke="{BORDER}" stroke-width="1.6"/>
  <text x="840" y="409" font-family="{FONT_FAMILY}" font-size="19" font-weight="700" fill="{TERRACOTTA}">Bridge 2: Keep 1-Pos AR Shift (h_i → x_(i+1), masked CE × 1/t)</text>
  {"".join(shift_parts)}

  <!-- Time-embedding-free + Ablation note -->
  <rect x="840" y="646" width="688" height="60" rx="9" fill="{SOFT_RED}" stroke="{TERRACOTTA}" stroke-width="1.8"/>
  <text x="858" y="672" font-family="{FONT_FAMILY}" font-size="17" font-weight="700" fill="{TERRACOTTA}">Bridge 3: Time-Embedding-Free (0 added params; t inferred from masks)</text>
  <text x="858" y="695" font-family="{FONT_FAMILY}" font-size="15.5" fill="{INK}">GPT2-M GSM8K-sym: no shift −15.2 pts (49.7→34.5); CD 20.2 vs AR 45.6 (−25.4)</text>

  <!-- DiffuLLaMA Bottom Metric Badges -->
  <rect x="840" y="722" width="218" height="98" rx="10" fill="{SOFT_BLUE}" stroke="{STEEL}" stroke-width="2.2"/>
  <text x="949" y="756" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="27" font-weight="700" fill="{STEEL}">63.1% GSM8K*</text>
  <text x="949" y="784" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="16" font-weight="700" fill="{INK}">DiffuLLaMA-7B</text>
  <text x="949" y="807" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="14.5" fill="{MUTED}">vs LLaMA2-7B 58.6%</text>

  <rect x="1075" y="722" width="218" height="98" rx="10" fill="{SOFT_BLUE}" stroke="{STEEL}" stroke-width="2.2"/>
  <text x="1184" y="756" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="27" font-weight="700" fill="{STEEL}">15.5% Infill</text>
  <text x="1184" y="784" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="16" font-weight="700" fill="{INK}">HumanEval Code</text>
  <text x="1184" y="807" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="14.5" fill="{MUTED}">vs 1.7% prefix LLaMA2</text>

  <rect x="1310" y="722" width="218" height="98" rx="10" fill="{SOFT_BLUE}" stroke="{STEEL}" stroke-width="2.2"/>
  <text x="1419" y="756" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="27" font-weight="700" fill="{STEEL}">1.52× Faster</text>
  <text x="1419" y="784" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="16" font-weight="700" fill="{INK}">2,048 tok (FA-2)</text>
  <text x="1419" y="807" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="14.5" fill="{MUTED}">23.5 s vs 35.7 s AR</text>

  <!-- Footer provenance -->
  <text x="48" y="876" font-family="{FONT_FAMILY}" font-size="14" fill="{MUTED}">Author diagrams illustrating Sahoo et al. (2024, arXiv:2406.07524) &amp; Gong et al. (2024, arXiv:2410.17891); ratios derived from Tables 1, 3, 5, 9, 10. GSM8K* = finetuned.</text>
</svg>
'''
    svg_path.write_text(svg, encoding="utf-8")
    root = ET.fromstring(svg)
    markers = [el for el in root.iter() if el.tag.endswith("marker")]
    assert len(markers) == 0, f"Found {len(markers)} <marker> tags in SVG!"
    render_svg_to_png(svg_path, png_path, 1600, 900)
    make_feed_preview(png_path)
    return {
        "file": png_path.name,
        "svg": svg_path.name,
        "role": "lead_social_cover",
        "kind": "author_illustration_with_derived_benchmarks",
        "provenance": "Author schematic diagrams (5-token absorbing chain, 4x4 attention annealing grid, 4-token shifted-logit diagram) annotated with table values and derived ratios from Sahoo et al. (2024, Tables 1, 5, 9, 10) and Gong et al. (2024, Tables 1, 3, 10).",
    }


def apply_textbook_rc() -> None:
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": CARD_BG,
        "savefig.facecolor": BG,
        "savefig.edgecolor": BG,
        "font.family": "sans-serif",
        "font.sans-serif": [MPL_FONT, "Helvetica", "Arial"],
        "axes.edgecolor": BORDER,
        "axes.linewidth": 1.4,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "svg.fonttype": "none",
    })


def build_figure_2_mdlm_benchmarks() -> dict:
    """Figure 2: LM1B Test Perplexity Bounds (Table 1 & full 4-row Table 8) + OWT Discrete-T Convergence (Table 11) + Table 9."""
    apply_textbook_rc()
    svg_path = OUT_DIR / "mdlm-perplexity-and-schedule-ablation.svg"
    png_path = OUT_DIR / "mdlm-perplexity-and-schedule-ablation.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=100, gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.155, right=0.965, top=0.81, bottom=0.14, wspace=0.26)

    fig.suptitle(
        "MDLM Tightens LM1B Diffusion Bounds by 17.5% and OWT Bounds as T → ∞",
        x=0.04, y=0.945, ha="left", fontsize=22, fontweight="bold", color=INK,
    )
    fig.text(
        0.04, 0.892,
        "Published benchmarks from Sahoo et al. (2024, arXiv:2406.07524): diffusion values are variational upper bounds (≤); OWT is the 100K-doc held-out validation split",
        ha="left", fontsize=13, color=MUTED,
    )

    # --- LEFT PANEL: LM1B Test Perplexity (Table 1, zero baseline) ---
    models = [
        "Diffusion-LM† (80M)",
        "D3PM absorb (70M)",
        "DiffusionBert (110M)",
        "SEDD 33B (110M)",
        "MDLM 33B (110M)",
        "MDLM 327B (110M)",
        "AR 327B (110M)",
    ]
    ppls = [118.62, 76.90, 63.78, 32.79, 27.04, 23.00, 20.86]
    is_diff = [True, True, True, True, True, True, False]
    colors = [SLATE, SLATE, SLATE, OCHRE, STEEL, STEEL, SAGE]
    y_pos = np.arange(len(models))

    bars = ax1.barh(y_pos, ppls, height=0.62, color=colors, edgecolor=INK, linewidth=1.1)
    for bar, d in zip(bars, is_diff):
        if not d:
            bar.set_hatch("//")
            bar.set_edgecolor(INK)

    ax1.invert_yaxis()
    ax1.set_xlim(0, 158)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=12.5, fontweight="bold")
    ax1.set_xlabel("LM1B Test Perplexity (lower is better; zero baseline)", fontsize=13, fontweight="bold", labelpad=8)
    ax1.set_title("A. LM1B Perplexity: Diffusion Bounds (≤) vs. AR (Table 1)", loc="left", fontsize=14, fontweight="bold", pad=12, color=STEEL)
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color=BORDER)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for idx, (val, d) in enumerate(zip(ppls, is_diff)):
        prefix = "≤ " if d else ""
        note = ""
        if idx == 4:
            note = "  (−17.5% bound vs SEDD)"
        elif idx == 5:
            note = "  (+10.3% bound vs AR)"
        elif idx == 6:
            note = "  (exact AR)"
        ax1.text(
            val + 2.0, idx, f"{prefix}{val:.2f}{note}",
            va="center", ha="left", fontsize=11.3,
            fontweight="bold" if idx >= 4 else "normal",
            color=STEEL if idx in (4, 5) else (SAGE if idx == 6 else INK),
        )

    # Full 4-row Table 8 ablation inset (explicitly including zero-masking 28.56 row, clear of AR label)
    ax1.text(
        0.46, 0.04,
        "Table 8 LM1B Ablation (≤ PPL, 5-seed SD):\n"
        "• Re-impl D3PM (T=1000): 28.51 ± 0.15\n"
        "• + Zero masking:        28.56 ± 0.15\n"
        "• + Carry-over (−1.37):  27.19 ± 0.07\n"
        "• + Continuous-time:     27.04 ± 0.01",
        transform=ax1.transAxes, ha="left", va="bottom", fontsize=9.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.42", facecolor=SOFT_BLUE, edgecolor=STEEL, linewidth=1.3),
    )

    # --- RIGHT PANEL: OWT Discrete-T Convergence (Table 11, base-10 log x-axis) ---
    T_vals = np.array([10, 20, 50, 100, 200, 500, 1000])
    owt_ppl = np.array([42.18, 30.70, 25.77, 24.35, 23.66, 23.26, 23.15])
    cont_limit = 23.05

    ax2.plot(T_vals, owt_ppl, color=STEEL, linewidth=2.8, marker="o", markersize=9, markerfacecolor=CARD_BG, markeredgewidth=2.5, label="MDLM discrete-T bound (Table 11)")
    ax2.axhline(cont_limit, color=TERRACOTTA, linestyle="--", linewidth=2.2, label="Continuous-time limit T → ∞ (23.05)")
    ax2.set_xscale("log", base=10)
    ax2.set_xticks(T_vals)
    ax2.set_xticklabels([str(t) for t in T_vals], fontsize=12)
    ax2.minorticks_off()
    ax2.set_ylim(20, 46)
    ax2.set_xlabel("Evaluation Discretization Steps T (base-10 log scale)", fontsize=13, fontweight="bold", labelpad=8)
    ax2.set_ylabel("OWT Held-Out Perplexity Bound (≤)", fontsize=13, fontweight="bold")
    ax2.set_title("B. OWT Bound Tightens as T → ∞ (Tables 9 & 11)", loc="left", fontsize=13.5, fontweight="bold", pad=12, color=STEEL)
    ax2.grid(True, linestyle="--", alpha=0.45, color=BORDER)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Direct value labels cleanly clear of curve (30.70 placed to upper-right of marker so curve never touches '3')
    offsets = [(0, 10), (26, 4), (16, 10), (10, 10), (4, 11), (0, 11), (-16, 11)]
    for x, y, (dx, dy) in zip(T_vals, owt_ppl, offsets):
        ax2.annotate(
            f"{y:.2f}", xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK,
        )

    ax2.legend(loc="upper right", frameon=True, facecolor=CARD_BG, edgecolor=BORDER, fontsize=11)

    # Left-aligned Table 9 Schedule Invariance box (clarifying σ = -log α naming & mean negative ELBO bound)
    ax2.text(
        0.23, 0.77,
        "Table 9: OWT Mean Neg. ELBO Bound (BPD)\n"
        "σ(t) Schedule   Mean   Var/point\n"
        "Log-Linear      3.30   1.81 (4.2× low)\n"
        "Cosine / Cos²   3.30   3.30\n"
        "Linear (exp α)  3.30   7.57",
        transform=ax2.transAxes, ha="left", va="top", fontsize=10.1, family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=SOFT_GOLD, edgecolor=OCHRE, linewidth=1.3),
    )

    fig.text(
        0.04, 0.032,
        "Source: Sahoo et al. (2024, arXiv:2406.07524) Tables 1 (†via He et al.), 8, 9, 11. Panel B omits zero (points/lines; OWT w/o time-cond.). Ratios derived from bounds.",
        ha="left", fontsize=11.0, color=MUTED,
    )

    fig.savefig(svg_path, format="svg", facecolor=BG)
    fig.savefig(png_path, format="png", dpi=100, facecolor=BG)
    plt.close(fig)

    im = Image.open(png_path).convert("RGB")
    im.save(png_path, format="PNG", dpi=(200, 200))
    make_feed_preview(png_path)
    return {
        "file": png_path.name,
        "svg": svg_path.name,
        "role": "benchmark_figure",
        "kind": "matplotlib_published_with_derived_ratios",
        "provenance": "Table values from Sahoo et al. (2024, arXiv:2406.07524) Tables 1, 8, 9, and 11; bound percentage differences and 4.2x variance ratio calculated from published table cells.",
    }


def build_figure_3_diffullama() -> dict:
    """Figure 3: DiffuLLaMA GSM8K-Symbolic Adaptation Ablation (Table 3) + Decoding Latency (Table 10)."""
    apply_textbook_rc()
    svg_path = OUT_DIR / "diffullama-adaptation-and-decoding-crossover.svg"
    png_path = OUT_DIR / "diffullama-adaptation-and-decoding-crossover.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=100, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.965, top=0.81, bottom=0.14, wspace=0.22)

    fig.suptitle(
        "Discrete Adaptation Preserves Pretrained Skills and Beats AR at 1,024–2,048 Tokens",
        x=0.04, y=0.945, ha="left", fontsize=21.2, fontweight="bold", color=INK,
    )
    fig.text(
        0.04, 0.892,
        "Published benchmarks from Gong et al. (2024, arXiv:2410.17891, ICLR 2025): GSM8K-symbolic ablations (Table 3) and FlashAttention-2 speed (Table 10)",
        ha="left", fontsize=13.2, color=MUTED,
    )

    # --- LEFT PANEL: GSM8K-Symbolic Adaptation Ablation (Table 3, zero baseline) ---
    # Added distinct hatching ('\\\\') on DD w/o mask anneal (STEEL) so adjacent STEEL & SAGE bars separate cleanly even in grayscale
    groups = ["Random Init", "GPT2-S (127M)", "GPT2-M (355M)"]
    methods = [
        ("AR (causal baseline)", [30.5, 44.8, 45.6], SLATE, "//"),
        ("CD (continuous diff.)", [27.9, 19.2, 20.2], TERRACOTTA, ""),
        ("DD w/o logit shift", [np.nan, 33.5, 34.5], OCHRE, ".."),
        ("DD w/o mask anneal", [np.nan, 43.3, 47.2], STEEL, "\\\\"),
        ("DD (full adaptation)", [28.0, 45.4, 49.7], SAGE, ""),
    ]
    x = np.arange(len(groups))
    width = 0.155
    offsets = (np.arange(len(methods)) - 2.0) * width

    for (label, vals, col, hatch), off in zip(methods, offsets):
        for gi, v in enumerate(vals):
            bx = x[gi] + off
            if np.isnan(v):
                ax1.text(bx, 1.6, "not reported", ha="center", va="bottom", fontsize=8.8, rotation=90, color=MUTED, fontweight="bold")
            else:
                ax1.bar(
                    bx, v, width=width * 0.9, color=col, edgecolor=INK, linewidth=1.0,
                    hatch=hatch if hatch else None,
                    label=label if gi == 1 else None,
                )
                ax1.text(bx, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=13, fontweight="bold")
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("GSM8K-Symbolic Accuracy (%, zero baseline)", fontsize=13, fontweight="bold")
    ax1.set_title("A. Why Discrete + Shift Works (GSM8K-Symbolic, Table 3)", loc="left", fontsize=14, fontweight="bold", pad=12, color=STEEL)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color=BORDER)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor=CARD_BG, edgecolor=BORDER, fontsize=10.5, ncol=2)

    ax1.annotate(
        "−15.2 pts\nwithout shift",
        xy=(2 + offsets[2], 37.8), xytext=(2 + offsets[2], 54.0),
        ha="center", fontsize=10.5, fontweight="bold", color=OCHRE,
        arrowprops=dict(arrowstyle="->", color=OCHRE, lw=1.8),
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SOFT_GOLD, edgecolor=OCHRE, lw=1.2),
    )

    # --- RIGHT PANEL: Single-Batch Latency Crossover (Table 10, FlashAttention-2, zero baseline) ---
    lengths = np.array([512, 1024, 2048])
    llama_t = np.array([9.2, 17.5, 35.7])
    diffu_t = np.array([12.5, 13.3, 23.5])

    ax2.plot(
        lengths, llama_t, color=TERRACOTTA, linewidth=3.0, linestyle="--",
        marker="s", markersize=9.5, markerfacecolor=CARD_BG, markeredgewidth=2.5,
        label="LLaMA2-7B (AR, L sequential steps)",
    )
    ax2.plot(
        lengths, diffu_t, color=STEEL, linewidth=3.0, linestyle="-",
        marker="o", markersize=9.5, markerfacecolor=CARD_BG, markeredgewidth=2.5,
        label="DiffuLLaMA-7B (T = 256 fixed steps)",
    )

    ax2.fill_between(lengths[1:], diffu_t[1:], llama_t[1:], color=SOFT_GREEN, alpha=0.65)

    # Clean non-colliding offsets: 9.2 s placed BELOW its square marker so dashed line never crosses 's'
    llama_offsets = [(0, -22), (-22, 10), (0, 11)]
    diffu_offsets = [(0, 11), (0, -22), (0, -22)]
    for lx, ly, dy, lo, do in zip(lengths, llama_t, diffu_t, llama_offsets, diffu_offsets):
        ax2.annotate(f"{ly:.1f} s", (lx, ly), xytext=lo, textcoords="offset points", ha="center", fontsize=12, fontweight="bold", color=TERRACOTTA)
        ax2.annotate(f"{dy:.1f} s", (lx, dy), xytext=do, textcoords="offset points", ha="center", fontsize=12, fontweight="bold", color=STEEL)

    ax2.annotate(
        "1.52× faster\nat 2,048 tokens\n(−12.2 s)",
        xy=(2048, 29.6), xytext=(1540, 31.8),
        ha="center", fontsize=11.5, fontweight="bold", color=SAGE,
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=2.0),
        bbox=dict(boxstyle="round,pad=0.4", facecolor=SOFT_GREEN, edgecolor=SAGE, lw=1.3),
    )

    ax2.set_xticks(lengths)
    ax2.set_xticklabels(["512", "1,024", "2,048"], fontsize=12.5, fontweight="bold")
    ax2.set_xlim(350, 2240)
    ax2.set_ylim(0, 42)
    ax2.set_xlabel("Generation Length (Tokens)", fontsize=13, fontweight="bold", labelpad=8)
    ax2.set_ylabel("Single-Batch Decoding Latency (Seconds, zero baseline)", fontsize=13, fontweight="bold")
    ax2.set_title("B. FlashAttention-2 Latency (Table 10, batch = 1)", loc="left", fontsize=13.5, fontweight="bold", pad=12, color=STEEL)
    ax2.grid(True, linestyle="--", alpha=0.45, color=BORDER)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor=CARD_BG, edgecolor=BORDER, fontsize=11)

    fig.text(
        0.04, 0.032,
        "Source: Gong et al. (2024, arXiv:2410.17891) Tables 3 and 10. Panel A marks two dashed Table 3 cells as 'not reported'. Speedup (1.52×) and −15.2 pts derived from table cells.",
        ha="left", fontsize=11.2, color=MUTED,
    )

    fig.savefig(svg_path, format="svg", facecolor=BG)
    fig.savefig(png_path, format="png", dpi=100, facecolor=BG)
    plt.close(fig)

    im = Image.open(png_path).convert("RGB")
    im.save(png_path, format="PNG", dpi=(200, 200))
    make_feed_preview(png_path)
    return {
        "file": png_path.name,
        "svg": svg_path.name,
        "role": "benchmark_figure",
        "kind": "matplotlib_published_with_derived_ratios",
        "provenance": "Table values from Gong et al. (2024, arXiv:2410.17891) Tables 3 and 10; 1.52x speedup and -15.2 pt shift delta calculated from published table cells.",
    }


def main() -> None:
    entries = [
        build_figure_1_cover(),
        build_figure_2_mdlm_benchmarks(),
        build_figure_3_diffullama(),
    ]
    manifest = {
        "slug": "anlp23",
        "revision": "v1 r2",
        "course": "CMU CS11-711 Advanced NLP (Fall 2025)",
        "lecture": "Class #27 (23rd lecture row): Advanced Modeling — Diffusion Language Models (Guest Lecture: Andre He)",
        "palette": {
            "background": BG,
            "card_bg": CARD_BG,
            "ink": INK,
            "muted": MUTED,
            "steel": STEEL,
            "terracotta": TERRACOTTA,
            "sage": SAGE,
            "ochre": OCHRE,
            "slate": SLATE,
        },
        "primary_sources": [
            "https://cmu-l3.github.io/anlp-fall2025/#schedule",
            "https://arxiv.org/abs/2406.07524",
            "https://arxiv.org/abs/2410.17891",
        ],
        "figures": entries,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Generated v1 r2 figures + manifest.json + 360px feed previews.")


if __name__ == "__main__":
    main()
