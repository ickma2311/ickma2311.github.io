#!/usr/bin/env python3
"""Generate 1600x900 SVG/PNG explanatory figures and verify math for CMU ANLP Lecture 13 (v1 r2)."""

from __future__ import annotations

from pathlib import Path
import json
import math
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET

OUT_DIR = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

PALETTE = {
    "background": "#FAF6EE",
    "ink": "#1F2A2E",
    "muted": "#5A554E",
    "blue": "#356482",
    "terracotta": "#B5493A",
    "terracotta_text": "#9E382B",
    "sage": "#4B6B46",
    "ochre": "#A87919",
    "ochre_text": "#855E12",
    "grid": "#DDD5C7",
    "card": "#F3ECE0",
}


def fig_paired_ci_and_clustering() -> str:
    """Figure 1 (Lead cover): Hypothetical paired 95% CIs (Slide 40) vs. Empirical clustered SEs (Slide 36)."""
    elems: list[str] = []

    # Prominent 360px-legible lead subtitle stating the core finding upfront
    elems.append(
        '<text x="72" y="138" font-size="28" font-weight="700" fill="#4B6B46">'
        'Only MATH (+2.5 pp) Excludes Zero; Clustering Widens Real Evals Up to 3.05x'
        '</text>'
    )

    # Panel cards
    elems.append('<rect x="72" y="170" width="746" height="638" rx="14" fill="#F3ECE0" stroke="#DDD5C7" stroke-width="1.5" />')
    elems.append('<rect x="842" y="170" width="686" height="638" rx="14" fill="#F3ECE0" stroke="#DDD5C7" stroke-width="1.5" />')

    # --- LEFT PANEL: Hypothetical Galleon vs Dreadnought (Miller Table 5 / Slide 40) ---
    elems.append('<text x="102" y="218" font-size="27" font-weight="700" fill="#1F2A2E">A. Hypothetical Gap: Galleon &#8722; Dreadnought</text>')
    elems.append('<text x="102" y="250" font-size="22" fill="#5A554E">Paired 95% CI in pp (Miller Table 5, Slide 40)</text>')

    lx0, lw = 278.0, 495.0
    vmin, vmax = -8.0, 6.0

    def lx(val: float) -> float:
        return lx0 + ((val - vmin) / (vmax - vmin)) * lw

    for tick in (-8, -6, -4, -2, 0, 2, 4, 6):
        tx = lx(tick)
        is_zero = tick == 0
        stroke = "#1F2A2E" if is_zero else "#DDD5C7"
        sw = "2.8" if is_zero else "1.3"
        dash = ' stroke-dasharray="7 5"' if is_zero else ""
        elems.append(f'<line x1="{tx:.1f}" y1="282" x2="{tx:.1f}" y2="716" stroke="{stroke}" stroke-width="{sw}"{dash} />')
        lbl = f"+{tick}" if tick > 0 else str(tick)
        elems.append(f'<text x="{tx:.1f}" y="752" text-anchor="middle" font-size="22" font-weight="{"700" if is_zero else "400"}" fill="#5A554E">{lbl}</text>')

    elems.append('<text x="525" y="790" text-anchor="middle" font-size="22" font-weight="700" fill="#5A554E">Score difference (pp)</text>')

    ci_rows = [
        ("MATH", "N=5,000 · &#961;=0.50", 2.5, 1.2, 3.8, True),
        ("HumanEval", "N=164 · &#961;=0.64", -3.1, -7.2, 1.0, False),
        ("MGSM", "N=2,500 · &#961;=0.37", -2.7, -6.1, 0.7, False),
    ]
    for idx, (name, sub, diff, lo, hi, sig) in enumerate(ci_rows):
        cy = 354.0 + idx * 134.0
        col_g = "#4B6B46" if sig else "#B5493A"
        col_t = "#4B6B46" if sig else "#9E382B"
        status = "Sig. (>0)" if sig else "Crosses 0"
        elems.append(f'<text x="260" y="{cy - 4:.1f}" text-anchor="end" font-size="27" font-weight="700" fill="#1F2A2E">{name}</text>')
        elems.append(f'<text x="260" y="{cy + 28:.1f}" text-anchor="end" font-size="21" fill="#5A554E">{sub}</text>')

        x_lo, x_hi, x_pt = lx(lo), lx(hi), lx(diff)
        elems.append(f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" stroke="{col_g}" stroke-width="6.5" stroke-linecap="round" />')
        elems.append(f'<line x1="{x_lo:.1f}" y1="{cy - 13:.1f}" x2="{x_lo:.1f}" y2="{cy + 13:.1f}" stroke="{col_g}" stroke-width="3.6" />')
        elems.append(f'<line x1="{x_hi:.1f}" y1="{cy - 13:.1f}" x2="{x_hi:.1f}" y2="{cy + 13:.1f}" stroke="{col_g}" stroke-width="3.6" />')
        if sig:
            elems.append(f'<circle cx="{x_pt:.1f}" cy="{cy:.1f}" r="11.5" fill="{col_g}" stroke="#FAF6EE" stroke-width="2.5" />')
        else:
            elems.append(f'<rect x="{x_pt - 10.5:.1f}" y="{cy - 10.5:.1f}" width="21" height="21" rx="3" fill="#FAF6EE" stroke="{col_g}" stroke-width="4.2" />')

        sign = "+" if diff > 0 else ""
        lo_s = f"+{lo:.1f}" if lo > 0 else f"{lo:.1f}"
        hi_s = f"+{hi:.1f}" if hi > 0 else f"{hi:.1f}"
        # Keep label centered over point, shifted inward from panel edges, with opaque pill
        label_x = min(max(x_pt, 420.0), 662.0)
        elems.append(f'<rect x="{label_x - 132:.1f}" y="{cy - 50:.1f}" width="264" height="30" rx="5" fill="#F3ECE0" opacity="0.95" />')
        elems.append(
            f'<text x="{label_x:.1f}" y="{cy - 27:.1f}" text-anchor="middle" font-size="24" font-weight="700" fill="{col_t}">'
            f'{sign}{diff:.1f} pp ({status})'
            '</text>'
        )
        elems.append(f'<rect x="{label_x - 136:.1f}" y="{cy + 18:.1f}" width="272" height="29" rx="5" fill="#F3ECE0" opacity="0.95" />')
        elems.append(
            f'<text x="{label_x:.1f}" y="{cy + 40:.1f}" text-anchor="middle" font-size="21" fill="#5A554E">'
            f'95% CI: ({lo_s}, {hi_s}) pp'
            '</text>'
        )

    # --- RIGHT PANEL: Empirical Anthropic SE inflation (Slide 36) ---
    elems.append('<text x="872" y="218" font-size="27" font-weight="700" fill="#1F2A2E">B. Empirical Evals: Clustering Inflates SE</text>')
    elems.append('<text x="872" y="250" font-size="22" fill="#5A554E">Anthropic benchmarks: Naive vs. Clustered (Slide 36)</text>')

    elems.append('<rect x="872" y="276" width="24" height="24" rx="4" fill="#356482" />')
    elems.append('<text x="906" y="296" font-size="22" font-weight="700" fill="#1F2A2E">Naive SE_CLT</text>')
    elems.append('<rect x="1098" y="276" width="24" height="24" rx="4" fill="#B5493A" />')
    elems.append('<text x="1132" y="296" font-size="22" font-weight="700" fill="#1F2A2E">SE_clustered</text>')

    rx0, rw = 1042.0, 355.0
    rmax = 2.0

    def rx(val: float) -> float:
        return rx0 + (val / rmax) * rw

    for tick in (0.0, 0.5, 1.0, 1.5, 2.0):
        tx = rx(tick)
        is_zero = tick == 0.0
        stroke = "#1F2A2E" if is_zero else "#DDD5C7"
        sw = "2.8" if is_zero else "1.3"
        elems.append(f'<line x1="{tx:.1f}" y1="322" x2="{tx:.1f}" y2="716" stroke="{stroke}" stroke-width="{sw}" />')
        elems.append(f'<text x="{tx:.1f}" y="752" text-anchor="middle" font-size="22" fill="#5A554E">{tick:.1f}</text>')

    elems.append('<text x="1220" y="790" text-anchor="middle" font-size="22" font-weight="700" fill="#5A554E">Standard error (pp or F1 pts)</text>')

    cl_rows = [
        ("DROP", "588 cl. (F1 pts)", 0.44, 1.34, "3.05x"),
        ("MGSM", "250 cl. (pp)", 0.86, 1.62, "1.88x"),
        ("RACE-H", "1,045 cl. (pp)", 0.46, 0.51, "1.10x"),
    ]
    for idx, (name, sub, se_clt, se_cl, ratio) in enumerate(cl_rows):
        cy = 382.0 + idx * 122.0
        elems.append(f'<text x="1024" y="{cy + 2:.1f}" text-anchor="end" font-size="27" font-weight="700" fill="#1F2A2E">{name}</text>')
        elems.append(f'<text x="1024" y="{cy + 32:.1f}" text-anchor="end" font-size="20" fill="#5A554E">{sub}</text>')

        w1 = (se_clt / rmax) * rw
        w2 = (se_cl / rmax) * rw
        elems.append(f'<rect x="{rx0:.1f}" y="{cy - 30:.1f}" width="{w1:.1f}" height="30" rx="5" fill="#356482" />')
        elems.append(f'<text x="{rx0 + w1 + 10:.1f}" y="{cy - 7:.1f}" font-size="23" font-weight="700" fill="#356482">{se_clt:.2f}</text>')

        elems.append(f'<rect x="{rx0:.1f}" y="{cy + 8:.1f}" width="{w2:.1f}" height="30" rx="5" fill="#B5493A" />')
        elems.append(
            f'<text x="{rx0 + w2 + 10:.1f}" y="{cy + 31:.1f}" font-size="23" font-weight="700" fill="#9E382B">'
            f'{se_cl:.2f} ({ratio})'
            '</text>'
        )

    elems.append(
        '<text x="72" y="856" font-size="21" fill="#5A554E">'
        'Source: CMU ANLP Lecture 13 (Miller 2024). Panel A: illustrative hypothetical models (Slide 40). Panel B: empirical evals (Slide 36).'
        '</text>'
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" width="1600" height="900">
  <rect width="1600" height="900" fill="#FAF6EE" />
  <g font-family="{FONT}">
    <text x="72" y="92" font-size="44" font-weight="700" fill="#1F2A2E">Error Bars Overturn Naive Leaderboard Rankings</text>
    {"".join(elems)}
  </g>
</svg>
"""


def _arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#5A554E") -> str:
    """Straight SVG arrow with explicit <polygon> arrowhead."""
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = (x2, y2)
    base_l = (x2 - 14 * ux + 7 * px, y2 - 14 * uy + 7 * py)
    base_r = (x2 - 14 * ux - 7 * px, y2 - 14 * uy - 7 * py)
    pts = f"{tip[0]:.1f},{tip[1]:.1f} {base_l[0]:.1f},{base_l[1]:.1f} {base_r[0]:.1f},{base_r[1]:.1f}"
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2 - 10 * ux:.1f}" y2="{y2 - 10 * uy:.1f}" stroke="{color}" stroke-width="3" />'
        f'<polygon points="{pts}" fill="{color}" />'
    )


def fig_evaluation_pipeline_and_failure_modes() -> str:
    """Figure 2: Three downstream evaluation pathways, concrete metrics, failure modes, and mitigations."""
    elems: list[str] = []

    elems.append(
        '<text x="72" y="138" font-size="24" fill="#5A554E">'
        'Expected downstream score E[m(y, y&#770;)] implemented via three metric families, failure modes, and mitigations'
        '</text>'
    )

    # Left source box: Model + Decoding + Benchmark (x=72..340)
    elems.append('<rect x="72" y="295" width="265" height="310" rx="14" fill="#F3ECE0" stroke="#356482" stroke-width="2.5" />')
    elems.append('<text x="204" y="346" text-anchor="middle" font-size="25" font-weight="700" fill="#1F2A2E">System &amp; Task</text>')
    elems.append('<text x="204" y="392" text-anchor="middle" font-size="21" fill="#1F2A2E">LM p&#952;(y | x)</text>')
    elems.append('<text x="204" y="426" text-anchor="middle" font-size="21" fill="#1F2A2E">Inference g(p&#952;, x)</text>')
    elems.append('<line x1="108" y1="454" x2="300" y2="454" stroke="#DDD5C7" stroke-width="1.5" />')
    elems.append('<text x="204" y="492" text-anchor="middle" font-size="21" font-weight="700" fill="#356482">Benchmark (D, m)</text>')
    elems.append('<text x="204" y="528" text-anchor="middle" font-size="19" fill="#5A554E">Loss &#8800; Task Score</text>')
    elems.append('<text x="204" y="558" text-anchor="middle" font-size="19" fill="#5A554E">(SIQA &amp; AlphaCode)</text>')

    # Column headers
    elems.append('<text x="580" y="200" text-anchor="middle" font-size="22" font-weight="700" fill="#5A554E">1. Task Metric m(y, y&#770;)</text>')
    elems.append('<text x="980" y="200" text-anchor="middle" font-size="22" font-weight="700" fill="#5A554E">2. Lecture Failure Mode</text>')
    elems.append('<text x="1365" y="200" text-anchor="middle" font-size="22" font-weight="700" fill="#5A554E">3. Mitigation (Paper / Practice)</text>')

    rows = [
        (
            230,
            "#356482",
            "Verifiable Match / Exec",
            "MMLU: 1[y = y&#770;] (57 subj.)",
            "HumanEval: pass@K (any of K passes all)",
            "Score Gap &amp; Edge Cases",
            "GSM8k &gt; GSM1k; Llemma leak",
            "GSM-Plus flip; HumanEval+",
            "Temporal Split &amp; Tests",
            "miniCTX post-cutoff split (Slide 21)",
            "Practice: add edge tests &amp; SEs",
        ),
        (
            425,
            "#855E12",
            "Automated Text Proxy",
            "ROUGE-1: 0.727 vs ROUGE-2: 0.0",
            "LLM Judge: z ~ LLM(x, y_A, y_B)",
            "Surface &amp; Order Bias",
            "Valid paraphrases score 0",
            "GPT-4 flips A/B by position",
            "Swap Order &amp; Calibrate",
            "Practice: average A/B &amp; B/A order",
            "Practice: model judge variance",
        ),
        (
            620,
            "#4B6B46",
            "Human Preference Vote",
            "Chatbot Arena blind A vs B",
            "Crowdsourced Elo ratings",
            "Cost &amp; Prompt Skew",
            "Slow, expensive, noisy",
            "User-prompt &amp; style confounds",
            "Stratify &amp; Define Estimand",
            "Practice: stratify prompt types",
            "Practice: paired SEs with tie rule",
        ),
    ]

    for y0, col, t1, s1a, s1b, t2, s2a, s2b, t3, s3a, s3b in rows:
        cy = y0 + 82
        elems.append(_arrow(337, 450, 395, cy, col))

        # Box 1
        elems.append(f'<rect x="400" y="{y0}" width="360" height="164" rx="12" fill="#F3ECE0" stroke="{col}" stroke-width="2.5" />')
        elems.append(f'<text x="580" y="{y0 + 38}" text-anchor="middle" font-size="23" font-weight="700" fill="{col}">{t1}</text>')
        elems.append(f'<text x="580" y="{y0 + 84}" text-anchor="middle" font-size="19" fill="#1F2A2E">{s1a}</text>')
        elems.append(f'<text x="580" y="{y0 + 124}" text-anchor="middle" font-size="19" fill="#1F2A2E">{s1b}</text>')

        elems.append(_arrow(760, cy, 808, cy, "#5A554E"))

        # Box 2
        elems.append(f'<rect x="812" y="{y0}" width="336" height="164" rx="12" fill="#F3ECE0" stroke="#B5493A" stroke-width="2.2" />')
        elems.append(f'<text x="980" y="{y0 + 38}" text-anchor="middle" font-size="23" font-weight="700" fill="#9E382B">{t2}</text>')
        elems.append(f'<text x="980" y="{y0 + 84}" text-anchor="middle" font-size="19" fill="#1F2A2E">{s2a}</text>')
        elems.append(f'<text x="980" y="{y0 + 124}" text-anchor="middle" font-size="19" fill="#1F2A2E">{s2b}</text>')

        elems.append(_arrow(1148, cy, 1196, cy, "#4B6B46"))

        # Box 3
        elems.append(f'<rect x="1200" y="{y0}" width="328" height="164" rx="12" fill="#F3ECE0" stroke="#4B6B46" stroke-width="2.2" />')
        elems.append(f'<text x="1364" y="{y0 + 38}" text-anchor="middle" font-size="23" font-weight="700" fill="#4B6B46">{t3}</text>')
        elems.append(f'<text x="1364" y="{y0 + 84}" text-anchor="middle" font-size="19" fill="#1F2A2E">{s3a}</text>')
        elems.append(f'<text x="1364" y="{y0 + 124}" text-anchor="middle" font-size="19" fill="#1F2A2E">{s3b}</text>')

    elems.append(
        '<text x="72" y="852" font-size="20" fill="#5A554E">'
        'Cols 1–2 &amp; miniCTX: CMU ANLP Lecture 13 (Slides 4–28). Col 3 items marked "Practice" are author-noted evaluation safeguards.'
        '</text>'
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" width="1600" height="900">
  <rect width="1600" height="900" fill="#FAF6EE" />
  <g font-family="{FONT}">
    <text x="72" y="92" font-size="40" font-weight="700" fill="#1F2A2E">Evaluation Choices Trade Speed Against Validity and Leakage</text>
    {"".join(elems)}
  </g>
</svg>
"""


def fig_se_scaling_and_contamination_gap() -> str:
    """Figure 3: Log10-log10 SE scaling (Slide 43) and GSM8k vs GSM1k held-out score gap (Slide 19)."""
    elems: list[str] = []

    elems.append(
        '<text x="72" y="138" font-size="24" fill="#5A554E">'
        'Left: Analytic Bernoulli SE on log10 axes (p = 0.86, Slide 43). Right: Seven named models from Slide 19 (all 24 fall below y = x).'
        '</text>'
    )

    # Panel cards
    elems.append('<rect x="72" y="172" width="705" height="630" rx="14" fill="#F3ECE0" stroke="#DDD5C7" stroke-width="1.5" />')
    elems.append('<rect x="807" y="172" width="721" height="630" rx="14" fill="#F3ECE0" stroke="#DDD5C7" stroke-width="1.5" />')

    # --- LEFT PANEL: Log10-Log10 SE scaling (Slide 43) ---
    elems.append('<text x="104" y="218" font-size="26" font-weight="700" fill="#1F2A2E">A. SE Scales as 1 / sqrt(n) (p = 0.86)</text>')
    elems.append('<text x="104" y="248" font-size="20" fill="#5A554E">Log10 axes: 4x independent questions halves SE</text>')

    px0, pw = 185.0, 540.0
    py0, ph = 290.0, 415.0

    logn_min, logn_max = math.log10(80.0), math.log10(6500.0)
    logse_min, logse_max = math.log10(0.004), math.log10(0.045)

    def px(n: float) -> float:
        return px0 + ((math.log10(n) - logn_min) / (logn_max - logn_min)) * pw

    def py(se: float) -> float:
        return py0 + ph - ((math.log10(se) - logse_min) / (logse_max - logse_min)) * ph

    for n_tick, n_lbl in [(100, "10^2"), (500, "500"), (1000, "10^3"), (5000, "5000")]:
        tx = px(n_tick)
        elems.append(f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py0 + ph:.1f}" stroke="#DDD5C7" stroke-width="1.3" />')
        elems.append(f'<text x="{tx:.1f}" y="{py0 + ph + 32:.1f}" text-anchor="middle" font-size="19" fill="#5A554E">{n_lbl}</text>')

    for se_tick, se_lbl in [(0.005, "0.005"), (0.01, "0.01"), (0.02, "0.02"), (0.03, "0.03")]:
        ty = py(se_tick)
        elems.append(f'<line x1="{px0:.1f}" y1="{ty:.1f}" x2="{px0 + pw:.1f}" y2="{ty:.1f}" stroke="#DDD5C7" stroke-width="1.3" />')
        elems.append(f'<text x="{px0 - 12:.1f}" y="{ty + 7:.1f}" text-anchor="end" font-size="19" fill="#5A554E">{se_lbl}</text>')

    elems.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="#5A554E" stroke-width="1.8" />')
    elems.append(f'<text x="{px0 + pw / 2:.1f}" y="782" text-anchor="middle" font-size="20" fill="#5A554E">Number of questions n (log10 scale)</text>')
    elems.append(f'<text x="112" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-size="20" fill="#5A554E" transform="rotate(-90 112 {py0 + ph / 2:.1f})">SE_Bernoulli (log10)</text>')

    pts_s43 = [
        (100, 0.0347, "n=100: 0.0347", 14, -10, "start"),
        (156, 0.0278, "n=156: 0.0278", 16, -6, "start"),
        (500, 0.0155, "n=500: 0.0155", 14, -10, "start"),
        (1000, 0.0110, "n=1,000: 0.0110", 14, -10, "start"),
        (2000, 0.0078, "n=2,000: 0.0078", -14, 22, "end"),
        (5000, 0.0049, "n=5,000: 0.0049", -16, 4, "end"),
    ]
    poly_pts = " ".join(f"{px(n):.1f},{py(se):.1f}" for n, se, *_ in pts_s43)
    elems.append(f'<polyline points="{poly_pts}" fill="none" stroke="#356482" stroke-width="4" />')

    for n, se, lbl, dx, dy, anch in pts_s43:
        cx, cy = px(n), py(se)
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="#356482" stroke="#FAF6EE" stroke-width="2" />')
        elems.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anch}" font-size="18" font-weight="700" fill="#1F2A2E">{lbl}</text>')

    # Callout for 4x -> 0.5x
    elems.append('<rect x="200" y="618" width="245" height="72" rx="8" fill="#FAF6EE" stroke="#356482" stroke-width="1.6" />')
    elems.append('<text x="322" y="647" text-anchor="middle" font-size="19" font-weight="700" fill="#356482">n=500 -&gt; n=2,000 (4x)</text>')
    elems.append('<text x="322" y="675" text-anchor="middle" font-size="19" fill="#1F2A2E">SE: 0.0155 -&gt; 0.0078 (0.50x)</text>')

    # --- RIGHT PANEL: GSM8k vs GSM1k (Slide 19) ---
    elems.append('<text x="839" y="218" font-size="26" font-weight="700" fill="#1F2A2E">B. Public GSM8k vs. Held-Out GSM1k</text>')
    elems.append('<text x="839" y="248" font-size="20" fill="#5A554E">Every plotted model drops below parity on unseen GSM1k</text>')

    sx0, sw = 920.0, 540.0
    sy0, sh = 290.0, 415.0
    smin, smax = 38.0, 68.0

    def sx(v: float) -> float:
        return sx0 + ((v - smin) / (smax - smin)) * sw

    def sy(v: float) -> float:
        return sy0 + sh - ((v - smin) / (smax - smin)) * sh

    for tick in (40, 45, 50, 55, 60, 65):
        tx = sx(tick)
        ty = sy(tick)
        elems.append(f'<line x1="{tx:.1f}" y1="{sy0:.1f}" x2="{tx:.1f}" y2="{sy0 + sh:.1f}" stroke="#DDD5C7" stroke-width="1.3" />')
        elems.append(f'<text x="{tx:.1f}" y="{sy0 + sh + 32:.1f}" text-anchor="middle" font-size="19" fill="#5A554E">{tick}%</text>')
        elems.append(f'<line x1="{sx0:.1f}" y1="{ty:.1f}" x2="{sx0 + sw:.1f}" y2="{ty:.1f}" stroke="#DDD5C7" stroke-width="1.3" />')
        elems.append(f'<text x="{sx0 - 12:.1f}" y="{ty + 7:.1f}" text-anchor="end" font-size="19" fill="#5A554E">{tick}%</text>')

    elems.append(f'<rect x="{sx0:.1f}" y="{sy0:.1f}" width="{sw:.1f}" height="{sh:.1f}" fill="none" stroke="#5A554E" stroke-width="1.8" />')
    elems.append(f'<text x="{sx0 + sw / 2:.1f}" y="782" text-anchor="middle" font-size="20" fill="#5A554E">Accuracy on GSM8k (%)</text>')
    elems.append(f'<text x="848" y="{sy0 + sh / 2:.1f}" text-anchor="middle" font-size="20" fill="#5A554E" transform="rotate(-90 848 {sy0 + sh / 2:.1f})">Accuracy on GSM1k (%)</text>')

    # y = x reference diagonal
    elems.append(
        f'<line x1="{sx(38):.1f}" y1="{sy(38):.1f}" x2="{sx(68):.1f}" y2="{sy(68):.1f}" '
        'stroke="#1F2A2E" stroke-width="2.2" stroke-dasharray="8 6" />'
    )
    elems.append(f'<text x="{sx(43.2):.1f}" y="{sy(46.2):.1f}" font-size="19" font-weight="700" fill="#1F2A2E" transform="rotate(-37 {sx(43.2):.1f} {sy(46.2):.1f})">y = x (no drop)</text>')

    # 7 named models from Slide 19 (Zhang et al. v1 Fig. 6): darkened text hues pass 4.5:1 on #F3ECE0
    models_s19 = [
        ("Mistral-7B-Inst-v0.2", 42.6, 39.9, "#356482", "#356482", 14, 6, "start"),
        ("Llama-3-8B", 49.9, 44.2, "#4B6B46", "#4B6B46", 14, 4, "start"),
        ("Xwin-Math-7B", 52.9, 42.8, "#B5493A", "#9E382B", 14, 10, "start"),
        ("Llama-2-70b", 53.8, 51.6, "#4B6B46", "#4B6B46", 14, 6, "start"),
        ("Phi-2", 56.9, 49.5, "#A87919", "#855E12", 0, 26, "middle"),
        ("Xwin-Math-13B", 63.1, 52.9, "#B5493A", "#9E382B", -12, -16, "end"),
        ("Mixtral-8x7B-Inst", 64.1, 59.4, "#356482", "#356482", -14, 6, "end"),
    ]
    for name, g8, g1, col_mark, col_txt, dx, dy, anch in models_s19:
        cx, cy = sx(g8), sy(g1)
        elems.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{sy(g8):.1f}" stroke="{col_txt}" stroke-width="1.8" stroke-dasharray="4 3" opacity="0.82" />')
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8.5" fill="{col_mark}" stroke="#FAF6EE" stroke-width="2" />')
        drop = g1 - g8
        txt = f"{name} ({drop:.1f} pp)"
        tw = len(txt) * 9.5 + 10
        tx = cx + dx
        ty = cy + dy
        rx_box = tx if anch == "start" else (tx - tw / 2 if anch == "middle" else tx - tw)
        elems.append(f'<rect x="{rx_box:.1f}" y="{ty - 17:.1f}" width="{tw:.1f}" height="23" rx="4" fill="#F3ECE0" opacity="0.94" />')
        elems.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anch}" font-size="17" font-weight="700" fill="{col_txt}">{txt}</text>')

    elems.append(
        '<text x="72" y="852" font-size="20" fill="#5A554E">'
        'Source: CMU ANLP Lecture 13, Slides 19 (Zhang et al. v1 Fig. 6) &amp; 43. Range [38%, 68%] omits origin; parity line shown.'
        '</text>'
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" width="1600" height="900">
  <rect width="1600" height="900" fill="#FAF6EE" />
  <g font-family="{FONT}">
    <text x="72" y="92" font-size="40" font-weight="700" fill="#1F2A2E">Halving Standard Error Needs 4x Questions; Held-Out GSM1k Drops</text>
    {"".join(elems)}
  </g>
</svg>
"""


def rasterize_svg(svg_str: str, png_path: Path) -> None:
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
* {{ margin: 0; padding: 0; border: 0; box-sizing: border-box; }}
html, body {{ width: 1600px; height: 900px; overflow: hidden; background: #FAF6EE; }}
svg {{ display: block; width: 1600px; height: 900px; }}
</style>
</head>
<body>{svg_str}</body>
</html>
"""
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        html_path = Path(tmp) / "fig.html"
        prof_dir = Path(tmp) / "profile"
        prof_dir.mkdir()
        html_path.write_text(html, encoding="utf-8")
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--user-data-dir={prof_dir}",
                "--force-device-scale-factor=1",
                "--window-size=1600,900",
                f"--screenshot={png_path}",
                f"file://{html_path}",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


def png_dimensions(png_path: Path) -> tuple[int, int]:
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Not PNG: {png_path}"
    return struct.unpack(">II", data[16:24])


def verify_svg_xml(svg_str: str, name: str) -> None:
    root = ET.fromstring(svg_str)
    assert root.tag.endswith("svg"), f"{name}: root not svg"


def compute_verified_math() -> dict:
    """Compute and cross-check all lecture metrics and constructed worked examples."""
    # Slide 24 ROUGE check
    p_r1, r_r1 = 4 / 5, 4 / 6
    f1_r1 = 2 * p_r1 * r_r1 / (p_r1 + r_r1)
    p_rl, r_rl = 2 / 5, 2 / 6
    f1_rl = 2 * p_rl * r_rl / (p_rl + r_rl)

    # Slide 33 Bernoulli plug-in SE check
    se_math_g = math.sqrt(0.655 * (1 - 0.655) / 5000) * 100.0
    se_math_d = math.sqrt(0.630 * (1 - 0.630) / 5000) * 100.0
    se_he_g_bin = math.sqrt(0.836 * (1 - 0.836) / 164) * 100.0
    se_he_d_bin = math.sqrt(0.867 * (1 - 0.867) / 164) * 100.0
    se_mgsm_g_bin = math.sqrt(0.753 * (1 - 0.753) / 2500) * 100.0

    # Slide 36 clustered SE ratios (printed vs recomputed from displayed 2dp)
    ratios = {
        "DROP": {"printed": 3.05, "from_displayed_2dp": round(1.34 / 0.44, 2)},
        "RACE-H": {"printed": 1.10, "from_displayed_2dp": round(0.51 / 0.46, 2)},
        "MGSM": {"printed": 1.88, "from_displayed_2dp": round(1.62 / 0.86, 2)},
    }

    # Slide 40 paired vs unpaired check + HumanEval marginal consistency check
    unpaired_math = math.sqrt(0.7**2 + 0.7**2)
    unpaired_he = math.sqrt(3.2**2 + 3.0**2)
    he_paired_from_slide33 = math.sqrt(3.2**2 + 3.0**2 - 2 * 0.64 * 3.2 * 3.0)
    unpaired_mgsm_cl = math.sqrt(1.6**2 + 1.5**2)

    # Slide 43 SE_Bernoulli (p = 0.86)
    s43 = {
        str(n): round(math.sqrt(0.86 * 0.14 / n), 4)
        for n in (100, 156, 500, 1000, 2000, 5000)
    }

    # Constructed 4-question paired vs unpaired SE check (not lecture data)
    sa = [1.0, 1.0, 0.0, 0.0]
    sb = [1.0, 0.0, 0.0, 0.0]
    n_c = 4
    mean_a = sum(sa) / n_c
    mean_b = sum(sb) / n_c
    var_a = sum((x - mean_a) ** 2 for x in sa) / (n_c - 1)
    var_b = sum((x - mean_b) ** 2 for x in sb) / (n_c - 1)
    se_a = math.sqrt(var_a / n_c)
    se_b = math.sqrt(var_b / n_c)
    se_unpaired_c = math.sqrt(se_a**2 + se_b**2)
    diffs = [a - b for a, b in zip(sa, sb)]
    mean_d = sum(diffs) / n_c
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n_c - 1)
    se_paired_c = math.sqrt(var_d / n_c)

    # Constructed 5-sample pass@K unbiased check (Chen et al. 2021)
    pass_at_1_unbiased = round(1.0 - math.comb(4, 1) / math.comb(5, 1), 4)
    pass_at_2_unbiased = round(1.0 - math.comb(4, 2) / math.comb(5, 2), 4)

    return {
        "slide24_rouge": {
            "rouge1_f1": round(f1_r1, 3),
            "rougeL_f1": round(f1_rl, 3),
        },
        "slide33_bernoulli_plugin_se_pp": {
            "MATH_Galleon": round(se_math_g, 2),
            "MATH_Dreadnought": round(se_math_d, 2),
            "HumanEval_Galleon_bernoulli_plugin": round(se_he_g_bin, 2),
            "HumanEval_Dreadnought_bernoulli_plugin": round(se_he_d_bin, 2),
            "MGSM_Galleon_iid": round(se_mgsm_g_bin, 2),
        },
        "slide36_clustered_ratios": ratios,
        "slide40_paired_and_unpaired_se_pp": {
            "MATH_unpaired": round(unpaired_math, 2),
            "HumanEval_unpaired": round(unpaired_he, 2),
            "HumanEval_paired_from_slide33_marginal_and_rho": round(he_paired_from_slide33, 2),
            "HumanEval_paired_printed_slide40": 2.1,
            "MGSM_unpaired_clustered": round(unpaired_mgsm_cl, 2),
        },
        "slide43_se_vs_n": s43,
        "constructed_4q_paired_check": {
            "mean_diff": mean_d,
            "se_a": round(se_a, 4),
            "se_b": round(se_b, 4),
            "se_unpaired": round(se_unpaired_c, 4),
            "se_paired": round(se_paired_c, 4),
            "reduction_pct": round((1.0 - se_paired_c / se_unpaired_c) * 100.0, 1),
        },
        "constructed_pass_at_k_n5_c1": {
            "pass_at_1": pass_at_1_unbiased,
            "pass_at_2": pass_at_2_unbiased,
        },
    }


def main() -> None:
    specs = [
        ("paired-ci-and-clustering", fig_paired_ci_and_clustering()),
        ("evaluation-pipeline-and-failure-modes", fig_evaluation_pipeline_and_failure_modes()),
        ("se-scaling-and-contamination-gap", fig_se_scaling_and_contamination_gap()),
    ]
    for name, svg_str in specs:
        verify_svg_xml(svg_str, name)
        svg_path = OUT_DIR / f"{name}.svg"
        png_path = OUT_DIR / f"{name}.png"
        svg_path.write_text(svg_str, encoding="utf-8")
        rasterize_svg(svg_str, png_path)
        w, h = png_dimensions(png_path)
        assert (w, h) == (1600, 900), f"{name} unexpected PNG size {w}x{h}"
        print(f"{name}: valid SVG + PNG {w}x{h}")

    manifest = {
        "lecture": "CMU CS11-711 Advanced NLP (Fall 2025) — Lecture 13: Evaluation and Benchmarks",
        "version": "v1 r2",
        "figures": [f"{name}.png" for name, _ in specs],
        "verified_math": compute_verified_math(),
        "palette": PALETTE,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
