#!/usr/bin/env python3
"""Generate v1 r2 figures and manifest.json for CMU ANLP Lecture 22 (Advanced Inference Strategies).

Outputs in ML/NLP/anlp22-assets/:
1. test-time-scaling-taxonomy.{svg,png}                    (Lead cover: explicit SVG -> 1600x900 RGB PNG)
2. parallel-aggregation-and-self-correction.{svg,png}      (Published Sun et al. 2024 MATH500 + Huang et al. 2024 GSM8K)
3. theorem2-marginalization-and-refinement-noise.{svg,png} (Constructed Theorem 2 + Slide 59 TAYLORSWIFT toy model)
4. manifest.json                                           (Provenance & verified numerical outputs)

Also saves 360px feed-width inspection previews under output/anlp22/feed_360/.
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

ASSETS_DIR = Path(__file__).resolve().parent
REPO = ASSETS_DIR.parents[2]
FEED_DIR = REPO / "output/anlp22/feed_360"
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


def clipped_normal_mean(mu: float, sigma: float, lo: float, hi: float) -> float:
    """Exact mean of X clipped to [lo, hi] for X ~ N(mu, sigma^2)."""
    a = (lo - mu) / sigma
    b = (hi - mu) / sigma
    phi = lambda z: math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return lo * Phi(a) + hi * (1.0 - Phi(b)) + mu * (Phi(b) - Phi(a)) + sigma * (phi(a) - phi(b))


def compute_verified_math() -> dict:
    """Record verbatim published slide/paper numbers and recompute constructed mathematical demos."""
    rng = np.random.default_rng(2026)

    # 1. Published Sun et al. (2024, arXiv:2403.09472, Fig. 4; Slide 42) 34B generator + 34B verifier on MATH500 (central estimates)
    sun_math = {
        "source": "Sun et al. (2024, arXiv:2403.09472, Fig. 4; Slide 42): 34B generator + 34B ORM+PRM on MATH500, central estimates only",
        "n_values": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
        "majority_voting": [23.21, 24.22, 29.80, 35.71, 40.28, 43.34, 45.16, 46.07, 46.52, 46.62, 46.53],
        "weighted_voting": [23.26, 29.58, 34.83, 39.21, 42.99, 45.84, 48.17, 49.87, 50.98, 51.81, 52.45],
        "best_of_n": [23.41, 29.76, 34.88, 39.10, 41.86, 43.94, 45.26, 45.97, 46.25, 46.37, 46.31],
        "weighted_vs_voting_1024_pts": round(52.45 - 46.53, 2),
        "weighted_vs_bon_1024_pts": round(52.45 - 46.31, 2),
    }

    # 2. Published Huang et al. (2024, arXiv:2310.01798, Fig. 1; Slide 58) GSM8K GPT-3.5 after 2 rounds
    huang_gsm8k = {
        "categories": ["No Change", "Correct to\nIncorrect", "Incorrect to\nCorrect", "Incorrect to\nIncorrect\n(diff. wrong)"],
        "pct": [74.7, 8.8, 7.6, 8.9],
        "sum_pct": round(74.7 + 8.8 + 7.6 + 8.9, 1),
        "net_delta_pts": round(7.6 - 8.8, 1),
    }

    # 3. Published Lightman et al. (2023) Best-of-1860 — Slide 31 verbatim
    lightman_1860 = {"ORM": 72.4, "PRM": 78.2, "Majority_Voting": 69.6}

    # 4. Published Minerva 62B MATH — Slide 38 verbatim
    minerva_62b = {
        "pass1_T0": 26.5,
        "majority_voting_1_at_k": 42.0,
        "pass1_T06": 21.8,
        "log_likelihood_1_at_k": 23.8,
    }

    # 5. Constructed Theorem 2 (Wu et al. 2024) + Reward-Hacking 3-answer demo (2,000 trials, seed 2026)
    Ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    TRIALS_T2 = 2000
    maxN = max(Ns)
    ans = rng.choice(3, size=(TRIALS_T2, maxN), p=[0.35, 0.45, 0.20])
    v = np.zeros((TRIALS_T2, maxN))
    m0, m1, m2 = (ans == 0), (ans == 1), (ans == 2)
    v[m0] = np.clip(rng.normal(0.78, 0.08, size=int(m0.sum())), 0.0, 0.96)
    v[m1] = np.clip(rng.normal(0.46, 0.08, size=int(m1.sum())), 0.0, 0.90)
    hack_fp = rng.random(int(m2.sum())) < 0.05  # 5% of a_hack draws = 1% of all draws
    v_m2 = np.clip(rng.normal(0.25, 0.05, size=int(m2.sum())), 0.0, 0.60)
    v_m2[hack_fp] = 0.99
    v[m2] = v_m2

    maj_acc, bon_acc, wv_acc = [], [], []
    for N in Ns:
        a_sub, v_sub = ans[:, :N], v[:, :N]
        c0 = (a_sub == 0).sum(axis=1) + rng.uniform(0, 1e-6, TRIALS_T2)
        c1 = (a_sub == 1).sum(axis=1) + rng.uniform(0, 1e-6, TRIALS_T2)
        c2 = (a_sub == 2).sum(axis=1) + rng.uniform(0, 1e-6, TRIALS_T2)
        maj_acc.append(round(float(np.mean((c0 > c1) & (c0 > c2)) * 100.0), 2))
        idx_max = np.argmax(v_sub, axis=1)
        bon_acc.append(round(float(np.mean(a_sub[np.arange(TRIALS_T2), idx_max] == 0) * 100.0), 2))
        w0 = np.sum(v_sub * (a_sub == 0), axis=1)
        w1 = np.sum(v_sub * (a_sub == 1), axis=1)
        w2 = np.sum(v_sub * (a_sub == 2), axis=1)
        wv_acc.append(round(float(np.mean((w0 > w1) & (w0 > w2)) * 100.0), 2))

    # Exact clipped expected v*g values
    ev0 = 0.35 * clipped_normal_mean(0.78, 0.08, 0.0, 0.96)
    ev1 = 0.45 * clipped_normal_mean(0.46, 0.08, 0.0, 0.90)
    ev2 = 0.20 * (0.95 * clipped_normal_mean(0.25, 0.05, 0.0, 0.60) + 0.05 * 0.99)

    theorem2_demo = {
        "seed": 2026,
        "numpy_version": np.__version__,
        "trials": TRIALS_T2,
        "probs": {"a_star": 0.35, "a_trap": 0.45, "a_hack": 0.20},
        "hack_spike_note": "v=0.99 occurs in 5% of a_hack draws (1.0% of all draws)",
        "expected_vg_clipped": {
            "a_star": round(ev0, 4),
            "a_trap": round(ev1, 4),
            "a_hack": round(ev2, 4),
        },
        "asymptotic_limits_pct": {"majority_voting": 0.0, "weighted_voting": 100.0},
        "n_values": Ns,
        "majority_voting_pct": maj_acc,
        "best_of_n_pct": bon_acc,
        "weighted_voting_pct": wv_acc,
        "bon_peak_pct": max(bon_acc),
        "bon_peak_n": Ns[int(np.argmax(bon_acc))],
    }

    # 6. Constructed reproduction of Slide 59 "TAYLORSWIFT" (L=11, uniform |V|=26) with empirical 10th-90th percentile bands
    L, V, T, TRIALS_TS = 11, 26, 300, 200
    target = np.arange(L)  # Under uniform i.i.d. sampling, any 11-symbol target has identical correct-count distribution
    rng_ts = np.random.default_rng(2026)

    def sim_refine(noise_p: float) -> dict:
        hist = np.zeros((TRIALS_TS, T))
        for tr in range(TRIALS_TS):
            seq = rng_ts.integers(0, V, size=L)
            hist[tr, 0] = int(np.sum(seq == target))
            for step in range(1, T):
                is_wrong = (seq != target)
                flagged = np.logical_xor(is_wrong, rng_ts.random(L) < noise_p) if noise_p > 0.0 else is_wrong
                n_resamp = int(np.sum(flagged))
                if n_resamp > 0:
                    seq[flagged] = rng_ts.integers(0, V, size=n_resamp)
                hist[tr, step] = int(np.sum(seq == target))
        return {
            "mean": hist.mean(axis=0).tolist(),
            "p10": np.percentile(hist, 10, axis=0).tolist(),
            "p90": np.percentile(hist, 90, axis=0).tolist(),
        }

    def sim_bon_ts() -> dict:
        hist = np.zeros((TRIALS_TS, T))
        for tr in range(TRIALS_TS):
            best_c = 0
            for step in range(T):
                c = int(np.sum(rng_ts.integers(0, V, size=L) == target))
                if c > best_c:
                    best_c = c
                hist[tr, step] = best_c
        return {
            "mean": hist.mean(axis=0).tolist(),
            "p10": np.percentile(hist, 10, axis=0).tolist(),
            "p90": np.percentile(hist, 90, axis=0).tolist(),
        }

    r00 = sim_refine(0.0)
    r01 = sim_refine(0.01)
    r40 = sim_refine(0.40)
    bon = sim_bon_ts()

    def markov_stationary(p: float) -> float:
        return L * (1.0 - p) / (1.0 + (V - 2.0) * p)

    ts_demo = {
        "seed": 2026,
        "numpy_version": np.__version__,
        "trials": TRIALS_TS,
        "length": L,
        "vocab": V,
        "generations": T,
        "metric_note": "Refinement tracks current sequence correct count; Best-of-N tracks running maximum over independent draws (10th-90th percentile empirical bands, zero clipping).",
        "markov_stationary_exact": {
            "p_0.00": round(markov_stationary(0.0), 2),
            "p_0.01": round(markov_stationary(0.01), 2),
            "p_0.40": round(markov_stationary(0.40), 2),
        },
        "step300_mc_mean": {
            "refine_0.00": round(float(r00["mean"][-1]), 2),
            "refine_0.01": round(float(r01["mean"][-1]), 2),
            "refine_0.40": round(float(r40["mean"][-1]), 2),
            "bon_0.00": round(float(bon["mean"][-1]), 2),
        },
        "curves": {"x": list(range(1, T + 1)), "r00": r00, "r01": r01, "r40": r40, "bon": bon},
    }

    return {
        "sun_et_al_2024_math": sun_math,
        "huang_et_al_2024_gsm8k": huang_gsm8k,
        "lightman_et_al_2023_best_of_1860": lightman_1860,
        "minerva_62b_math": minerva_62b,
        "theorem2_demo": theorem2_demo,
        "taylorswift_demo": ts_demo,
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
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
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
        subprocess.run(
            [
                CHROME_BIN, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                "--window-size=1600,900", "--force-device-scale-factor=1",
                f"--screenshot={raw_png}", f"file://{html_path}",
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        with Image.open(raw_png) as im:
            im.convert("RGB").crop((0, 0, 1600, 900)).save(png_path, format="PNG", dpi=(200, 200), optimize=True)
    make_feed_preview(png_path)


def save_mpl_outputs(fig: mpl.figure.Figure, stem: str) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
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


def arrow_poly(x1: float, y1: float, x2: float, y2: float, color: str, stroke: float = 2.6, head: float = 11.0) -> str:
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


def figure_1_test_time_taxonomy() -> None:
    """Explicit SVG lead cover (1600x900) engineered for crisp 360px feed legibility (large titles, badges, and 1 key worked comparison per pillar)."""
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
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
        f'<rect width="1600" height="900" fill="{bg}"/>',
        f'<text x="44" y="68" font-family="{FONT}" font-size="45" font-weight="800" fill="{ink}">Test-Time Compute: Sample, Refine, or Think Longer</text>',
        f'<text x="44" y="106" font-family="{FONT}" font-size="23" font-weight="500" fill="{muted}">Three scaling levers trade verifier quality and feedback noise against inference token budgets</text>',
        f'<line x1="44" y1="124" x2="1556" y2="124" stroke="{grid}" stroke-width="1.8"/>',
    ]

    # --- COLUMN 1: SAMPLE MANY (PARALLEL) ---
    parts.append(f'<rect x="44" y="144" width="486" height="696" rx="14" fill="{card}" stroke="{grid}" stroke-width="1.6"/>')
    parts.append(f'<text x="68" y="192" font-family="{FONT}" font-size="33" font-weight="800" fill="{blue}">1. Sample Many</text>')
    parts.append(f'<rect x="68" y="210" width="438" height="66" rx="10" fill="{blue}"/>')
    parts.append(f'<text x="287" y="252" text-anchor="middle" font-family="{FONT}" font-size="26" font-weight="800" fill="{white}">Weighted Voting &gt; Best-of-N</text>')

    parts.append(f'<rect x="68" y="298" width="438" height="162" rx="10" fill="{blue_s}" stroke="{blue}" stroke-width="1.6"/>')
    parts.append(f'<text x="86" y="334" font-family="{FONT}" font-size="22" font-weight="800" fill="{blue}">Parallel Aggregation Rules</text>')
    parts.append(f'<text x="86" y="372" font-family="{FONT}" font-size="21" font-weight="700" fill="{ink}">Best-of-N: argmax v(y_i)</text>')
    parts.append(f'<text x="86" y="408" font-family="{FONT}" font-size="21" font-weight="700" fill="{ink}">Weighted: argmax Σ v(y_i) · 1[a(y_i)=a]</text>')
    parts.append(f'<text x="86" y="442" font-family="{FONT}" font-size="18.5" fill="{muted}">N → ∞ limit: argmax Σ_z v · g (Thm. 2)</text>')

    parts.append(f'<rect x="68" y="482" width="438" height="174" rx="10" fill="{card_l}" stroke="{grid}" stroke-width="1.5"/>')
    parts.append(f'<text x="86" y="518" font-family="{FONT}" font-size="22" font-weight="800" fill="{ink}">MATH500 (Sun et al., N=1024)</text>')
    parts.append(f'<text x="86" y="562" font-family="{FONT}" font-size="27" font-weight="800" fill="{sage}">Weighted Voting: 52.45%</text>')
    parts.append(f'<text x="86" y="600" font-family="{FONT}" font-size="21" font-weight="700" fill="{ink}">Majority 46.53% · BoN 46.31%</text>')
    parts.append(f'<text x="86" y="636" font-family="{FONT}" font-size="18.5" fill="{muted}">Lightman PRM (N=1860): 78.2% vs 72.4%</text>')

    parts.append(f'<rect x="68" y="678" width="438" height="138" rx="10" fill="{terra_s}" stroke="{terra_f}" stroke-width="1.6"/>')
    parts.append(f'<text x="86" y="714" font-family="{FONT}" font-size="21.5" font-weight="800" fill="{terra}">Risk: Verifier Reward Hacking</text>')
    parts.append(f'<text x="86" y="752" font-family="{FONT}" font-size="20" font-weight="700" fill="{ink}">Cobbe et al.: peaks ~39.6% (N=400)</text>')
    parts.append(f'<text x="86" y="788" font-family="{FONT}" font-size="20" font-weight="800" fill="{terra}">drops to ~37.2% by N=3,200</text>')

    # --- COLUMN 2: REFINE SEQUENTIALLY ---
    parts.append(f'<rect x="557" y="144" width="486" height="696" rx="14" fill="{card}" stroke="{grid}" stroke-width="1.6"/>')
    parts.append(f'<text x="581" y="192" font-family="{FONT}" font-size="33" font-weight="800" fill="{terra}">2. Refine Sequentially</text>')
    parts.append(f'<rect x="581" y="210" width="438" height="66" rx="10" fill="{terra_f}"/>')
    parts.append(f'<text x="800" y="252" text-anchor="middle" font-family="{FONT}" font-size="26" font-weight="800" fill="{white}">Extrinsic Wins · Intrinsic Drifts</text>')

    # Loop diagram box
    parts.append(f'<rect x="581" y="298" width="438" height="162" rx="10" fill="{card_l}" stroke="{grid}" stroke-width="1.5"/>')
    parts.append(f'<text x="599" y="332" font-family="{FONT}" font-size="21" font-weight="800" fill="{ink}">Feedback Loop: y^(i+1) ~ g(x, y^(i), F)</text>')
    parts.append(f'<rect x="601" y="352" width="114" height="52" rx="8" fill="{blue_s}" stroke="{blue}" stroke-width="2.0"/>')
    parts.append(f'<text x="658" y="384" text-anchor="middle" font-family="{FONT}" font-size="20" font-weight="800" fill="{ink}">Draft y</text>')
    parts.append(arrow_poly(715, 378, 748, 378, ink, stroke=2.6, head=10.5))
    parts.append(f'<rect x="748" y="352" width="128" height="52" rx="8" fill="{ochre_s}" stroke="{ochre_f}" stroke-width="2.0"/>')
    parts.append(f'<text x="812" y="384" text-anchor="middle" font-family="{FONT}" font-size="20" font-weight="800" fill="{ink}">Check F</text>')
    parts.append(arrow_poly(876, 378, 907, 378, ink, stroke=2.6, head=10.5))
    parts.append(f'<rect x="907" y="352" width="94" height="52" rx="8" fill="{sage_s}" stroke="{sage_f}" stroke-width="2.0"/>')
    parts.append(f'<text x="954" y="384" text-anchor="middle" font-family="{FONT}" font-size="20" font-weight="800" fill="{ink}">Revise</text>')
    parts.append(f'<polyline points="954,404 954,438 658,438 658,404" fill="none" stroke="{muted}" stroke-width="2.2"/>')
    parts.append('<polygon points="658,404 651,415 665,415" fill="#4E5D64"/>')

    # Extrinsic box
    parts.append(f'<rect x="581" y="482" width="438" height="156" rx="10" fill="{sage_s}" stroke="{sage_f}" stroke-width="1.6"/>')
    parts.append(f'<text x="599" y="518" font-family="{FONT}" font-size="22" font-weight="800" fill="{sage}">Extrinsic Verifiers Succeed</text>')
    parts.append(f'<text x="599" y="556" font-family="{FONT}" font-size="20.5" font-weight="700" fill="{ink}">MBPP (UT + Expl.): 72.2% → 75.6%</text>')
    parts.append(f'<text x="599" y="592" font-family="{FONT}" font-size="20.5" font-weight="700" fill="{ink}">AlphaVerus (Verifier): ~27% → ~33%</text>')
    parts.append(f'<text x="599" y="622" font-family="{FONT}" font-size="17.5" fill="{muted}">Localizes exact bugs; breaks parallel plateau</text>')

    # Intrinsic box
    parts.append(f'<rect x="581" y="658" width="438" height="158" rx="10" fill="{terra_s}" stroke="{terra_f}" stroke-width="1.6"/>')
    parts.append(f'<text x="599" y="694" font-family="{FONT}" font-size="22" font-weight="800" fill="{terra}">Intrinsic Critique Fails Math</text>')
    parts.append(f'<text x="599" y="734" font-family="{FONT}" font-size="24" font-weight="800" fill="{terra}">GSM8K: -1.2 pts net (2 rds)</text>')
    parts.append(f'<text x="599" y="768" font-family="{FONT}" font-size="19.5" font-weight="700" fill="{ink}">8.8% Correct→Wrong vs 7.6% Fixed</text>')
    parts.append(f'<text x="599" y="798" font-family="{FONT}" font-size="17.5" fill="{muted}">Huang et al. (2024), GPT-3.5 self-critique</text>')

    # --- COLUMN 3: THINK LONGER (LONG CoT) ---
    parts.append(f'<rect x="1070" y="144" width="486" height="696" rx="14" fill="{card}" stroke="{grid}" stroke-width="1.6"/>')
    parts.append(f'<text x="1094" y="192" font-family="{FONT}" font-size="33" font-weight="800" fill="{sage}">3. Think Longer</text>')
    parts.append(f'<rect x="1094" y="210" width="438" height="66" rx="10" fill="{sage_f}"/>')
    parts.append(f'<text x="1313" y="252" text-anchor="middle" font-family="{FONT}" font-size="26" font-weight="800" fill="{white}">RL Search · L1 Length Control</text>')

    parts.append(f'<rect x="1094" y="298" width="438" height="162" rx="10" fill="{sage_s}" stroke="{sage_f}" stroke-width="1.6"/>')
    parts.append(f'<text x="1112" y="334" font-family="{FONT}" font-size="22" font-weight="800" fill="{sage}">Long CoT Internalizes Search</text>')
    parts.append(f'<text x="1112" y="372" font-family="{FONT}" font-size="21" font-weight="800" fill="{ink}">Sample (z, y) ~ p_θ(z, y | x)</text>')
    parts.append(f'<text x="1112" y="408" font-family="{FONT}" font-size="19.5" fill="{ink}">Backtracking, retries &amp; verification</text>')
    parts.append(f'<text x="1112" y="440" font-family="{FONT}" font-size="18" fill="{muted}">Learned via RL on verifiable outcomes</text>')

    parts.append(f'<rect x="1094" y="482" width="438" height="156" rx="10" fill="{blue_s}" stroke="{blue}" stroke-width="1.6"/>')
    parts.append(f'<text x="1112" y="518" font-family="{FONT}" font-size="22" font-weight="800" fill="{blue}">DeepSeek-R1-Zero (AIME 2024)</text>')
    parts.append(f'<text x="1112" y="560" font-family="{FONT}" font-size="25" font-weight="800" fill="{sage}">pass@1 77.9% → Cons@16 86.7%</text>')
    parts.append(f'<text x="1112" y="596" font-family="{FONT}" font-size="19.5" font-weight="700" fill="{ink}">Train length rises ~500 → ~14K tok</text>')
    parts.append(f'<text x="1112" y="624" font-family="{FONT}" font-size="17.5" fill="{muted}">Long CoT stacks cleanly with voting</text>')

    parts.append(f'<rect x="1094" y="658" width="438" height="158" rx="10" fill="{ochre_s}" stroke="{ochre_f}" stroke-width="1.6"/>')
    parts.append(f'<text x="1112" y="694" font-family="{FONT}" font-size="22" font-weight="800" fill="{ochre}">Controlling Token Budgets</text>')
    parts.append(f'<text x="1112" y="732" font-family="{FONT}" font-size="20" font-weight="700" fill="{ink}">s1: test-time "wait" / "final answer"</text>')
    parts.append(f'<text x="1112" y="768" font-family="{FONT}" font-size="20.5" font-weight="800" fill="{sage}">L1: RL length penalty beats s1</text>')
    parts.append(f'<text x="1112" y="798" font-family="{FONT}" font-size="17.5" fill="{muted}">Across 512–3,600 requested token budgets</text>')

    parts.append(
        f'<text x="44" y="874" font-family="{FONT}" font-size="15.5" fill="{muted}">'
        'Sources: CMU ANLP Fall 2025 Lecture 22 — Cobbe et al. (2021), Lightman et al. (2023), Sun et al. (2024), Huang et al. (2024), DeepSeek (2025), Muennighoff et al. (2025), Aggarwal &amp; Welleck (2025).'
        '</text>'
    )
    parts.append("</svg>")
    render_svg_to_png("\n".join(parts), "test-time-scaling-taxonomy")


def figure_2_measured_benchmarks(v: dict) -> None:
    """Matplotlib 2-panel published benchmarks: Sun et al. 2024 MATH500 (Slide 42) + Huang et al. 2024 GSM8K (Slide 58)."""
    with mpl.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(8.0, 4.5), dpi=200, facecolor=PALETTE["background"],
            gridspec_kw={"width_ratios": [1.18, 0.92], "wspace": 0.25},
        )
        fig.subplots_adjust(left=0.088, right=0.975, top=0.79, bottom=0.185)

        fig.text(
            0.032, 0.935,
            "Weighted Voting Beats Best-of-N by +6.1 Pts on MATH500; Intrinsic Self-Correction Hurts GSM8K",
            fontsize=10.4, fontweight="bold", color=PALETTE["ink"],
        )
        fig.text(
            0.032, 0.880,
            "Published central estimates  ·  Left: 34B MATH500 (Sun et al. 2024, Fig. 4)  ·  Right: GSM8K GPT-3.5, 2 rounds (Huang et al. 2024)",
            fontsize=7.4, color=PALETTE["muted"],
        )

        # --- LEFT PANEL: Sun et al. 2024 MATH500 (base-2 log x, linear y 20-56%, markers + lines) ---
        sm = v["sun_et_al_2024_math"]
        ns = np.array(sm["n_values"], dtype=float)
        ax1.set_facecolor(PALETTE["background"])
        ax1.plot(ns, sm["weighted_voting"], color=PALETTE["sage_fill"], linestyle="-", marker="o", markersize=5.4, lw=2.3, label="Weighted Voting")
        ax1.plot(ns, sm["majority_voting"], color=PALETTE["terracotta_fill"], linestyle="--", marker="s", markersize=5.0, lw=2.0, label="Majority Voting")
        ax1.plot(ns, sm["best_of_n"], color=PALETTE["blue"], linestyle="-.", marker="^", markersize=5.3, lw=2.0, label="Best-of-N")

        ax1.annotate("52.45%", xy=(1024, 52.45), xytext=(-26, 7), textcoords="offset points", fontsize=7.2, fontweight="bold", color=PALETTE["sage"])
        ax1.annotate("46.53%", xy=(1024, 46.53), xytext=(-28, 7), textcoords="offset points", fontsize=6.9, fontweight="bold", color=PALETTE["terracotta"])
        ax1.annotate("46.31%", xy=(1024, 46.31), xytext=(-28, -13), textcoords="offset points", fontsize=6.9, fontweight="bold", color=PALETTE["blue"])

        ax1.annotate(
            "N=1024: +5.92 pts vs Voting\n+6.14 pts vs Best-of-N",
            xy=(1024, 52.45), xytext=(2.2, 50.6),
            fontsize=6.8, fontweight="bold", color=PALETTE["sage"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["sage_soft"], edgecolor=PALETTE["sage_fill"], lw=0.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["sage"], lw=1.1, connectionstyle="arc3,rad=-0.10"),
        )

        ax1.set_xscale("log", base=2)
        ax1.set_xlim(0.75, 1650)
        ax1.set_ylim(20, 56.5)
        ax1.set_xticks(ns)
        ax1.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256", "512", "1024"], fontsize=6.5, fontweight="bold")
        ax1.set_xlabel("Number of Generated Solutions N (base-2 log)", fontsize=8.1, fontweight="bold")
        ax1.set_ylabel("MATH500 Solve Rate (%)", fontsize=8.2, fontweight="bold")
        ax1.set_title("MATH500 (34B + Learned RM, Central Est.)", fontsize=8.6, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax1.grid(True, color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="lower right", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=6.9)

        # --- RIGHT PANEL: Huang et al. 2024 GSM8K GPT-3.5 (ZERO-BASELINE bar chart) ---
        hg = v["huang_et_al_2024_gsm8k"]
        ax2.set_facecolor(PALETTE["background"])
        x_pos = np.arange(4)
        bar_cols = [PALETTE["blue"], PALETTE["terracotta_fill"], PALETTE["sage_fill"], PALETTE["slate_dark"]]
        bars = ax2.bar(x_pos, hg["pct"], width=0.58, color=bar_cols, edgecolor=PALETTE["ink"], linewidth=0.8, zorder=3)
        for rect, val in zip(bars, hg["pct"]):
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0, val + 1.6,
                f"{val:.1f}%", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=PALETTE["ink"],
            )

        ax2.annotate(
            "Net accuracy: -1.2 pts\n(8.8% broken > 7.6% fixed;\nafter 2 intrinsic rounds)",
            xy=(1.5, 11.2), xytext=(1.12, 43.0),
            fontsize=6.9, fontweight="bold", color=PALETTE["terracotta"],
            bbox=dict(boxstyle="round,pad=0.26", facecolor=PALETTE["terracotta_soft"], edgecolor=PALETTE["terracotta_fill"], lw=0.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["terracotta"], lw=1.2),
            zorder=5,
        )

        ax2.set_ylim(0, 86.0)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(hg["categories"], fontsize=6.5, fontweight="bold")
        ax2.set_ylabel("Share of GSM8K Responses (%)", fontsize=8.2, fontweight="bold")
        ax2.set_title("GSM8K Intrinsic Self-Correction (Zero Baseline)", fontsize=8.5, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax2.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8, zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        fig.text(
            0.032, 0.025,
            "Sources: Left from Sun et al. (2024, arXiv:2403.09472 Fig. 4; Slide 42; central estimates without variability bands). Right from Huang et al. (2024; Slide 58; sums to 100.0%).",
            fontsize=6.2, color=PALETTE["muted"],
        )
        save_mpl_outputs(fig, "parallel-aggregation-and-self-correction")


def figure_3_constructed_theory(v: dict) -> None:
    """Matplotlib 2-panel constructed mathematical demonstrations: Theorem 2 + Slide 59 TAYLORSWIFT toy model."""
    with mpl.rc_context(STYLE_RC):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(8.0, 4.5), dpi=200, facecolor=PALETTE["background"],
            gridspec_kw={"width_ratios": [1.0, 1.05], "wspace": 0.25},
        )
        fig.subplots_adjust(left=0.088, right=0.975, top=0.79, bottom=0.185)

        fig.text(
            0.032, 0.935,
            "Weighted Voting Converges to Σ v·g; Feedback Noise Caps Sequential Refinement",
            fontsize=10.8, fontweight="bold", color=PALETTE["ink"],
        )
        fig.text(
            0.032, 0.880,
            "Constructed demos (seed=2026)  ·  Left: Wu et al. Theorem 2 (2,000 trials)  ·  Right: Slide 59 unigram model (200 trials, 10–90% bands)",
            fontsize=7.3, color=PALETTE["muted"],
        )

        # --- LEFT PANEL: Constructed Theorem 2 & Reward-Hacking 3-answer demo ---
        t2 = v["theorem2_demo"]
        ns = np.array(t2["n_values"], dtype=float)
        ax1.set_facecolor(PALETTE["background"])
        ax1.plot(ns, t2["weighted_voting_pct"], color=PALETTE["sage_fill"], linestyle="-", marker="o", markersize=5.2, lw=2.3, label="Weighted Voting (E[v·g]: 0.273 > 0.207)")
        ax1.plot(ns, t2["best_of_n_pct"], color=PALETTE["blue"], linestyle="-.", marker="^", markersize=5.4, lw=2.1, label="Best-of-N (1% overall v=0.99 FP spike)")
        ax1.plot(ns, t2["majority_voting_pct"], color=PALETTE["terracotta_fill"], linestyle="--", marker="s", markersize=4.8, lw=2.0, label="Majority Voting (g(a*)=0.35 < 0.45)")

        # Place Best-of-N annotation cleanly beside its N=8 peak inside upper-left whitespace (zero curve crossings, zero gutter overflow)
        ax1.annotate(
            f"BoN peaks {t2['bon_peak_pct']:.1f}% (N={t2['bon_peak_n']}),\nthen hacks to {t2['best_of_n_pct'][-1]:.1f}%",
            xy=(t2["bon_peak_n"], t2["bon_peak_pct"]), xytext=(0.95, 92.5),
            fontsize=6.5, fontweight="bold", color=PALETTE["blue"],
            bbox=dict(boxstyle="round,pad=0.23", facecolor=PALETTE["blue_soft"], edgecolor=PALETTE["blue"], lw=0.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue"], lw=1.1),
        )
        ax1.annotate(
            f"N=512: {t2['weighted_voting_pct'][-1]:.2f}%\n(limit 100%)",
            xy=(512, t2["weighted_voting_pct"][-1]), xytext=(4, -28), textcoords="offset points",
            ha="right", fontsize=6.7, fontweight="bold", color=PALETTE["sage"],
        )

        ax1.set_xscale("log", base=2)
        ax1.set_xlim(0.75, 760)
        ax1.set_ylim(-3, 108)
        ax1.set_xticks(ns)
        ax1.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"], fontsize=6.7, fontweight="bold")
        ax1.set_xlabel("Candidate Samples N (base-2 log)", fontsize=8.2, fontweight="bold")
        ax1.set_ylabel("Accuracy on Constructed Problem (%)", fontsize=8.1, fontweight="bold")
        ax1.set_title("Constructed Theorem 2 & Reward-Hacking Limit", fontsize=8.6, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax1.grid(True, color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=6.3)

        # --- RIGHT PANEL: Constructed Slide 59 "TAYLORSWIFT" refinement noise toy model (empirical 10th-90th percentile bands, zero clipping) ---
        ts = v["taylorswift_demo"]
        c = ts["curves"]
        xs = np.array(c["x"])
        ax2.set_facecolor(PALETTE["background"])
        ax2.axhline(11.0, color=PALETTE["muted"], linestyle=":", linewidth=1.2, label="Target optimal (11/11 chars)")

        def plot_qband(series: dict, col: str, ls: str, lbl: str):
            ax2.fill_between(xs, series["p10"], series["p90"], color=col, alpha=0.14)
            ax2.plot(xs, series["mean"], color=col, linestyle=ls, lw=2.1, label=lbl)

        plot_qband(c["r00"], PALETTE["blue"], "-", f"Refine cur (p=0.00 -> {ts['step300_mc_mean']['refine_0.00']:.2f})")
        plot_qband(c["r01"], PALETTE["ochre_fill"], "-.", f"Refine cur (p=0.01 -> {ts['step300_mc_mean']['refine_0.01']:.2f})")
        plot_qband(c["bon"], PALETTE["terracotta_fill"], "--", f"Best-of-N best (p=0 -> {ts['step300_mc_mean']['bon_0.00']:.2f})")
        plot_qband(c["r40"], PALETTE["sage_fill"], ":", f"Refine cur (p=0.40 -> {ts['step300_mc_mean']['refine_0.40']:.2f})")

        ax2.annotate(
            "Markov steady state (p=0.01):\n11(1-p)/(1+24p) = 8.78",
            xy=(230, c["r01"]["mean"][229]), xytext=(26, 6.2),
            fontsize=6.3, fontweight="bold", color=PALETTE["ochre"],
            bbox=dict(boxstyle="round,pad=0.23", facecolor=PALETTE["ochre_soft"], edgecolor=PALETTE["ochre_fill"], lw=0.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ochre"], lw=1.1),
        )

        ax2.set_xlim(0, 305)
        ax2.set_ylim(-0.3, 11.8)
        ax2.set_yticks([0, 2, 4, 6, 8, 10, 11])
        ax2.set_xlabel("Total Sequence Generations", fontsize=8.2, fontweight="bold")
        ax2.set_ylabel("Correct Characters (out of 11)", fontsize=8.2, fontweight="bold")
        ax2.set_title("Constructed Unigram Refinement Toy Model", fontsize=8.6, fontweight="bold", color=PALETTE["ink"], pad=7)
        ax2.grid(True, color=PALETTE["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=6.0)

        fig.text(
            0.032, 0.025,
            "Note: Constructed demonstrations (Slides 28, 43–46 Thm. 2; Slide 59 unigram model with uniform |V|=26, symmetric flip noise p, 10th–90th percentile empirical bands).",
            fontsize=6.2, color=PALETTE["muted"],
        )
        save_mpl_outputs(fig, "theorem2-marginalization-and-refinement-noise")


def main() -> None:
    verified = compute_verified_math()
    figure_1_test_time_taxonomy()
    figure_2_measured_benchmarks(verified)
    figure_3_constructed_theory(verified)

    compact = dict(verified)
    compact["taylorswift_demo"] = {k: val for k, val in verified["taylorswift_demo"].items() if k != "curves"}

    manifest = {
        "lecture": "CMU CS11-711 Advanced NLP (Fall 2025) — Lecture 22: Advanced Inference Strategies",
        "version": "v1 r2",
        "numpy_version": np.__version__,
        "figures": [
            {
                "png": "test-time-scaling-taxonomy.png",
                "svg": "test-time-scaling-taxonomy.svg",
                "generator": "explicit SVG + Chrome headless raster (1600x900)",
                "role": "lead_cover",
                "sources": [
                    "Author synthesis of Lecture 22 Slides 14-73 designed for 360px feed legibility",
                    "Sun et al. (2024, arXiv:2403.09472 Fig. 4; Slide 42), Lightman et al. (2023; Slide 31), Cobbe et al. (2021; Slide 28)",
                    "Chen et al. (2023 MBPP Table 1(b); Slide 52), AlphaVerus (Slide 54), Huang et al. (2024 GSM8K 2-round; Slide 58), DeepSeek-R1-Zero (Slide 67), s1 (Slide 70), L1 (Slide 72)",
                ],
            },
            {
                "png": "parallel-aggregation-and-self-correction.png",
                "svg": "parallel-aggregation-and-self-correction.svg",
                "generator": "matplotlib 200dpi (8x4.5 in) -> opaque RGB 1600x900 PNG",
                "role": "published_benchmarks",
                "sources": [
                    "Left: Central estimates from Sun et al. (2024, arXiv:2403.09472 Fig. 4; Slide 42) 34B generator + 34B verifier on MATH500 (omits original paper variability bands)",
                    "Right: Verbatim 4-category GSM8K GPT-3.5 2-round intrinsic self-correction breakdown from Huang et al. (2024; Slide 58)",
                ],
            },
            {
                "png": "theorem2-marginalization-and-refinement-noise.png",
                "svg": "theorem2-marginalization-and-refinement-noise.svg",
                "generator": "matplotlib 200dpi (8x4.5 in) -> opaque RGB 1600x900 PNG",
                "role": "constructed_mathematical_demos",
                "sources": [
                    "Left: Constructed 3-answer Theorem 2 + reward-hacking Monte Carlo demo (2,000 trials, seed=2026; exact clipped expected v*g)",
                    "Right: Constructed reproduction of Slide 59 unigram refinement model (L=11, uniform |V|=26, symmetric flip noise p, 200 trials, 10th-90th percentile empirical bands) with exact Markov steady-state formula",
                ],
            },
        ],
        "verified_math": compact,
    }
    (ASSETS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Generated Lecture 22 v1 r2 figures + manifest.json successfully.")


if __name__ == "__main__":
    main()
