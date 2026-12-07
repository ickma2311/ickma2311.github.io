#!/usr/bin/env python3
"""Generate 1600x900 SVG/PNG explanatory figures and verify math for CMU ANLP Lecture 17 (v1 r2)."""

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
FEED_DIR = REPO_ROOT / "output" / "anlp17" / "feed_360"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

PALETTE = {
    "background": "#FAF6EE",
    "ink": "#1F2A2E",
    "muted": "#4A453F",
    "blue": "#356482",
    "terracotta": "#B5493A",
    "terracotta_text": "#9E382B",
    "sage": "#4B6B46",
    "sage_text": "#354D32",
    "ochre": "#A87919",
    "ochre_text": "#7C580F",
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
    """Compute exact entropy values and rollout scaling arithmetic for Figure 3."""
    steps = [
        ("1. Scroll down", "Routine", [0.92, 0.04, 0.02, 0.02]),
        ("2. Focus bar", "Routine", [0.90, 0.05, 0.03, 0.02]),
        ("3. Type query", "Routine", [0.94, 0.03, 0.02, 0.01]),
        ("4. Pick result", "Decision", [0.38, 0.32, 0.18, 0.12]),
        ("5. Scroll pane", "Routine", [0.88, 0.06, 0.04, 0.02]),
        ("6. Open menu", "Decision", [0.42, 0.28, 0.20, 0.10]),
        ("7. Toggle flag", "Decision", [0.48, 0.27, 0.15, 0.10]),
        ("8. Click Done", "Routine", [0.95, 0.02, 0.02, 0.01]),
    ]
    tau_h = 0.80
    entropy_rows = []
    for label, kind, probs in steps:
        assert abs(sum(probs) - 1.0) < 1e-9
        h = -sum(p * math.log(p) for p in probs if p > 0)
        entropy_rows.append(
            {
                "label": label,
                "kind": kind,
                "probs": probs,
                "entropy_nats": round(h, 4),
                "active": h >= tau_h,
            }
        )

    n_traj = 180
    steps_per_traj = 15
    env_sec_per_step = 1.5
    serial_env_per_traj = steps_per_traj * env_sec_per_step  # 22.5 s
    gpu_sec_per_batch = 12.0
    m_values = [10, 30, 60, 90, 180]
    scaling_rows = []
    for m in m_values:
        waves = math.ceil(n_traj / m)
        env_sec = waves * serial_env_per_traj
        total_sec = env_sec + gpu_sec_per_batch
        scaling_rows.append(
            {
                "instances": m,
                "waves": waves,
                "env_sec": round(env_sec, 1),
                "gpu_sec": gpu_sec_per_batch,
                "total_sec": round(total_sec, 1),
                "cpu_share_pct": round(100.0 * env_sec / total_sec, 1),
            }
        )

    return {
        "entropy_filter_worked_example": {
            "tau_h_nats": tau_h,
            "max_4way_entropy_nats": round(math.log(4), 4),
            "active_steps": sum(1 for r in entropy_rows if r["active"]),
            "total_steps": len(entropy_rows),
            "masked_pct": round(
                100.0 * sum(1 for r in entropy_rows if not r["active"]) / len(entropy_rows), 1
            ),
            "steps": entropy_rows,
        },
        "rollout_scaling_worked_model": {
            "n_traj": n_traj,
            "steps_per_traj": steps_per_traj,
            "env_sec_per_step": env_sec_per_step,
            "serial_env_per_traj": serial_env_per_traj,
            "gpu_sec_per_batch": gpu_sec_per_batch,
            "speedup_180_vs_10": round(scaling_rows[0]["total_sec"] / scaling_rows[-1]["total_sec"], 2),
            "rows": scaling_rows,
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
    """Save crisp SVG and opaque RGB 1600x900 PNG from Matplotlib figure."""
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
        rx: int = 14,
        dash: str = "",
    ) -> str:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return (
            f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash_attr}/>'
        )

    def arrow(x1: float, y1: float, x2: float, y2: float, col: str, sw: float = 3.0, dashed: bool = False) -> str:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        lx2, ly2 = x2 - 12 * ux, y2 - 12 * uy
        px, py = -uy, ux
        ah, aw = 16.0, 7.0
        bx, by = x2 - ah * ux, y2 - ah * uy
        p1 = f"{x2:.1f},{y2:.1f}"
        p2 = f"{bx + aw * px:.1f},{by + aw * py:.1f}"
        p3 = f"{bx - aw * px:.1f},{by - aw * py:.1f}"
        dash_attr = ' stroke-dasharray="9,6"' if dashed else ""
        return (
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
            f'stroke="{col}" stroke-width="{sw}"{dash_attr}/>'
            f'<polygon points="{p1} {p2} {p3}" fill="{col}"/>'
        )

    return txt, box, arrow


def figure_1_agent_loop_and_environments() -> None:
    """Lead figure: Large-type policy-environment loop + 3 interface tiers readable at 360px."""
    txt, box, arrow = svg_helpers()
    w, h = 1600, 900
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="{PALETTE["background"]}"/>',
        txt(48, 68, "An Agent Is a Policy Loop Whose Interface Sets Generality", 40, "700", PALETTE["ink"]),
        txt(48, 106, "Policy pi(a_t | s_t) vs. environment E(s_{t+1} | s_t, a_t) across three interface tiers (Slides 2-41, 50-55)", 22, "400", PALETTE["muted"]),

        # Left Panel: Policy-Environment Loop
        box(48, 136, 564, 700, PALETTE["card"], PALETTE["blue"], 2.6),
        txt(78, 184, "1. Policy-Environment Loop", 28, "700", PALETTE["blue"]),

        box(78, 212, 504, 128, PALETTE["background"], PALETTE["blue"], 2.2, 12),
        txt(330, 260, "Agent Policy  pi_theta(a_t | s_t)", 25, "700", PALETTE["blue"], "middle"),
        txt(330, 296, "Rule-based, LLM, or VLM policy", 20, "400", PALETTE["ink"], "middle"),
        txt(330, 325, "Emits action a_t (or thought z_t, a_t)", 19, "600", PALETTE["muted"], "middle"),

        box(78, 434, 504, 134, PALETTE["background"], PALETTE["ochre"], 2.2, 12),
        txt(330, 482, "Environment  E(s_{t+1} | s_t, a_t)", 25, "700", PALETTE["ochre_text"], "middle"),
        txt(330, 518, "Executes action; returns new state s_{t+1}", 20, "400", PALETTE["ink"], "middle"),
        txt(330, 548, "Supplies reward r_{t+1} (often terminal r_T)", 19, "600", PALETTE["muted"], "middle"),

        arrow(180, 340, 180, 434, PALETTE["blue"], 3.6),
        txt(194, 396, "action a_t", 21, "700", PALETTE["blue"]),
        arrow(426, 434, 426, 340, PALETTE["ochre_text"], 3.6),
        txt(440, 396, "s_{t+1}, r_{t+1}", 20, "700", PALETTE["ochre_text"]),

        # Token-level LM vs Multi-Step Agent comparison box
        box(78, 594, 504, 216, PALETTE["background"], PALETTE["terracotta"], 2.0, 12),
        txt(102, 634, "Token-Level LM vs. Multi-Step Agent", 22, "700", PALETTE["terracotta_text"]),
        txt(102, 672, "Token-level LM (L16): s_{t+1} = (s_t, y_t)", 20, "700", PALETTE["ink"]),
        txt(102, 702, "Deterministic token append; score at end", 19, "400", PALETTE["muted"]),
        txt(102, 742, "Multi-step Agent (L17): s_{t+1} ~ E(. | s_t, a_t)", 20, "700", PALETTE["blue"]),
        txt(102, 774, "Search / bash / clicks inject new external state;", 19, "400", PALETTE["ink"]),
        txt(102, 800, "costly rollouts and delayed credit assignment", 19, "400", PALETTE["muted"]),

        arrow(612, 486, 654, 486, PALETTE["ink"], 3.6),

        # Right Panel: Three Environment Tiers (large concise type for 360px)
        txt(662, 174, "2. Three Interface Tiers (Slides 23-41, 17_agents/)", 28, "700", PALETTE["ink"]),

        # Tier A
        box(662, 198, 846, 194, PALETTE["card"], PALETTE["blue"], 2.4, 14),
        box(682, 220, 250, 150, PALETTE["background"], PALETTE["blue"], 2.0, 10),
        txt(807, 272, "Tier A: Text API", 25, "700", PALETTE["blue"], "middle"),
        txt(807, 308, "Domain-Specific", 20, "600", PALETTE["ink"], "middle"),
        txt(807, 344, "Strong domain priors", 18, "400", PALETTE["muted"], "middle"),

        txt(954, 254, "State: DOM, repo stdout, or search snippet", 21, "700", PALETTE["ink"]),
        txt(954, 294, "Action: CLICK_ELEMENT, search_file, Search", 20, "600", PALETTE["blue"]),
        txt(954, 332, "Examples: llm_agent.py, SWE-agent, WebGPT", 19, "400", PALETTE["muted"]),
        txt(954, 368, "Tradeoff: Narrower scope, per-domain API", 19, "600", PALETTE["sage_text"]),

        # Tier B
        box(662, 418, 846, 194, PALETTE["card"], PALETTE["sage"], 2.4, 14),
        box(682, 440, 250, 150, PALETTE["background"], PALETTE["sage"], 2.0, 10),
        txt(807, 492, "Tier B: Visual UI", 25, "700", PALETTE["sage_text"], "middle"),
        txt(807, 528, "Text + Screenshots", 20, "600", PALETTE["ink"], "middle"),
        txt(807, 564, "Pixel grounded UI", 18, "400", PALETTE["muted"], "middle"),

        txt(954, 474, "State: Webpage screenshot + instruction", 21, "700", PALETTE["ink"]),
        txt(954, 514, "Action: CLICK_COORDS / MOVE_COORDS (+ web UI)", 20, "600", PALETTE["sage_text"]),
        txt(954, 552, "Examples: vlm_agent.py, MiniWoB, VisualWebArena", 19, "400", PALETTE["muted"]),
        txt(954, 588, "Tradeoff: No DOM crutch; pixel grounding errors", 19, "600", PALETTE["ochre_text"]),

        # Tier C
        box(662, 638, 846, 198, PALETTE["card"], PALETTE["terracotta"], 2.4, 14),
        box(682, 660, 250, 154, PALETTE["background"], PALETTE["terracotta"], 2.0, 10),
        txt(807, 712, "Tier C: Computer-Use", 22, "700", PALETTE["terracotta_text"], "middle"),
        txt(807, 748, "General OS / IDE", 20, "600", PALETTE["ink"], "middle"),
        txt(807, 784, "Task-agnostic loop", 18, "400", PALETTE["muted"], "middle"),

        txt(954, 694, "State: Full OS/IDE screenshot (+ a11y tree)", 21, "700", PALETTE["ink"]),
        txt(954, 734, "Action: Mouse + keyboard [+ bash / file tools]", 20, "600", PALETTE["terracotta_text"]),
        txt(954, 772, "Examples: OSWorld, PwPBench, Claude CU", 19, "400", PALETTE["muted"]),
        txt(954, 808, "Tradeoff: Task-agnostic; harder search & rewards", 19, "600", PALETTE["terracotta_text"]),

        arrow(1538, 234, 1538, 806, PALETTE["muted"], 2.8, dashed=True),
        '<text x="1566" y="520" font-family="' + FONT + '" font-size="20" font-weight="700" fill="' + PALETTE["muted"] + '" text-anchor="middle" transform="rotate(-90 1566 520)">More general interface</text>',

        txt(48, 876, "Source: Author synthesis of CMU CS11-711 Fall 2025 Lecture 17 (Slides 2-41, 50-55) and 17_agents code. Benchmark details in caption and text.", 17, "400", PALETTE["muted"]),
        "</svg>",
    ]
    rasterize_svg_via_chrome("\n".join(parts), "agent-loop-and-environments")


def figure_2_patterns_and_tool_contract() -> None:
    """Architecture figure: CoT derivation, scaffolding assembly, and exact Slide 49 JSON tool contract."""
    txt, box, arrow = svg_helpers()
    w, h = 1600, 900
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="{PALETTE["background"]}"/>',
        txt(48, 66, "CoT, Scaffolding, and JSON Contracts Structure One Turn", 38, "700", PALETTE["ink"]),
        txt(48, 102, "Observation assembly, Slide 44 thought-action factorization, and Slide 49 nested tool-call schema", 20, "400", PALETTE["muted"]),

        # Column 1: Scaffolding Input Builder
        box(48, 132, 458, 582, PALETTE["card"], PALETTE["blue"], 2.4),
        txt(72, 174, "1. Scaffolding Builds Input", 24, "700", PALETTE["blue"]),
        txt(72, 202, "Slides 45-46: Role, tool spec, history", 17, "600", PALETTE["muted"]),

        box(72, 226, 410, 114, PALETTE["background"], PALETTE["blue"], 1.9, 10),
        txt(92, 258, "System Prompt + Role", 19, "700", PALETTE["blue"]),
        txt(92, 288, "Sets path rules & tool usage conventions", 17, "400", PALETTE["ink"]),
        txt(92, 316, "e.g., OpenHands CodeAct + 15 browser fns", 16, "400", PALETTE["muted"]),

        box(72, 356, 410, 160, PALETTE["background"], PALETTE["ochre"], 1.9, 10),
        txt(92, 388, "Tool Definition (Request JSON, Slide 49)", 19, "700", PALETTE["ochre_text"]),
        txt(92, 418, "\"type\": \"function\", \"name\": \"get_weather\"", 16, "600", PALETTE["ink"]),
        txt(92, 446, "\"parameters\": {\"location\": str, \"unit\": enum}", 16, "400", PALETTE["ink"]),
        txt(92, 474, "\"required\": [\"location\"]", 16, "400", PALETTE["muted"]),
        txt(92, 500, "Serialized into model context string", 16, "600", PALETTE["ochre_text"]),

        box(72, 532, 410, 160, PALETTE["background"], PALETTE["grid"], 1.9, 10),
        txt(92, 564, "State & History Buffer h_t", 19, "700", PALETTE["ink"]),
        txt(92, 594, "s_0 (task) + (a_0, o_0) + ... + s_t", 17, "600", PALETTE["blue"]),
        txt(92, 624, "llm_agent.py appends action strings", 16, "400", PALETTE["muted"]),
        txt(92, 650, "Claude CU pairs GUI clicks + bash +", 16, "400", PALETTE["muted"]),
        txt(92, 676, "str_replace / view / create file tools", 16, "400", PALETTE["muted"]),

        arrow(506, 422, 554, 422, PALETTE["ink"], 3.2),

        # Column 2: Policy CoT + Exact Nested Tool Call
        box(554, 132, 492, 582, PALETTE["card"], PALETTE["terracotta"], 2.4),
        txt(578, 174, "2. Policy Samples (Thought, Action)", 24, "700", PALETTE["terracotta_text"]),
        txt(578, 202, "Slide 44: Chain-of-thought action split", 17, "600", PALETTE["muted"]),

        box(578, 226, 444, 146, PALETTE["background"], PALETTE["terracotta"], 1.9, 10),
        txt(598, 258, "Expanded by chain rule from Slide 44:", 19, "700", PALETTE["terracotta_text"]),
        txt(598, 292, "pi_theta(z_t, a_t | s_t) =", 19, "700", PALETTE["ink"]),
        txt(616, 324, "pi_theta(z_t | s_t) * pi_theta(a_t | s_t, z_t)", 18, "700", PALETTE["blue"]),
        txt(598, 354, "Emits thought z_t before action a_t", 16, "400", PALETTE["muted"]),

        box(578, 388, 444, 168, PALETTE["background"], PALETTE["blue"], 1.9, 10),
        txt(598, 418, "Assistant Tool Call (Slide 49 nested JSON)", 19, "700", PALETTE["blue"]),
        txt(598, 446, "z_t: \"Check Paris...\" (illustrative CoT)", 16, "400", PALETTE["muted"]),
        txt(598, 474, "\"role\": \"assistant\", \"content\": null,", 16, "600", PALETTE["ink"]),
        txt(598, 500, "\"tool_calls\": [{\"id\": \"call_abc123\",", 16, "600", PALETTE["ink"]),
        txt(606, 526, "\"function\": {\"name\": \"get_weather\",", 16, "600", PALETTE["blue"]),
        txt(614, 548, "\"arguments\": \"{\\\"location\\\": \\\"Paris\\\"}\"}}]", 15, "600", PALETTE["blue"]),

        box(578, 572, 444, 120, PALETTE["background"], PALETTE["sage"], 1.9, 10),
        txt(598, 604, "Training Loss Masking (Slide 44, 53:55):", 18, "700", PALETTE["sage_text"]),
        txt(598, 634, "Typical loss: over (z_t, a_t) [or a_t only]", 17, "700", PALETTE["sage_text"]),
        txt(598, 662, "Observations s_t, o_t masked from loss", 17, "600", PALETTE["terracotta_text"]),

        arrow(1046, 422, 1094, 422, PALETTE["ink"], 3.2),

        # Column 3: Parser & Runtime Execution
        box(1094, 132, 458, 582, PALETTE["card"], PALETTE["sage"], 2.4),
        txt(1118, 174, "3. Parse, Execute & Append", 24, "700", PALETTE["sage_text"]),
        txt(1118, 202, "Slides 47-49, 56: Runtime & Tool Server", 17, "600", PALETTE["muted"]),

        box(1118, 226, 410, 136, PALETTE["background"], PALETTE["sage"], 1.9, 10),
        txt(1138, 258, "Scaffolding Parser", 19, "700", PALETTE["sage_text"]),
        txt(1138, 288, "Validates JSON tool call or text line", 17, "400", PALETTE["ink"]),
        txt(1138, 316, "Unknown cmd: llm_agent ValueError vs", 16, "400", PALETTE["muted"]),
        txt(1138, 342, "vlm_agent NONE (empty -> IndexError)", 16, "400", PALETTE["muted"]),

        box(1118, 380, 410, 148, PALETTE["background"], PALETTE["ochre"], 1.9, 10),
        txt(1138, 412, "Tool Runtime / Environment", 19, "700", PALETTE["ochre_text"]),
        txt(1138, 442, "Executes function in sandbox or API:", 17, "400", PALETTE["ink"]),
        txt(1138, 470, "Calculator | Search | DB | Bash | Browser", 17, "600", PALETTE["ink"]),
        txt(1138, 498, "VerlTool: Load Env -> Run -> Save Env", 16, "400", PALETTE["muted"]),

        box(1118, 546, 410, 146, PALETTE["background"], PALETTE["blue"], 1.9, 10),
        txt(1138, 578, "Tool Result Message (Slide 49)", 19, "700", PALETTE["blue"]),
        txt(1138, 608, "{\"role\": \"tool\", \"tool_call_id\": \"call_abc123\",", 15, "600", PALETTE["ink"]),
        txt(1138, 636, " \"content\": \"Weather in Paris: 22°C,", 15, "600", PALETTE["blue"]),
        txt(1148, 662, "partly cloudy\"}  ->  appended as s_{t+1}", 15, "600", PALETTE["muted"]),

        box(48, 744, 1504, 90, PALETTE["card"], PALETTE["ink"], 1.8, 12),
        txt(800, 780, "Next Turn Loop: s_{t+1} appends tool output to history h_{t+1} -> Scaffolding re-prompts policy until End / Answer / Finish", 19, "700", PALETTE["ink"], "middle"),
        txt(800, 812, "RL View (Slide 47): submit action -> observe transition.   Augmented-LM View: LM + standardized tool definitions & results.", 17, "400", PALETTE["muted"], "middle"),

        arrow(1323, 714, 1323, 744, PALETTE["sage_text"], 2.8),
        arrow(277, 744, 277, 714, PALETTE["blue"], 2.8, dashed=True),

        txt(48, 876, "Source: Author synthesis of CMU CS11-711 Fall 2025 Lecture 17 Slides 44-52, 56 and 17_agents code (llm_agent.py, vlm_agent.py). Quote z_t is illustrative.", 16, "400", PALETTE["muted"]),
        "</svg>",
    ]
    rasterize_svg_via_chrome("\n".join(parts), "agent-patterns-and-tool-contract")


def figure_3_multistep_grpo_worked_example(verified: dict) -> None:
    """Matplotlib 2-panel quantitative chart: Simplified entropy proxy + CPU env scaling model."""
    ef = verified["entropy_filter_worked_example"]
    sc = verified["rollout_scaling_worked_model"]

    with mpl.rc_context(STYLE_RC):
        fig = plt.figure(figsize=(8.0, 4.5), dpi=200, facecolor=PALETTE["background"])
        gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], left=0.075, right=0.975, top=0.77, bottom=0.19, wspace=0.28)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        fig.text(
            0.035,
            0.925,
            "High-Entropy Filtering and Environment Scaling in Multi-Turn GRPO",
            fontsize=14.0,
            fontweight="bold",
            color=PALETTE["ink"],
        )
        fig.text(
            0.035,
            0.868,
            "Constructed worked examples illustrating Slide 55 mechanisms (DART-GUI: entropy gate; 180 environment instances)",
            fontsize=9.0,
            color=PALETTE["muted"],
        )

        # Panel A: Constructed simplified 4-action entropy proxy with zero baseline
        ax1.set_facecolor(PALETTE["background"])
        steps = ef["steps"]
        x = np.arange(len(steps))
        entropies = [r["entropy_nats"] for r in steps]
        active = [r["active"] for r in steps]
        tau_h = ef["tau_h_nats"]

        for i, (h_val, is_act) in enumerate(zip(entropies, active)):
            if is_act:
                ax1.bar(
                    i,
                    h_val,
                    width=0.64,
                    color=PALETTE["blue"],
                    edgecolor=PALETTE["ink"],
                    linewidth=0.9,
                    zorder=3,
                    label="GRPO loss active (H >= 0.80)" if i == 3 else None,
                )
            else:
                ax1.bar(
                    i,
                    h_val,
                    width=0.64,
                    color=PALETTE["card"],
                    edgecolor=PALETTE["terracotta"],
                    linewidth=1.1,
                    hatch="///",
                    zorder=3,
                    label="Masked routine step (H < 0.80)" if i == 0 else None,
                )
            txt_col = PALETTE["blue"] if is_act else PALETTE["terracotta_text"]
            ax1.text(i, h_val + 0.035, f"{h_val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=txt_col)

        ax1.axhline(tau_h, color=PALETTE["ochre_text"], linestyle="--", linewidth=1.4, zorder=4)
        ax1.text(1.05, tau_h + 0.045, f"Gate tau_H = {tau_h:.2f} nats", ha="center", fontsize=7.6, fontweight="bold", color=PALETTE["ochre_text"])

        ax1.text(
            6.1,
            1.73,
            "3/8 steps active (62.5% masked)",
            ha="center",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["ink"],
            bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["card"], ec=PALETTE["grid"], lw=0.8),
        )

        ax1.set_title("A. Step Entropy Gate (Simplified Proxy)", loc="left", fontsize=10.3, fontweight="bold", pad=8)
        ax1.set_ylabel("Policy action entropy H_t (nats)", fontsize=9.0)
        ax1.set_xticks(x)
        ax1.set_xticklabels([r["label"] for r in steps], rotation=28, ha="right", fontsize=7.7)
        ax1.set_ylim(0.0, 1.84)
        ax1.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, zorder=0)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.tick_params(axis="y", labelsize=8.4)
        ax1.legend(loc="upper left", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=7.1)

        # Panel B: Constructed CPU env vs GPU wall-clock time across parallel instances M
        ax2.set_facecolor(PALETTE["background"])
        rows = sc["rows"]
        xm = np.arange(len(rows))
        env_t = np.array([r["env_sec"] for r in rows])
        gpu_t = np.array([r["gpu_sec"] for r in rows])
        totals = env_t + gpu_t

        ax2.bar(
            xm,
            env_t,
            width=0.58,
            color=PALETTE["terracotta"],
            edgecolor=PALETTE["ink"],
            linewidth=0.9,
            zorder=3,
            label="CPU environment stepping (waves * 22.5s)",
        )
        ax2.bar(
            xm,
            gpu_t,
            bottom=env_t,
            width=0.58,
            color=PALETTE["card"],
            edgecolor=PALETTE["blue"],
            linewidth=1.1,
            hatch="xxx",
            zorder=3,
            label="GPU policy forward batch (12.0s fixed)",
        )

        for i, (tot, r) in enumerate(zip(totals, rows)):
            ax2.text(
                i,
                tot + 8.0,
                f"{tot:.1f}s\n({r['waves']}w)",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["ink"],
            )

        ax2.annotate(
            f"Slide 55: M=180 env instances\nToy model: {rows[-1]['total_sec']:.1f}s (1w, {sc['speedup_180_vs_10']}x vs M=10)",
            xy=(4, rows[-1]["total_sec"] + 38),
            xytext=(1.65, 245),
            fontsize=7.4,
            fontweight="bold",
            color=PALETTE["sage_text"],
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["sage"], lw=1.2),
            bbox=dict(boxstyle="round,pad=0.26", fc=PALETTE["card"], ec=PALETTE["sage"], lw=0.8),
            zorder=5,
        )

        ax2.set_title("B. 180-Traj Rollout Time (Toy Model)", loc="left", fontsize=10.3, fontweight="bold", pad=8)
        ax2.set_xlabel("Parallel environment instances M", fontsize=9.0, labelpad=6)
        ax2.set_ylabel("Wall-clock time for 180 trajectories (s)", fontsize=9.0)
        ax2.set_xticks(xm)
        ax2.set_xticklabels([f"M={r['instances']}" for r in rows], fontsize=8.3)
        ax2.set_ylim(0.0, 485.0)
        ax2.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.tick_params(axis="y", labelsize=8.4)
        ax2.legend(loc="upper right", frameon=True, facecolor=PALETTE["card"], edgecolor=PALETTE["grid"], fontsize=7.1)

        fig.text(
            0.035,
            0.026,
            "Source: Constructed 4-action entropy proxy (DART-GUI: mean token entropy, top-80% group) and toy 180-traj model (15 steps x 1.5s env; Slide 55: 180 instances).",
            fontsize=7.0,
            color=PALETTE["muted"],
        )
        save_mpl_outputs(fig, "multistep-grpo-entropy-and-bottleneck")


def main() -> None:
    verified = compute_verified_math()
    figure_1_agent_loop_and_environments()
    figure_2_patterns_and_tool_contract()
    figure_3_multistep_grpo_worked_example(verified)

    manifest = {
        "lecture": "CMU CS11-711 Advanced NLP (Fall 2025) — Lecture 17: Agents and RL",
        "version": "v1 r2",
        "figures": [
            {
                "png": "agent-loop-and-environments.png",
                "svg": "agent-loop-and-environments.svg",
                "generator": "explicit SVG + Chrome headless raster (1600x900)",
                "role": "lead_cover",
                "sources": [
                    "Author synthesis of Slides 2-41, 50-52, 54-55",
                    "Official 17_agents code: trivial_agent.py, llm_agent.py, vlm_agent.py",
                ],
            },
            {
                "png": "agent-patterns-and-tool-contract.png",
                "svg": "agent-patterns-and-tool-contract.svg",
                "generator": "explicit SVG + Chrome headless raster (1600x900)",
                "role": "patterns_and_tool_contract",
                "sources": [
                    "Author synthesis of Slides 44-52, 56",
                    "Official 17_agents code: llm_agent.py, vlm_agent.py",
                ],
            },
            {
                "png": "multistep-grpo-entropy-and-bottleneck.png",
                "svg": "multistep-grpo-entropy-and-bottleneck.svg",
                "generator": "matplotlib 200dpi (8x4.5 in) -> opaque RGB 1600x900 PNG",
                "role": "rl_entropy_and_rollout_scaling",
                "sources": [
                    "Constructed simplified 4-action entropy proxy and 180-trajectory toy timing model illustrating Slide 55 (DART-GUI: high-entropy state gating, 180 environment instances)",
                ],
            },
        ],
        "verified_math": verified,
    }
    (ASSETS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Generated v1 r2 figures + manifest.json successfully.")


if __name__ == "__main__":
    main()
