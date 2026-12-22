"""Build docs/Project3_Presentation.pptx from the experiment outputs in results/.

    pip install python-pptx
    python docs/build_deck.py

Put the E-JUST logo at docs/assets/ejust_logo.png to show it on the title slide.
"""
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
LOGO = ROOT / "docs" / "assets" / "ejust_logo.png"
OUT = ROOT / "docs" / "Project3_Presentation.pptx"
S = pd.read_csv(ROOT / "results" / "summary.csv")

NAME, SID = "Nour Ezz", "320230072"
TITLE = "Multi-Objective Graph Partitioning with GNN + Reinforcement Learning"
COURSE = "Trends in AI — Semester 7  ·  E-JUST"

NAVY, BLUE, ORANGE, TEAL = "0F2A4A", "2563EB", "F97316", "10B981"
INK, MUTED, TINT, LINE, WHITE, GREY = "1F2937", "6B7280", "EEF2F7", "D1D5DB", "FFFFFF", "9CA3AF"


def rgb(h):
    return RGBColor.from_string(h)


def v(variant, ts, metric="cut_ratio"):
    return float(S[(S.variant == variant) & (S.test_set == ts)].iloc[0][f"{metric}_mean"])


def sd(variant, ts):
    return float(S[(S.variant == variant) & (S.test_set == ts)].iloc[0]["cut_ratio_std"])


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5
page = {"n": 0}


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = rgb(color)


def text(slide, x, y, w, h, s, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = s if isinstance(s, list) else [s]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = ln if isinstance(ln, list) else [(ln, bold)]
        for t, b in runs:
            r = p.add_run()
            r.text = t
            r.font.size, r.font.bold, r.font.italic = Pt(size), b, italic
            r.font.color.rgb = rgb(color)
            r.font.name = "Calibri"
    if name:
        tb.name = name
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, gap=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        head, body = it if isinstance(it, tuple) else (None, it)
        r0 = p.add_run()
        r0.text = "•  "
        r0.font.size, r0.font.color.rgb, r0.font.name = Pt(size), rgb(BLUE), "Calibri"
        if head:
            r = p.add_run()
            r.text = head
            r.font.bold, r.font.size, r.font.color.rgb, r.font.name = True, Pt(size), rgb(color), "Calibri"
        r = p.add_run()
        r.text = body
        r.font.size, r.font.color.rgb, r.font.name = Pt(size), rgb(color), "Calibri"
    return tb


def card(slide, x, y, w, h, fill=TINT, radius=0.06):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def circle_num(slide, x, y, d, label, fill=BLUE, size=16):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, rgb(WHITE), "Calibri"
    return s


def new_slide(title, kicker=None, dark=False, notes=None):
    s = prs.slides.add_slide(BLANK)
    page["n"] += 1
    bg(s, NAVY if dark else WHITE)
    if title:
        if kicker:
            text(s, 0.7, 0.42, 9, 0.3, kicker.upper(), size=12, bold=True, color=ORANGE if dark else BLUE)
        text(s, 0.7, 0.72, 11.9, 0.8, title, size=34, bold=True, color=WHITE if dark else NAVY,
             name="Title")
    if page["n"] > 1:
        text(s, 0.7, 7.05, 8, 0.25, f"{NAME} · {SID}  |  {TITLE}", size=10,
             color=GREY if dark else MUTED)
        text(s, 12.0, 7.05, 0.65, 0.25, str(page["n"]), size=10, color=GREY if dark else MUTED,
             align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def style_chart(ch, legend=True, size=12):
    ch.font.size = Pt(size)
    ch.font.name = "Calibri"
    ch.font.color.rgb = rgb(INK)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
    va = ch.value_axis
    va.major_gridlines.format.line.color.rgb = rgb("E5E7EB")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    va.tick_labels.font.color.rgb = rgb(MUTED)
    ch.category_axis.format.line.color.rgb = rgb(LINE)
    ch.category_axis.tick_labels.font.size = Pt(size)


def color_series(ch, colors):
    for s, c in zip(ch.plots[0].series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(c)


# ============================================================ 1 title
s = new_slide(None, dark=True)
if LOGO.exists():
    card(s, 0.7, 0.5, 1.45, 1.45, fill=WHITE, radius=0.1)
    from PIL import Image as _I
    _w, _h = _I.open(LOGO).size
    _hh = 1.15
    s.shapes.add_picture(str(LOGO), Inches(0.7 + (1.45 - _hh * _w / _h) / 2), Inches(0.65), height=Inches(_hh))
else:
    text(s, 0.7, 0.6, 4, 0.7, "E-JUST", size=32, bold=True, color=WHITE)
text(s, 0.7 if not LOGO.exists() else 2.45, 1.18 if not LOGO.exists() else 1.05, 8, 0.4,
     "EGYPT-JAPAN UNIVERSITY OF SCIENCE AND TECHNOLOGY", size=14, bold=True, color="CBD5E1")
text(s, 0.7, 2.35, 8.0, 0.4, "GNN + REINFORCEMENT LEARNING RESEARCH PROJECT", size=13, bold=True, color=ORANGE)
text(s, 0.7, 2.85, 7.9, 2.3, TITLE, size=42, bold=True, color=WHITE)
text(s, 0.7, 5.55, 7, 0.5, NAME, size=24, bold=True, color=WHITE)
text(s, 0.7, 6.05, 7, 0.4, f"ID {SID}   ·   {COURSE}", size=15, color="CBD5E1")
# decorative graph motif (right side)
import math
nodes = [(10.2, 1.9), (11.6, 1.5), (12.3, 2.9), (10.9, 3.2), (9.6, 3.6), (11.5, 4.5), (10.2, 5.2), (12.2, 5.7),
         (9.4, 2.4), (11.0, 6.3)]
edges = [(0, 1), (1, 2), (0, 3), (3, 2), (3, 4), (3, 5), (4, 6), (5, 6), (5, 7), (0, 8), (8, 4), (6, 9), (5, 9)]
cols = [BLUE, BLUE, ORANGE, BLUE, TEAL, ORANGE, TEAL, ORANGE, BLUE, TEAL]
for a, b in edges:
    ln = s.shapes.add_connector(1, Inches(nodes[a][0]), Inches(nodes[a][1]), Inches(nodes[b][0]), Inches(nodes[b][1]))
    ln.line.color.rgb = rgb("3B5B84")
    ln.line.width = Pt(1.5)
for (x, y), c in zip(nodes, cols):
    d = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - 0.2), Inches(y - 0.2), Inches(0.4), Inches(0.4))
    d.fill.solid()
    d.fill.fore_color.rgb = rgb(c)
    d.line.color.rgb = rgb(NAVY)
    d.line.width = Pt(2)
    d.shadow.inherit = False
s.notes_slide.notes_text_frame.text = (
    "Introduce yourself and the project: a GNN + PPO agent that splits a graph into four balanced parts "
    "with as few cut edges as possible. About 10 minutes plus questions.")

# ============================================================ 2 problem
s = new_slide("Split a graph into balanced parts with few cut edges",
              "Problem and motivation",
              notes="Both goals pull against each other: one giant part has zero cut but is maximally unbalanced. "
                    "Applications: distributed graph processing, parallel simulation, sharding, VLSI.")
stats = [("k = 4", "parts to fill", BLUE), ("cut ratio", "fraction of edges between parts", ORANGE),
         ("imbalance", "largest part vs. the ideal size", TEAL)]
for i, (big, small, c) in enumerate(stats):
    x = 0.7 + i * 2.55
    card(s, x, 1.95, 2.35, 1.75)
    text(s, x + 0.2, 2.2, 2.0, 0.6, big, size=28, bold=True, color=c)
    text(s, x + 0.2, 2.95, 2.0, 0.7, small, size=14, color=MUTED)
bullets(s, 0.7, 4.05, 7.3, 2.8, [
    ("Why it matters. ", "Distributed graph processing, parallel simulation, database sharding."),
    ("Why it is hard. ", "NP-hard; small cut and good balance compete."),
    ("Why learn it. ", "A policy could adapt to a graph family and trade the two goals through its reward."),
    ("Caveat. ", "Strong classical tools exist (Kernighan–Lin, METIS), so the bar is high."),
], size=16)
card(s, 8.5, 1.95, 4.15, 4.7, fill=NAVY)
text(s, 8.85, 2.2, 3.5, 0.4, "OBJECTIVE", size=12, bold=True, color=ORANGE)
text(s, 8.85, 2.65, 3.5, 3.9, [
    "minimise", [("cut(π) = Σ c(u,v)", True)], "over edges with π(u) ≠ π(v)", "",
    "keep", [("load_p ≤ cap", True)], "for every part p", "",
    "cap = max((1+ε)·W/k, ⌈W/k⌉)", "ε = 0.05",
], size=16, color=WHITE)

# ============================================================ 3 research questions
s = new_slide("Four research questions", "Motivation", notes="Answer each one explicitly in the results section.")
rqs = [("RQ1", "Does GNN + PPO beat streaming greedy and classical methods?", "LDG · spectral · Kernighan–Lin"),
       ("RQ2", "Does message passing help?", "GNN encoder vs. MLP encoder, same features"),
       ("RQ3", "Does it generalise beyond training?", "larger graphs · unseen families · noise · real graphs"),
       ("RQ4", "How does the reward weight β move the trade-off?", "cut vs. imbalance sensitivity sweep")]
for i, (tag, q, sub) in enumerate(rqs):
    x, y = 0.7 + (i % 2) * 6.1, 1.95 + (i // 2) * 2.45
    card(s, x, y, 5.85, 2.2)
    circle_num(s, x + 0.3, y + 0.3, 0.75, tag, fill=[BLUE, ORANGE, TEAL, NAVY][i], size=15)
    text(s, x + 1.3, y + 0.3, 4.3, 1.1, q, size=20, bold=True, color=NAVY)
    text(s, x + 1.3, y + 1.45, 4.3, 0.6, sub, size=14, color=MUTED)

# ============================================================ 4 data
s = new_slide("Graphs: synthetic for training, unseen and real for testing", "Dataset and graph construction",
              notes="Nodes are vertices, edges are undirected and unit weight. Every split has its own seed so there is no "
                    "leakage. The example is Les Miserables, k = 4; dashed red edges are cut.")
s.shapes.add_picture(str(FIG / "fig_example_lesmis.png"), Inches(0.7), Inches(1.75), width=Inches(7.5))
text(s, 0.7, 4.05, 7.5, 0.4, "Les Misérables (77 nodes), k = 4. Dashed red = cut edges.", size=12, color=MUTED, italic=True)
rows = [("train", "ER · BA · SBM, 40–80 nodes, new graph per episode"),
        ("val", "20 graphs, checkpoint selection"),
        ("test_iid", "50 graphs, same distribution"),
        ("test_large", "20 graphs, 200–300 nodes"),
        ("test_xl", "5 graphs, 800–1000 nodes"),
        ("test_shift", "30 unseen families: RGG, Watts–Strogatz"),
        ("test_noisy", "IID graphs with 20% edges rewired"),
        ("real", "Karate · Les Misérables · email-Eu-core · ca-GrQc")]
y0 = 4.6
for i, (a, b) in enumerate(rows):
    col, row = i // 4, i % 4
    x = 0.7 + col * 3.95
    text(s, x, y0 + row * 0.5, 1.1, 0.4, a, size=13, bold=True, color=BLUE)
    text(s, x + 1.15, y0 + row * 0.5, 2.7, 0.45, b, size=12, color=INK)
card(s, 8.6, 1.75, 4.05, 4.95)
text(s, 8.9, 1.95, 3.5, 0.4, "GRAPH DEFINITION", size=12, bold=True, color=BLUE)
bullets(s, 8.9, 2.45, 3.5, 4.2, [
    ("Nodes: ", "vertices to assign"),
    ("Edges: ", "undirected, unit weight"),
    ("Type: ", "static, homogeneous"),
    ("Node features: ", "6 (assigned, current, degree, weight, neighbour counts)"),
    ("Part features: ", "5 (load, space, neighbour share, Δcut, progress)"),
    ("Environment: ", "synthetic, exact objective"),
], size=14, gap=7)

# ============================================================ 5 architecture
s = new_slide("A GNN encoder with a part-equivariant policy head", "Proposed method",
              notes="GraphSAGE or GAT, three layers, hidden size 64. The scorer is shared across parts, so relabelling parts "
                    "does not change the policy and the same weights work for any k. PPO with an action mask.")
s.shapes.add_picture(str(FIG / "fig_architecture.png"), Inches(1.35), Inches(1.75), width=Inches(10.6))
cols = [("Encoder", "GraphSAGE / GAT, 3 layers, residual + LayerNorm"),
        ("Scorer", "one MLP applied to every part; masked softmax"),
        ("Training", "PPO, GAE λ = 0.95, 200k steps, 16 parallel envs")]
for i, (a, b) in enumerate(cols):
    x = 0.7 + i * 4.05
    card(s, x, 5.55, 3.85, 1.2)
    text(s, x + 0.25, 5.7, 3.4, 0.35, a, size=16, bold=True, color=NAVY)
    text(s, x + 0.25, 6.08, 3.4, 0.6, b, size=13, color=MUTED)

# ============================================================ 6 environment
s = new_slide("Environment: assign one node at a time", "State, action and reward",
              notes="Illegal actions are masked, so capacity can never be violated. The return equals minus the weighted sum "
                    "of cut ratio and imbalance, so each objective is reported separately.")
cards = [("State", BLUE, ["Graph + partial assignment", "6 node features", "5 features per part", "BFS node order"]),
         ("Action", ORANGE, ["Pick a part for the current node", "Mask: load + w(v) ≤ cap", "No illegal action possible"]),
         ("Reward", TEAL, ["−α · Δcut / |E| each step", "−β · imbalance at the end", "γ = 1, finite episode"])]
for i, (head, c, items) in enumerate(cards):
    x = 0.7 + i * 4.05
    card(s, x, 1.95, 3.85, 3.35)
    circle_num(s, x + 0.3, 2.2, 0.55, str(i + 1), fill=c, size=16)
    text(s, x + 1.05, 2.27, 2.6, 0.45, head, size=22, bold=True, color=NAVY)
    bullets(s, x + 0.3, 3.05, 3.3, 2.2, items, size=15, gap=6)
card(s, 0.7, 5.55, 11.95, 1.2, fill=NAVY)
text(s, 1.0, 5.72, 11.4, 0.4, "RETURN", size=12, bold=True, color=ORANGE)
text(s, 1.0, 6.08, 11.4, 0.5, "R = −( α · cut ratio + β · imbalance )      α = β = 1 by default", size=22, bold=True,
     color=WHITE)

# ============================================================ 7 setup / baselines
s = new_slide("Baselines and protocol", "Experimental setup",
              notes="Every PPO variant has the same budget. Checkpoints are selected on validation only. METIS was not installed, "
                    "so it is not reported.")
base = [("Random", "heuristic"), ("LDG", "streaming greedy"), ("Spectral", "Fiedler bisection"),
        ("Kernighan–Lin", "swap refinement"), ("PPO-MLP", "RL, no GNN"), ("GAP", "GNN, no RL"),
        ("PPO-SAGE", "proposed"), ("PPO-GAT", "proposed")]
for i, (a, b) in enumerate(base):
    x, y = 0.7 + (i % 4) * 3.05, 1.95 + (i // 4) * 1.45
    prop = b == "proposed"
    card(s, x, y, 2.85, 1.25, fill=BLUE if prop else TINT)
    text(s, x + 0.25, y + 0.22, 2.4, 0.4, a, size=19, bold=True, color=WHITE if prop else NAVY)
    text(s, x + 0.25, y + 0.7, 2.4, 0.4, b, size=14, color="DBEAFE" if prop else MUTED)
stats = [("5", "seeds per learned method"), ("200k", "environment steps, same for every PPO variant"),
         ("6", "test sets incl. unseen & real"), ("CPU", "laptop, 5–13 min per run")]
for i, (big, small) in enumerate(stats):
    x = 0.7 + i * 3.05
    text(s, x, 5.0, 2.85, 0.7, big, size=38, bold=True, color=ORANGE if i % 2 else BLUE)
    text(s, x, 5.8, 2.7, 0.8, small, size=14, color=MUTED)

# ============================================================ 8 main results
s = new_slide("GNN + PPO beats LDG and the MLP, but not Kernighan–Lin", "Main results",
              notes="Lower is better. PPO-SAGE and PPO-GAT beat LDG with p below 0.001 on IID, large, noisy and unseen graphs. "
                    "Kernighan-Lin wins everywhere. GAP, the GNN without RL, is the weakest learned method.")
cd = CategoryChartData()
meths = [("random", "Random"), ("gap_sage", "GAP\n(GNN, no RL)"), ("ldg", "LDG"), ("ppo_mlp", "PPO-MLP\n(no GNN)"),
         ("spectral", "Spectral"), ("ppo_sage", "PPO-SAGE"), ("ppo_gat", "PPO-GAT"), ("kl", "Kernighan–\nLin")]
cd.categories = [m[1] for m in meths]
cd.add_series("IID (40–80 nodes)", [round(v(m, "test_iid"), 3) for m, _ in meths])
cd.add_series("Large (200–300)", [round(v(m, "test_large"), 3) for m, _ in meths])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.7), Inches(8.6), Inches(5.2), cd)
ch = gf.chart
style_chart(ch, True, 12)
ch.has_title = True
ch.chart_title.text_frame.text = "Edge-cut ratio (lower is better), mean over 5 seeds"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 0.8
ch.value_axis.tick_labels.number_format = "0.0"
ch.value_axis.tick_labels.number_format_is_linked = False
color_series(ch, [BLUE, "93C5FD"])
ch.plots[0].gap_width, ch.plots[0].overlap = 60, -5
pl = ch.plots[0]
pl.has_data_labels = True
pl.data_labels.font.size = Pt(10)
pl.data_labels.number_format = "0.00"
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
callouts = [("0.486", "PPO-GAT on IID graphs", BLUE), ("0.560", "LDG on the same graphs", MUTED),
            ("0.404", "Kernighan–Lin, still best", ORANGE)]
for i, (big, small, c) in enumerate(callouts):
    y = 1.85 + i * 1.65
    card(s, 9.55, y, 3.1, 1.45)
    text(s, 9.8, y + 0.15, 2.7, 0.7, big, size=34, bold=True, color=c)
    text(s, 9.8, y + 0.9, 2.7, 0.5, small, size=13, color=MUTED)

# ============================================================ 9 ablation
s = new_slide("Message passing helps; BFS order helps transfer", "Ablation",
              notes="Removing the GNN raises the cut by about 0.025. Random node order is slightly better on IID graphs "
                    "but clearly worse on unseen families and real graphs. Local part features add little because the GNN recovers them.")
cd = CategoryChartData()
cd.categories = ["IID", "Unseen families", "Real graphs"]
abl = [("ppo_sage", "PPO-SAGE (full)", BLUE), ("ppo_mlp", "No GNN (MLP)", ORANGE),
       ("ppo_sage_nolocal", "No local features", TEAL), ("ppo_sage_randorder", "Random order", "A78BFA")]
for k, lab, _ in abl:
    cd.add_series(lab, [round(v(k, t), 3) for t in ("test_iid", "test_shift", "real")])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.7), Inches(7.6), Inches(5.2), cd)
ch = gf.chart
style_chart(ch, True, 12)
ch.has_title = True
ch.chart_title.text_frame.text = "Edge-cut ratio (lower is better)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 0.6
ch.value_axis.tick_labels.number_format = "0.0"
ch.value_axis.tick_labels.number_format_is_linked = False
color_series(ch, [c for _, _, c in abl])
ch.plots[0].gap_width, ch.plots[0].overlap = 70, -5
pl = ch.plots[0]
pl.has_data_labels = True
pl.data_labels.font.size = Pt(10)
pl.data_labels.number_format = "0.00"
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
findings = [("GNN vs MLP", "+0.025 cut without message passing", BLUE),
            ("Local features", "little effect; the GNN recovers them", TEAL),
            ("Node order", "random wins on IID (0.474) but loses on shift and real", "7C3AED")]
for i, (a, b, c) in enumerate(findings):
    y = 1.85 + i * 1.65
    card(s, 8.55, y, 4.1, 1.45)
    text(s, 8.8, y + 0.15, 3.7, 0.4, a, size=18, bold=True, color=c)
    text(s, 8.8, y + 0.6, 3.65, 0.8, b, size=14, color=INK)

# ============================================================ 10 generalisation
s = new_slide("The advantage over LDG carries over to harder test sets", "Robustness and generalisation",
              notes="Trained only on 40-80 node ER, BA and SBM graphs. No retraining for any of these sets. "
                    "On real graphs the average comes from four graphs only, so it is weak evidence; ca-GrQc is a tie with LDG for PPO-SAGE.")
cd = CategoryChartData()
tsets = [("test_iid", "IID"), ("test_large", "Large\n200–300"), ("test_xl", "XL\n800–1000"),
         ("test_shift", "Unseen\nfamilies"), ("test_noisy", "Noisy\ntopology"), ("real", "Real\ngraphs")]
cd.categories = [n for _, n in tsets]
lines = [("ldg", "LDG", GREY), ("ppo_sage", "PPO-SAGE", BLUE), ("ppo_gat", "PPO-GAT", TEAL), ("kl", "Kernighan–Lin", ORANGE)]
for k, lab, _ in lines:
    cd.add_series(lab, [round(v(k, t), 3) for t, _ in tsets])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.7), Inches(8.3), Inches(5.2), cd)
ch = gf.chart
style_chart(ch, True, 12)
ch.has_title = True
ch.chart_title.text_frame.text = "Edge-cut ratio (lower is better)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0.1, 0.7
ch.value_axis.major_unit = 0.1
ch.value_axis.tick_labels.number_format = "0.0"
ch.value_axis.tick_labels.number_format_is_linked = False
for ser, (_, _, c) in zip(ch.plots[0].series, lines):
    ser.format.line.color.rgb = rgb(c)
    ser.format.line.width = Pt(3)
    ser.smooth = False
    ser.marker.format.fill.solid()
    ser.marker.format.fill.fore_color.rgb = rgb(c)
    ser.marker.format.line.color.rgb = rgb(c)
    ser.marker.size = 8
gaps = [("−13%", "cut vs. LDG on IID (PPO-GAT)"), ("−15%", "on 200–300 node graphs"),
        ("−15%", "on 800–1000 node graphs")]
for i, (big, small) in enumerate(gaps):
    y = 1.85 + i * 1.65
    card(s, 9.25, y, 3.4, 1.45)
    text(s, 9.5, y + 0.15, 3.0, 0.7, big, size=34, bold=True, color=TEAL)
    text(s, 9.5, y + 0.9, 2.95, 0.5, small, size=13, color=MUTED)

# ============================================================ 11 trade-off + cost
s = new_slide("β trades cut for balance; inference is the main cost", "Sensitivity and runtime",
              notes="With a loose cap the reward decides the balance. Between beta 1 and 5 the imbalance falls from 0.32 to 0.04 "
                    "while the cut rises from 0.450 to 0.502. The learned policies are 30 to 70 times slower than greedy on small graphs.")
s.shapes.add_picture(str(FIG / "fig_beta_sweep.png"), Inches(0.7), Inches(1.7), width=Inches(6.0))
text(s, 0.7, 5.85, 6.0, 0.9, "PPO-SAGE retrained with β ∈ {0, 0.5, 1, 2, 5} and ε = 0.5 (3 seeds). "
     "A weighted sum shows the trade-off but is not a Pareto method.", size=13, color=MUTED, italic=True)
text(s, 7.4, 1.8, 5.2, 0.4, "RUNTIME PER GRAPH (CPU)", size=12, bold=True, color=BLUE)
rt = [("Method", "40–80 nodes", "800–1000"), ("LDG", "0.005 s", "0.06 s"), ("Kernighan–Lin", "0.010 s", "0.24 s"),
      ("PPO-MLP", "0.15 s", "4.3 s"), ("PPO-SAGE", "0.21 s", "7.0 s"), ("PPO-GAT", "0.33 s", "12.8 s")]
tbl = s.shapes.add_table(len(rt), 3, Inches(7.4), Inches(2.25), Inches(5.25), Inches(2.8)).table
tbl.columns[0].width, tbl.columns[1].width, tbl.columns[2].width = Inches(2.0), Inches(1.65), Inches(1.6)
for r, row in enumerate(rt):
    for c, val in enumerate(row):
        cl = tbl.cell(r, c)
        cl.text = val
        p = cl.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        p.runs[0].font.size, p.runs[0].font.name = Pt(14), "Calibri"
        p.runs[0].font.bold = r == 0
        p.runs[0].font.color.rgb = rgb(WHITE if r == 0 else INK)
        cl.fill.solid()
        cl.fill.fore_color.rgb = rgb(NAVY if r == 0 else (TINT if r % 2 == 0 else WHITE))
        cl.vertical_anchor = MSO_ANCHOR.MIDDLE
card(s, 7.4, 5.35, 5.25, 1.4, fill=NAVY)
text(s, 7.7, 5.5, 4.7, 1.1, [[("30–70× slower ", True), ("than greedy on small graphs.", False)],
                               [("Training adds 5–13 min per run.", False)]], size=16, color=WHITE,
     anchor=MSO_ANCHOR.MIDDLE)

# ============================================================ 12 conclusion
s = new_slide("What we learned, and what is still open", "Limitations, conclusion and future work",
              notes="Be explicit: this does not show that learned partitioners beat strong classical tools. "
                    "The most direct next step is a reassignment action so the agent can refine a complete partition.")
cols = [("Conclusions", BLUE, [
    "GNN + PPO beats LDG by 11–15% in cut, significant at p < 0.001",
    "Message passing adds about 0.025 cut ratio over an MLP",
    "Transfers to 15× larger and unseen graphs without retraining",
]), ("Limitations", ORANGE, [
    "Kernighan–Lin is still 20–25% better on IID graphs",
    "30–70× slower than greedy; METIS not tested",
    "Small synthetic training graphs, k = 4, greedy decoding",
]), ("Future work", TEAL, [
    "Reassignment actions to refine a full partition",
    "Multilevel coarsening + RL",
    "Constrained RL or Pareto fronts instead of a weighted sum",
])]
for i, (head, c, items) in enumerate(cols):
    x = 0.7 + i * 4.05
    card(s, x, 1.95, 3.85, 4.2)
    circle_num(s, x + 0.3, 2.2, 0.5, str(i + 1), fill=c, size=15)
    text(s, x + 1.0, 2.25, 2.7, 0.45, head, size=22, bold=True, color=NAVY)
    bullets(s, x + 0.3, 3.05, 3.3, 3.5, items, size=15, gap=10)

# ============================================================ 13 reproducibility
s = new_slide("Reproducibility and references", "Source code", dark=True,
              notes="Everything runs from the README. Tests: 23 passed. The code base started from an open-source repository, "
                    "and documentation was prepared with AI assistance; both are stated in the README.")
text(s, 0.7, 1.85, 5.6, 0.4, "RUN IT", size=12, bold=True, color=ORANGE)
cmds = ["pip install -r requirements.txt", "python -m pytest -q tests", "python scripts/run_all.py --quick",
        "python scripts/run_all.py", "python docs/build_report.py"]
card(s, 0.7, 2.3, 6.1, 2.55, fill="16365F")
text(s, 1.0, 2.5, 5.6, 2.3, cmds, size=14, color="E2E8F0")
for sh in s.shapes:
    if sh.has_text_frame and sh.text_frame.text.startswith("pip install"):
        for p in sh.text_frame.paragraphs:
            p.space_after = Pt(6)
            for r in p.runs:
                r.font.name = "Consolas"
bullets(s, 0.7, 5.15, 6.1, 1.7, [
    "5 seeds, fixed data seeds, configs in configs/default.yaml",
    "Checkpoints, logs and software versions saved per run",
    "Reused code and AI assistance are declared in the README",
], size=14, color="E2E8F0", gap=6)
text(s, 7.3, 1.85, 5.4, 0.4, "KEY REFERENCES", size=12, bold=True, color=ORANGE)
refs = ["Kernighan & Lin, Bell Syst. Tech. J., 1970", "Karypis & Kumar (METIS), SIAM J. Sci. Comput., 1998",
        "Stanton & Kliot (LDG), KDD, 2012", "Hamilton et al. (GraphSAGE), NeurIPS, 2017",
        "Veličković et al. (GAT), ICLR, 2018", "Schulman et al. (PPO), arXiv:1707.06347, 2017",
        "Nazi et al. (GAP), arXiv:1903.00614, 2019", "Khalil et al., NeurIPS, 2017"]
text(s, 7.3, 2.3, 5.4, 3.6, refs, size=14, color="E2E8F0")
for sh in s.shapes:
    if sh.has_text_frame and sh.text_frame.text.startswith("Kernighan & Lin"):
        for p in sh.text_frame.paragraphs:
            p.space_after = Pt(7)
text(s, 7.3, 6.0, 5.4, 0.6, "Thank you — questions?", size=26, bold=True, color=WHITE)

prs.save(OUT)
print("saved", OUT)
