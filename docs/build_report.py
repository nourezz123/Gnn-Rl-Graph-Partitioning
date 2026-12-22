"""Build docs/Project3_Report.docx from the experiment outputs in results/.

    pip install python-docx
    python docs/build_report.py

Put the E-JUST logo at docs/assets/ejust_logo.png to show it on the cover page.
"""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
LOGO = ROOT / "docs" / "assets" / "ejust_logo.png"
OUT = ROOT / "docs" / "Project3_Report.docx"

STUDENT, STUDENT_ID = "Nour Ezz", "320230072"
UNIVERSITY = "Egypt-Japan University of Science and Technology (E-JUST)"
COURSE = "Trends in AI — Semester 7"
TITLE = "Multi-Objective Graph Partitioning Using GNN + Reinforcement Learning"
DATE = "December 2026"

NAVY = RGBColor(0x0F, 0x2A, 0x4A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GREY = RGBColor(0x6B, 0x72, 0x80)

S = pd.read_csv(ROOT / "results" / "summary.csv")
SIG = pd.read_csv(ROOT / "results" / "significance.csv")


def cell(variant, ts, metric="cut_ratio", d=3, pm=True):
    r = S[(S.variant == variant) & (S.test_set == ts)].iloc[0]
    m, s = r[f"{metric}_mean"], r[f"{metric}_std"]
    return f"{m:.{d}f} ± {s:.{d}f}" if pm and s > 0 else f"{m:.{d}f}"


# ------------------------------------------------------------------ document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)  # A4
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Inches(1))
sec.top_margin, sec.bottom_margin = Inches(0.9), Inches(0.9)

st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(11)
st["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.12
for name, size, color, before in (("Heading 1", 18, NAVY, 18), ("Heading 2", 13.5, BLUE, 12),
                                  ("Heading 3", 11.5, NAVY, 8)):
    h = st[name]
    h.font.name, h.font.size, h.font.bold, h.font.color.rgb = "Calibri", Pt(size), True, color
    h._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    h._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(6)
    h.paragraph_format.keep_with_next = True


def shade(c, hex_fill):
    tcPr = c._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def borders(table, color="D1D5DB"):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "insideH"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:color"), color)
        b.append(e)
    tblPr.append(b)


def para(text="", bold=False, italic=False, size=None, color=None, align=None, after=None, style=None):
    p = doc.add_paragraph(style=style)
    if text:
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def rich(parts, style=None):
    """parts: list of (text, bold) tuples."""
    p = doc.add_paragraph(style=style)
    for t, b in parts:
        p.add_run(t).bold = b
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def table(header, rows, widths, align_first_left=True, font=9.5, bold_rows=(), best_col=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    borders(t)
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.width = Inches(widths[i])
        shade(c, "0F2A4A")
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and align_first_left) else WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold, r.font.size, r.font.color.rgb = True, Pt(font), RGBColor(255, 255, 255)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].width = Inches(widths[i])
            if ri % 2 == 1:
                shade(cells[i], "F3F4F6")
            p = cells[i].paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            long_text = len(str(v)) > 22 and not any(ch.isdigit() for ch in str(v)[:3])
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if ((i == 0 and align_first_left) or long_text)
                           else WD_ALIGN_PARAGRAPH.CENTER)
            r = p.add_run(str(v))
            r.font.size = Pt(font)
            r.bold = ri in bold_rows
    for row in t.rows[:-1]:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True
    for row in t.rows:
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(name, width, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Inches(width))
    c = para(caption, italic=True, size=9.5, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
    return c


def caption(text):
    para(text, italic=True, size=9.5, color=GREY, after=4).paragraph_format.keep_with_next = True


def footer_page_numbers(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{STUDENT} · {STUDENT_ID}   |   Page ")
    r.font.size, r.font.color.rgb = Pt(9), GREY
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        run = p.add_run()
        run.font.size, run.font.color.rgb = Pt(9), GREY
        if kind:
            f = OxmlElement("w:fldChar")
            f.set(qn("w:fldCharType"), kind)
            run._r.append(f)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = txt
            run._r.append(it)


# ------------------------------------------------------------------ 1. cover page
para(after=30)
if LOGO.exists():
    lp = doc.add_paragraph()
    lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lp.add_run().add_picture(str(LOGO), height=Inches(1.5))
else:
    para("E-JUST", bold=True, size=34, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para(UNIVERSITY.upper(), bold=True, size=13, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER, after=70)
para("GNN + REINFORCEMENT LEARNING RESEARCH PROJECT", bold=True, size=10.5, color=BLUE,
     align=WD_ALIGN_PARAGRAPH.CENTER, after=14)
para(TITLE, bold=True, size=27, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
para("Project 3 — a GraphSAGE / GAT policy trained with PPO to partition graphs into balanced parts",
     italic=True, size=12, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, after=90)
para("Student", size=10, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para(STUDENT, bold=True, size=20, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para(f"ID: {STUDENT_ID}", bold=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=40)
para(f"Course: {COURSE}", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para(f"Submission date: {DATE}", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
doc.add_page_break()

body = doc.add_section(WD_SECTION.NEW_PAGE)
body.footer.is_linked_to_previous = False
footer_page_numbers(body)

# ------------------------------------------------------------------ 2. abstract
doc.add_heading("Abstract", 1)
para(
    "Balanced graph partitioning splits the nodes of a graph into k groups of similar size while cutting as "
    "few edges as possible. It is NP-hard, and the two goals — small cut and good balance — compete. This "
    "project trains a policy that assigns nodes to four parts one at a time. The policy is a GraphSAGE or GAT "
    "encoder followed by a part-equivariant scoring head, trained with Proximal Policy Optimization (PPO) and "
    "an action mask that enforces a capacity limit. Training uses synthetic graphs of 40–80 nodes."
)
para(
    "Every method is tested on 50 in-distribution graphs, 20 larger graphs (200–300 nodes), 5 very large "
    "graphs (800–1000 nodes), 30 graphs from unseen families, 50 noisy-topology graphs and 4 real graphs. "
    "Baselines are random assignment, LDG, spectral bisection and Kernighan–Lin, plus PPO without a GNN "
    "(MLP) and a GNN without RL (GAP-style). All learned methods use 5 seeds."
)
para(
    "On in-distribution graphs the edge-cut ratio is 0.497 ± 0.013 for PPO-SAGE and 0.486 ± 0.011 for "
    "PPO-GAT, against 0.560 for LDG, 0.524 ± 0.006 for PPO-MLP and 0.624 ± 0.007 for the GNN without RL "
    "(lower is better). The gain over LDG is statistically significant (Wilcoxon p < 0.001) and holds on "
    "larger graphs, noisy graphs and unseen families. However, Kernighan–Lin reaches 0.404 and beats every "
    "learned method on every test set. The learned policy is also 30–70 times slower than greedy at "
    "inference on small graphs. The study therefore shows that message passing helps a learned partitioner, but not that "
    "a learned partitioner beats strong classical heuristics."
)

# ------------------------------------------------------------------ 3. introduction
doc.add_heading("1. Introduction and problem definition", 1)
doc.add_heading("1.1 Motivation", 2)
para(
    "Partitioning a graph into balanced parts is a basic step in distributed graph processing, parallel "
    "simulation, database sharding and circuit layout. A good partition keeps most edges inside a part, so "
    "that parts need little communication, and keeps part sizes equal, so that no machine is overloaded. "
    "Classical tools such as METIS are fast and strong, but they are fixed algorithms. A learned policy could "
    "in principle adapt to a graph family and trade the two goals off through its reward."
)
doc.add_heading("1.2 Objective", 2)
para(
    "Given an undirected graph G = (V, E) with node weights w(v), edge weights c(u,v) and a number of parts k, "
    "find an assignment π : V → {0, …, k−1} that minimises the edge cut and keeps the load balanced:"
)
bullets([
    ("Edge cut: ", "cut(π) = Σ c(u,v) over edges with π(u) ≠ π(v). We report the cut ratio cut/|E|."),
    ("Imbalance: ", "max_p load_p / (W/k) − 1, where load_p is the total weight in part p and W = Σ w(v)."),
    ("Capacity: ", "load_p ≤ cap for every part, with cap = max((1+ε)·W/k, ⌈W/k⌉) and ε = 0.05."),
])
para("Putting every node in one part gives zero cut and the worst balance, which is why the problem has two objectives.")
doc.add_heading("1.3 Research questions", 2)
bullets([
    ("RQ1 ", "Does a GNN + PPO policy find lower-cut balanced partitions than streaming greedy (LDG) and "
             "classical methods (spectral, Kernighan–Lin)?"),
    ("RQ2 ", "Does message passing help? A GNN encoder is compared with an MLP encoder that sees the same "
             "per-node features but no edges."),
    ("RQ3 ", "Does a policy trained on 40–80-node graphs generalise to larger graphs, unseen graph families, "
             "noisy topology and real-world graphs?"),
    ("RQ4 ", "How does the balance weight β move the cut–imbalance trade-off?"),
])
doc.add_heading("1.4 Scope and contribution", 2)
para(
    "The graphs are static, undirected and unit-weight, and k = 4. GNN + PPO on its own is not new. The "
    "contribution of this project is (i) a policy head that is equivariant to part relabelling, so one set of "
    "weights serves any k, and (ii) a controlled study of generalisation across size, family, noise and real "
    "graphs, with an honest comparison to strong classical baselines."
)

# ------------------------------------------------------------------ 4. related work
doc.add_heading("2. Related work", 1)
para(
    "Classical partitioning. Kernighan and Lin [1] improve a partition by swapping node pairs that reduce the "
    "cut. Spectral bisection splits a graph with the Fiedler vector of its Laplacian. Multilevel methods such as "
    "METIS [2] coarsen the graph, partition it and refine it, and are the practical standard. Streaming "
    "heuristics such as Linear Deterministic Greedy (LDG) [3] place each node as it arrives, which makes them "
    "the natural comparison for a policy that also assigns nodes one at a time."
)
para(
    "Graph neural networks. GCN [4], GraphSAGE [5] and GAT [6] compute node embeddings by aggregating "
    "neighbour information. GraphSAGE is inductive and handles graphs of any size, which suits a policy "
    "trained on small graphs and tested on large ones."
)
para(
    "Learning for combinatorial optimisation. Khalil et al. [7] learn greedy heuristics over graphs with "
    "reinforcement learning. PPO [8] with generalised advantage estimation [9] is a stable on-policy method "
    "that handles masked discrete actions. For partitioning, GAP [10] trains a GNN without RL by minimising a "
    "differentiable expected normalised cut with a balance penalty; it is used here as the GNN-without-RL baseline."
)
para(
    "Position of this work. The combination of a GNN encoder and PPO is standard. This report does not claim "
    "a new algorithm; it contributes the part-equivariant head and a controlled, multi-seed evaluation that "
    "includes negative results."
)

# ------------------------------------------------------------------ 5. dataset and graph
doc.add_heading("3. Dataset and graph construction", 1)
doc.add_heading("3.1 Graphs and environment type", 2)
para(
    "The environment is synthetic with exact objective computation, so no simulator approximation is "
    "involved. A fresh training graph is sampled for every episode from three families — Erdős–Rényi (ER), "
    "Barabási–Albert (BA) and stochastic block model (SBM) — with 40–80 nodes and average degree about 6. "
    "All graphs are undirected, static, homogeneous and unit-weight. The graph never changes during an episode; "
    "only the assignment state does."
)
doc.add_heading("3.2 Splits", 2)
para("Each split is generated from its own seed, so training graphs never appear in a test set.")
table(
    ["Split", "Content", "Purpose"],
    [
        ["train", "new ER / BA / SBM graph each episode, 40–80 nodes", "training"],
        ["val", "20 graphs, same distribution (seed 1000)", "checkpoint selection"],
        ["test_iid", "50 graphs, same distribution (seed 2000)", "main result"],
        ["test_large", "20 graphs, 200–300 nodes (seed 3000)", "size generalisation"],
        ["test_xl", "5 graphs, 800–1000 nodes (seed 4000)", "size generalisation, runtime"],
        ["test_shift", "30 graphs, unseen families RGG and Watts–Strogatz (seed 5000)", "distribution shift"],
        ["test_noisy", "test_iid with 20% of edges rewired (seed 6000)", "topology noise"],
        ["real", "Karate club, Les Misérables, email-Eu-core, ca-GrQc", "real-world transfer"],
    ],
    [1.1, 3.9, 1.5],
)
doc.add_heading("3.3 Real graphs and licences", 2)
para(
    "Karate club (Zachary, 1977) and Les Misérables (Knuth, 1993) ship with NetworkX. email-Eu-core (Yin et "
    "al., KDD 2017) and ca-GrQc (Leskovec et al., ACM TKDD 2007) come from the Stanford SNAP collection, "
    "which publishes them openly for research. Preprocessing for every graph: undirected simple graph, "
    "self-loops removed, largest connected component, unit node and edge weights."
)
figure("fig_example_lesmis.png", 6.4,
       "Figure 1. Les Misérables (77 nodes, real graph), k = 4. Colours are parts; dashed red edges are cut. "
       "Seed 0 of each learned method; node order identical to the evaluation.")
doc.add_heading("3.4 Limitations of the data", 2)
para(
    "Training graphs are small and synthetic, and weights are all one. The real graphs are social or "
    "collaboration networks. Results should not be read as covering road networks, meshes or weighted graphs."
)

# ------------------------------------------------------------------ 6. methodology
doc.add_heading("4. Methodology", 1)
doc.add_heading("4.1 Markov decision process", 2)
table(
    ["Element", "Definition"],
    [
        ["Episode", "Assign nodes one by one in BFS order from a random start node; |V| steps, no truncation"],
        ["Action", "Choose a part a_t ∈ {0, …, k−1} for the current node v_t"],
        ["Mask", "Part p is legal only if load_p + w(v_t) ≤ cap. Illegal actions are impossible, not penalised"],
        ["Transition", "Deterministic: update the assignment, the part loads and the neighbour-to-part counters"],
        ["Reward", "r_t = −α·Δcut_t/|E|; on the last step add −β·imbalance(π). Return = −(α·cut ratio + β·imbalance)"],
        ["Discount", "γ = 1 (finite episodes); GAE λ = 0.95"],
        ["Weights", "α = 1, β = 1 by default; β is varied in the sensitivity study"],
    ],
    [1.2, 5.3],
)
para("Observation. Each node has 6 features and each part has 5 features.")
table(
    ["Node features (6)", "Part features (5), for the current node v_t"],
    [
        ["assigned flag", "load_p / cap"],
        ["is-current-node flag", "free space if v_t is placed in p"],
        ["degree / max degree", "share of v_t's neighbours already in p"],
        ["node weight / mean weight", "Δcut if v_t is placed in p, divided by deg(v_t)"],
        ["fraction of neighbours assigned", "progress t / |V|"],
        ["is-neighbour-of-current flag", ""],
    ],
    [3.25, 3.25],
    align_first_left=True,
)
doc.add_heading("4.2 Architecture", 2)
figure("fig_architecture.png", 6.4,
       "Figure 2. Policy and critic. The scorer is shared across parts, so the policy is equivariant to part "
       "relabelling and the same weights work for any k.")
para(
    "Node features pass through a linear layer and three GNN layers (GraphSAGE or GAT, hidden size 64) with "
    "residual connections and LayerNorm. For each part p the scorer receives the embedding of the current "
    "node, the mean embedding of the nodes already in p, the mean embedding of the whole graph and the part "
    "features. It outputs one logit per part; illegal parts are masked before the softmax. The critic pools "
    "the per-part representations. The MLP variant replaces the GNN layers with per-node linear layers, so it "
    "receives identical features but no message passing."
)
doc.add_heading("4.3 Training algorithm", 2)
para(
    "PPO is implemented directly in gpart/ppo.py, because the observations are graphs whose size changes "
    "between episodes and Stable-Baselines3 does not support that. Pseudocode:"
)
code = (
    "repeat until 200,000 environment steps:\n"
    "    collect 128 steps from each of 16 parallel graph environments (2048 transitions)\n"
    "    compute GAE advantages (γ = 1, λ = 0.95) and normalise them\n"
    "    for 4 epochs, for each minibatch of 256:\n"
    "        ratio = π_new(a|s) / π_old(a|s)\n"
    "        L = −min(ratio·A, clip(ratio, 0.8, 1.2)·A) + 0.5·L_value − 0.01·entropy\n"
    "        gradient step (Adam, lr 3e-4, gradient clip 0.5)\n"
    "    every 5 iterations: evaluate on the validation set; keep the best checkpoint"
)
cp = doc.add_paragraph()
cp.paragraph_format.left_indent = Inches(0.25)
rr = cp.add_run(code)
rr.font.name, rr.font.size = "Consolas", Pt(9)
doc.add_heading("4.4 Baselines", 2)
table(
    ["Method", "Role", "Description"],
    [
        ["Random", "heuristic", "random feasible assignment in the same node order"],
        ["LDG", "heuristic", "streaming greedy; scores a part by neighbours in it × remaining capacity [3]"],
        ["Spectral", "classical", "recursive bisection using the Fiedler vector"],
        ["Kernighan–Lin", "classical", "recursive bisection with pairwise swap refinement [1]"],
        ["METIS", "classical", "optional; not installed in this study, so not reported"],
        ["PPO-MLP", "RL, no GNN", "same PPO and features, encoder has no message passing"],
        ["GAP (SAGE)", "GNN, no RL", "unsupervised expected-cut + balance loss, then arg-max and capacity repair [10]"],
        ["PPO-SAGE / PPO-GAT", "proposed", "GNN encoder + PPO + part-equivariant head"],
    ],
    [1.5, 1.1, 3.9],
)

# ------------------------------------------------------------------ 7. experimental setup
doc.add_heading("5. Experimental setup", 1)
table(
    ["Item", "Value"],
    [
        ["k, ε", "4 parts, capacity tolerance ε = 0.05 (ε = 0.5 in the β sweep)"],
        ["Model", "hidden size 64, 3 GNN layers; 63,554 parameters (SAGE), 51,650 (GAT), 51,266 (MLP)"],
        ["PPO", "200,000 steps, 16 envs × 128 steps, 4 epochs, minibatch 256, lr 3e-4, clip 0.2, entropy 0.01"],
        ["GAP baseline", "600 epochs, 16 graphs per epoch, lr 1e-3; 25,924 parameters"],
        ["Seeds", "5 (0–4) for every learned variant and seeded baseline; 3 seeds for the β sweep"],
        ["Budget fairness", "equal environment steps, learning rate and width for every PPO variant; "
                            "checkpoints chosen on validation only"],
        ["Decoding", "greedy (arg-max) at test time, same node order for every streaming method"],
        ["Hardware / software", "CPU only; Python 3.12.4, PyTorch 2.15.0+cpu, PyTorch Geometric 2.8.1, NetworkX 3.6"],
        ["Statistics", "per-seed mean over graphs, then mean ± std over seeds; 95% CI in summary.csv; "
                       "Wilcoxon signed-rank test per graph against LDG"],
    ],
    [1.5, 5.0],
)
para("Metrics: cut ratio, imbalance, capacity-violation rate, runtime per graph, training time and parameter count.")

# ------------------------------------------------------------------ 8. results
doc.add_heading("6. Results and analysis", 1)
doc.add_heading("6.1 Main comparison", 2)
caption("Table 1. Edge-cut ratio (lower is better), mean ± std over 5 seeds. Deterministic methods have no spread.")
order = [("random", "Random"), ("ldg", "LDG"), ("spectral", "Spectral"), ("kl", "Kernighan–Lin"),
         ("gap_sage", "GAP (GNN, no RL)"), ("ppo_mlp", "PPO-MLP (RL, no GNN)"),
         ("ppo_sage", "PPO-SAGE"), ("ppo_gat", "PPO-GAT")]
sets = [("test_iid", "IID"), ("test_large", "Large"), ("test_xl", "XL"), ("test_shift", "Unseen fam."),
        ("test_noisy", "Noisy"), ("real", "Real")]
table(["Method"] + [n for _, n in sets],
      [[lab] + [cell(v, ts) for ts, _ in sets] for v, lab in order],
      [1.55] + [0.82] * 6, font=8.5, bold_rows=(3,))
para(
    "Kernighan–Lin is the best method on every test set. Among learned methods the order is stable: "
    "PPO-GAT ≈ PPO-SAGE < PPO-MLP < GAP. The two GNN policies cut 11–13% fewer edges than LDG on IID graphs "
    "and about 15% fewer on larger graphs, but still cut 20–25% more edges than Kernighan–Lin on IID graphs."
)
caption("Table 2. Imbalance and capacity violations on IID graphs. All methods respect the capacity.")
table(["Method", "Imbalance (IID)", "Violation rate (IID)", "Imbalance (Large)"],
      [[lab, cell(v, "test_iid", "imbalance", 4), cell(v, "test_iid", "violation", 3, False),
        cell(v, "test_large", "imbalance", 4)] for v, lab in order],
      [1.9, 1.5, 1.6, 1.5], font=9)
para(
    "On IID graphs the imbalance is 0.027 for every method: with 40–80 nodes and k = 4 the capacity "
    "mask leaves almost no freedom, so the comparison is decided by the cut. No method violates the capacity."
)
figure("fig_results_cut_ratio.png", 6.5,
       "Figure 3. Cut ratio of every method on every test set (mean ± std over seeds).")

doc.add_heading("6.2 Significance", 2)
caption("Table 3. Wilcoxon signed-rank test per graph against LDG. A negative difference means a lower cut.")
rows = []
for v, lab in (("ppo_sage", "PPO-SAGE"), ("ppo_gat", "PPO-GAT"), ("ppo_mlp", "PPO-MLP"), ("gap_sage", "GAP")):
    row = [lab]
    for ts in ("test_iid", "test_large", "test_noisy", "test_shift"):
        r = SIG[(SIG.variant == v) & (SIG.test_set == ts)].iloc[0]
        row.append(f"{r.mean_diff_cut_ratio:+.3f} (p={r.p_value:.0e})")
    rows.append(row)
table(["Variant vs LDG", "IID", "Large", "Noisy", "Unseen fam."], rows, [1.3, 1.3, 1.3, 1.3, 1.3], font=8.5)
para(
    "PPO-SAGE and PPO-GAT beat LDG on all four test sets with p < 0.001. PPO-MLP is significantly better on "
    "three sets but not on unseen families (p = 0.11). GAP is significantly worse than LDG everywhere. "
    "Each test uses the per-graph results pooled across seeds, so it shows that the effect is systematic "
    "across graphs; it is not a test across independent training runs."
)

doc.add_heading("6.3 Does message passing help? (RQ2) and ablations", 2)
caption("Table 4. Ablation: cut ratio (mean ± std over 5 seeds).")
abl = [("ppo_sage", "PPO-SAGE (full)"), ("ppo_gat", "PPO-GAT"), ("ppo_mlp", "No GNN (MLP encoder)"),
       ("ppo_sage_nolocal", "No local part features"), ("ppo_sage_randorder", "Random node order")]
table(["Variant"] + [n for ts, n in sets if ts != "test_xl"],
      [[lab] + [cell(v, ts) for ts, _ in sets if ts != "test_xl"] for v, lab in abl],
      [1.9] + [0.92] * 5, font=8.5)
bullets([
    ("GNN vs MLP. ", "Removing message passing raises the cut ratio from 0.497 to 0.524 on IID graphs, "
                     "0.447 to 0.471 on large graphs and 0.264 to 0.291 on unseen families. The gap is "
                     "about 0.025 and is larger than the seed spread, so message passing does help. "
                     "On real graphs the difference is small (0.373 vs 0.379) and the MLP varies more across seeds."),
    ("Local part features. ", "Removing the explicit neighbour-in-part features changes little (0.503 vs 0.497 "
                              "on IID). The GNN recovers most of that information through message passing, "
                              "but real-graph results become more variable (±0.030)."),
    ("Node order. ", "A random order is better than BFS on IID graphs (0.474 vs 0.497) and equal on large "
                     "graphs, but much worse on unseen families (0.319 vs 0.264) and real graphs "
                     "(0.439 vs 0.373). BFS order therefore helps transfer, but it is not uniformly "
                     "better, so the design choice is only partly supported."),
    ("SAGE vs GAT. ", "GAT is slightly better on every set (0.486 vs 0.497 on IID), but the gap is about one "
                      "standard deviation, and GAT takes 2.2× longer to train."),
])
figure("fig_training_curves.png", 6.2, "Figure 4. Training curves (validation objective) for each variant.")

doc.add_heading("6.4 Robustness and generalisation (RQ3)", 2)
para(
    "The policy was trained only on 40–80-node ER, BA and SBM graphs. Without retraining, its advantage over "
    "LDG holds on 200–300-node graphs (0.447 vs 0.525), on 800–1000-node graphs (0.446 vs 0.516), on "
    "unseen families (0.264 vs 0.310), on graphs with 20% rewired edges (0.502 vs 0.556) and on the real "
    "graphs (0.373 vs 0.427). The relative gap over LDG does not shrink with size. Kernighan–Lin keeps its "
    "lead everywhere. On individual real graphs the picture is mixed:"
)
rg = []
for g, lab in (("karate", "Karate (34 nodes)"), ("les_miserables", "Les Misérables (77)"),
               ("email-Eu-core", "email-Eu-core (986)"), ("ca-GrQc", "ca-GrQc (4158)")):
    raw = pd.read_csv(ROOT / "results" / "results_raw.csv")
    sub = raw[(raw.test_set == "real") & (raw.graph == g)]
    vals = [sub[sub.variant == v].cut_ratio.mean() for v in ("ldg", "kl", "ppo_mlp", "ppo_sage", "ppo_gat")]
    rg.append([lab] + [f"{x:.3f}" for x in vals])
caption("Table 5. Cut ratio on each real graph (mean over seeds).")
table(["Real graph", "LDG", "KL", "PPO-MLP", "PPO-SAGE", "PPO-GAT"], rg, [1.9, 0.9, 0.9, 1.0, 1.0, 1.0], font=9)
para(
    "On ca-GrQc, a sparse collaboration graph of about 4,000 nodes, LDG (0.183) is as good as PPO-SAGE "
    "(0.184), and PPO-GAT (0.135) is the only learned method that improves on it. On Karate the three PPO "
    "variants are close to each other and well above Kernighan–Lin. These real-graph averages come from "
    "four graphs only, so they are weak evidence."
)
figure("fig_generalisation.png", 6.0, "Figure 5. Cut ratio as the test distribution moves away from the training set.")

doc.add_heading("6.5 Cut–balance trade-off (RQ4)", 2)
para(
    "PPO-SAGE was retrained with β ∈ {0, 0.5, 1, 2, 5} and a loose cap (ε = 0.5) so that balance is driven by "
    "the reward instead of the mask (3 seeds each, IID graphs)."
)
caption("Table 6. Reward-weight sensitivity.")
table(["β", "Cut ratio", "Imbalance"],
      [["0", "0.446 ± 0.011", "0.441 ± 0.003"], ["0.5", "0.454 ± 0.026", "0.429 ± 0.032"],
       ["1", "0.450 ± 0.020", "0.320 ± 0.053"], ["2", "0.484 ± 0.006", "0.083 ± 0.029"],
       ["5", "0.502 ± 0.007", "0.041 ± 0.003"]],
      [1.2, 2.0, 2.0], font=9.5)
para(
    "A larger β trades cut for balance: from β = 1 to β = 5 the imbalance falls from 0.32 to 0.04 while the cut "
    "ratio rises from 0.450 to 0.502. The cut barely changes for β ≤ 1, so the useful range lies between "
    "β = 1 and β = 2. Even at β = 5 the policy does not reach the cut of the hard-capacity setting "
    "(0.497 at imbalance 0.027), so a weighted-sum reward is a weaker way to enforce balance than a mask. "
    "A weighted sum can also hide trade-offs; a constrained or Pareto method would give the whole front."
)
figure("fig_beta_sweep.png", 5.0, "Figure 6. Cut ratio against imbalance for the β sweep, with the baselines for reference.")

doc.add_heading("6.6 Computational cost", 2)
caption("Table 7. Cost per method. Inference is seconds per graph on CPU; training is wall-clock per run.")
table(["Method", "Inference IID (s)", "Inference XL (s)", "Training / run", "Parameters"],
      [["Random", cell("random", "test_iid", "runtime_s", 4, False), cell("random", "test_xl", "runtime_s", 3, False), "—", "—"],
       ["LDG", cell("ldg", "test_iid", "runtime_s", 4, False), cell("ldg", "test_xl", "runtime_s", 3, False), "—", "—"],
       ["Kernighan–Lin", cell("kl", "test_iid", "runtime_s", 4, False), cell("kl", "test_xl", "runtime_s", 3, False), "—", "—"],
       ["Spectral", cell("spectral", "test_iid", "runtime_s", 4, False), cell("spectral", "test_xl", "runtime_s", 3, False), "—", "—"],
       ["GAP", cell("gap_sage", "test_iid", "runtime_s", 4, False), cell("gap_sage", "test_xl", "runtime_s", 3, False), "58 s", "25,924"],
       ["PPO-MLP", cell("ppo_mlp", "test_iid", "runtime_s", 3, False), cell("ppo_mlp", "test_xl", "runtime_s", 1, False), "298 s", "51,266"],
       ["PPO-SAGE", cell("ppo_sage", "test_iid", "runtime_s", 3, False), cell("ppo_sage", "test_xl", "runtime_s", 1, False), "352 s", "63,554"],
       ["PPO-GAT", cell("ppo_gat", "test_iid", "runtime_s", 3, False), cell("ppo_gat", "test_xl", "runtime_s", 1, False), "790 s", "51,650"]],
      [1.4, 1.3, 1.3, 1.3, 1.2], font=9)
para(
    "The PPO policies need one forward pass per node, so inference is about 0.15–0.33 s for a 40–80-node graph "
    "and 4–13 s for an 800–1000-node graph, against 0.005–0.06 s for LDG. This is a 30–70× slowdown on "
    "small graphs and more than 70× on the largest. Training adds 5–13 minutes per run. Runtime is the weakest part of the learned approach."
)
figure("fig_runtime.png", 5.4, "Figure 7. Runtime per graph.")

# ------------------------------------------------------------------ 9. discussion
doc.add_heading("7. Discussion and limitations", 1)
bullets([
    ("Main finding. ", "A GNN policy trained with PPO learns a better streaming partitioner than LDG, "
                       "uses message passing productively, and transfers to larger and different graphs. "
                       "It does not match Kernighan–Lin."),
    ("Why Kernighan–Lin wins. ", "The agent places each node once and never revises it. Kernighan–Lin "
                                 "repeatedly improves a complete partition. Giving the agent a "
                                 "reassignment action is the most direct way to close the gap."),
    ("GAP is weak here. ", "The unsupervised GNN's arg-max assignment already has a cut ratio of 0.602 on IID "
                           "graphs and breaks the capacity on 97% of them; the capacity repair adds a further "
                           "0.02 (final 0.624). The result is specific to our implementation and its "
                           "budget of 600 epochs."),
    ("Failure cases. ", "The policy's advantage over LDG is smallest on sparse, locally clustered graphs "
                        "(ca-GrQc, Watts–Strogatz). A plausible reason is that methods with a global view "
                        "profit most there, but this was not tested."),
    ("Threats to validity. ", "Training graphs are synthetic and small; k = 4 only; decoding is greedy; "
                              "the ablation conclusions rest on 5 seeds and gaps of 0.01–0.03; baselines "
                              "were not tuned; METIS was not evaluated; the per-graph significance test "
                              "pools seeds; the real-graph set has four graphs."),
    ("Cost. ", "RL training adds minutes of compute, and inference is 30–70× slower than greedy, "
               "for a partition that is still worse than a classical method."),
    ("Ethics and safety. ", "No personal data is used. SNAP graphs are anonymised public datasets and are "
                            "used under their research terms."),
])

# ------------------------------------------------------------------ 10. conclusion
doc.add_heading("8. Conclusion and future work", 1)
para(
    "A part-equivariant GNN + PPO policy partitions graphs into four balanced parts with a lower cut than "
    "streaming greedy (0.497 vs 0.560 on IID graphs, p < 0.001) and than the same policy without message "
    "passing (0.524). It generalises to graphs up to about 15 times larger, to unseen families, to noisy "
    "topology and to real graphs. It remains 20–25% worse than Kernighan–Lin and much slower at inference, "
    "and the weighted-sum reward exposes a trade-off between cut and balance without solving it."
)
para("Next steps:")
bullets([
    "add a reassignment action so the agent can refine a complete partition, as Kernighan–Lin does;",
    "use multilevel coarsening with RL on the coarse graph;",
    "replace the weighted sum with constrained RL (Lagrangian) or Pareto-conditioned policies;",
    "evaluate against METIS and on weighted, larger and different-k settings;",
    "test on weighted and heterogeneous graphs.",
])

# ------------------------------------------------------------------ 11. references
doc.add_heading("References", 1)
refs = [
    "B. W. Kernighan and S. Lin, “An efficient heuristic procedure for partitioning graphs,” Bell System Technical Journal, 49(2), 291–307, 1970.",
    "G. Karypis and V. Kumar, “A fast and high quality multilevel scheme for partitioning irregular graphs,” SIAM Journal on Scientific Computing, 20(1), 359–392, 1998.",
    "I. Stanton and G. Kliot, “Streaming graph partitioning for large distributed graphs,” in Proc. ACM SIGKDD, 2012.",
    "T. N. Kipf and M. Welling, “Semi-supervised classification with graph convolutional networks,” in ICLR, 2017.",
    "W. L. Hamilton, R. Ying and J. Leskovec, “Inductive representation learning on large graphs,” in NeurIPS, 2017.",
    "P. Veličković et al., “Graph attention networks,” in ICLR, 2018.",
    "E. Khalil, H. Dai, Y. Zhang, B. Dilkina and L. Song, “Learning combinatorial optimization algorithms over graphs,” in NeurIPS, 2017.",
    "J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, “Proximal policy optimization algorithms,” arXiv:1707.06347, 2017.",
    "J. Schulman, P. Moritz, S. Levine, M. Jordan and P. Abbeel, “High-dimensional continuous control using generalized advantage estimation,” in ICLR, 2016.",
    "A. Nazi, W. Hang, A. Goldie, S. Ravi and A. Mirhoseini, “GAP: Generalizable approximate graph partitioning framework,” arXiv:1903.00614, 2019.",
    "M. Fey and J. E. Lenssen, “Fast graph representation learning with PyTorch Geometric,” in ICLR Workshop on Representation Learning on Graphs and Manifolds, 2019.",
    "J. Leskovec and A. Krevl, “SNAP Datasets: Stanford large network dataset collection,” http://snap.stanford.edu/data, 2014.",
    "W. W. Zachary, “An information flow model for conflict and fission in small groups,” Journal of Anthropological Research, 33(4), 452–473, 1977.",
    "D. E. Knuth, The Stanford GraphBase: A Platform for Combinatorial Computing, Addison-Wesley, 1993.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.35)
    p.paragraph_format.first_line_indent = Inches(-0.35)
    p.paragraph_format.space_after = Pt(3)
    p.add_run(f"[{i}]  ").bold = True
    p.add_run(r).font.size = Pt(10)

doc.add_heading("Appendix A. Reproducibility", 1)
para("All commands are run from the project folder. Full details are in README.md.")
for cmd in ("pip install -r requirements.txt",
            "python -m pytest -q tests",
            "python scripts/run_all.py --quick          # pipeline check, a few minutes",
            "python scripts/run_all.py                  # full experiments, about 83 minutes on CPU",
            "python scripts/make_extra_figures.py",
            "python docs/build_report.py"):
    cp = doc.add_paragraph()
    cp.paragraph_format.left_indent = Inches(0.25)
    cp.paragraph_format.space_after = Pt(1)
    r = cp.add_run(cmd)
    r.font.name, r.font.size = "Consolas", Pt(9)
doc.add_heading("Appendix B. Reused code and AI assistance", 1)
para(
    "The training and evaluation code was taken from an open-source GitHub repository "
    "(Gnn-Rl-Graph-Partitioning) and used as the starting point. Libraries: PyTorch, PyTorch Geometric, "
    "Gymnasium, NetworkX, SciPy, pandas, Matplotlib. The report, slides, README and the extra-figure and "
    "build scripts were prepared with assistance from Claude (Anthropic); every number in them is read from "
    "the experiment outputs in results/."
)

doc.save(OUT)
print("saved", OUT)
