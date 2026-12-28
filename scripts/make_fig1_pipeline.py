# Fig. 1: end-to-end benchmarking pipeline (double-column, IEEE width 7.16 in).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
import numpy as np

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.2,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
W, H = 7.16, 2.62
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

INK = "#1b2631"; MUTED = "#4a5763"; ARROW = "#2f3b45"
# Restrained journal palette: navy / teal / indigo / charcoal, one crimson accent for N/A.
NAVY, TEAL, INDIGO, CHAR, CRIMSON = "#17375E", "#0F6E6A", "#3A3F8F", "#2F3B45", "#B42318"
def tint(hexc, a):
    c = np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)]) / 255.
    return tuple(1 - a * (1 - c))
PAL = {  # fill, edge
    "data":  (tint(NAVY, .06), NAVY),
    "prep":  (tint(TEAL, .08), TEAL),
    "model": (tint(NAVY, .08), NAVY),
    "expl":  (tint(TEAL, .08), TEAL),
    "axis":  (tint(INDIGO, .07), INDIGO),
    "out":   (tint(CHAR, .06), CHAR),
    "na":    (tint(CRIMSON, .08), CRIMSON),
}
HEAD = {1: NAVY, 2: TEAL, 3: INDIGO, 4: CHAR}

def box(x, y, w, h, kind, r=0.05, lw=1.0):
    f, e = PAL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=f, ec=e, lw=lw))
    return e

def text(x, y, s, size=7.2, w="normal", c=INK, ha="center", va="center", style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=w, color=c, ha=ha, va=va, fontstyle=style,
            linespacing=1.18)

def arrow(x0, y0, x1, y1, c=ARROW, lw=1.0, ms=7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
                                 color=c, lw=lw, shrinkA=0, shrinkB=0))

def panel(x, w, num, title):
    col = HEAD[num]
    ax.add_patch(FancyBboxPatch((x, 0.05), w, H - 0.10, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="white", ec=col, lw=1.1))
    # solid header band
    ax.add_patch(FancyBboxPatch((x, H - 0.37), w, 0.32, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=col, ec=col, lw=1.1))
    ax.add_patch(plt.Rectangle((x, H - 0.37), w, 0.12, fc=col, ec=col, lw=0))   # square lower corners
    ax.add_patch(plt.Circle((x + 0.17, H - 0.21), 0.085, fc="white", ec="white"))
    text(x + 0.17, H - 0.212, str(num), size=7, w="bold", c=col)
    text(x + 0.31, H - 0.212, title, size=8.0, w="bold", c="white", ha="left")

TOP = H - 0.46          # top of the content area inside each panel
BOT = 0.14              # bottom of the content area
# column geometry
cols = [(0.06, 2.42), (2.60, 1.42), (4.14, 1.66), (5.92, 1.18)]

# ---------------- 1. Data, preprocessing, backbone ----------------
x0, w0 = cols[0]
panel(x0, w0, 1, "Data and grading model")
import sys
img = np.asarray(Image.open(sys.argv[1] if len(sys.argv) > 1 else "assets/fundus_example_idrid.png").convert("RGB"))
iw = 0.70
ia = fig.add_axes([(x0 + 0.12) / W, (TOP - iw) / H, iw / W, iw / H]); ia.imshow(img); ia.axis("off")
dx = x0 + 0.92
text(dx, TOP - 0.06, "Public fundus datasets", size=7.4, w="bold", ha="left")
text(dx, TOP - 0.25, "IDRiD: 371 train · 103 official test", size=6.8, ha="left")
text(dx, TOP - 0.41, "APTOS-2019: 2,930 train · 366 test", size=6.8, ha="left")
text(dx, TOP - 0.57, "5 grades (0–4) · unique retinas", size=6.4, c=MUTED, ha="left")
# preprocessing chips
py = TOP - 0.98
text(x0 + 0.12, py + 0.15, "Preprocessing", size=7.0, w="bold", ha="left", c=PAL["prep"][1])
chips = ["ROI crop", "224×224", "CLAHE", "Normalize", "Augment*"]
cx = x0 + 0.12; cw = [0.44, 0.44, 0.38, 0.50, 0.48]
for i, (s, wc) in enumerate(zip(chips, cw)):
    box(cx, py - 0.17, wc - 0.04, 0.20, "prep", r=0.05, lw=0.8)
    text(cx + (wc - 0.04) / 2, py - 0.07, s, size=6.0)
    if i < len(chips) - 1:
        arrow(cx + wc - 0.04, py - 0.07, cx + wc + 0.0, py - 0.07, ms=3.5, lw=0.6)
    cx += wc + 0.0
text(x0 + 0.12 + 1.50, py + 0.15, "(*train split only)", size=5.8, c=MUTED, ha="left", style="italic")
# backbones
by = BOT + 0.0; bh = 0.60
text(x0 + 0.12, by + bh + 0.13, "Backbones (identical training pipeline)", size=7.0, w="bold", ha="left",
     c=PAL["model"][1])
bw = (w0 - 0.30) / 2
for i, (name, sub) in enumerate([("ViT-B/16", "global attention"), ("Swin-Tiny", "shifted windows")]):
    bx = x0 + 0.12 + i * (bw + 0.06)
    box(bx, by, bw, bh, "model")
    text(bx + bw / 2, by + bh - 0.15, name, size=7.6, w="bold")
    text(bx + bw / 2, by + bh - 0.31, sub, size=6.5, c=MUTED)
    text(bx + bw / 2, by + 0.10, "5-grade output", size=6.3, c=PAL["model"][1], style="italic")

# ---------------- 2. Explainers ----------------
x1, w1 = cols[1]
panel(x1, w1, 2, "Explainers")
text(x1 + 0.10, TOP - 0.03, "Shared (both backbones)", size=6.8, w="bold", ha="left", c=PAL["expl"][1])
ey = TOP - 0.20
for s in ["Grad-CAM", "Integrated Gradients", "Transformer Attribution", "Input-Gradient (baseline)"]:
    box(x1 + 0.10, ey - 0.105, w1 - 0.20, 0.21, "expl", r=0.05, lw=0.8)
    text(x1 + w1 / 2, ey, s, size=6.6)
    ey -= 0.275
text(x1 + 0.10, ey + 0.05, "Backbone-specific", size=6.8, w="bold", ha="left", c=PAL["expl"][1])
ey -= 0.19
for s, sub in [("Attention Rollout", "ViT only"), ("TokenNorm surrogate", "Swin only")]:
    box(x1 + 0.10, ey - 0.15, w1 - 0.20, 0.30, "expl", r=0.05, lw=0.8)
    text(x1 + w1 / 2, ey + 0.05, s, size=6.6)
    text(x1 + w1 / 2, ey - 0.08, sub, size=5.9, c=MUTED, style="italic")
    ey -= 0.375

# ---------------- 3. Trustworthiness axes ----------------
x2, w2 = cols[2]
panel(x2, w2, 3, "Trustworthiness axes")
axes_spec = [
    ("Faithfulness", ["Deletion ↓ / insertion ↑ AUC, 50 steps", "blurred baseline (k = 51, σ = 15)", "53–60 images × 3 seeds"], False),
    ("Sanity", ["Cascading model randomization", "f = 0.25 / 0.50 / 1.00, n = 30", "pass if mean |ρ| < τ = 0.30"], False),
    ("Plausibility", ["AUPRC ratio vs. chance", "precision / recall / IoU at top-k", "lesion masks, n = 81"], True),
]
avail = TOP - BOT; gap = 0.07
hs = [0.555, 0.555, avail - 1.11 - 2 * gap - 0.02]
ay = TOP - 0.02
for (name, lines, idrid), h in zip(axes_spec, hs):
    box(x2 + 0.10, ay - h, w2 - 0.20, h, "axis")
    text(x2 + w2 / 2, ay - 0.12, name, size=7.4, w="bold")
    for k, ln in enumerate(lines):
        text(x2 + w2 / 2, ay - 0.25 - 0.115 * k, ln, size=6.0)
    if idrid:
        box(x2 + 0.24, ay - h + 0.045, w2 - 0.48, 0.145, "na", r=0.04, lw=0.7)
        text(x2 + w2 / 2, ay - h + 0.117, "IDRiD only · APTOS: N/A", size=5.8, w="bold", c=PAL["na"][1])
    ay -= h + gap

# ---------------- 4. Outcome ----------------
x3, w3 = cols[3]
panel(x3, w3, 4, "Outcome")
oy = TOP - 0.02
box(x3 + 0.10, oy - 0.78, w3 - 0.20, 0.78, "out")
text(x3 + w3 / 2, oy - 0.14, "Per-axis verdict", size=7.0, w="bold")
for k, s in enumerate(["faithfulness rank", "sanity pass / fail", "plausibility rank"]):
    text(x3 + w3 / 2, oy - 0.33 - 0.135 * k, s, size=6.1)
oy -= 0.88
box(x3 + 0.10, oy - 0.62, w3 - 0.20, 0.62, "out")
text(x3 + w3 / 2, oy - 0.14, "Selected explainer", size=7.0, w="bold")
text(x3 + w3 / 2, oy - 0.38, "highest insertion AUC\namong sanity passes", size=6.0)
oy -= 0.72
box(x3 + 0.10, BOT, w3 - 0.20, oy - BOT, "out")
text(x3 + w3 / 2, (oy + BOT) / 2 + 0.08, "Scorecard", size=7.0, w="bold")
text(x3 + w3 / 2, (oy + BOT) / 2 - 0.09, "2 backbones × 2 datasets", size=5.6)

# ---------------- connecting arrows ----------------
mid = (TOP + BOT) / 2
for (xa, wa), (xb, _) in zip(cols[:-1], cols[1:]):
    arrow(xa + wa - 0.005, mid, xb + 0.005, mid, c=ARROW, lw=1.8, ms=12)

fig.savefig("Fig1_Pipeline.pdf")
fig.savefig("Fig1_Pipeline.png", dpi=600)
print("ok")
