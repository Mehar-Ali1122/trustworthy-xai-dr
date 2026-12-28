# Fig. 2: per-grade test recall, from results/per_class_test.csv (primary seed 42).
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import numpy as np

csv = sys.argv[1] if len(sys.argv) > 1 else "results/per_class_test.csv"
df = pd.read_csv(csv)
assert set(df.grade) == {0, 1, 2, 3, 4}
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
INK, MUTED, GRID = "#1f2933", "#616e7c", "#e4e7eb"
COL = {"ViT-B16": "#0072B2", "Swin-T": "#E69F00"}     # Okabe-Ito blue / orange (CVD-safe pair)
LABEL = {"ViT-B16": "ViT-B/16", "Swin-T": "Swin-Tiny"}
LOW_N = 20

fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.25), sharey=True,
                         gridspec_kw={"wspace": 0.08})
bw = 0.38
for ax, ds, title in zip(axes, ["IDRiD", "APTOS"], ["IDRiD (test n = 103)", "APTOS-2019 (test n = 366)"]):
    sub = df[df.run.str.endswith(ds)]
    n = sub[sub.run.str.startswith("ViT")].sort_values("grade").support.to_numpy()
    assert (n == sub[sub.run.str.startswith("Swin")].sort_values("grade").support.to_numpy()).all()
    assert n.sum() == (103 if ds == "IDRiD" else 366)
    x = np.arange(5)
    for g in x:
        if n[g] < LOW_N:
            ax.axvspan(g - 0.5, g + 0.5, color="#f3f4f6", zorder=0, lw=0)
    for k, bb in enumerate(["ViT-B16", "Swin-T"]):
        r = sub[sub.run == f"{bb}_{ds}"].sort_values("grade").recall.to_numpy()
        xs = x + (k - 0.5) * bw
        ax.bar(xs, r, width=bw - 0.04, color=COL[bb], zorder=3, lw=0)
        for xi, ri in zip(xs, r):
            if ri > 0:
                ax.text(xi, ri + 0.018, f"{ri:.2f}", ha="center", va="bottom", fontsize=4.6,
                        color=INK, rotation=90, zorder=4)
    if ds == "IDRiD":
        ax.plot([1 - bw / 2, 1 + bw / 2], [0.006, 0.006], color="#b42318", lw=1.6,
                solid_capstyle="butt", zorder=5)
        ax.annotate("recall = 0\n(both)", xy=(1, 0.025), xytext=(1, 0.30),
                    ha="center", va="bottom", fontsize=5.4, color="#b42318",
                    arrowprops=dict(arrowstyle="-|>", color="#b42318", lw=0.6, mutation_scale=5))
    ax.set_xticks(x)
    ax.set_xticklabels([f"G{g}\nn={n[g]}" for g in x], fontsize=5.8, color=INK, linespacing=1.0)
    ax.set_xlim(-0.55, 4.55); ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=1); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.set_title(title, fontsize=6.8, fontweight="bold", color=INK, pad=3)
axes[1].tick_params(axis="y", length=0)
axes[1].spines["left"].set_visible(False)
axes[0].set_ylabel("Test recall", fontsize=6.6, color=INK)
handles = [Patch(color=COL["ViT-B16"], label=LABEL["ViT-B16"]),
           Patch(color=COL["Swin-T"], label=LABEL["Swin-T"]),
           Patch(facecolor="#f3f4f6", edgecolor="#cbd2d9", lw=0.4, label=f"test support < {LOW_N}")]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=5.9,
           bbox_to_anchor=(0.53, 1.005), handlelength=1.1, handleheight=0.8, columnspacing=1.2,
           handletextpad=0.4)
fig.subplots_adjust(left=0.135, right=0.995, top=0.835, bottom=0.165)
fig.savefig("Fig2_PerGrade_Recall.pdf")
fig.savefig("Fig2_PerGrade_Recall.png", dpi=600)
print("ok")
