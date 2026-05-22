"""
Draw the CNN architecture used for CH4 emission prediction.
Saves to plotting/paper_plots/figure_cnn_architecture.png
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

BASE = "/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/users/mustafa.farhan/models/ch4_emission_model"
OUT  = f"{BASE}/plotting/paper_plots/figure_cnn_architecture.png"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

# ---------------------------------------------------------------- colors
C_INPUT  = "#4C9AFF"   # blue
C_CONV   = "#36B37E"   # green
C_POOL   = "#FFAB00"   # amber
C_GAP    = "#FF7452"   # orange-red
C_FC     = "#9F7AEA"   # purple
C_DROP   = "#E0E0E0"   # gray (label only)
C_OUT    = "#0B3D91"   # navy
EDGE     = "#222222"
TXT      = "#111111"

fig, ax = plt.subplots(figsize=(16, 6.2))
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis("off")

def block(x, y, w, h, color, label_top=None, label_bot=None,
          label_in=None, edge=EDGE, lw=1.2, txt_color=TXT,
          top_fs=10, bot_fs=9, in_fs=10, in_color="white", in_bold=True):
    """Draw a rounded rectangle 'block' with optional labels."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.15,rounding_size=0.6",
        linewidth=lw, edgecolor=edge, facecolor=color, alpha=0.95,
    )
    ax.add_patch(box)
    if label_in:
        ax.text(x + w/2, y + h/2, label_in, ha="center", va="center",
                fontsize=in_fs, color=in_color,
                fontweight="bold" if in_bold else "normal")
    if label_top:
        ax.text(x + w/2, y + h + 0.6, label_top, ha="center", va="bottom",
                fontsize=top_fs, color=txt_color, fontweight="bold")
    if label_bot:
        ax.text(x + w/2, y - 0.6, label_bot, ha="center", va="top",
                fontsize=bot_fs, color=txt_color)
    return box

def arrow(x0, y0, x1, y1, color="#333333", lw=1.6):
    a = FancyArrowPatch((x0, y0), (x1, y1),
                        arrowstyle="-|>", mutation_scale=14,
                        linewidth=lw, color=color)
    ax.add_patch(a)

# vertical centerline
yc = 19

# ----------------------------------------------------------- INPUT patch
# Draw stacked feature channels for the input
x0 = 1.5
patch_w, patch_h = 5.5, 6.5
n_ch = 7
for i in range(n_ch):
    off = i * 0.55
    rect = Rectangle(
        (x0 + off, yc - patch_h/2 - off*0.4),
        patch_w, patch_h,
        linewidth=1.0, edgecolor=EDGE,
        facecolor=C_INPUT, alpha=0.85 - i*0.08,
    )
    ax.add_patch(rect)
# label
ax.text(x0 + patch_w/2 + 1.8, yc + patch_h/2 + 2.0,
        "Input patch", ha="center", fontsize=11, fontweight="bold", color=TXT)
ax.text(x0 + patch_w/2 + 1.8, yc - patch_h/2 - 2.0,
        "9 × 9 × 7", ha="center", fontsize=10, color=TXT)
ax.text(x0 + patch_w/2 + 1.8, yc - patch_h/2 - 3.6,
        "(ch4_anom, u, v, |w|,\nBLH, pop, lat)",
        ha="center", fontsize=8.2, color="#444")

# arrow into encoder
arrow(x0 + patch_w + 3.5, yc, 13.5, yc)

# ------------------------------------------------------------- ENCODER
# Conv blocks: (label_top, label_bottom, height, color)
# heights encode spatial size (9x9 vs 4x4), widths encode channel count
def conv_h(ch):
    return 4.0 + 0.022 * ch       # block height scales mildly with channels

enc_specs = [
    # (top, bot, width, height_factor_after_pool?, channels, spatial_after)
    ("Conv 3×3",  "32 ch",   3.2,  9, 32),
    ("Conv 3×3",  "64 ch",   3.6,  9, 64),
    # MaxPool 2×2
    ("Conv 3×3",  "96 ch",   3.6,  4, 96),
    ("Conv 3×3",  "128 ch",  3.9,  4, 128),
    ("Conv 3×3",  "192 ch",  4.2,  4, 192),
]

# horizontal layout
x = 14
gap_small = 1.3
pool_w = 2.3

# helper: draw conv block with footprint indicator
def conv_block(x, label, ch_label, w, spatial, ch):
    h = 7.2 if spatial == 9 else 4.6   # bigger when 9x9
    box = block(x, yc - h/2, w, h, C_CONV,
                label_top=label, label_bot=ch_label,
                label_in="", txt_color=TXT, top_fs=9, bot_fs=8.5)
    # spatial size tag inside
    ax.text(x + w/2, yc, f"{spatial}×{spatial}",
            ha="center", va="center", fontsize=8.5,
            color="white", fontweight="bold")
    return x + w

# Conv 1
x = conv_block(x, "Conv 3×3", "BN+ReLU\n32 ch", 3.4, 9, 32)
arrow(x + 0.2, yc, x + gap_small + 0.0, yc)
x += gap_small + 0.2
# Conv 2
x = conv_block(x, "Conv 3×3", "BN+ReLU\n64 ch", 3.6, 9, 64)
arrow(x + 0.2, yc, x + gap_small + 0.0, yc)
x += gap_small + 0.2
# MaxPool 2x2
block(x, yc - 4.0/2, pool_w, 4.0, C_POOL,
      label_top="MaxPool", label_bot="9→4",
      label_in="2×2", top_fs=9, bot_fs=8.5,
      in_color=TXT, in_bold=True)
x += pool_w
arrow(x + 0.2, yc, x + gap_small + 0.0, yc)
x += gap_small + 0.2
# Conv 3
x = conv_block(x, "Conv 3×3", "BN+ReLU\n96 ch", 3.8, 4, 96)
arrow(x + 0.2, yc, x + gap_small + 0.0, yc)
x += gap_small + 0.2
# Conv 4
x = conv_block(x, "Conv 3×3", "BN+ReLU\n128 ch", 4.0, 4, 128)
arrow(x + 0.2, yc, x + gap_small + 0.0, yc)
x += gap_small + 0.2
# Conv 5
x = conv_block(x, "Conv 3×3", "BN+ReLU\n192 ch", 4.3, 4, 192)
arrow(x + 0.2, yc, x + gap_small + 0.0, yc)
x += gap_small + 0.2

# Group bracket for "Conv encoder"
enc_x0 = 14
enc_x1 = x - 0.2
by = yc + 7.5
ax.plot([enc_x0, enc_x1], [by, by], color="#666", lw=1.0)
ax.plot([enc_x0, enc_x0], [by, by - 0.5], color="#666", lw=1.0)
ax.plot([enc_x1, enc_x1], [by, by - 0.5], color="#666", lw=1.0)
ax.text((enc_x0 + enc_x1)/2, by + 0.6, "Convolutional encoder  (5 conv layers + 1 pool)",
        ha="center", fontsize=10.5, fontweight="bold", color=TXT)

# ---------------------------------------------- Global Average Pool
gap_w = 3.2
block(x, yc - 4.0/2, gap_w, 4.0, C_GAP,
      label_top="GAP", label_bot="4×4 → 1",
      label_in="AdaptAvg", top_fs=9, bot_fs=8.5, in_fs=8.5,
      in_color="white", in_bold=True)
x += gap_w
arrow(x + 0.2, yc, x + 1.6, yc)
x += 1.8

# Flatten / embedding vector (thin tall bar)
emb_w, emb_h = 1.0, 8.5
block(x, yc - emb_h/2, emb_w, emb_h, "#1F6FEB",
      label_top=None, label_bot="192-d\nembed",
      label_in="", top_fs=9, bot_fs=8.5)
x += emb_w
arrow(x + 0.2, yc, x + 1.6, yc)
x += 1.8

# ---------------------------------------------- MLP head
def fc_block(x, w, h, label_top, dim_label, drop=False):
    block(x, yc - h/2, w, h, C_FC,
          label_top=label_top, label_bot=dim_label,
          label_in="", top_fs=9, bot_fs=8.5)
    if drop:
        ax.text(x + w/2, yc, "Drop\n0.4",
                ha="center", va="center", fontsize=7.8,
                color="white", fontweight="bold")
    return x + w

fc1_w, fc1_h = 2.4, 7.6
x = fc_block(x, fc1_w, fc1_h, "FC + ReLU", "192 → 1024", drop=True)
arrow(x + 0.2, yc, x + 1.2, yc)
x += 1.4

fc2_w, fc2_h = 2.2, 5.8
x = fc_block(x, fc2_w, fc2_h, "FC + ReLU", "1024 → 512", drop=True)
arrow(x + 0.2, yc, x + 1.2, yc)
x += 1.4

fc3_w, fc3_h = 1.8, 3.0
block(x, yc - fc3_h/2, fc3_w, fc3_h, C_OUT,
      label_top="FC", label_bot="512 → 1",
      label_in="", top_fs=9, bot_fs=8.5)
x += fc3_w
arrow(x + 0.2, yc, x + 1.8, yc)
x += 2.0

# MLP bracket
mlp_x0 = enc_x1 + 1.8 + gap_w + 1.8 + emb_w + 0.0
mlp_x1 = x - 2.0
by2 = yc + 7.5
ax.plot([mlp_x0, mlp_x1], [by2, by2], color="#666", lw=1.0)
ax.plot([mlp_x0, mlp_x0], [by2, by2 - 0.5], color="#666", lw=1.0)
ax.plot([mlp_x1, mlp_x1], [by2, by2 - 0.5], color="#666", lw=1.0)
ax.text((mlp_x0 + mlp_x1)/2, by2 + 0.6, "MLP head  (Dropout = 0.4)",
        ha="center", fontsize=10.5, fontweight="bold", color=TXT)

# ---------------------------------------------- Output
out_w, out_h = 5.0, 3.4
ox = x
block(ox, yc - out_h/2, out_w, out_h, "#FFFFFF",
      edge=C_OUT, lw=2.0,
      label_top="Output", label_bot="MSE loss (log₁₀)",
      label_in="log₁₀ ( E )", top_fs=10, bot_fs=8.5,
      in_color=C_OUT, in_bold=True)

# ---------------------------------------------- Legend
legend_handles = [
    mpatches.Patch(facecolor=C_INPUT, edgecolor=EDGE, label="Input (multi-channel patch)"),
    mpatches.Patch(facecolor=C_CONV,  edgecolor=EDGE, label="Conv 3×3 + BN + ReLU"),
    mpatches.Patch(facecolor=C_POOL,  edgecolor=EDGE, label="MaxPool 2×2"),
    mpatches.Patch(facecolor=C_GAP,   edgecolor=EDGE, label="Adaptive AvgPool"),
    mpatches.Patch(facecolor=C_FC,    edgecolor=EDGE, label="Fully connected + Dropout"),
    mpatches.Patch(facecolor=C_OUT,   edgecolor=EDGE, label="Regression output"),
]
ax.legend(handles=legend_handles, loc="lower center",
          ncol=6, frameon=False, fontsize=9.5,
          bbox_to_anchor=(0.5, -0.02))

# Title
ax.text(50, 38.0,
        "CNN architecture for per-pixel CH₄ emission regression",
        ha="center", fontsize=14, fontweight="bold", color="#0B3D91")
ax.text(50, 36.0,
        "9 × 9 × 7 patch  →  5 conv layers (32→64→96→128→192)  →  GAP → 192-d  →  "
        "MLP 1024 → 512 → 1  →  log₁₀(emissions)",
        ha="center", fontsize=10, color="#444")

plt.tight_layout()
plt.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved → {OUT}")
