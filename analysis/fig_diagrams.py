import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

from diagram_helpers import OUT, arrow, box
from style import *


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.04, dpi=600)
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(FULL_W, 3.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.4, 24), 99.2, 19.4, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=BLUE, lw=0.9, ls="--"))
    ax.text(1.8, 41.2, "Attribution layer", fontsize=8, fontweight="bold", color=BLUE, va="center")
    ax.add_patch(FancyBboxPatch((0.4, 0.4), 99.2, 20.4, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=ORANGE, lw=0.9, ls="--"))
    ax.text(98.2, 18.4, "Evidence layer", fontsize=8, fontweight="bold", color=ORANGE, va="center", ha="right")

    box(ax, 2, 27, 11, 9.5, "Image\nfile", TINT_C, fs=7.5)
    box(ax, 17, 27, 14, 9.5, "Normalisation\n(crop, resize,\nJPEG Q95)", TINT_A, fs=7)
    box(ax, 36, 27, 22, 9.5, "Frozen CLIP ViT-B/32\nclass tokens of\nlayers 6, 8, 10, 12", TINT_A, fs=7)
    box(ax, 62, 27, 15, 9.5, "Softmax head,\ntemperature\nscaling", TINT_A, fs=7)
    box(ax, 81, 27, 17, 9.5, "Decision rule\nargmax class,\nabstain if MSP < τ", TINT_A, fs=7)
    arrow(ax, 13, 31.7, 17, 31.7)
    arrow(ax, 31, 31.7, 36, 31.7)
    arrow(ax, 58, 31.7, 62, 31.7)
    arrow(ax, 77, 31.7, 81, 31.7)

    box(ax, 2, 4.5, 14, 10, "Chunking\n(64 KiB,\nindex-bound)", TINT_B, fs=7)
    box(ax, 21, 4.5, 15, 10, "Records\nD, S, P,\nV, C, T", TINT_B, fs=7)
    box(ax, 41, 4.5, 15, 10, "SHA3-256\nMerkle tree", TINT_B, fs=7)
    box(ax, 61, 4.5, 15, 10, "ML-DSA-65\nsigned header", TINT_B, fs=7)
    box(ax, 81, 4.5, 17, 10, "Verifier\nrecomputes root\nand decision", TINT_C, fs=7)
    arrow(ax, 7.5, 27, 7.5, 14.5)
    arrow(ax, 89.5, 27, 89.5, 22.6, lw=0.9)
    ax.plot([89.5, 28.5], [22.6, 22.6], color=INK, lw=0.9, solid_capstyle="butt")
    arrow(ax, 28.5, 22.6, 28.5, 14.5)
    arrow(ax, 16, 9.5, 21, 9.5)
    arrow(ax, 36, 9.5, 41, 9.5)
    arrow(ax, 56, 9.5, 61, 9.5)
    arrow(ax, 76, 9.5, 81, 9.5)
    ax.text(60, 23.6, "committed outputs and policy", fontsize=6.8, ha="center", va="center", color=GREY,
            bbox=dict(fc="white", ec="none", pad=1.0))
    save(fig, "fig_pipeline")


def fig_bundle():
    fig, ax = plt.subplots(figsize=(FULL_W, 3.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 63)
    ax.axis("off")

    def line(x0, y0, x1, y1):
        ax.plot([x0, x1], [y0, y1], color=INK, lw=0.7, solid_capstyle="butt", zorder=1)

    lw_, lh = 8.0, 5.2
    leaf_x = [8 + 10 * i for i in range(8)]
    leaf_lab = ["M0", "M1", "M2", "D", "S", "P", "V", "C"]
    yl = 20.0
    for x, lab in zip(leaf_x, leaf_lab):
        box(ax, x - lw_ / 2, yl, lw_, lh, lab, TINT_A, fs=7.2)
    box(ax, 92 - lw_ / 2, yl, lw_, lh, "T", TINT_A, fs=7.2)

    nw, nh = 5.0, 4.4
    lvl1 = [(leaf_x[2 * i] + leaf_x[2 * i + 1]) / 2 for i in range(4)]
    lvl2 = [(lvl1[0] + lvl1[1]) / 2, (lvl1[2] + lvl1[3]) / 2]
    top = (lvl2[0] + lvl2[1]) / 2
    y1, y2, y3, yr = 29.5, 38.5, 47.5, 56.5
    for i, x in enumerate(lvl1):
        line(x, y1, leaf_x[2 * i], yl + lh)
        line(x, y1, leaf_x[2 * i + 1], yl + lh)
    for i, x in enumerate(lvl2):
        line(x, y2, lvl1[2 * i], y1 + nh)
        line(x, y2, lvl1[2 * i + 1], y1 + nh)
    line(top, y3, lvl2[0], y2 + nh)
    line(top, y3, lvl2[1], y2 + nh)
    root_x = 62.0
    line(root_x, yr, top, y3 + nh)
    line(root_x, yr, 92, yl + lh)
    for x in lvl1:
        box(ax, x - nw / 2, y1, nw, nh, "H", TINT_C, fs=6.8)
    for x in lvl2:
        box(ax, x - nw / 2, y2, nw, nh, "H", TINT_C, fs=6.8)
    box(ax, top - nw / 2, y3, nw, nh, "H", TINT_C, fs=6.8)
    box(ax, root_x - 6.5, yr, 13.0, 5.6, r"root $\rho$", TINT_B, fs=7.2, weight="bold")

    ax.text(1, 61.4, "leaf: H(0x00 || data)", fontsize=6.8, ha="left", va="center", color=GREY)
    ax.text(1, 57.9, "inner node: H(0x01 || left || right)", fontsize=6.8, ha="left", va="center", color=GREY)
    ax.text(1, 54.4, "media leaf data: M || i || chunk i", fontsize=6.8, ha="left", va="center", color=GREY)

    ax.plot([leaf_x[0] - 4, leaf_x[2] + 4], [17.6, 17.6], color=GREY, lw=0.7)
    ax.text((leaf_x[0] + leaf_x[2]) / 2, 14.4, "media chunks of 64 KiB", fontsize=6.9, ha="center", va="center", color=GREY)
    ax.plot([leaf_x[3] - 4, 96], [17.6, 17.6], color=GREY, lw=0.7)
    ax.text((leaf_x[3] - 4 + 96) / 2, 14.4, "records: D detection, S decision, P policy, V model digest, C case, T time", fontsize=6.9, ha="center", va="center", color=GREY)

    box(ax, 2, 0.5, 38, 8.0, "Signed header: suite, case, key id,\nmodel digest, time, chunk size,\ncounts, root", TINT_B, fs=6.8)
    box(ax, 46, 0.5, 24, 8.0, "ML-DSA-65 signature\n(3309 bytes)", TINT_B, fs=6.8)
    box(ax, 76, 0.5, 22, 8.0, "Bundle = header\n+ signature", TINT_C, fs=6.8)
    arrow(ax, 40, 4.5, 46, 4.5)
    arrow(ax, 70, 4.5, 76, 4.5)
    save(fig, "fig_bundle")


if __name__ == "__main__":
    fig_pipeline()
    fig_bundle()
