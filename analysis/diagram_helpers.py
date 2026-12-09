import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

from style import *

RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.environ.get("FIG_DIR", os.path.join(os.path.dirname(HERE), "figures"))
os.makedirs(OUT, exist_ok=True)


def box(ax, x, y, w, h, text, fc=TINT_A, ec=INK, fs=8, lw=0.8, weight="normal", ls="-", align="center"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.8", fc=fc, ec=ec, lw=lw, ls=ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=weight,
            linespacing=1.25)
    return p


def arrow(ax, x0, y0, x1, y1, lw=0.9, style="-|>", color=INK, ls="-", rad=0.0):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8, lw=lw, color=color,
                        ls=ls, shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=%s" % rad)
    ax.add_patch(a)
