import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from style import BLUE, GREY, INK, ORANGE, TEAL, COL_W, FULL_W

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
ML = os.path.join(RES, "ml")
OUT = os.environ.get("FIG_DIR", os.path.join(ROOT, "figures"))
os.makedirs(OUT, exist_ok=True)
PURPLE = "#7a4a9e"
RED = "#b3261e"
matplotlib.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                            "legend.fontsize": 7, "legend.frameon": False, "xtick.direction": "out", "ytick.direction": "out"})


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.04, dpi=600)
    plt.close(fig)


def fig_layers():
    sel = json.load(open(os.path.join(ML, "selection_validation.json")))
    d = sel["layer_sweep_val_seed0"]
    idx = np.arange(1, 13)
    f1 = np.array([d[str(i)]["macro_f1"] for i in idx])
    full = sel["val_macro_f1_by_seed"]["clip_multi"][0]
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    ax.plot(idx, f1, "-o", color=BLUE, lw=1.3, ms=3.5)
    ax.axhline(full, color=ORANGE, lw=1.1, ls="--")
    ax.text(1.0, full + 0.012, "layers 6, 8, 10 and 12 combined", color=ORANGE, fontsize=7, va="bottom")
    ax.set_xlabel("CLIP ViT-B/32 transformer layer")
    ax.set_ylabel("Macro-F1 (validation)")
    ax.set_xticks(idx)
    ax.set_ylim(0.5, 1.0)
    ax.margins(x=0.04)
    save(fig, "fig_layers")


def reliability(p, y, bins=10):
    conf = p.max(1)
    acc = (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 20:
            xs.append(conf[m].mean())
            ys.append(acc[m].mean())
    return np.array(xs), np.array(ys)


def fig_reliability():
    z = np.load(os.path.join(ML, "preds", "confirm_id_clip_multi_seed0.npz"))
    y = z["y"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    ax.plot([0.4, 1], [0.4, 1], color=GREY, lw=0.8, ls=":")
    for p, lab, c, mk in ((z["p_uncal"], "before temperature scaling", ORANGE, "s"), (z["p"], "after temperature scaling", BLUE, "o")):
        x_, y_ = reliability(p, y)
        ax.plot(x_, y_, "-" + mk, color=c, lw=1.2, ms=3.2, label=lab)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0.3, 1.02)
    ax.legend(loc="lower right")
    save(fig, "fig_reliability")


SC = [("msp_uncal", "MSP, uncalibrated", GREY), ("msp", "MSP, calibrated", BLUE), ("energy", "Energy", ORANGE), ("maha", "Mahalanobis", TEAL)]


def fig_logo(model="clip_multi"):
    d = json.load(open(os.path.join(ML, "confirm_logo_results.json")))[model]
    names = {"1": "text2img", "2": "inpainting", "3": "insight"}
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    w = 0.19
    for j, (k, lab, c) in enumerate(SC):
        mu, sd = [], []
        for g in "123":
            v = [d[g][s][k]["auroc_unknown_rejection"] for s in d[g]]
            mu.append(np.mean(v))
            sd.append(np.std(v))
        xs = np.arange(3) + (j - 1.5) * w
        ax.bar(xs, mu, w * 0.9, yerr=sd, color=c, label=lab, error_kw=dict(lw=0.8, capsize=1.5))
    ax.axhline(0.5, color=INK, lw=0.8, ls=":")
    ax.set_xticks(range(3))
    ax.set_xticklabels([names[g] for g in "123"])
    ax.set_xlabel("Held-out generator")
    ax.set_ylabel("Unknown-generator rejection AUROC")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper right", ncol=2, fontsize=6.5, columnspacing=0.8, handlelength=1.0)
    save(fig, "fig_logo_rejection")


def fig_robust():
    d = json.load(open(os.path.join(ML, "robustness.json")))["results"]
    kinds = list(d.keys())
    labels = {"clean": "none", "jpeg90": "JPEG 90", "jpeg70": "JPEG 70", "jpeg50": "JPEG 50", "downup128": "down-up 128", "blur1": "blur 1.0", "noise4": "noise 4"}
    models = [("clip_proj", "CLIP projection", GREY, "^"), ("clip_multi", "CLIP layers 6 to 12", BLUE, "o"), ("full", "CLIP + forensic", TEAL, "s"), ("forensic_gbm", "Forensic statistics", ORANGE, "D"), ("resnet18", "ResNet-18", PURPLE, "v")]
    fig, ax = plt.subplots(figsize=(FULL_W * 0.62, 2.7))
    x = np.arange(len(kinds))
    for m, lab, c, mk in models:
        ax.plot(x, [d[k][m]["macro_f1"] for k in kinds], "-" + mk, color=c, lw=1.2, ms=3.6, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[k] for k in kinds], rotation=20, ha="right")
    ax.set_xlabel("Test-time perturbation")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.0, 1.0)
    ax.margins(x=0.04)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, fontsize=7, columnspacing=1.2)
    save(fig, "fig_robustness")


def fig_scaling():
    d = json.load(open(os.path.join(RES, "bundle_scaling.json")))["rows"]
    mib = np.array([r["media_mib"] for r in d])
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    for key, lab, c, mk in (("build_sign_ms", "Build and sign", BLUE, "o"), ("verify_full_ms", "Full verification", ORANGE, "s"), ("verify_chunk_ms", "One-chunk verification", TEAL, "^")):
        ax.plot(mib, [r[key]["median"] for r in d], "-" + mk, color=c, lw=1.2, ms=3.6, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.25, 1, 4, 16, 64, 256])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: ("%g" % v)))
    ax.set_xlabel("File size (MiB)")
    ax.set_ylabel("Median time (ms)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ("%g" % v)))
    ax.legend(loc="upper left")
    save(fig, "fig_scaling")


if __name__ == "__main__":
    what = sys.argv[1:] or ["layers", "reliability", "logo", "robust", "scaling"]
    for w in what:
        {"layers": fig_layers, "reliability": fig_reliability, "logo": fig_logo, "robust": fig_robust, "scaling": fig_scaling}[w]()
