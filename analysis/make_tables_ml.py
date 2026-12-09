import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ML = os.path.join(ROOT, "results", "ml")
RES = os.path.join(ROOT, "results")
OUT = os.environ.get("TAB_DIR", os.path.join(ROOT, "tables"))
os.makedirs(OUT, exist_ok=True)
PROPOSED = "clip_multi"
CONF = os.environ.get("MODE", "confirm") == "confirm"
PRE = "confirm_" if CONF else ""
SCOPE = "confirmation set" if CONF else "test split"


def load_id():
    d = json.load(open(os.path.join(ML, PRE + "id_results.json")))
    return d if CONF else d["res"]


def write(name, text):
    open(os.path.join(OUT, name), "w").write(text)


def ms(v, d=3):
    return f"{np.mean(v):.{d}f} $\\pm$ {np.std(v):.{d}f}"


NAMES = {"clip_proj": "CLIP projection, linear probe", "clip_last": "CLIP last layer", "clip_multi": "CLIP layers 6, 8, 10, 12 (proposed)",
         "full": "CLIP layers and forensic statistics", "forensic": "Forensic statistics, linear", "forensic_gbm": "Forensic statistics, boosting",
         "meta_gbm": "Header fields, raw files (control)", "stats_gbm": "Colour and size statistics (control)"}


def tab_id():
    r = load_id()
    cnn = json.load(open(os.path.join(ML, PRE + "cnn_results.json")))
    lines = ["\\begin{table*}", "\\caption{In-distribution results on the " + SCOPE + " (mean and standard deviation over five seeds).}", "\\label{tab:id}", "\\centering", "\\small",
             "\\begin{tabular}{lccccc}", "\\toprule", "Model & Macro-F1 & AUROC & TPR at 1\\% FPR & ECE before & ECE after \\\\", "\\midrule"]
    order = ["clip_proj", "clip_last", "clip_multi", "full", "forensic_gbm"]
    for k in order:
        v = r[k]
        g = lambda m, key: [v[str(s)][m][key] for s in range(5)]
        lines.append(f"{NAMES[k]} & {ms(g('cal','macro_f1'))} & {ms(g('cal','auroc_bin'))} & {ms(g('cal','tpr_at_1fpr'))} & {ms(g('uncal','ece'))} & {ms(g('cal','ece'))} \\\\")
    c = cnn
    lines.append(f"ResNet-18, fine-tuned (one seed) & {c['cal']['macro_f1']:.3f} & {c['cal']['auroc_bin']:.3f} & {c['cal']['tpr_at_1fpr']:.3f} & {c['uncal']['ece']:.3f} & {c['cal']['ece']:.3f} \\\\")
    lines.append("\\midrule")
    for k in ["meta_gbm", "stats_gbm"]:
        v = r[k]
        g = lambda m, key: [v[str(s)][m][key] for s in range(5)]
        lines.append(f"{NAMES[k]} & {ms(g('cal','macro_f1'))} & {ms(g('cal','auroc_bin'))} & {ms(g('cal','tpr_at_1fpr'))} & {ms(g('uncal','ece'))} & {ms(g('cal','ece'))} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    write("tab_id.tex", "\n".join(lines) + "\n")


def tab_stats():
    s = json.load(open(os.path.join(ML, f"stats_{PROPOSED}" + ("_confirm" if CONF else "") + ".json")))["id"]
    lines = ["\\begin{table*}", "\\caption{Paired differences from the proposed model on the " + ("confirmation set" if CONF else "seed-0 test split") + ", seed 0.}", "\\label{tab:paired}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{llcc}", "\\toprule", "Metric & Comparison & Diff. [95\\% CI] & $p_{\\mathrm{Holm}}$ \\\\", "\\midrule"]
    short = {"clip_proj": "CLIP projection", "clip_last": "CLIP last layer", "full": "CLIP and forensic statistics", "forensic_gbm": "Forensic boosting", "resnet18": "ResNet-18"}
    for met, lab in (("macro_f1", "Macro-F1"), ("auroc_bin", "AUROC")):
        first = True
        for b, v in s["paired"][met].items():
            if b not in short:
                continue
            p = v["p_holm"]
            ptxt = "$\\le0.005$" if p <= 0.0051 else f"{p:.3f}"
            dd = 3 if met == "macro_f1" else 4
            fmt = lambda x: (f"{x:+.{dd}f}" if round(x, dd) != 0 else f"{0:.{dd}f}").replace("-", "$-$")
            lines.append(f"{lab if first else ''} & {short[b]} & {fmt(v['diff'])} [{fmt(v['ci_lo'])}, {fmt(v['ci_hi'])}] & {ptxt} \\\\")
            first = False
        lines.append("\\midrule" if met != "auroc_bin" else "")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    write("tab_paired.tex", "\n".join(lines) + "\n")


def tab_logo():
    d = json.load(open(os.path.join(ML, PRE + "logo_results.json")))
    names = {"1": "text2img", "2": "inpainting", "3": "insight"}
    lines = ["\\begin{table}", "\\caption{Detection of the held-out generator as non-real (AUROC, mean over five seeds).}", "\\label{tab:logo-det}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.6cm}ccc}", "\\toprule", "Model & text2img & inpainting & insight \\\\", "\\midrule"]
    for k in ["clip_proj", "clip_last", "clip_multi", "full", "forensic_gbm"]:
        row = []
        for g in "123":
            v = [d[k][g][s]["det_auroc_unseen_vs_real"] for s in d[k][g]]
            row.append(f"{np.mean(v):.3f}")
        lines.append(f"{NAMES[k].replace(' (proposed)', '')} & " + " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_logo_det.tex", "\n".join(lines) + "\n")

    SC = [("msp_uncal", "MSP, uncalibrated"), ("msp", "MSP, calibrated"), ("energy", "Energy"), ("maha", "Mahalanobis")]
    lines = ["\\begin{table*}", "\\caption{Rejection of the held-out generator by the proposed model, mean over five seeds.}", "\\label{tab:logo-rej}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{llcccc}", "\\toprule", "Held-out & Score & Rejection AUROC & Known accepted & Unknown accepted & Accepted and misattributed \\\\", "\\midrule"]
    k = PROPOSED
    for g in "123":
        first = True
        for sk, sl in SC:
            f = lambda key: np.mean([d[k][g][s][sk][key] for s in d[k][g]])
            lines.append(f"{names[g] if first else ''} & {sl} & {f('auroc_unknown_rejection'):.3f} & {f('known_accept_rate'):.3f} & {f('unknown_accept_rate'):.3f} & {f('accepted_misattr_rate'):.3f} \\\\")
            first = False
        lines.append("\\midrule" if g != "3" else "")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    write("tab_logo_rej.tex", "\n".join(lines) + "\n")


def tab_robust():
    d = json.load(open(os.path.join(ML, "robustness.json")))
    res = d["results"]
    labels = {"clean": "None", "jpeg90": "JPEG 90", "jpeg70": "JPEG 70", "jpeg50": "JPEG 50", "downup128": "Down-up 128", "blur1": "Blur $\\sigma{=}1$", "noise4": "Noise $\\sigma{=}4$"}
    models = [("clip_proj", "\\shortstack{CLIP\\\\proj.}"), ("clip_multi", "\\shortstack{CLIP\\\\6 to 12}"), ("full", "\\shortstack{+ foren-\\\\sic}"), ("forensic_gbm", "\\shortstack{Foren-\\\\sic}"), ("resnet18", "\\shortstack{ResNet\\\\18}")]
    lines = ["\\begin{table}", f"\\caption{{Macro-F1 under test-time perturbations ({d['n_identities']} development test identities).}}", "\\label{tab:robust}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{l" + "c" * len(models) + "}", "\\toprule", "Perturbation & " + " & ".join(m[1] for m in models) + " \\\\", "\\midrule"]
    for k in res:
        lines.append(labels[k] + " & " + " & ".join(f"{res[k][m]['macro_f1']:.3f}" for m, _ in models) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_robust.tex", "\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    what = sys.argv[1:] or ["id", "stats", "logo", "robust"]
    for w in what:
        {"id": tab_id, "stats": tab_stats, "logo": tab_logo, "robust": tab_robust}[w]()
