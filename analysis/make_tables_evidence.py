import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.environ.get("TAB_DIR", os.path.join(ROOT, "tables"))
os.makedirs(OUT, exist_ok=True)


def write(name, text):
    open(os.path.join(OUT, name), "w").write(text)


def primitives():
    d = json.load(open(os.path.join(RES, "primitives.json")))["signers"]
    lines = ["\\begin{table}", "\\caption{Key and signature sizes (bytes) and median timings (ms).}", "\\label{tab:prim}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{lrrrrr}", "\\toprule", "Scheme & PK & SK & Sig. & Sign & Verify \\\\", "\\midrule"]
    for n in ["Ed25519", "ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]:
        r = d[n]
        lines.append(f"{n} & {r['pk_bytes']} & {r['sk_bytes']} & {r['sig_bytes']} & {r['sign_ms']['median']:.3f} & {r['verify_ms']['median']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_prim.tex", "\n".join(lines) + "\n")


def scaling():
    d = json.load(open(os.path.join(RES, "bundle_scaling.json")))["rows"]
    lines = ["\\begin{table}", "\\caption{Bundle cost by file size (median over repetitions, ML-DSA-65).}", "\\label{tab:scaling}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{rrrrr}", "\\toprule", "Size (MiB) & Chunks & Build (ms) & Verify (ms) & Chunk (ms) \\\\", "\\midrule"]
    for r in d:
        lines.append(f"{r['media_mib']:g} & {r['chunks']} & {r['build_sign_ms']['median']:.2f} & {r['verify_full_ms']['median']:.2f} & {r['verify_chunk_ms']['median']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_scaling.tex", "\n".join(lines) + "\n")


def tamper():
    t = json.load(open(os.path.join(RES, "tamper.json")))
    real = json.load(open(os.path.join(RES, "ml", "bundle_real.json")))["tamper"]
    a, b = t["suites"][0], t["suites"][1]
    syn = {x["attack"]: (x["accepted"], x["trials"]) for x in a["attacks"]}
    ed = {x["attack"]: (x["accepted"], x["trials"]) for x in b["attacks"]}
    names = list(syn.keys())
    for k in real:
        if k not in names:
            names.insert(names.index("Verification under wrong key"), k) if "Verification under wrong key" in names else names.append(k)
    f = lambda d, k: f"{d[k][0]}/{d[k][1]}" if k in d else "n/a"
    fr = lambda k: f"{real[k]['accepted']}/{real[k]['trials']}" if k in real else "n/a"
    lines = ["\\begin{table}", "\\caption{Modified bundles accepted by the verifier (accepted/trials).}", "\\label{tab:tamper}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{2.9cm}ccc}", "\\toprule", "Modification & \\shortstack{Synthetic\\\\ML-DSA-65} & \\shortstack{Synthetic\\\\Ed25519} & \\shortstack{DFF\\\\ML-DSA-65} \\\\", "\\midrule",
             f"Unmodified bundle & {a['benign']['accepted']}/{a['benign']['total']} & {b['benign']['accepted']}/{b['benign']['total']} & "
             f"{json.load(open(os.path.join(RES, 'ml', 'bundle_real.json')))['benign_accepted']}/{json.load(open(os.path.join(RES, 'ml', 'bundle_real.json')))['n_images']} \\\\", "\\midrule"]
    for n in names:
        lines.append(f"{n} & {f(syn, n)} & {f(ed, n)} & {fr(n)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_tamper.tex", "\n".join(lines) + "\n")


def inconsistent():
    t = json.load(open(os.path.join(RES, "tamper.json")))["inconsistent_producer"]
    r = json.load(open(os.path.join(RES, "ml", "bundle_real.json")))["inconsistent_abstain_signed"]
    lab = {"class_not_argmax": "Class is not the arg max", "abstain_wrong": "Abstention flag contradicts score and threshold", "score_not_msp": "Score differs from maximum probability",
           "detection_label_wrong": "Detection label contradicts class", "probs_not_normalised": "Probabilities do not sum to one"}
    lines = ["\\begin{table}", "\\caption{Validly signed but inconsistent bundles accepted (accepted/trials).}", "\\label{tab:inconsistent}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{4.3cm}cc}", "\\toprule", "Inconsistency & \\shortstack{Signature\\\\only} & \\shortstack{With\\\\check} \\\\", "\\midrule"]
    for k, v in t["kinds"].items():
        lines.append(f"{lab[k]} (synthetic) & {v['accepted_signature_and_root_only']}/{t['trials']} & {v['accepted_with_consistency_check']}/{t['trials']} \\\\")
    lines.append(f"Abstention flag flipped (DFF) & {r['accepted_signature_root_only']}/{r['trials']} & {r['accepted_with_check']}/{r['trials']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_inconsistent.tex", "\n".join(lines) + "\n")


def chain():
    d = json.load(open(os.path.join(RES, "chain_tamper.json")))
    lines = ["\\begin{table}", f"\\caption{{Modified custody chains accepted (length {d['length']}, accepted/trials).}}", "\\label{tab:chain}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{lc}", "\\toprule", "Modification & Accepted \\\\", "\\midrule", f"Unmodified chain & {d['benign_accepted']}/{d['trials']} \\\\"]
    for x in d["attacks"]:
        lines.append(f"{x['attack']} & {x['accepted']}/{x['trials']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_chain.tex", "\n".join(lines) + "\n")


if __name__ == "__main__":
    for f_ in (primitives, scaling, tamper, inconsistent, chain):
        f_()
