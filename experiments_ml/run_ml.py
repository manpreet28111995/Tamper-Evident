import json
import os
import pickle
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fdet.data import feature_set, load_features, mask_for, split_identities
from fdet.heads import (Mahalanobis, Scaler, SoftmaxHead, brier, ece, energy_score, fit_temperature, macro_f1, nll,
                        softmax, tpr_at_fpr)

CFG = json.load(open(os.path.join(ROOT, "configs", "dff.json")))
OUT = os.path.join(ROOT, "results", "ml")
os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
FSETS = ["clip_proj", "clip_last", "clip_multi", "forensic", "full"]
L2 = {}
LOG = open(os.path.join(ROOT, "logs", "run_ml.log"), "a")


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


def id_metrics(p, y, uncal_nll=None):
    pred = p.argmax(1)
    s = 1 - p[:, 0]
    return dict(acc=float(accuracy_score(y, pred)), macro_f1=macro_f1(y, pred), auroc_bin=float(roc_auc_score(y > 0, s)),
                tpr_at_1fpr=tpr_at_fpr(y > 0, s, 0.01), ece=ece(p, y), brier=brier(p, y),
                nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()))


def make_head(fs, tr, k, l2):
    if fs == "forensic_gbm":
        return None
    return SoftmaxHead(l2=l2).fit(tr, None, k)


def fit_lr(x, y, k, l2):
    return SoftmaxHead(l2=l2).fit(x, y, k)


def choose_l2(xtr, ytr, xva, yva, k, grid=(1e-4, 1e-3, 1e-2)):
    best = None
    for l2 in grid:
        h = fit_lr(xtr, ytr, k, l2)
        v = nll(h.logits(xva), yva)
        log(f"    l2={l2:g} val_nll={v:.4f}")
        if best is None or v < best[0]:
            best = (v, l2)
    return best[1]


def run_id(d, y, ids, n_ident):
    res = {}
    for seed in SEEDS:
        tri, vai, tei = split_identities(n_ident, seed)
        tr, va, te = (mask_for(ids, s) for s in (tri, vai, tei))
        for fs in FSETS + ["forensic_gbm", "meta_gbm", "stats_gbm"]:
            t0 = time.time()
            base = fs.replace("_gbm", "")
            x = feature_set(d, base if fs.endswith("_gbm") else fs)
            if fs.endswith("_gbm"):
                gb = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(x[tr], y[tr])
                zva, zte = np.log(np.clip(gb.predict_proba(x[va]), 1e-9, 1)), np.log(np.clip(gb.predict_proba(x[te]), 1e-9, 1))
                scaler = None
            else:
                scaler = Scaler().fit(x[tr])
                xs = scaler(x)
                if fs not in L2:
                    if seed == 0:
                        L2[fs] = choose_l2(xs[tr], y[tr], xs[va], y[va], 4)
                    else:
                        L2[fs] = 1e-3
                head = fit_lr(xs[tr], y[tr], 4, L2[fs])
                zva, zte = head.logits(xs[va]), head.logits(xs[te])
            T = fit_temperature(zva.astype(np.float32), y[va])
            p_uncal, p_cal = softmax(zte), softmax(zte / T)
            r = dict(T=T, uncal=id_metrics(p_uncal, y[te]), cal=id_metrics(p_cal, y[te]), seconds=time.time() - t0)
            res.setdefault(fs, {})[str(seed)] = r
            if seed == 0:
                np.savez_compressed(os.path.join(OUT, "preds", f"id_{fs}_seed0.npz"), p=p_cal, p_uncal=p_uncal, y=y[te], ids=ids[te])
                if not fs.endswith("_gbm"):
                    pickle.dump(dict(scaler=scaler, w=head.w, b=head.b, T=T, l2=L2[fs], fs=fs), open(os.path.join(OUT, "preds", f"head_{fs}_seed0.pkl"), "wb"))
                else:
                    pickle.dump(dict(model=gb, T=T, fs=fs), open(os.path.join(OUT, "preds", f"head_{fs}_seed0.pkl"), "wb"))
            log(f"ID seed={seed} {fs:13s} cal macroF1={r['cal']['macro_f1']:.4f} AUROC={r['cal']['auroc_bin']:.4f} ECE={r['cal']['ece']:.4f} ({r['seconds']:.0f}s)")
        json.dump(dict(res=res, l2=L2), open(os.path.join(OUT, "id_results.json"), "w"), indent=1)
    return res


def logo_one(d, y, ids, n_ident, seed, g, fs, gbm=False, te_override=None):
    tri, vai, tei = split_identities(n_ident, seed)
    tr, va, te = (mask_for(ids, s) for s in (tri, vai, tei))
    if te_override is not None:
        te = te_override
    known = [c for c in range(4) if c != g]
    remap = np.full(4, -1)
    for i, c in enumerate(known):
        remap[c] = i
    kt, kv = tr & (y != g), va & (y != g)
    x = feature_set(d, fs)
    scaler = Scaler().fit(x[kt])
    xs = scaler(x)
    ytr, yva = remap[y[kt]], remap[y[kv]]
    if gbm:
        gb = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(xs[kt], ytr)
        lg = lambda m: np.log(np.clip(gb.predict_proba(xs[m]), 1e-9, 1))
    else:
        head = fit_lr(xs[kt], ytr, 3, L2.get(fs, 1e-3))
        lg = lambda m: head.logits(xs[m])
    zva, zte = lg(kv), lg(te)
    T = fit_temperature(zva.astype(np.float32), yva)
    pva, pte = softmax(zva / T), softmax(zte / T)
    pva_u, pte_u = softmax(zva), softmax(zte)
    mah = Mahalanobis(min(128, xs.shape[1] - 1)).fit(xs[kt], ytr, 3)
    sc_va = {"msp_uncal": pva_u.max(1), "msp": pva.max(1), "energy": energy_score(zva / T), "maha": mah.score(xs[kv])}
    sc_te = {"msp_uncal": pte_u.max(1), "msp": pte.max(1), "energy": energy_score(zte / T), "maha": mah.score(xs[te])}
    yt = y[te]
    unk = yt == g
    out = {"T": T}
    pred = pte.argmax(1)
    s_real = 1 - pte[:, 0]
    sel = (yt == 0) | unk
    out["det_auroc_unseen_vs_real"] = float(roc_auc_score(unk[sel], s_real[sel]))
    s_val_real = 1 - pva[yva == 0, 0]
    for fpr in (0.05, 0.01):
        thr = np.quantile(s_val_real, 1 - fpr)
        out[f"det_tpr_unseen_at_{int(fpr * 100)}pct_fpr"] = float((s_real[unk] > thr).mean())
        out[f"det_real_fpr_test_at_{int(fpr * 100)}pct"] = float((s_real[yt == 0] > thr).mean())
    out["pred_as_real_rate"] = float((pred[unk] == 0).mean())
    out["closed_confident_misattr_rate"] = float(((pred[unk] != 0) & (pte[unk].max(1) >= 0.9)).mean())
    out["closed_misattr_rate"] = float((pred[unk] != 0).mean())
    kn = ~unk
    out["known_macro_f1"] = macro_f1(remap[yt[kn]], pred[kn])
    for name in sc_va:
        thr = float(np.quantile(sc_va[name], 0.05))
        s = sc_te[name]
        r = {}
        r["auroc_unknown_rejection"] = float(roc_auc_score(unk, -s))
        r["unknown_accept_rate"] = float((s[unk] >= thr).mean())
        r["known_accept_rate"] = float((s[kn] >= thr).mean())
        r["accepted_misattr_rate"] = float(((pred[unk] != 0) & (s[unk] >= thr)).mean())
        acc_k = kn & (s >= thr)
        r["known_macro_f1_accepted"] = macro_f1(remap[yt[acc_k]], pred[acc_k]) if acc_k.sum() > 10 else None
        out[name] = r
    return out, dict(p=pte, y=yt, scores={k: v for k, v in sc_te.items()}, ids=ids[te])


def run_logo(d, y, ids, n_ident):
    res = {}
    for seed in SEEDS:
        for g in (1, 2, 3):
            for fs, gbm in [("clip_proj", False), ("clip_last", False), ("clip_multi", False), ("forensic", True), ("full", False)]:
                t0 = time.time()
                r, preds = logo_one(d, y, ids, n_ident, seed, g, fs, gbm)
                r["seconds"] = time.time() - t0
                key = fs + ("_gbm" if gbm else "")
                res.setdefault(key, {}).setdefault(str(g), {})[str(seed)] = r
                if seed == 0:
                    np.savez_compressed(os.path.join(OUT, "preds", f"logo_{key}_g{g}_seed0.npz"), p=preds["p"], y=preds["y"], ids=preds["ids"], **{f"s_{k}": v for k, v in preds["scores"].items()})
                log(f"LOGO seed={seed} g={g} {key:14s} detAUROC={r['det_auroc_unseen_vs_real']:.3f} rejAUROC(msp/maha/energy)={r['msp']['auroc_unknown_rejection']:.3f}/{r['maha']['auroc_unknown_rejection']:.3f}/{r['energy']['auroc_unknown_rejection']:.3f} ({r['seconds']:.0f}s)")
        json.dump(res, open(os.path.join(OUT, "logo_results.json"), "w"), indent=1)
    return res


def run_layers(d, y, ids, n_ident):
    res = {}
    tri, vai, tei = split_identities(n_ident, 0)
    tr, va, te = (mask_for(ids, s) for s in (tri, vai, tei))
    for layer in range(12):
        x = d["cls"][:, layer].astype(np.float32)
        sc = Scaler().fit(x[tr])
        xs = sc(x)
        h = fit_lr(xs[tr], y[tr], 4, 1e-3)
        T = fit_temperature(h.logits(xs[va]).astype(np.float32), y[va])
        res[str(layer + 1)] = id_metrics(softmax(h.logits(xs[te]) / T), y[te])
        log(f"layer {layer + 1}: macroF1={res[str(layer + 1)]['macro_f1']:.4f} AUROC={res[str(layer + 1)]['auroc_bin']:.4f}")
    json.dump(res, open(os.path.join(OUT, "layer_sweep.json"), "w"), indent=1)


if __name__ == "__main__":
    what = sys.argv[1:] or ["id", "logo", "layers"]
    d = load_features(CFG["feature_dir"])
    y, ids = d["labels"], d["ids"]
    n_ident = int(ids.max()) + 1
    log("loaded", len(y), "images,", n_ident, "identities; class counts", np.bincount(y).tolist())
    if "id" in what:
        run_id(d, y, ids, n_ident)
    if os.path.exists(os.path.join(OUT, "id_results.json")):
        L2.update(json.load(open(os.path.join(OUT, "id_results.json")))["l2"])
    if "logo" in what:
        run_logo(d, y, ids, n_ident)
    if "layers" in what:
        run_layers(d, y, ids, n_ident)
