"""Stage B: evaluation of the frozen design on the confirmation identities.

Heads are trained on the development training identities of each seed, temperature is fitted on
the development validation identities, and every metric is computed on the confirmation
identities, which were not used for any choice (see select_model.py).
"""
import json
import os
import pickle
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments_ml import run_ml
from experiments_ml.run_ml import id_metrics, logo_one
from fdet.data import feature_set, load_features, mask_for, split_identities
from fdet.heads import Scaler, SoftmaxHead, fit_temperature, softmax

DEV = json.load(open(os.path.join(ROOT, "configs", "dff.json")))
CON = json.load(open(os.path.join(ROOT, "configs", "dff_confirm.json")))
OUT = os.path.join(ROOT, "results", "ml")
SEEDS = [0, 1, 2, 3, 4]
FSETS = ["clip_proj", "clip_last", "clip_multi", "full", "forensic_gbm", "meta_gbm", "stats_gbm"]
LOGO_SETS = [("clip_proj", False), ("clip_last", False), ("clip_multi", False), ("forensic", True), ("full", False)]
LOG = open(os.path.join(ROOT, "logs", "confirm.log"), "a")


def log(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    LOG.write(m + "\n")
    LOG.flush()


def run_id(dev, con, l2):
    y, ids = dev["labels"], dev["ids"]
    n_dev = int(ids.max()) + 1
    yc, idc = con["labels"], con["ids"]
    res = {}
    for seed in SEEDS:
        tri, vai, _ = split_identities(n_dev, seed)
        tr, va = mask_for(ids, tri), mask_for(ids, vai)
        for fs in FSETS:
            t0 = time.time()
            if fs.endswith("_gbm"):
                base = fs[:-4]
                x, xc = feature_set(dev, base), feature_set(con, base)
                gb = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(x[tr], y[tr])
                zva = np.log(np.clip(gb.predict_proba(x[va]), 1e-9, 1))
                zte = np.log(np.clip(gb.predict_proba(xc), 1e-9, 1))
            else:
                x, xc = feature_set(dev, fs), feature_set(con, fs)
                sc = Scaler().fit(x[tr])
                head = SoftmaxHead(l2=l2[fs]).fit(sc(x)[tr], y[tr], 4)
                zva, zte = head.logits(sc(x)[va]), head.logits(sc(xc))
            T = fit_temperature(zva.astype(np.float32), y[va])
            p_u, p_c = softmax(zte), softmax(zte / T)
            r = dict(T=T, uncal=id_metrics(p_u, yc), cal=id_metrics(p_c, yc), seconds=time.time() - t0)
            res.setdefault(fs, {})[str(seed)] = r
            if seed == 0:
                np.savez_compressed(os.path.join(OUT, "preds", f"confirm_id_{fs}_seed0.npz"), p=p_c, p_uncal=p_u, y=yc, ids=idc)
            log(f"CONFIRM ID seed={seed} {fs:13s} macroF1={r['cal']['macro_f1']:.4f} AUROC={r['cal']['auroc_bin']:.4f} ECE={r['cal']['ece']:.4f}")
        json.dump(res, open(os.path.join(OUT, "confirm_id_results.json"), "w"), indent=1)
    return res


def run_logo(dev, con, l2):
    run_ml.L2.update(l2)
    keys = ("cls", "emb", "forensic", "stats", "meta")
    n_dev_img = len(dev["labels"])
    n_dev = int(dev["ids"].max()) + 1
    both = {k: np.concatenate([dev[k], con[k]]) for k in keys}
    y = np.concatenate([dev["labels"], con["labels"]])
    ids = np.concatenate([dev["ids"], con["ids"] + n_dev])
    te = np.zeros(len(y), bool)
    te[n_dev_img:] = True
    res = {}
    for seed in SEEDS:
        for g in (1, 2, 3):
            for fs, gbm in LOGO_SETS:
                t0 = time.time()
                r, preds = logo_one(both, y, ids, n_dev, seed, g, fs, gbm, te_override=te)
                r["seconds"] = time.time() - t0
                key = fs + ("_gbm" if gbm else "")
                res.setdefault(key, {}).setdefault(str(g), {})[str(seed)] = r
                if seed == 0:
                    np.savez_compressed(os.path.join(OUT, "preds", f"confirm_logo_{key}_g{g}_seed0.npz"), p=preds["p"], y=preds["y"],
                                        ids=preds["ids"], **{f"s_{k}": v for k, v in preds["scores"].items()})
                log(f"CONFIRM LOGO seed={seed} g={g} {key:14s} detAUROC={r['det_auroc_unseen_vs_real']:.3f} rejAUROC(msp)={r['msp']['auroc_unknown_rejection']:.3f}")
        json.dump(res, open(os.path.join(OUT, "confirm_logo_results.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    sel = json.load(open(os.path.join(OUT, "selection_validation.json")))
    log("selection record:", sel["selected"], "created", sel["created_utc"])
    what = sys.argv[1:] or ["id", "logo"]
    dev, con = load_features(DEV["feature_dir"]), load_features(CON["feature_dir"])
    l2 = json.load(open(os.path.join(OUT, "id_results.json")))["l2"]
    log("dev", len(dev["labels"]), "images; confirmation", len(con["labels"]), "images", np.bincount(con["labels"]).tolist())
    if "id" in what:
        run_id(dev, con, l2)
    if "logo" in what:
        run_logo(dev, con, l2)
