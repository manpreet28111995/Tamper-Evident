import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fdet.data import load_features

CFG = json.load(open(os.path.join(ROOT, "configs", "dff.json")))
OUT = os.path.join(ROOT, "results", "ml")
META_COLS = ["width", "height", "mode", "file_bytes", "qtable_hash", "n_tables"]
STAT_COLS = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "norm_jpeg_bytes"]


def cv_auc(x, yb, groups, seed=0):
    oof = np.zeros(len(yb))
    for tr, te in GroupKFold(5).split(x, yb, groups):
        m = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(x[tr], yb[tr])
        oof[te] = m.predict_proba(x[te])[:, 1]
    return float(roc_auc_score(yb, oof))


def main():
    d = load_features(CFG["feature_dir"])
    y, ids = d["labels"], d["ids"]
    yb = (y > 0).astype(int)
    meta, stats = d["meta"].astype(np.float64), d["stats"].astype(np.float64)
    res = {"n_images": int(len(y)), "n_identities": int(ids.max()) + 1, "raw_files": {}, "normalised": {}, "fake_vs_fake_normalised_stats": None}
    for j, c in enumerate(META_COLS):
        res["raw_files"][c] = cv_auc(meta[:, [j]], yb, ids)
    res["raw_files"]["all_header_fields"] = cv_auc(meta, yb, ids)
    for j, c in enumerate(STAT_COLS):
        res["normalised"][c] = cv_auc(stats[:, [j]], yb, ids)
    res["normalised"]["all_control_stats"] = cv_auc(stats, yb, ids)
    sel = y > 0
    ok = []
    for a, b in ((1, 2), (1, 3), (2, 3)):
        m = (y == a) | (y == b)
        ok.append(cv_auc(stats[m], (y[m] == b).astype(int), ids[m]))
    res["fake_vs_fake_normalised_stats"] = dict(zip(["text2img_vs_inpainting", "text2img_vs_insight", "inpainting_vs_insight"], ok))
    json.dump(res, open(os.path.join(OUT, "shortcut_audit_10k.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
