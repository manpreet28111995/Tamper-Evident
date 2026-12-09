"""Stage A: model selection on validation identities only.

The rule below was fixed before any image of the confirmation identities was evaluated.
Candidates are fitted on the training identities of each of five splits and scored on the
validation identities of the same split. Test identities are not read.

Rule: take the candidate with the highest mean validation macro-F1 over seeds 0 to 4.
Every candidate whose paired difference to the leader has a mean smaller than one
standard error (over the five seeds) is treated as tied with it; among tied candidates
the one with the fewest input dimensions is selected.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fdet.data import feature_set, load_features, mask_for, split_identities
from fdet.heads import Scaler, SoftmaxHead, fit_temperature, macro_f1, nll, softmax

CFG = json.load(open(os.path.join(ROOT, "configs", "dff.json")))
OUT = os.path.join(ROOT, "results", "ml")
SEEDS = [0, 1, 2, 3, 4]
CANDIDATES = ["clip_proj", "clip_last", "clip_multi", "full", "forensic_gbm"]


def main():
    assert "confirm" not in CFG["feature_dir"], "selection must read the development features only"
    d = load_features(CFG["feature_dir"])
    y, ids = d["labels"], d["ids"]
    n_ident = int(ids.max()) + 1
    l2 = json.load(open(os.path.join(OUT, "id_results.json")))["l2"]
    val = {c: [] for c in CANDIDATES}
    dims = {}
    for seed in SEEDS:
        tri, vai, _ = split_identities(n_ident, seed)
        tr, va = mask_for(ids, tri), mask_for(ids, vai)
        for c in CANDIDATES:
            if c == "forensic_gbm":
                x = feature_set(d, "forensic")
                gb = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(x[tr], y[tr])
                pred = gb.predict(x[va])
            else:
                x = feature_set(d, c)
                sc = Scaler().fit(x[tr])
                xs = sc(x)
                h = SoftmaxHead(l2=l2[c]).fit(xs[tr], y[tr], 4)
                pred = h.logits(xs[va]).argmax(1)
            dims[c] = int(x.shape[1])
            val[c].append(float(macro_f1(y[va], pred)))
            print(f"seed={seed} {c:13s} val macro-F1={val[c][-1]:.4f}", flush=True)
    mean = {c: float(np.mean(v)) for c, v in val.items()}
    leader = max(mean, key=mean.get)
    paired = {}
    tied = []
    for c in CANDIDATES:
        diff = np.array(val[leader]) - np.array(val[c])
        se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if c != leader else 0.0
        paired[c] = dict(mean_diff_to_leader=float(diff.mean()), se=se)
        if c == leader or diff.mean() < se:
            tied.append(c)
    selected = min(tied, key=lambda c: dims[c])
    # single-layer validation sweep (seed 0), descriptive only
    tri, vai, _ = split_identities(n_ident, 0)
    tr, va = mask_for(ids, tri), mask_for(ids, vai)
    layers = {}
    for layer in range(12):
        x = d["cls"][:, layer].astype(np.float32)
        sc = Scaler().fit(x[tr])
        xs = sc(x)
        h = SoftmaxHead(l2=1e-3).fit(xs[tr], y[tr], 4)
        z = h.logits(xs[va])
        T = fit_temperature(z.astype(np.float32), y[va])
        layers[str(layer + 1)] = dict(macro_f1=float(macro_f1(y[va], z.argmax(1))), nll=float(nll(z / T, y[va])))
    rec = dict(rule=__doc__.strip(), created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
               feature_dir=CFG["feature_dir"], seeds=SEEDS, candidates=CANDIDATES, input_dims=dims,
               val_macro_f1_by_seed=val, val_macro_f1_mean=mean, leader=leader, paired_to_leader=paired,
               tied_with_leader=tied, selected=selected, layer_sweep_val_seed0=layers)
    json.dump(rec, open(os.path.join(OUT, "selection_validation.json"), "w"), indent=1)
    print("leader", leader, "tied", tied, "selected", selected)


if __name__ == "__main__":
    main()
