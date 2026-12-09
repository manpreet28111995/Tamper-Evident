import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fdet.heads import ece

OUT = os.path.join(ROOT, "results", "ml")
B = 1000
PROPOSED = sys.argv[1] if len(sys.argv) > 1 else "full"
PREFIX = sys.argv[2] if len(sys.argv) > 2 else ""
ID_BASELINES = ["clip_proj", "clip_last", "clip_multi", "full", "forensic_gbm", "resnet18"]
RNG = np.random.RandomState(2026)


def macro_f1(y, pred, k=4):
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    p = tp / np.maximum(cm.sum(0), 1)
    r = tp / np.maximum(cm.sum(1), 1)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    return f.mean()


def auroc(pos, s):
    r = rankdata(s)
    n1 = pos.sum()
    n0 = len(pos) - n1
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def groups(ids):
    u, inv = np.unique(ids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return order.reshape(len(u), -1)


def boot_idx(g, nb):
    for _ in range(nb):
        pick = RNG.randint(0, len(g), len(g))
        yield g[pick].ravel()


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def summarise(diffs, point):
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return dict(diff=float(point), ci_lo=float(lo), ci_hi=float(hi), p_raw=float(max(p, 1.0 / (len(diffs) + 1))))


def id_stats():
    P = {m: np.load(os.path.join(OUT, "preds", f"{PREFIX}id_{m}_seed0.npz")) for m in set(ID_BASELINES + [PROPOSED])}
    y, ids = P[PROPOSED]["y"], P[PROPOSED]["ids"]
    for m, v in P.items():
        assert (v["y"] == y).all() and (v["ids"] == ids).all(), m
    g = groups(ids)
    metrics = {
        "macro_f1": lambda yy, p: macro_f1(yy, p.argmax(1)),
        "auroc_bin": lambda yy, p: auroc(yy > 0, 1 - p[:, 0]),
        "ece": lambda yy, p: ece(p, yy),
    }
    res = {"proposed": PROPOSED, "B": B, "n_test_images": int(len(y)), "n_test_identities": int(len(g)), "ci": {}, "paired": {}}
    boots = list(boot_idx(g, B))
    for name, fn in metrics.items():
        cur = {m: np.array([fn(y[ix], P[m]["p"][ix]) for ix in boots]) for m in P}
        pt = {m: fn(y, P[m]["p"]) for m in P}
        res["ci"][name] = {m: dict(point=float(pt[m]), lo=float(np.percentile(cur[m], 2.5)), hi=float(np.percentile(cur[m], 97.5))) for m in P}
        rows = []
        for b in ID_BASELINES:
            if b == PROPOSED:
                continue
            rows.append((b, summarise(cur[PROPOSED] - cur[b], pt[PROPOSED] - pt[b])))
        adj = holm(np.array([r[1]["p_raw"] for r in rows]))
        res["paired"][name] = {b: dict(s, p_holm=float(a)) for (b, s), a in zip(rows, adj)}
        # calibration effect for the proposed model
        if name in ("ece",):
            pu = P[PROPOSED]["p_uncal"]
            du = np.array([fn(y[ix], pu[ix]) for ix in boots])
            res["ci"]["ece_uncal_" + PROPOSED] = dict(point=float(fn(y, pu)), lo=float(np.percentile(du, 2.5)), hi=float(np.percentile(du, 97.5)))
            res["calibration_effect"] = summarise(cur[PROPOSED] - du, pt[PROPOSED] - fn(y, pu))
    return res


def logo_stats(key):
    res = {}
    for g_ in (1, 2, 3):
        f = os.path.join(OUT, "preds", f"{PREFIX}logo_{key}_g{g_}_seed0.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        y, ids = z["y"], z["ids"]
        unk = y == g_
        g = groups(ids)
        boots = list(boot_idx(g, B))
        sc = {k[2:]: z[k] for k in z.files if k.startswith("s_")}
        pt = {k: auroc(unk, -v) for k, v in sc.items()}
        cur = {k: np.array([auroc(unk[ix], -v[ix]) for ix in boots]) for k, v in sc.items()}
        rows = []
        for a, b in (("msp", "msp_uncal"), ("msp", "energy"), ("msp", "maha"), ("maha", "energy")):
            rows.append((f"{a}-{b}", summarise(cur[a] - cur[b], pt[a] - pt[b])))
        adj = holm(np.array([r[1]["p_raw"] for r in rows]))
        res[str(g_)] = dict(auroc={k: dict(point=float(pt[k]), lo=float(np.percentile(cur[k], 2.5)), hi=float(np.percentile(cur[k], 97.5))) for k in sc},
                            paired={n: dict(s, p_holm=float(a)) for (n, s), a in zip(rows, adj)})
    return res


if __name__ == "__main__":
    out = {"id": id_stats(), "logo": {k: logo_stats(k) for k in ("full", "clip_multi", "clip_proj")}}
    json.dump(out, open(os.path.join(OUT, "stats_%s%s.json" % (PROPOSED, "_" + PREFIX.strip("_") if PREFIX else "")), "w"), indent=1)
    print(json.dumps(out["id"]["paired"], indent=1)[:3000])
