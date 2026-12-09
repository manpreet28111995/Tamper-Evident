import glob
import json
import os

import numpy as np

CLIP_LAYERS_MULTI = (5, 7, 9, 11)


def load_features(feature_dir):
    files = sorted(glob.glob(os.path.join(feature_dir, "chunk_*.npz")))
    parts = [np.load(f) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("ids", "labels", "meta", "forensic", "stats", "cls", "emb")}
    d["identities"] = json.load(open(os.path.join(feature_dir, "identities.json")))
    return d


def feature_set(d, name):
    if name == "clip_proj":
        return d["emb"].astype(np.float32)
    if name == "clip_last":
        return d["cls"][:, 11].astype(np.float32)
    if name == "clip_multi":
        return np.concatenate([d["cls"][:, i] for i in CLIP_LAYERS_MULTI], 1).astype(np.float32)
    if name == "forensic":
        return d["forensic"].astype(np.float32)
    if name == "full":
        return np.concatenate([feature_set(d, "clip_multi"), d["forensic"].astype(np.float32)], 1)
    if name == "stats":
        return d["stats"].astype(np.float32)
    if name == "meta":
        return d["meta"].astype(np.float32)
    raise KeyError(name)


def split_identities(n_ident, seed, frac=(0.6, 0.2, 0.2)):
    perm = np.random.RandomState(seed).permutation(n_ident)
    a = int(frac[0] * n_ident)
    b = int((frac[0] + frac[1]) * n_ident)
    return perm[:a], perm[a:b], perm[b:]


def mask_for(ids, ident_subset):
    return np.isin(ids, ident_subset)
