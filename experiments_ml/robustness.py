import io
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, ResNetForImageClassification

RESNET_DIR = __import__("os").environ.get("DFF_RESNET_DIR", "models/resnet18")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fdet.blobs import load_blobs
from fdet.data import CLIP_LAYERS_MULTI, load_features, mask_for, split_identities
from fdet.forensic import forensic_features
from fdet.heads import softmax
from fdet.normalise import normalise
from experiments_ml.run_ml import id_metrics

CFG = json.load(open(os.path.join(ROOT, "configs", "dff.json")))
OUT = os.path.join(ROOT, "results", "ml")
N_IDENT = int(sys.argv[1]) if len(sys.argv) > 1 else 400
CMEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CSTD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
RMEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RSTD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODELS = ["clip_proj", "clip_multi", "full", "forensic_gbm"]


def perturb(arr, kind, rng):
    if kind == "clean":
        return arr
    if kind.startswith("jpeg"):
        q = int(kind[4:])
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, "JPEG", quality=q)
        return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    if kind == "downup128":
        im = Image.fromarray(arr).resize((128, 128), Image.BICUBIC).resize((256, 256), Image.BICUBIC)
        return np.asarray(im)
    if kind == "blur1":
        return cv2.GaussianBlur(arr, (0, 0), 1.0)
    if kind == "noise4":
        n = rng.normal(0, 4.0, arr.shape)
        return np.clip(np.rint(arr.astype(np.float64) + n), 0, 255).astype(np.uint8)
    raise KeyError(kind)


KINDS = ["clean", "jpeg90", "jpeg70", "jpeg50", "downup128", "blur1", "noise4"]


def main():
    torch.set_num_threads(2)
    d = load_features(CFG["feature_dir"])
    y_all, ids_all = d["labels"], d["ids"]
    n = int(ids_all.max()) + 1
    names = d["identities"]
    tri, vai, tei = split_identities(n, 0)
    chosen = np.sort(np.random.RandomState(3).choice(np.sort(tei), N_IDENT, replace=False))
    blobs = load_blobs(CFG["data_root"], CFG["classes"], [names[i] for i in chosen])
    base = {}
    for i in chosen:
        for c, cls in enumerate(CFG["classes"]):
            base[(int(i), c)], _ = normalise(blobs[cls][names[i]], CFG["resize"], CFG["jpeg_quality"])
    del blobs
    clip = CLIPModel.from_pretrained(CFG["clip_dir"]).eval()
    cnn = ResNetForImageClassification.from_pretrained(RESNET_DIR, num_labels=4, ignore_mismatched_sizes=True)
    cnn.load_state_dict(torch.load(os.path.join(OUT, "preds", "resnet18_seed0.pt")))
    cnn.eval()
    heads = {m: pickle.load(open(os.path.join(OUT, "preds", f"head_{m}_seed0.pkl"), "rb")) for m in MODELS}
    res = {}
    prev = os.path.join(OUT, "robustness.json")
    if os.path.exists(prev):
        res = json.load(open(prev))["results"]
    keys = [(int(i), c) for i in chosen for c in range(4)]
    y = np.array([c for _, c in keys])
    for kind in KINDS:
        if kind in res:
            continue
        t0 = time.time()
        rng = np.random.RandomState(100)
        arrs = [perturb(base[k], kind, rng) for k in keys]
        forn = np.stack([forensic_features(a) for a in arrs])
        crops = np.stack([a[16:240, 16:240] for a in arrs])
        del arrs
        tens = lambda c, mu, sd: torch.from_numpy((c.astype(np.float32) / 255 - mu) / sd).permute(0, 3, 1, 2).contiguous()
        cls, emb, rl = [], [], []
        with torch.inference_mode():
            for b in range(0, len(crops), 32):
                xc, xr = tens(crops[b:b + 32], CMEAN, CSTD), tens(crops[b:b + 32], RMEAN, RSTD)
                o = clip.vision_model(pixel_values=xc, output_hidden_states=True)
                cls.append(torch.stack([h[:, 0, :] for h in o.hidden_states[1:]], 1).half().numpy())
                emb.append(clip.visual_projection(o.pooler_output).numpy())
                rl.append(cnn(pixel_values=xr).logits.numpy())
        cls, emb, rl = np.concatenate(cls), np.concatenate(emb), np.concatenate(rl)
        feats = {"clip_proj": emb, "clip_multi": np.concatenate([cls[:, i].astype(np.float32) for i in CLIP_LAYERS_MULTI], 1)}
        feats["full"] = np.concatenate([feats["clip_multi"], forn], 1)
        feats["forensic_gbm"] = forn
        out = {}
        for m in MODELS:
            h = heads[m]
            if m == "forensic_gbm":
                z = np.log(np.clip(h["model"].predict_proba(feats[m]), 1e-9, 1))
            else:
                z = h["scaler"](feats[m]) @ h["w"] + h["b"]
            p = softmax(z / h["T"])
            out[m] = dict(**id_metrics(p, y), mean_msp=float(p.max(1).mean()))
        T = json.load(open(os.path.join(OUT, "cnn_results.json")))["T"]
        p = softmax(rl / T)
        out["resnet18"] = dict(**id_metrics(p, y), mean_msp=float(p.max(1).mean()))
        res[kind] = out
        print(kind, {m: round(out[m]["macro_f1"], 3) for m in out}, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(dict(n_identities=int(N_IDENT), n_images=len(y), results=res), open(os.path.join(OUT, "robustness.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
