"""ResNet-18 baseline evaluated on the confirmation identities with the saved seed-0 checkpoint."""
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import ResNetForImageClassification

RESNET_DIR = __import__("os").environ.get("DFF_RESNET_DIR", "models/resnet18")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments_ml.cnn_baseline import crops, logits_for
from experiments_ml.run_ml import id_metrics
from fdet.blobs import load_blobs
from fdet.data import split_identities
from fdet.heads import fit_temperature, softmax

DEV = json.load(open(os.path.join(ROOT, "configs", "dff.json")))
CON = json.load(open(os.path.join(ROOT, "configs", "dff_confirm.json")))
OUT = os.path.join(ROOT, "results", "ml")
N_VAL = 500


def main():
    torch.set_num_threads(2)
    t0 = time.time()
    model = ResNetForImageClassification.from_pretrained(RESNET_DIR, num_labels=4, ignore_mismatched_sizes=True)
    model.load_state_dict(torch.load(os.path.join(OUT, "preds", "resnet18_seed0.pt")))
    dev_names = json.load(open(os.path.join(DEV["feature_dir"], "identities.json")))
    _, vai, _ = split_identities(len(dev_names), 0)
    va_names = [dev_names[i] for i in vai[:N_VAL]]
    xva = crops(load_blobs(DEV["data_root"], DEV["classes"], va_names), va_names)
    yva = np.tile(np.arange(4), len(va_names))
    T = fit_temperature(logits_for(model, xva).astype(np.float32), yva)
    con_names = json.load(open(os.path.join(CON["feature_dir"], "identities.json")))
    blobs = load_blobs(CON["data_root"], CON["classes"], con_names)
    zs = []
    for b in range(0, len(con_names), 500):
        names = con_names[b:b + 500]
        zs.append(logits_for(model, crops(blobs, names)))
        print(f"{b + len(names)}/{len(con_names)} identities, {time.time() - t0:.0f}s", flush=True)
    z = np.concatenate(zs)
    y = np.tile(np.arange(4), len(con_names))
    ids = np.repeat(np.arange(len(con_names)), 4)
    p_c, p_u = softmax(z / T), softmax(z)
    np.savez_compressed(os.path.join(OUT, "preds", "confirm_id_resnet18_seed0.npz"), p=p_c, p_uncal=p_u, y=y, ids=ids)
    res = dict(T=T, uncal=id_metrics(p_u, y), cal=id_metrics(p_c, y), seconds=time.time() - t0)
    json.dump(res, open(os.path.join(OUT, "confirm_cnn_results.json"), "w"), indent=1)
    print(json.dumps(res["cal"], indent=1))


if __name__ == "__main__":
    main()
