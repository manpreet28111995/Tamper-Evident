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
from fdet.blobs import load_blobs
from fdet.data import split_identities
from fdet.heads import fit_temperature, softmax
from fdet.normalise import normalise
from experiments_ml.run_ml import id_metrics

CFG = json.load(open(os.path.join(ROOT, "configs", "dff.json")))
OUT = os.path.join(ROOT, "results", "ml")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
N_TRAIN, N_VAL, EPOCHS, BATCH, LR = 1500, 500, 2, 32, 1e-4


def crops(blobs, names):
    x = np.empty((len(names) * 4, 224, 224, 3), np.uint8)
    for i, nm in enumerate(names):
        for c, cls in enumerate(CFG["classes"]):
            arr, _ = normalise(blobs[cls][nm], CFG["resize"], CFG["jpeg_quality"])
            x[i * 4 + c] = arr[16:240, 16:240]
    return x


def to_tensor(x):
    return torch.from_numpy(((x.astype(np.float32) / 255.0 - MEAN) / STD)).permute(0, 3, 1, 2).contiguous()


def logits_for(model, x, bs=64):
    out = []
    model.eval()
    with torch.inference_mode():
        for b in range(0, len(x), bs):
            out.append(model(pixel_values=to_tensor(x[b:b + bs])).logits.numpy())
    return np.concatenate(out)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    subset = json.load(open(os.path.join(CFG["feature_dir"], "identities.json")))
    tri, vai, tei = split_identities(len(subset), 0)
    tr_i, va_i, te_i = tri[:N_TRAIN], vai[:N_VAL], np.sort(tei)
    need = sorted(set(subset[i] for i in np.concatenate([tr_i, va_i, te_i])))
    t0 = time.time()
    blobs = load_blobs(CFG["data_root"], CFG["classes"], need)
    xtr, xva, xte = (crops(blobs, [subset[i] for i in s]) for s in (tr_i, va_i, te_i))
    ytr, yva, yte = (np.tile(np.arange(4), len(s)) for s in (tr_i, va_i, te_i))
    del blobs
    print(f"prepared {len(xtr)}/{len(xva)}/{len(xte)} images in {time.time() - t0:.0f}s", flush=True)
    model = ResNetForImageClassification.from_pretrained(RESNET_DIR, num_labels=4, ignore_mismatched_sizes=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * (len(xtr) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    ytr_t = torch.from_numpy(ytr).long()
    log = []
    step = 0
    for ep in range(EPOCHS):
        model.train()
        perm = np.random.permutation(len(xtr))
        for b in range(0, len(perm) - BATCH + 1, BATCH):
            idx = perm[b:b + BATCH]
            xb = to_tensor(xtr[idx])
            if np.random.rand() < 0.5:
                xb = xb.flip(3)
            loss = torch.nn.functional.cross_entropy(model(pixel_values=xb).logits, ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                log.append((step, float(loss)))
                print(f"epoch {ep} step {step}/{steps} loss {float(loss):.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save(model.state_dict(), os.path.join(OUT, "preds", "resnet18_seed0.pt"))
    zva = logits_for(model, xva)
    T = fit_temperature(zva.astype(np.float32), yva)
    zte = logits_for(model, xte)
    p_cal, p_unc = softmax(zte / T), softmax(zte)
    ids_te = np.repeat(te_i, 4)
    np.savez_compressed(os.path.join(OUT, "preds", "id_resnet18_seed0.npz"), p=p_cal, p_uncal=p_unc, y=yte, ids=ids_te)
    res = dict(T=T, uncal=id_metrics(p_unc, yte), cal=id_metrics(p_cal, yte), train_identities=N_TRAIN, epochs=EPOCHS, batch=BATCH, lr=LR,
               train_images=len(xtr), seconds=time.time() - t0, loss_log=log)
    json.dump(res, open(os.path.join(OUT, "cnn_results.json"), "w"), indent=1)
    print(json.dumps(res["cal"], indent=1))


if __name__ == "__main__":
    main()
