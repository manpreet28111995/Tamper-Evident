import io
import json
import os
import random
import sys
import time
import zipfile

import numpy as np
import torch
from transformers import CLIPModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fdet.forensic import control_stats, forensic_features
from fdet.normalise import normalise, raw_meta

CFG = json.load(open(sys.argv[1]))
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def main():
    torch.set_num_threads(CFG["torch_threads"])
    torch.manual_seed(0)
    out = CFG["feature_dir"]
    os.makedirs(out, exist_ok=True)
    z0 = zipfile.ZipFile(os.path.join(CFG["data_root"], "wiki.zip"))
    names = sorted(i.filename.split("/", 1)[1] for i in z0.infolist() if not i.is_dir())
    if CFG.get("exclude_identities"):
        used = set(json.load(open(CFG["exclude_identities"])))
        names = [n for n in names if n not in used]
    subset = random.Random(CFG["subset_seed"]).sample(names, CFG["n_identities"])
    json.dump(subset, open(os.path.join(out, "identities.json"), "w"))
    blobs = {}
    for c in CFG["classes"]:
        raw = open(os.path.join(CFG["data_root"], c + ".zip"), "rb").read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        blobs[c] = {nm: z.read(f"{c}/{nm}") for nm in subset}
        del raw, z
        print("loaded", c, len(blobs[c]), flush=True)
    model = CLIPModel.from_pretrained(CFG["clip_dir"]).eval()
    k = CFG["chunk_identities"]
    crop, size = CFG["crop"], CFG["resize"]
    off = (size - crop) // 2
    t0 = time.time()
    for ci in range(0, len(subset), k):
        path = os.path.join(out, f"chunk_{ci // k:04d}.npz")
        if os.path.exists(path):
            continue
        ids, labels, meta, forn, stats, imgs = [], [], [], [], [], []
        for j, nm in enumerate(subset[ci:ci + k]):
            for lab, c in enumerate(CFG["classes"]):
                data = blobs[c][nm]
                meta.append(raw_meta(data))
                arr, nbytes = normalise(data, size, CFG["jpeg_quality"])
                forn.append(forensic_features(arr))
                stats.append(control_stats(arr, nbytes))
                imgs.append(arr[off:off + crop, off:off + crop])
                ids.append(ci + j)
                labels.append(lab)
        x = (np.stack(imgs).astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
        cls, emb = [], []
        with torch.inference_mode():
            for b in range(0, len(x), 32):
                o = model.vision_model(pixel_values=x[b:b + 32], output_hidden_states=True)
                cls.append(torch.stack([h[:, 0, :] for h in o.hidden_states[1:]], 1).half().numpy())
                emb.append(model.visual_projection(o.pooler_output).numpy())
        np.savez(path, ids=np.array(ids), labels=np.array(labels), meta=np.array(meta, dtype=np.int64),
                 forensic=np.stack(forn), stats=np.stack(stats), cls=np.concatenate(cls), emb=np.concatenate(emb))
        done = ci + k
        print(f"{done}/{len(subset)} identities, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
