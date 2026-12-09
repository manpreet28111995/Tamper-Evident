import sys, zipfile, os, io, random, json, hashlib
import numpy as np
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, GroupKFold
root = sys.argv[1]; n = int(sys.argv[2])
classes = ["wiki", "text2img", "inpainting", "insight"]
zs = {c: zipfile.ZipFile(os.path.join(root, c + ".zip")) for c in classes}
names = sorted(i.filename.split("/", 1)[1] for i in zs["wiki"].infolist() if not i.is_dir())
sel = random.Random(1).sample(names, n)
QREF = None
rows, y, grp = [], [], []
for gi, nm in enumerate(sel):
    for ci, c in enumerate(classes):
        data = zs[c].read(f"{c}/{nm}")
        im = Image.open(io.BytesIO(data))
        qt = getattr(im, "quantization", None) or {}
        q0 = qt.get(0, [0] * 64)
        rows.append([im.size[0], im.size[1], len(data), len(data) / (im.size[0] * im.size[1]), int(im.mode != "RGB"), int(np.mean(q0) * 100), int(len(qt))])
        y.append(0 if c == "wiki" else 1); grp.append(gi)
X = np.array(rows, float); y = np.array(y); grp = np.array(grp)
names_f = ["w", "h", "bytes", "bytes/px", "non-RGB", "meanQ0x100", "nTables"]
res = {}
for label, cols in {"size+mode only": [0, 1, 4], "file bytes": [2, 3], "JPEG tables": [5, 6], "all header features": list(range(7))}.items():
    sc = cross_val_score(GradientBoostingClassifier(random_state=0), X[:, cols], y, groups=grp, cv=GroupKFold(5), scoring="roc_auc")
    res[label] = (float(sc.mean()), float(sc.std()))
    print(f"real-vs-fake AUC from {label:22s}: {sc.mean():.4f} +- {sc.std():.4f}")
real = X[y == 0]
print("real images with 512x512:", float(np.mean((real[:, 0] == 512) & (real[:, 1] == 512))), " non-RGB:", float(real[:, 4].mean()))
json.dump(res, open("shortcut_audit.json", "w"), indent=1)
