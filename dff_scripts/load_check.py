import sys, zipfile, os, io, random, collections, json, hashlib
import numpy as np
from PIL import Image
root = sys.argv[1]
classes = ["wiki", "text2img", "inpainting", "insight"]
zs = {c: zipfile.ZipFile(os.path.join(root, c + ".zip")) for c in classes}
names = {c: sorted(i.filename.split("/", 1)[1] for i in zs[c].infolist() if not i.is_dir()) for c in classes}
same = all(names[c] == names["wiki"] for c in classes)
print("identical relative filename sets across the four archives:", same)
ids = collections.Counter(n.split("/")[1].split("_")[0] for n in names["wiki"])
print("unique image ids", len(ids), "unique files", len(set(names["wiki"])))
subj = collections.Counter(n.split("/")[1].split("_")[0] for n in names["wiki"])
print("files per id: max", max(subj.values()), "n ids with >1:", sum(v > 1 for v in subj.values()))
sizes = {c: np.array([i.file_size for i in zs[c].infolist() if not i.is_dir()]) for c in classes}
for c in classes:
    s = sizes[c]
    print(f"{c:10s} file bytes: mean {s.mean():9.0f} median {np.median(s):9.0f} min {s.min()} max {s.max()}")
rng = random.Random(0)
sample = rng.sample(names["wiki"], 400)
out = {}
for c in classes:
    dims = collections.Counter(); modes = collections.Counter(); q = collections.Counter(); sub = collections.Counter(); arr_shape = None
    for n in sample:
        data = zs[c].read(f"{c}/{n}")
        im = Image.open(io.BytesIO(data)); im.load()
        dims[im.size] += 1; modes[im.mode] += 1
        qt = getattr(im, "quantization", None)
        q[hashlib.md5(json.dumps({k: list(v) for k, v in qt.items()}).encode()).hexdigest()[:8] if qt else None] += 1
        sub[im.info.get("progressive", 0)] += 1
        a = np.asarray(im.convert("RGB")); arr_shape = a.shape
    out[c] = (dims.most_common(4), dict(modes), len(q), q.most_common(3))
    print(c, "sizes", dims.most_common(4), "modes", dict(modes), "distinct JPEG quant tables:", len(q), q.most_common(3), "tensor", arr_shape)
