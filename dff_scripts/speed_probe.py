import sys, zipfile, os, io, time, random
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel
root = sys.argv[1]
torch.set_num_threads(2)
m = CLIPModel.from_pretrained("models/clip-b32").eval()
classes = ["wiki", "text2img", "inpainting", "insight"]
zs = {c: zipfile.ZipFile(os.path.join(root, c + ".zip")) for c in classes}
names = sorted(i.filename.split("/", 1)[1] for i in zs["wiki"].infolist() if not i.is_dir())
sel = random.Random(2).sample(names, 16)
mean = np.array([0.48145466, 0.4578275, 0.40821073]); std = np.array([0.26862954, 0.26130258, 0.27577711])
def prep(data):
    im = Image.open(io.BytesIO(data)).convert("RGB").resize((224, 224), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, "JPEG", quality=95); im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return ((np.asarray(im) / 255.0 - mean) / std).transpose(2, 0, 1)
t0 = time.time()
x = torch.tensor(np.stack([prep(zs[c].read(f"{c}/{n}")) for n in sel for c in classes[:2]]), dtype=torch.float32)
t1 = time.time()
with torch.no_grad():
    f = m.get_image_features(pixel_values=x)
t2 = time.time()
print("prep s/img", (t1 - t0) / len(x), "clip s/img", (t2 - t1) / len(x), "feat", tuple(f.shape if hasattr(f,'shape') else f.pooler_output.shape))
