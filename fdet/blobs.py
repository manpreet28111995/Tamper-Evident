import io
import zipfile


def load_blobs(data_root, classes, names):
    out = {}
    for c in classes:
        raw = open(f"{data_root}/{c}.zip", "rb").read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        out[c] = {nm: z.read(f"{c}/{nm}") for nm in names}
        del raw, z
    return out
