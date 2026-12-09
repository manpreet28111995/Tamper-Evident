import io

import numpy as np
from PIL import Image


def load_rgb(data):
    im = Image.open(io.BytesIO(data))
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        im = im.convert("RGBA")
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def normalise(data, size=256, quality=95):
    im = load_rgb(data)
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, subsampling=2)
    nbytes = buf.tell()
    out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return np.asarray(out), nbytes


def raw_meta(data):
    im = Image.open(io.BytesIO(data))
    qt = getattr(im, "quantization", None) or {}
    qh = 0
    if qt:
        import zlib
        qh = zlib.crc32(repr(sorted((k, tuple(v)) for k, v in qt.items())).encode()) & 0x7FFFFFFF
    mode = {"RGB": 0, "L": 1, "RGBA": 2, "P": 3}.get(im.mode, 4)
    return [im.size[0], im.size[1], mode, len(data), qh, int(len(qt))]
