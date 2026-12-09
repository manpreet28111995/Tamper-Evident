import io

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import kurtosis, skew

NBINS = 32
_cache = {}


def _radial_index(n):
    if n not in _cache:
        y, x = np.indices((n, n))
        r = np.hypot(y - n // 2, x - n // 2)
        idx = np.minimum((r / (n / 2) * NBINS).astype(int), NBINS - 1)
        mask = r <= n / 2
        win = np.outer(np.hanning(n), np.hanning(n))
        _cache[n] = (idx, mask, win, r)
    return _cache[n]


def radial_profile(img, n):
    idx, mask, win, _ = _radial_index(n)
    f = np.fft.fftshift(np.fft.fft2(img * win))
    mag = np.log1p(np.abs(f))
    sums = np.bincount(idx[mask], weights=mag[mask], minlength=NBINS)
    cnt = np.bincount(idx[mask], minlength=NBINS)
    return sums / np.maximum(cnt, 1), np.abs(f) ** 2


def recompress_gap(rgb, q):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=q, subsampling=2)
    back = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).astype(np.float32)
    return float(np.mean(np.abs(back - rgb.astype(np.float32))))


def forensic_features(rgb):
    n = rgb.shape[0]
    x = rgb.astype(np.float32)
    gray = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    res = gray - ndimage.gaussian_filter(gray, 1.0)
    f = [res.std(), skew(res.ravel()), kurtosis(res.ravel())]
    for c in range(3):
        f.append((x[..., c] - ndimage.gaussian_filter(x[..., c], 1.0)).std())
    prof, power = radial_profile(gray - gray.mean(), n)
    rprof, _ = radial_profile(res, n)
    _, _, _, r = _radial_index(n)
    tot = power.sum() + 1e-9
    hf = [power[r > n * 0.25].sum() / tot, power[r > n * 0.375].sum() / tot]
    ghost = [recompress_gap(rgb, q) for q in (40, 60, 80)]
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    grad = [gx.mean(), gy.mean(), np.concatenate([gx.ravel(), gy.ravel()]).std()]
    return np.array(f + list(prof) + list(rprof) + ghost + grad + hf, dtype=np.float32)


def control_stats(rgb, nbytes):
    x = rgb.astype(np.float32)
    return np.array(list(x.mean(axis=(0, 1))) + list(x.std(axis=(0, 1))) + [nbytes], dtype=np.float32)
