"""Fetch the four DeepFakeFace archives and verify them against the recorded SHA-256 digests.

Usage:
  python scripts/download_dff.py --dest /path/to/raw            # download missing archives, then verify
  python scripts/download_dff.py --dest /path/to/raw --check    # verify only
"""
import argparse, hashlib, os, sys, urllib.request

BASE = "https://huggingface.co/datasets/OpenRL/DeepFakeFace/resolve/main/"
SHA256 = {
    "wiki.zip": "e83b55d6692d54e5aad38427531fa831bf30d1051ccc4267d4db90f03aaa7136",
    "text2img.zip": "95e628873d1daea2b539a6bdf5036728a6879470ac37d6a487e091208db28f3b",
    "inpainting.zip": "795b751f0967b2d940fbd9825e05c541666ec6f8c634acc7640044542897b7b2",
    "insight.zip": "3265a6f1eed49c55068c88929608d31c38db4588d942b9679b5f5ed1479ba5d7",
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    ok = True
    for name, want in SHA256.items():
        p = os.path.join(a.dest, name)
        if not os.path.exists(p) and not a.check:
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(BASE + name, p)
        if not os.path.exists(p):
            print(name, "MISSING"); ok = False; continue
        got = sha256(p)
        print(name, "OK" if got == want else "MISMATCH " + got, flush=True)
        ok &= got == want
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
