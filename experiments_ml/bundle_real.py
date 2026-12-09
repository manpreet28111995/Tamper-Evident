import json
import os
import pickle
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from dataclasses import replace

from dtf import MLDSASigner, Policy, build_bundle, verify_bundle
from dtf.bundle import Bundle
from fdet.blobs import load_blobs
from fdet.data import feature_set, load_features, mask_for, split_identities
from fdet.heads import softmax

CFG = json.load(open(os.path.join(ROOT, "configs", "dff.json")))
OUT = os.path.join(ROOT, "results", "ml")
FS = sys.argv[1] if len(sys.argv) > 1 else "full"
N_IDENT = int(sys.argv[2]) if len(sys.argv) > 2 else 100


def flip(b, r):
    out = bytearray(b)
    out[r.randrange(len(out))] ^= 1 << r.randrange(8)
    return bytes(out)


def main():
    d = load_features(CFG["feature_dir"])
    y, ids = d["labels"], d["ids"]
    n = int(ids.max()) + 1
    names = d["identities"]
    tri, vai, tei = split_identities(n, 0)
    va, te = mask_for(ids, vai), mask_for(ids, tei)
    h = pickle.load(open(os.path.join(OUT, "preds", f"head_{FS}_seed0.pkl"), "rb"))
    x = h["scaler"](feature_set(d, FS))
    probs = softmax((x @ h["w"] + h["b"]) / h["T"])
    thr = float(np.quantile(probs[va].max(1), 0.05))
    pol = Policy(float(h["T"]), thr, "msp")
    rng = np.random.RandomState(5)
    chosen = np.sort(rng.choice(np.sort(tei), N_IDENT, replace=False))
    blobs = load_blobs(CFG["data_root"], CFG["classes"], [names[i] for i in chosen])
    signer = MLDSASigner("ML-DSA-65")
    kp, other = signer.keygen(), signer.keygen()
    digest = bytes.fromhex(h.get("digest", "00" * 32)) if isinstance(h.get("digest"), str) else b"\x00" * 32
    import hashlib
    digest = hashlib.sha3_256(pickle.dumps((h["w"].tobytes(), h["b"].tobytes(), float(h["T"]), FS))).digest()
    items = []
    for i in chosen:
        for c, cls in enumerate(CFG["classes"]):
            row = np.where((ids == i) & (y == c))[0][0]
            p = [float(v) for v in probs[row]]
            cl = int(np.argmax(p))
            sc = float(max(p))
            att = (cl, int(sc < thr), sc, p)
            det = (int(cl != 0), 1.0 - p[0])
            media = blobs[cls][names[i]]
            items.append(dict(media=media, det=det, att=att, true=c, row=int(row)))
    res = dict(feature_set=FS, n_images=len(items), n_identities=int(N_IDENT), threshold=thr, temperature=pol.temperature,
               abstained=int(sum(it["att"][1] for it in items)))
    t_build, t_ver, sizes, bsz = [], [], [], []
    for k, it in enumerate(items):
        t0 = time.perf_counter()
        b, _ = build_bundle(it["media"], it["det"], it["att"], pol, digest, f"DFF-{k:05d}", "2026-12-02T00:00:00Z", signer, kp)
        t_build.append((time.perf_counter() - t0) * 1e3)
        it["bundle"] = b
        t0 = time.perf_counter()
        ok = verify_bundle(b, it["media"], it["det"], it["att"], pol, signer, kp.public)
        t_ver.append((time.perf_counter() - t0) * 1e3)
        it["ok"] = ok
        sizes.append(len(it["media"]))
        bsz.append(b.size_bytes())
    res["benign_accepted"] = int(sum(it["ok"] for it in items))
    res["media_bytes_median"] = float(np.median(sizes))
    res["bundle_bytes"] = int(np.median(bsz))
    res["build_ms"] = dict(median=float(np.median(t_build)), p95=float(np.percentile(t_build, 95)))
    res["verify_ms"] = dict(median=float(np.median(t_ver)), p95=float(np.percentile(t_ver, 95)))

    r = random.Random(11)
    att_res = {}

    def run(name, fn):
        acc = 0
        for k, it in enumerate(items):
            b, m, det, att, p, pk = fn(k, it)
            acc += verify_bundle(b, m, det, att, p, signer, pk)
        att_res[name] = dict(trials=len(items), accepted=int(acc))

    run("Media bit flip", lambda k, it: (it["bundle"], flip(it["media"], r), it["det"], it["att"], pol, kp.public))
    run("Detection label flip", lambda k, it: (it["bundle"], it["media"], (1 - it["det"][0], it["det"][1]), it["att"], pol, kp.public))
    run("Attribution class change", lambda k, it: (it["bundle"], it["media"], it["det"], ((it["att"][0] + 1) % 4,) + it["att"][1:], pol, kp.public))
    run("Abstention flag flip", lambda k, it: (it["bundle"], it["media"], it["det"], (it["att"][0], 1 - it["att"][1]) + it["att"][2:], pol, kp.public))

    def swap_probs(k, it):
        pr = list(it["att"][3])
        pr[0], pr[1] = pr[1], pr[0]
        return it["bundle"], it["media"], it["det"], it["att"][:3] + (pr,), pol, kp.public

    run("Probability vector edit", swap_probs)
    run("Threshold edit", lambda k, it: (it["bundle"], it["media"], it["det"], it["att"], Policy(pol.temperature, pol.threshold * 0.5, "msp"), kp.public))
    run("Temperature edit", lambda k, it: (it["bundle"], it["media"], it["det"], it["att"], Policy(pol.temperature * 1.1, pol.threshold, "msp"), kp.public))
    run("Bundle replay on another image", lambda k, it: (it["bundle"],) + (lambda o: (o["media"], o["det"], o["att"]))(items[(k + 1) % len(items)]) + (pol, kp.public))
    run("Verification under wrong key", lambda k, it: (it["bundle"], it["media"], it["det"], it["att"], pol, other.public))
    res["tamper"] = att_res

    # signed but inconsistent decisions (producer error), with and without the consistency check
    inc_ok, inc_nocheck = 0, 0
    for k, it in enumerate(items):
        att = (it["att"][0], 1 - it["att"][1]) + it["att"][2:]
        b, _ = build_bundle(it["media"], it["det"], att, pol, digest, f"DFF-X{k:05d}", "2026-12-02T00:00:00Z", signer, kp)
        inc_ok += verify_bundle(b, it["media"], it["det"], att, pol, signer, kp.public)
        inc_nocheck += verify_bundle(b, it["media"], it["det"], att, pol, signer, kp.public, check_decision=False)
    res["inconsistent_abstain_signed"] = dict(trials=len(items), accepted_with_check=int(inc_ok), accepted_signature_root_only=int(inc_nocheck))
    json.dump(res, open(os.path.join(OUT, "bundle_real.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
