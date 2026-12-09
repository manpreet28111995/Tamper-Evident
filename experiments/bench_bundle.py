import os
import time

import random
from common import consistent_outputs, quantiles, rng_bytes, save, timeit_ms
from dtf import MLDSASigner, build_bundle, verify_bundle, verify_chunk
from dtf.bundle import DEFAULT_CHUNK

SIZES_MIB = [0.25, 1, 4, 16, 64, 256]
SEED = 11


def case(size_bytes, signer, kp):
    media = rng_bytes(SEED, size_bytes)
    det, att, pol = consistent_outputs(random.Random(SEED))
    args = dict(detection=det, attribution=att, policy=pol,
                model_digest=b"\x42" * 32, case_id="CASE-BENCH", timestamp="2026-01-01T00:00:00Z")
    return media, args


def main():
    signer = MLDSASigner("ML-DSA-65")
    kp = signer.keygen()
    rows = []
    for mib in SIZES_MIB:
        size = int(mib * 1024 * 1024)
        media, args = case(size, signer, kp)
        reps = 40 if mib <= 16 else 12
        build = timeit_ms(lambda: build_bundle(media, signer=signer, keypair=kp, **args), reps, warmup=3)
        bundle, tree = build_bundle(media, signer=signer, keypair=kp, **args)
        full = timeit_ms(lambda: verify_bundle(bundle, media, args["detection"], args["attribution"],
                                              args["policy"], signer, kp.public),
                         reps, warmup=3)
        idx = bundle.header.n_media_chunks // 2
        chunk = media[idx * DEFAULT_CHUNK:(idx + 1) * DEFAULT_CHUNK]
        proof = tree.inclusion_proof(idx)
        sel = timeit_ms(lambda: verify_chunk(bundle, idx, chunk, proof, signer, kp.public), 400)
        sign_only = timeit_ms(lambda: signer.sign(kp.secret, bundle.header.encode()), 200)
        rows.append({
            "media_mib": mib, "chunks": bundle.header.n_media_chunks, "leaves": bundle.header.n_leaves,
            "build_sign_ms": quantiles(build), "verify_full_ms": quantiles(full),
            "verify_chunk_ms": quantiles(sel), "sign_only_ms": quantiles(sign_only),
            "bundle_header_sig_bytes": bundle.size_bytes(), "proof_bytes": 32 * len(proof),
        })
        print(mib, rows[-1]["build_sign_ms"]["median"], rows[-1]["verify_full_ms"]["median"], rows[-1]["verify_chunk_ms"]["median"])
    save("bundle_scaling.json", {"chunk_bytes": DEFAULT_CHUNK, "suite": signer.name, "rows": rows})


if __name__ == "__main__":
    main()
