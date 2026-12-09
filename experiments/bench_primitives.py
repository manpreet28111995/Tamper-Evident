import hashlib
import time

from common import environment, quantiles, rng_bytes, save, timeit_ms
from dtf.signers import Ed25519Signer, MLDSASigner

REPS = 2000


def bench(signer, msg):
    kp = signer.keygen()
    sig = signer.sign(kp.secret, msg)
    assert signer.verify(kp.public, msg, sig)
    return {
        "pk_bytes": len(kp.public), "sk_bytes": len(kp.secret), "sig_bytes": len(sig),
        "keygen_ms": quantiles(timeit_ms(signer.keygen, REPS)),
        "sign_ms": quantiles(timeit_ms(lambda: signer.sign(kp.secret, msg), REPS)),
        "verify_ms": quantiles(timeit_ms(lambda: signer.verify(kp.public, msg, sig), REPS)),
    }


def hash_throughput(name, size=16 * 1024 * 1024, reps=15):
    data = rng_bytes(7, size)
    fn = getattr(hashlib, name)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn(data).digest()
        ts.append(time.perf_counter() - t)
    ts.sort()
    return size / ts[len(ts) // 2] / 1e6


def main():
    msg = rng_bytes(1, 320)
    res = {"environment": environment(), "message_bytes": len(msg), "reps": REPS, "signers": {}}
    for s in [Ed25519Signer(), MLDSASigner("ML-DSA-44"), MLDSASigner("ML-DSA-65"), MLDSASigner("ML-DSA-87")]:
        res["signers"][s.name] = bench(s, msg)
        print(s.name, res["signers"][s.name]["sign_ms"]["median"], res["signers"][s.name]["verify_ms"]["median"])
    res["hash_MBps"] = {"sha3_256": hash_throughput("sha3_256"), "sha256": hash_throughput("sha256")}
    print(res["hash_MBps"])
    save("primitives.json", res)


if __name__ == "__main__":
    main()
