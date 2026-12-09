from common import quantiles, save, timeit_ms
from dtf import MLDSASigner, CustodyChain
from dtf.bundle import key_id

LENGTHS = [1, 2, 4, 8, 16, 32, 64, 128]


def main():
    signer = MLDSASigner("ML-DSA-65")
    actors = [signer.keygen() for _ in range(4)]
    directory = {key_id(a.public): a.public for a in actors}
    root = b"\x07" * 32
    rows = []
    for n in LENGTHS:
        chain = CustodyChain(signer)
        for i in range(n):
            chain.append(root, "transfer", "2026-01-01T00:00:%02dZ" % (i % 60), actors[i % 4])
        ok = chain.verify(directory, root)
        t = timeit_ms(lambda: chain.verify(directory, root), 30, warmup=2)
        rows.append({"length": n, "verified": ok, "verify_ms": quantiles(t),
                     "storage_bytes": sum(len(r.payload()) + len(r.signature) for r in chain.records)})
        print(n, ok, rows[-1]["verify_ms"]["median"])
    save("custody_chain.json", {"suite": signer.name, "rows": rows})


if __name__ == "__main__":
    main()
