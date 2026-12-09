import copy
import random

from common import save
from dtf import MLDSASigner, CustodyChain
from dtf.bundle import key_id

TRIALS = 1000
LENGTH = 8


def make_chain(signer, actors, r):
    chain = CustodyChain(signer)
    root = r.randbytes(32)
    for i in range(LENGTH):
        chain.append(root, r.choice(["acquire", "analyse", "transfer", "store", "release"]),
                     "2026-02-%02dT%02d:00:00Z" % (1 + i, r.randint(0, 23)), actors[i % len(actors)])
    return chain, root


def edit_field(chain, root, r, other):
    rec = r.choice(chain.records)
    rec.action = rec.action + "x"


def delete_middle(chain, root, r, other):
    del chain.records[r.randrange(1, LENGTH - 1)]


def swap_two(chain, root, r, other):
    i, j = r.sample(range(LENGTH), 2)
    chain.records[i], chain.records[j] = chain.records[j], chain.records[i]


def replace_signature(chain, root, r, other):
    i = r.randrange(LENGTH)
    chain.records[i].signature = other.records[i].signature


def wrong_root(chain, root, r, other):
    chain.records[r.randrange(LENGTH)].bundle_root = r.randbytes(32)


def insert_forged(chain, root, r, other):
    i = r.randrange(1, LENGTH)
    rec = copy.deepcopy(other.records[i])
    chain.records.insert(i, rec)


def truncate_tail(chain, root, r, other):
    del chain.records[-1]


ATTACKS = [
    ("Record field edit", edit_field),
    ("Record deletion (interior)", delete_middle),
    ("Record reordering", swap_two),
    ("Signature substitution", replace_signature),
    ("Bundle root substitution", wrong_root),
    ("Foreign record insertion", insert_forged),
    ("Tail truncation", truncate_tail),
]


def main():
    signer = MLDSASigner("ML-DSA-65")
    actors = [signer.keygen() for _ in range(3)]
    directory = {key_id(a.public): a.public for a in actors}
    r = random.Random(77)
    res = {"suite": signer.name, "length": LENGTH, "trials": TRIALS, "attacks": []}
    ok = 0
    for _ in range(TRIALS):
        chain, root = make_chain(signer, actors, r)
        ok += chain.verify(directory, root)
    res["benign_accepted"] = ok
    for name, atk in ATTACKS:
        acc = 0
        for _ in range(TRIALS):
            chain, root = make_chain(signer, actors, r)
            other, _ = make_chain(signer, actors, r)
            atk(chain, root, r, other)
            acc += chain.verify(directory, root)
        res["attacks"].append({"attack": name, "trials": TRIALS, "accepted": acc})
        print(name, acc, "/", TRIALS)
    save("chain_tamper.json", res)


if __name__ == "__main__":
    main()
