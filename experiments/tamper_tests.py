import copy
import hashlib
import random
from dataclasses import replace

from common import consistent_outputs, rng_bytes, save
from dtf import MLDSASigner, Ed25519Signer, Policy, build_bundle, verify_bundle, MerkleTree
from dtf.bundle import BundleHeader, Bundle, key_id, DEFAULT_CHUNK, media_leaf, leaves_for, encode_records
from dtf.merkle import leaf_hash, node_hash

TRIALS = 2000
MEDIA_BYTES = 1024 * 1024


def fresh(signer, kp, r):
    media = r.randbytes(MEDIA_BYTES)
    det, att, pol = consistent_outputs(r)
    args = dict(detection=det, attribution=att, policy=pol,
                model_digest=r.randbytes(32), case_id="CASE-%05d" % r.randint(0, 99999),
                timestamp="2026-01-%02dT%02d:00:00Z" % (r.randint(1, 28), r.randint(0, 23)))
    bundle, tree = build_bundle(media, signer=signer, keypair=kp, **args)
    return media, args, bundle, tree


def check(bundle, media, args, signer, pk, check_decision=True):
    return verify_bundle(bundle, media, args["detection"], args["attribution"], args["policy"],
                         signer, pk, check_decision=check_decision)


def flip(b, r):
    out = bytearray(b)
    out[r.randrange(len(out))] ^= 1 << r.randrange(8)
    return bytes(out)


def atk_media_bitflip(m, a, b, t, r, ctx):
    return b, flip(m, r), a


def atk_truncate(m, a, b, t, r, ctx):
    return b, m[:-DEFAULT_CHUNK], a


def atk_append(m, a, b, t, r, ctx):
    return b, m + r.randbytes(DEFAULT_CHUNK), a


def atk_reorder(m, a, b, t, r, ctx):
    n = len(m) // DEFAULT_CHUNK
    i, j = r.sample(range(n), 2)
    c = [m[k * DEFAULT_CHUNK:(k + 1) * DEFAULT_CHUNK] for k in range(n)]
    c[i], c[j] = c[j], c[i]
    return b, b"".join(c), a


def atk_label(m, a, b, t, r, ctx):
    a2 = dict(a)
    a2["detection"] = (1 - a["detection"][0], a["detection"][1])
    return b, m, a2


def atk_score(m, a, b, t, r, ctx):
    a2 = dict(a)
    a2["detection"] = (a["detection"][0], min(1.0, a["detection"][1] + 0.01 + r.random() * 0.01))
    return b, m, a2


def atk_source(m, a, b, t, r, ctx):
    a2 = dict(a)
    c, ab, sc, pr = a["attribution"]
    a2["attribution"] = ((c + 1 + r.randrange(3)) % 4, ab, sc, pr)
    return b, m, a2


def atk_abstain(m, a, b, t, r, ctx):
    a2 = dict(a)
    c, ab, sc, pr = a["attribution"]
    a2["attribution"] = (c, 1 - ab, sc, pr)
    return b, m, a2


def atk_probs(m, a, b, t, r, ctx):
    a2 = dict(a)
    c, ab, sc, pr = a["attribution"]
    pr2 = list(pr)
    i, j = r.sample(range(4), 2)
    pr2[i], pr2[j] = pr2[j], pr2[i]
    if pr2 == list(pr):
        pr2[i] = pr2[i] * 0.999
    a2["attribution"] = (c, ab, sc, pr2)
    return b, m, a2


def atk_threshold(m, a, b, t, r, ctx):
    a2 = dict(a)
    p = a["policy"]
    a2["policy"] = Policy(p.temperature, p.threshold + 0.01 + 0.2 * r.random(), p.scorer)
    return b, m, a2


def atk_temperature(m, a, b, t, r, ctx):
    a2 = dict(a)
    p = a["policy"]
    a2["policy"] = Policy(p.temperature * (1.01 + r.random()), p.threshold, p.scorer)
    return b, m, a2


def atk_timestamp(m, a, b, t, r, ctx):
    h = replace(b.header, timestamp="2025-12-31T00:00:00Z")
    return Bundle(h, b.signature), m, a


def atk_model_swap(m, a, b, t, r, ctx):
    h = replace(b.header, model_digest=r.randbytes(32))
    return Bundle(h, b.signature), m, a


def atk_case_replay(m, a, b, t, r, ctx):
    h = replace(b.header, case_id=b.header.case_id + "-X")
    return Bundle(h, b.signature), m, a


def atk_header_counts(m, a, b, t, r, ctx):
    h = replace(b.header, n_leaves=b.header.n_leaves - 1)
    return Bundle(h, b.signature), m, a


def atk_signature_bitflip(m, a, b, t, r, ctx):
    return Bundle(b.header, flip(b.signature, r)), m, a


def atk_wrong_key(m, a, b, t, r, ctx):
    ctx["pk"] = ctx["other_pk"]
    return b, m, a


def atk_signature_transplant(m, a, b, t, r, ctx):
    other = ctx["other_bundle"]
    return Bundle(b.header, other.signature), m, a


ATTACKS = [
    ("Media bit flip", atk_media_bitflip),
    ("Media truncation", atk_truncate),
    ("Media extension", atk_append),
    ("Chunk reordering", atk_reorder),
    ("Detection label flip", atk_label),
    ("Detection score edit", atk_score),
    ("Attribution class change", atk_source),
    ("Abstention flag flip", atk_abstain),
    ("Probability vector edit", atk_probs),
    ("Threshold edit", atk_threshold),
    ("Temperature edit", atk_temperature),
    ("Timestamp back-dating", atk_timestamp),
    ("Model-version swap", atk_model_swap),
    ("Case identifier replay", atk_case_replay),
    ("Header count edit", atk_header_counts),
    ("Signature bit flip", atk_signature_bitflip),
    ("Verification under wrong key", atk_wrong_key),
    ("Signature transplant", atk_signature_transplant),
]


def run_suite(signer, trials):
    r = random.Random(2026)
    kp = signer.keygen()
    other = signer.keygen()
    out = {"suite": signer.name, "trials": trials, "benign": {}, "attacks": []}
    accepted = 0
    for _ in range(trials):
        m, a, b, t = fresh(signer, kp, r)
        accepted += check(b, m, a, signer, kp.public)
    out["benign"] = {"accepted": accepted, "total": trials}
    for name, atk in ATTACKS:
        forged = 0
        for _ in range(trials):
            m, a, b, t = fresh(signer, kp, r)
            ctx = {"pk": kp.public, "other_pk": other.public}
            if atk is atk_signature_transplant:
                _, _, ob, _ = fresh(signer, kp, r)
                ctx["other_bundle"] = ob
            nb, nm, na = atk(m, a, b, t, r, ctx)
            forged += check(nb, nm, na, signer, ctx["pk"])
        out["attacks"].append({"attack": name, "trials": trials, "accepted": forged})
        print(signer.name, name, forged, "/", trials)
    return out


def inconsistent_producer_test(signer, trials):
    """Validly signed bundles whose committed outputs violate the decision rule."""
    r = random.Random(77)
    kp = signer.keygen()
    out = {"suite": signer.name, "trials": trials, "kinds": {}}
    kinds = ["class_not_argmax", "abstain_wrong", "score_not_msp", "detection_label_wrong", "probs_not_normalised"]
    for kind in kinds:
        with_check = 0
        without_check = 0
        for _ in range(trials):
            media = r.randbytes(64 * 1024)
            det, att, pol = consistent_outputs(r)
            c, ab, sc, pr = att
            pr = list(pr)
            if kind == "class_not_argmax":
                att = ((c + 1 + r.randrange(3)) % 4, ab, sc, pr)
            elif kind == "abstain_wrong":
                att = (c, 1 - ab, sc, pr)
            elif kind == "score_not_msp":
                att = (c, ab, max(0.0, min(1.0, sc + 0.05)), pr)
            elif kind == "detection_label_wrong":
                det = (1 - det[0], det[1])
            else:
                att = (c, ab, sc, [x * 1.1 for x in pr])
            args = dict(detection=det, attribution=att, policy=pol, model_digest=r.randbytes(32),
                        case_id="C", timestamp="2026-01-01T00:00:00Z")
            bundle, _ = build_bundle(media, signer=signer, keypair=kp, **args)
            with_check += verify_bundle(bundle, media, det, att, pol, signer, kp.public, check_decision=True)
            without_check += verify_bundle(bundle, media, det, att, pol, signer, kp.public, check_decision=False)
        out["kinds"][kind] = {"accepted_with_consistency_check": with_check,
                              "accepted_signature_and_root_only": without_check}
        print("inconsistent", kind, with_check, without_check)
    return out


def naive_root(leaves):
    hs = [hashlib.sha3_256(x).digest() for x in leaves]
    while len(hs) > 1:
        if len(hs) % 2:
            hs.append(hs[-1])
        hs = [hashlib.sha3_256(hs[i] + hs[i + 1]).digest() for i in range(0, len(hs), 2)]
    return hs[0]


def domain_separation_test(trials):
    r = random.Random(99)
    naive_accept = 0
    ours_accept = 0
    for _ in range(trials):
        n = r.choice([2, 4, 8, 16])
        leaves = [r.randbytes(48) for _ in range(n)]
        half = n // 2
        left = naive_root(leaves[:half])
        right = naive_root(leaves[half:])
        forged = left + right
        naive_accept += naive_root([forged]) == naive_root(leaves)
        tree = MerkleTree(leaves)
        l2 = MerkleTree(leaves[:half]).root
        r2 = MerkleTree(leaves[half:]).root
        ours_accept += MerkleTree([l2 + r2]).root == tree.root
    return {"trials": trials, "naive_forged_accepted": naive_accept, "domain_separated_forged_accepted": ours_accept}


def main():
    res = {"media_bytes": MEDIA_BYTES, "chunk_bytes": DEFAULT_CHUNK, "suites": []}
    res["suites"].append(run_suite(MLDSASigner("ML-DSA-65"), TRIALS))
    res["suites"].append(run_suite(Ed25519Signer(), 500))
    res["inconsistent_producer"] = inconsistent_producer_test(MLDSASigner("ML-DSA-65"), 500)
    res["domain_separation"] = domain_separation_test(2000)
    print(res["domain_separation"])
    save("tamper.json", res)


if __name__ == "__main__":
    main()
