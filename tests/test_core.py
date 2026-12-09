import os

import pytest

from dtf import MerkleTree, verify_inclusion, MLDSASigner, Ed25519Signer, build_bundle, verify_bundle, verify_chunk, Policy, decision_consistent
from dtf.merkle import leaf_hash, node_hash
from dtf.custody import CustodyChain


def make(signer, media=None):
    kp = signer.keygen()
    media = media if media is not None else os.urandom(300_000)
    args = dict(detection=(1, 0.8), attribution=(2, 0, 0.5, [0.2, 0.15, 0.5, 0.15]),
                policy=Policy(1.3, 0.4, "msp"),
                model_digest=b"\x11" * 32, case_id="CASE-0001", timestamp="2026-01-01T00:00:00Z")
    bundle, tree = build_bundle(media, signer=signer, keypair=kp, **args)
    return kp, media, args, bundle, tree


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 13, 64, 100])
def test_inclusion_proofs(n):
    leaves = [os.urandom(40) for _ in range(n)]
    tree = MerkleTree(leaves)
    for i in range(n):
        assert verify_inclusion(leaves[i], i, n, tree.inclusion_proof(i), tree.root)
    assert not verify_inclusion(leaves[0] + b"x", 0, n, tree.inclusion_proof(0), tree.root)


def test_domain_separation():
    a, b = os.urandom(32), os.urandom(32)
    inner = node_hash(leaf_hash(a), leaf_hash(b))
    fake_leaf = leaf_hash(leaf_hash(a) + leaf_hash(b))
    assert inner != fake_leaf


def test_sizes_match_standard():
    s = MLDSASigner("ML-DSA-65")
    kp = s.keygen()
    assert len(kp.public) == 1952 and len(s.sign(kp.secret, b"m")) == 3309


@pytest.mark.parametrize("signer", [MLDSASigner("ML-DSA-65"), Ed25519Signer()])
def test_bundle_roundtrip(signer):
    kp, media, args, bundle, _ = make(signer)
    assert verify_bundle(bundle, media, args["detection"], args["attribution"], args["policy"],
                         signer, kp.public)


def test_media_tamper_rejected():
    signer = MLDSASigner("ML-DSA-65")
    kp, media, args, bundle, _ = make(signer)
    bad = bytearray(media)
    bad[1234] ^= 1
    assert not verify_bundle(bundle, bytes(bad), args["detection"], args["attribution"],
                             args["policy"], signer, kp.public)


def test_label_tamper_rejected():
    signer = MLDSASigner("ML-DSA-65")
    kp, media, args, bundle, _ = make(signer)
    assert not verify_bundle(bundle, media, (0, 0.8), args["attribution"], args["policy"],
                             signer, kp.public)


def test_selective_chunk():
    signer = MLDSASigner("ML-DSA-65")
    kp, media, args, bundle, tree = make(signer)
    cs = bundle.header.chunk_size
    i = 2
    assert verify_chunk(bundle, i, media[i * cs:(i + 1) * cs], tree.inclusion_proof(i), signer, kp.public)
    assert not verify_chunk(bundle, i, media[(i + 1) * cs:(i + 2) * cs], tree.inclusion_proof(i), signer, kp.public)


def test_custody_chain():
    signer = MLDSASigner("ML-DSA-65")
    kp, media, args, bundle, _ = make(signer)
    chain = CustodyChain(signer)
    for k in range(4):
        chain.append(bundle.header.root, "transfer-%d" % k, "2026-01-0%dT00:00:00Z" % (k + 1), kp)
    directory = {bundle.header.key_id: kp.public}
    assert chain.verify(directory, bundle.header.root)
    chain.records[1].action = "altered"
    assert not chain.verify(directory, bundle.header.root)


def test_policy_edit_rejected():
    signer = MLDSASigner("ML-DSA-65")
    kp, media, args, bundle, _ = make(signer)
    assert not verify_bundle(bundle, media, args["detection"], args["attribution"],
                             Policy(1.3, 0.6, "msp"), signer, kp.public)


def test_signed_but_inconsistent_decision_rejected():
    signer = MLDSASigner("ML-DSA-65")
    kp = signer.keygen()
    media = os.urandom(100_000)
    det, att = (1, 0.8), (2, 1, 0.5, [0.2, 0.15, 0.5, 0.15])
    pol = Policy(1.3, 0.4, "msp")
    assert not decision_consistent(det, att, pol)
    bundle, _ = build_bundle(media, det, att, pol, b"\x11" * 32, "C", "2026-01-01T00:00:00Z", signer, kp)
    assert not verify_bundle(bundle, media, det, att, pol, signer, kp.public)
    assert verify_bundle(bundle, media, det, att, pol, signer, kp.public, check_decision=False)
