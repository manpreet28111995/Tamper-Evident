import hashlib
import struct
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .encoding import f32, fields, lp, lp_str, u8, u32, u64
from .merkle import MerkleTree, verify_inclusion

MAGIC = b"DTF-BUNDLE-v1"
DEFAULT_CHUNK = 64 * 1024
RECORD_KINDS = (b"D", b"S", b"P", b"V", b"C", b"T")


@dataclass
class BundleHeader:
    suite: str
    case_id: str
    key_id: bytes
    model_digest: bytes
    timestamp: str
    chunk_size: int
    media_length: int
    n_media_chunks: int
    n_leaves: int
    root: bytes

    def encode(self) -> bytes:
        return MAGIC + fields(
            self.suite.encode(), self.case_id.encode(), self.key_id, self.model_digest,
            self.timestamp.encode(), u32(self.chunk_size), u64(self.media_length),
            u32(self.n_media_chunks), u32(self.n_leaves), self.root)


@dataclass
class Bundle:
    header: BundleHeader
    signature: bytes

    def size_bytes(self) -> int:
        return len(self.header.encode()) + len(self.signature)


def key_id(public: bytes) -> bytes:
    return hashlib.sha3_256(b"DTF-KEYID" + public).digest()


def split_media(media: bytes, chunk_size: int) -> List[bytes]:
    if not media:
        return [b""]
    return [media[i:i + chunk_size] for i in range(0, len(media), chunk_size)]


def media_leaf(index: int, chunk: bytes) -> bytes:
    return b"M" + u64(index) + chunk


def record_leaf(kind: bytes, payload: bytes) -> bytes:
    return kind + lp(payload)


@dataclass
class Policy:
    temperature: float
    threshold: float
    scorer: str


def encode_records(detection: Tuple[int, float], attribution: Tuple[int, int, float, Sequence[float]],
                   policy: Policy, model_digest: bytes, case_id: str, timestamp: str) -> List[bytes]:
    d_label, d_score = detection
    a_class, a_abstain, a_score, a_probs = attribution
    d = u8(d_label) + f32(d_score)
    s = u8(a_class) + u8(a_abstain) + f32(a_score) + b"".join(f32(p) for p in a_probs)
    p = f32(policy.temperature) + f32(policy.threshold) + lp_str(policy.scorer)
    return [
        record_leaf(b"D", d),
        record_leaf(b"S", s),
        record_leaf(b"P", p),
        record_leaf(b"V", model_digest),
        record_leaf(b"C", case_id.encode()),
        record_leaf(b"T", timestamp.encode()),
    ]


def decision_consistent(detection: Tuple[int, float], attribution: Tuple[int, int, float, Sequence[float]],
                        policy: Policy, tol: float = 1e-5) -> bool:
    d_label, d_score = detection
    a_class, a_abstain, a_score, a_probs = attribution
    probs = [struct.unpack(">f", f32(x))[0] for x in a_probs]
    if abs(sum(probs) - 1.0) > 1e-3 or min(probs) < 0.0:
        return False
    if a_class != max(range(len(probs)), key=lambda i: probs[i]):
        return False
    if abs(d_score - (1.0 - probs[0])) > tol or d_label != int(a_class != 0):
        return False
    if policy.scorer == "msp" and abs(a_score - max(probs)) > tol:
        return False
    return a_abstain == int(a_score < policy.threshold)


def leaves_for(media: bytes, chunk_size: int, records: Sequence[bytes]) -> Tuple[List[bytes], int]:
    chunks = split_media(media, chunk_size)
    leaves = [media_leaf(i, c) for i, c in enumerate(chunks)] + list(records)
    return leaves, len(chunks)


def build_bundle(media: bytes, detection: Tuple[int, float], attribution: Tuple[int, int, float, Sequence[float]],
                 policy: Policy, model_digest: bytes, case_id: str,
                 timestamp: str, signer, keypair, chunk_size: int = DEFAULT_CHUNK):
    records = encode_records(detection, attribution, policy, model_digest, case_id, timestamp)
    leaves, n_chunks = leaves_for(media, chunk_size, records)
    tree = MerkleTree(leaves)
    header = BundleHeader(
        suite=signer.name, case_id=case_id, key_id=key_id(keypair.public), model_digest=model_digest,
        timestamp=timestamp, chunk_size=chunk_size, media_length=len(media),
        n_media_chunks=n_chunks, n_leaves=len(leaves), root=tree.root)
    signature = signer.sign(keypair.secret, header.encode())
    return Bundle(header, signature), tree


def verify_header(bundle: Bundle, signer, public: bytes) -> bool:
    if bundle.header.suite != signer.name:
        return False
    if bundle.header.key_id != key_id(public):
        return False
    return signer.verify(public, bundle.header.encode(), bundle.signature)


def verify_bundle(bundle: Bundle, media: bytes, detection: Tuple[int, float],
                  attribution: Tuple[int, int, float, Sequence[float]], policy: Policy,
                  signer, public: bytes, check_decision: bool = True) -> bool:
    hd = bundle.header
    if not verify_header(bundle, signer, public):
        return False
    if len(media) != hd.media_length:
        return False
    records = encode_records(detection, attribution, policy, hd.model_digest, hd.case_id, hd.timestamp)
    leaves, n_chunks = leaves_for(media, hd.chunk_size, records)
    if n_chunks != hd.n_media_chunks or len(leaves) != hd.n_leaves:
        return False
    if MerkleTree(leaves).root != hd.root:
        return False
    return decision_consistent(detection, attribution, policy) if check_decision else True


def verify_chunk(bundle: Bundle, index: int, chunk: bytes, proof: Sequence[bytes],
                 signer, public: bytes) -> bool:
    hd = bundle.header
    if not verify_header(bundle, signer, public):
        return False
    if not 0 <= index < hd.n_media_chunks:
        return False
    if index < hd.n_media_chunks - 1 and len(chunk) != hd.chunk_size:
        return False
    return verify_inclusion(media_leaf(index, chunk), index, hd.n_leaves, proof, hd.root)
