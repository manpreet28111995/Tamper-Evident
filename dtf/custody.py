import hashlib
from dataclasses import dataclass
from typing import List

from .encoding import fields, u64
from .bundle import key_id

GENESIS = b"\x00" * 32
RECORD_MAGIC = b"DTF-CUSTODY-v1"


@dataclass
class CustodyRecord:
    index: int
    prev_hash: bytes
    bundle_root: bytes
    actor_key_id: bytes
    action: str
    timestamp: str
    signature: bytes = b""

    def payload(self) -> bytes:
        return RECORD_MAGIC + fields(
            u64(self.index), self.prev_hash, self.bundle_root, self.actor_key_id,
            self.action.encode(), self.timestamp.encode())

    def digest(self) -> bytes:
        return hashlib.sha3_256(self.payload() + self.signature).digest()


class CustodyChain:
    def __init__(self, signer):
        self.signer = signer
        self.records: List[CustodyRecord] = []

    def append(self, bundle_root: bytes, action: str, timestamp: str, keypair) -> CustodyRecord:
        prev = self.records[-1].digest() if self.records else GENESIS
        rec = CustodyRecord(len(self.records), prev, bundle_root, key_id(keypair.public), action, timestamp)
        rec.signature = self.signer.sign(keypair.secret, rec.payload())
        self.records.append(rec)
        return rec

    def verify(self, directory: dict, expected_root: bytes) -> bool:
        prev = GENESIS
        for i, rec in enumerate(self.records):
            if rec.index != i or rec.prev_hash != prev or rec.bundle_root != expected_root:
                return False
            pk = directory.get(rec.actor_key_id)
            if pk is None or not self.signer.verify(pk, rec.payload(), rec.signature):
                return False
            prev = rec.digest()
        return True
