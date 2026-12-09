import hashlib
from typing import List, Sequence

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"


def h(data: bytes) -> bytes:
    return hashlib.sha3_256(data).digest()


def leaf_hash(data: bytes) -> bytes:
    return h(LEAF_PREFIX + data)


def node_hash(left: bytes, right: bytes) -> bytes:
    return h(NODE_PREFIX + left + right)


def _split(n: int) -> int:
    k = 1
    while k * 2 < n:
        k *= 2
    return k


def _root(hashes: Sequence[bytes]) -> bytes:
    n = len(hashes)
    if n == 1:
        return hashes[0]
    k = _split(n)
    return node_hash(_root(hashes[:k]), _root(hashes[k:]))


def _path(index: int, hashes: Sequence[bytes]) -> List[bytes]:
    n = len(hashes)
    if n == 1:
        return []
    k = _split(n)
    if index < k:
        return _path(index, hashes[:k]) + [_root(hashes[k:])]
    return _path(index - k, hashes[k:]) + [_root(hashes[:k])]


class MerkleTree:
    def __init__(self, leaves: Sequence[bytes]):
        if len(leaves) == 0:
            raise ValueError("a Merkle tree needs at least one leaf")
        self.leaf_hashes = [leaf_hash(x) for x in leaves]
        self.size = len(self.leaf_hashes)
        self.root = _root(self.leaf_hashes)

    def inclusion_proof(self, index: int) -> List[bytes]:
        if not 0 <= index < self.size:
            raise IndexError(index)
        return _path(index, self.leaf_hashes)


def verify_inclusion(leaf: bytes, index: int, size: int, proof: Sequence[bytes], root: bytes) -> bool:
    if not 0 <= index < size:
        return False
    try:
        computed = _climb(leaf_hash(leaf), index, size, list(proof))
    except ValueError:
        return False
    return computed == root


def _climb(current: bytes, index: int, size: int, proof: List[bytes]) -> bytes:
    if size == 1:
        if proof:
            raise ValueError("proof too long")
        return current
    if not proof:
        raise ValueError("proof too short")
    k = _split(size)
    sibling = proof[-1]
    rest = proof[:-1]
    if index < k:
        return node_hash(_climb(current, index, k, rest), sibling)
    return node_hash(sibling, _climb(current, index - k, size - k, rest))
