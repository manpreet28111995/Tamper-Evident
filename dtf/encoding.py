import struct
from typing import Iterable


def u8(x: int) -> bytes:
    return struct.pack(">B", x)


def u32(x: int) -> bytes:
    return struct.pack(">I", x)


def u64(x: int) -> bytes:
    return struct.pack(">Q", x)


def f32(x: float) -> bytes:
    return struct.pack(">f", x)


def lp(data: bytes) -> bytes:
    return u32(len(data)) + data


def lp_str(s: str) -> bytes:
    return lp(s.encode("utf-8"))


def fields(*parts: bytes) -> bytes:
    return b"".join(lp(p) for p in parts)


def read_fields(blob: bytes) -> Iterable[bytes]:
    pos = 0
    while pos < len(blob):
        (n,) = struct.unpack_from(">I", blob, pos)
        pos += 4
        yield blob[pos:pos + n]
        pos += n
