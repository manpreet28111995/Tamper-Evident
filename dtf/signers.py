import ctypes
import functools
import os
from dataclasses import dataclass
from typing import Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

CONTEXT = b"DeepTrace-Forensics/bundle/v1"

_SIZES = {
    "ML-DSA-44": (1312, 2560, 2420),
    "ML-DSA-65": (1952, 4032, 3309),
    "ML-DSA-87": (2592, 4896, 4627),
}

_lib = None


def _liboqs():
    global _lib
    if _lib is not None:
        return _lib
    candidates = [
        os.environ.get("LIBOQS_PATH", ""),
        "liboqs.so",
        "liboqs.dylib",
        os.path.expanduser("~/.local/lib/liboqs.so"),
        "/usr/local/lib/liboqs.so",
    ]
    last = None
    for c in candidates:
        if not c:
            continue
        try:
            lib = ctypes.CDLL(c)
            break
        except OSError as e:
            last = e
    else:
        raise RuntimeError("liboqs shared library not found; set LIBOQS_PATH") from last
    lib.OQS_SIG_new.restype = ctypes.c_void_p
    lib.OQS_SIG_new.argtypes = [ctypes.c_char_p]
    lib.OQS_SIG_free.argtypes = [ctypes.c_void_p]
    lib.OQS_SIG_keypair.restype = ctypes.c_int
    lib.OQS_SIG_keypair.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.OQS_SIG_sign_with_ctx_str.restype = ctypes.c_int
    lib.OQS_SIG_sign_with_ctx_str.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
    ]
    lib.OQS_SIG_verify_with_ctx_str.restype = ctypes.c_int
    lib.OQS_SIG_verify_with_ctx_str.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
    ]
    _lib = lib
    return lib


@dataclass
class KeyPair:
    public: bytes
    secret: bytes


class MLDSASigner:
    def __init__(self, level: str = "ML-DSA-65"):
        if level not in _SIZES:
            raise ValueError(level)
        self.name = level
        self.pk_len, self.sk_len, self.sig_len = _SIZES[level]
        lib = _liboqs()
        self._sig = lib.OQS_SIG_new(level.encode())
        if not self._sig:
            raise RuntimeError("algorithm not enabled in this liboqs build: " + level)

    def __del__(self):
        try:
            _liboqs().OQS_SIG_free(self._sig)
        except Exception:
            pass

    def keygen(self) -> KeyPair:
        pk = ctypes.create_string_buffer(self.pk_len)
        sk = ctypes.create_string_buffer(self.sk_len)
        if _liboqs().OQS_SIG_keypair(self._sig, pk, sk) != 0:
            raise RuntimeError("key generation failed")
        return KeyPair(pk.raw, sk.raw)

    def sign(self, secret: bytes, message: bytes) -> bytes:
        sig = ctypes.create_string_buffer(self.sig_len)
        n = ctypes.c_size_t(0)
        rc = _liboqs().OQS_SIG_sign_with_ctx_str(
            self._sig, sig, ctypes.byref(n), message, len(message), CONTEXT, len(CONTEXT), secret)
        if rc != 0:
            raise RuntimeError("signing failed")
        return sig.raw[:n.value]

    def verify(self, public: bytes, message: bytes, signature: bytes) -> bool:
        if len(public) != self.pk_len or len(signature) != self.sig_len:
            return False
        rc = _liboqs().OQS_SIG_verify_with_ctx_str(
            self._sig, message, len(message), signature, len(signature), CONTEXT, len(CONTEXT), public)
        return rc == 0


@functools.lru_cache(maxsize=64)
def _ed_private(raw: bytes):
    return ed25519.Ed25519PrivateKey.from_private_bytes(raw)


@functools.lru_cache(maxsize=64)
def _ed_public(raw: bytes):
    return ed25519.Ed25519PublicKey.from_public_bytes(raw)


class Ed25519Signer:
    name = "Ed25519"
    pk_len, sk_len, sig_len = 32, 32, 64

    def keygen(self) -> KeyPair:
        sk = ed25519.Ed25519PrivateKey.generate()
        raw_sk = sk.private_bytes(
            serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
        raw_pk = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return KeyPair(raw_pk, raw_sk)

    def sign(self, secret: bytes, message: bytes) -> bytes:
        return _ed_private(secret).sign(CONTEXT + message)

    def verify(self, public: bytes, message: bytes, signature: bytes) -> bool:
        try:
            _ed_public(public).verify(signature, CONTEXT + message)
            return True
        except (InvalidSignature, ValueError):
            return False


def load_signer(name: str):
    if name == "Ed25519":
        return Ed25519Signer()
    return MLDSASigner(name)
