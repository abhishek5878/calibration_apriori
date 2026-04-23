"""
AES-256-CBC token encryption / decryption.

Used to encrypt Figma OAuth access tokens before storing in the database.
"""

import os
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding as sym_padding

_SECRET = (os.getenv("FIGMA_STATE_SECRET", "") or "").ljust(32)[:32].encode()
_IV_LENGTH = 16


def encrypt_token(plaintext: str) -> str:
    """Encrypt a string → 'iv_hex:ciphertext_hex'."""
    iv = os.urandom(_IV_LENGTH)
    cipher = Cipher(algorithms.AES(_SECRET), modes.CBC(iv))
    encryptor = cipher.encryptor()

    # PKCS7 pad to AES block size
    padder = sym_padding.PKCS7(128).padder()
    padded = padder.update(plaintext.encode()) + padder.finalize()

    ct = encryptor.update(padded) + encryptor.finalize()
    return iv.hex() + ":" + ct.hex()


def decrypt_token(token: str) -> str:
    """Decrypt 'iv_hex:ciphertext_hex' → plaintext string."""
    iv_hex, ct_hex = token.split(":")
    iv = bytes.fromhex(iv_hex)
    ct = bytes.fromhex(ct_hex)

    cipher = Cipher(algorithms.AES(_SECRET), modes.CBC(iv))
    decryptor = cipher.decryptor()

    padded = decryptor.update(ct) + decryptor.finalize()

    unpadder = sym_padding.PKCS7(128).unpadder()
    plaintext = unpadder.update(padded) + unpadder.finalize()
    return plaintext.decode()
