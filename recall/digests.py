"""Validation for the canonical spelling of content digests."""


def is_sha256_hex(value: str) -> bool:
    """True for exactly 64 lower case hexadecimal characters, the one digest spelling stored."""
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)
