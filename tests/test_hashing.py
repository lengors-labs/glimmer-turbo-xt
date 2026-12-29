"""Tests for SHA-256 hashing helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

from glimmer_turbo_xt.hashing import sha256_bytes, sha256_file, sha256_json


def test_sha256_bytes_matches_known_vector() -> None:
    assert (
        sha256_bytes(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert sha256_bytes(b"") == hashlib.sha256(b"").hexdigest()


def test_sha256_file_matches_bytes_for_binary_content(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 5000
    path = tmp_path / "payload.bin"
    path.write_bytes(payload)

    assert sha256_file(path) == sha256_bytes(payload)
    assert len(sha256_file(path)) == 64


def test_sha256_json_is_canonical_across_key_order() -> None:
    first = sha256_json({"b": [2, 3], "a": 1})
    second = sha256_json({"a": 1, "b": [2, 3]})

    assert first == second == sha256_bytes(b'{"a":1,"b":[2,3]}')


def test_sha256_json_distinguishes_values_and_preserves_unicode() -> None:
    assert sha256_json({"name": "café"}) != sha256_json({"name": "cafe"})
    assert sha256_json(None) == sha256_bytes(b"null")
