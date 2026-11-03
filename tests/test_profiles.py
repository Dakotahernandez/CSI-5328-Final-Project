"""Profile derivation."""

from __future__ import annotations

import pytest

from unnamed.config import load_config
from unnamed.embed import profiles


def _chunking(**overrides):
    cfg = load_config()
    return cfg.chunking.model_copy(update=overrides)


def test_same_config_same_hash():
    assert profiles.compute_chunk_profile(_chunking()) == profiles.compute_chunk_profile(
        _chunking()
    )


def test_profile_is_12_hex_chars():
    p = profiles.compute_chunk_profile(_chunking())
    assert len(p) == 12
    int(p, 16)  # raises if not hex


@pytest.mark.parametrize(
    "field, value",
    [
        ("version", 99),
        ("target_tokens", 256),
        ("overlap_tokens", 40),
        ("min_tokens", 32),
        ("max_tokens", 2048),
    ],
)
def test_any_boundary_affecting_field_changes_hash(field, value):
    base = profiles.compute_chunk_profile(_chunking())
    changed = profiles.compute_chunk_profile(_chunking(**{field: value}))
    assert base != changed, f"changing {field} must change the chunk profile"


def test_non_boundary_fields_do_not_change_hash():
    """Boundary-preference booleans do not enter the hash."""
    base = profiles.compute_chunk_profile(_chunking())
    same = profiles.compute_chunk_profile(_chunking(prefer_paragraph_boundaries=False))
    assert base == same


def test_embed_profile_is_readable_and_dim_qualified():
    cfg = load_config()
    p = profiles.compute_embed_profile(cfg.embedding)
    assert p == "all-MiniLM-L6-v2-384"


def test_embed_profile_changes_with_dim():
    cfg = load_config()
    other = cfg.embedding.model_copy(update={"dim": 768})
    assert profiles.compute_embed_profile(cfg.embedding) != profiles.compute_embed_profile(other)


def test_chunk_id_format():
    assert profiles.make_chunk_id("ca5-001", "abc123def456", 7) == "ca5-001:abc123def456:0007"


def test_index_filenames_pair_both_profiles():
    f = profiles.index_filename("aaa", "bbb")
    m = profiles.index_idmap_filename("aaa", "bbb")
    assert f == "index_aaa_bbb.faiss"
    assert m.startswith("index_aaa_bbb.")
