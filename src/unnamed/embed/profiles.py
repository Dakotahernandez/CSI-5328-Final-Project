"""Chunk and embed profiles.

Two orthogonal profiles identify every vector:

- ``chunk_profile`` — hash of the chunking configuration. Two chunking arms
  produce disjoint chunk rows that coexist in the same tables.
- ``embed_profile`` — human-readable id of the embedding configuration. Two
  embedding models produce coexisting vectors over the same chunks.

The pair fully identifies (chunking arm x embedding arm). ``chunk_id`` embeds
the chunk profile, so ``(chunk_id, embed_profile)`` on the vectors table is
globally unique across both dimensions.

These functions are the ONLY place either profile may be constructed. Anything
else formatting a profile string is a bug.
"""

from __future__ import annotations

import hashlib

from unnamed.config import ChunkingConfig, EmbeddingConfig

# Length of the chunk-profile hex prefix.
_CHUNK_PROFILE_LEN = 12


def compute_chunk_profile(chunking: ChunkingConfig) -> str:
    """Derive the chunk profile from every parameter that changes chunk
    boundaries.

    Identical text chunked differently must never share a profile -- that is
    the entire point of the profile.
    """
    blob = "|".join(
        str(part)
        for part in (
            chunking.version,
            chunking.target_tokens,
            chunking.overlap_tokens,
            chunking.min_tokens,
            chunking.max_tokens,
        )
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:_CHUNK_PROFILE_LEN]


def compute_embed_profile(embedding: EmbeddingConfig) -> str:
    """Human-readable embedding profile: model basename plus dimension.

    Readable on purpose — it appears in index filenames and run records, and
    ``all-MiniLM-L6-v2-384`` is auditable where a hash is not. Dimension is
    included so a model swapped under a stable name with a different dim can
    never silently collide.
    """
    slug = embedding.model.rsplit("/", 1)[-1]
    return f"{slug}-{embedding.dim}"


def make_chunk_id(case_id: str, chunk_profile: str, chunk_index: int) -> str:
    """Chunk id format: globally unique across chunk profiles."""
    return f"{case_id}:{chunk_profile}:{chunk_index:04d}"


def index_filename(chunk_profile: str, embed_profile: str) -> str:
    """FAISS index filename for one (chunking arm x embedding arm) pair."""
    return f"index_{chunk_profile}_{embed_profile}.faiss"


def index_idmap_filename(chunk_profile: str, embed_profile: str) -> str:
    """Sidecar row_id -> chunk_id map; loaded and length-checked with the index."""
    return f"index_{chunk_profile}_{embed_profile}.idmap.json"
