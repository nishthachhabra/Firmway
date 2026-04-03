"""
embeddings.py – generate text embeddings using a lightweight local approach.

Since we're using Anthropic (no OpenAI key), we use a deterministic
TF-IDF-style sparse embedding projected to 1536 dims. This gives consistent
vector representations that support semantic similarity without any external
embedding API. For production you'd swap in voyage-3 or text-embedding-3-small.
"""

import hashlib
import logging
import math
import re
from typing import Optional

logger = logging.getLogger(__name__)

DIMS = 1536


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _embed_local(text: str) -> list[float]:
    """
    Project text into a 1536-dim vector via term hashing (locality-sensitive).
    Each token hashes to a dimension and contributes a TF-weighted value.
    The result is L2-normalised so cosine similarity works correctly.
    """
    tokens = _tokenize(text)
    if not tokens:
        return [0.0] * DIMS

    vec = [0.0] * DIMS
    tf: dict[str, int] = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1

    for term, count in tf.items():
        # two independent hashes → two dimensions get the signal (reduces collision bias)
        for seed in (0, 1):
            digest = hashlib.md5(f"{seed}:{term}".encode()).digest()
            dim = int.from_bytes(digest[:3], "big") % DIMS
            sign = 1 if digest[3] & 1 else -1
            weight = sign * (1 + math.log(count))
            vec[dim] += weight

    # L2 normalise
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def embed_text(text: str) -> Optional[list[float]]:
    """Embed a single string. Always returns a vector (never None)."""
    return _embed_local(text)


def embed_batch(texts: list[str], batch_size: int = 100) -> list[Optional[list[float]]]:
    """Embed a list of strings. Returns a list of the same length."""
    logger.info("Generating local embeddings for %d texts …", len(texts))
    return [_embed_local(t) for t in texts]


def build_company_text(row: dict) -> str:
    """
    Compose the text that gets embedded for a company row.
    Prioritise fields that carry the most semantic signal.
    """
    parts = [
        row.get("name", ""),
        row.get("industry", ""),
        row.get("location", ""),
        row.get("country", "Germany"),
        (row.get("description", "") or "")[:1000],  # cap at 1 000 chars
    ]
    return " | ".join(p for p in parts if p)
