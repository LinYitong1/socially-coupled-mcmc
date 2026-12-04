#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Save/load precomputed probe candidate embeddings for Model 4 v2 runs."""

from __future__ import annotations

import hashlib
import json
import logging
import os

logger = logging.getLogger(__name__)
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

RUNNER_DIR = os.path.dirname(os.path.abspath(__file__))


def meta_path_for(cache_npz: str) -> str:
    base, _ = os.path.splitext(cache_npz)
    return base + ".meta.json"


def file_fingerprint(path: Optional[str]) -> Optional[str]:
    """Content fingerprint (size + SHA-256); stable across rsync / HPC copies."""
    if not path or not os.path.isfile(path):
        return None
    st = os.stat(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return "%d|%s" % (int(st.st_size), digest.hexdigest())


def build_meta(
    probe_json: str,
    category_file: Optional[str],
    max_candidates: int,
    model_name: str,
    embed_batch: int,
    candidate_source: str,
    n_tokens: int,
    embed_dim: int,
) -> Dict[str, Any]:
    return {
        "version": 1,
        "probe_json": os.path.abspath(probe_json),
        "probe_fingerprint": file_fingerprint(probe_json),
        "category_file": os.path.abspath(category_file) if category_file else None,
        "category_fingerprint": file_fingerprint(category_file),
        "max_candidates": int(max_candidates),
        "model_name": str(model_name),
        "embed_batch": int(embed_batch),
        "normalize_embeddings": True,
        "candidate_source": str(candidate_source),
        "n_tokens": int(n_tokens),
        "embed_dim": int(embed_dim),
    }


def validate_meta(meta: Dict[str, Any], args: Any) -> None:
    """Raise ValueError if cache does not match current simulate arguments."""
    errors: List[str] = []

    if int(meta.get("max_candidates", -1)) != int(args.max_candidates):
        errors.append(
            "max_candidates cache=%s args=%s"
            % (meta.get("max_candidates"), args.max_candidates)
        )
    if str(meta.get("model_name")) != str(args.model_name):
        errors.append(
            "model_name cache=%s args=%s" % (meta.get("model_name"), args.model_name)
        )

    probe_fp = file_fingerprint(args.json_file)
    if meta.get("probe_fingerprint") and probe_fp is None:
        errors.append("probe_summary.json not found (needed only for cache verification)")
    elif meta.get("probe_fingerprint") and probe_fp != meta.get("probe_fingerprint"):
        errors.append("probe_summary.json changed since cache was built")

    cat_arg = getattr(args, "category_file", None)
    cat_fp = file_fingerprint(cat_arg) if cat_arg else None
    meta_cat_fp = meta.get("category_fingerprint")
    if meta_cat_fp != cat_fp:
        errors.append("category_map.json mismatch (cache vs current run)")

    if errors:
        raise ValueError(
            "Embedding cache stale or incompatible:\n  - "
            + "\n  - ".join(errors)
            + "\nRebuild with: python3 00_Model_code/00_build_probe_embedding_cache.py"
        )


class CachedVectorExtractor:
    """Drop-in replacement for VectorExtractor when vectors are precomputed."""

    def __init__(self, vector_by_token: Dict[str, np.ndarray]) -> None:
        self.vector_cache = vector_by_token

    def extract_vectors(self, tokens: List[Any]) -> List[Any]:
        missing = []
        for t in tokens:
            vec = self.vector_cache.get(t.token)
            if vec is None:
                missing.append(t.token)
            else:
                t.vector = vec
        if missing:
            raise KeyError(
                "Embedding cache missing %d tokens (first: %r). Rebuild cache."
                % (len(missing), missing[0])
            )
        return tokens


def build_candidates_and_vectors(
    mod: Any,
    json_file: str,
    category_file: Optional[str],
    max_candidates: int,
    model_name: str,
    device: str,
    embed_batch: int,
) -> Tuple[List[Any], str, np.ndarray]:
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    candidates, _, _, candidate_source = mod.build_candidates_from_json(
        data, max_candidates=max_candidates
    )
    if category_file:
        with open(category_file, "r", encoding="utf-8") as f:
            cat_map = json.load(f)
        candidates = mod.map_categories(candidates, cat_map)
    else:
        for t in candidates:
            t.category = t.category or "other"

    extractor = mod.VectorExtractor(
        model_name=model_name,
        device=device,
        batch_size=embed_batch,
        normalize_embeddings=True,
    )
    candidates = extractor.extract_vectors(candidates)
    vectors = np.stack([t.vector for t in candidates], axis=0).astype(np.float32)
    return candidates, candidate_source, vectors


def save_embedding_cache(
    cache_npz: str,
    candidates: List[Any],
    vectors: np.ndarray,
    meta: Dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(cache_npz)) or ".", exist_ok=True)
    tokens = np.array([t.token for t in candidates], dtype=object)
    probabilities = np.array([float(t.probability) for t in candidates], dtype=np.float64)
    categories = np.array([t.category or "other" for t in candidates], dtype=object)
    np.savez_compressed(
        cache_npz,
        tokens=tokens,
        probabilities=probabilities,
        categories=categories,
        vectors=vectors.astype(np.float32),
    )
    with open(meta_path_for(cache_npz), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    logger.info("Wrote cache: %s", cache_npz)
    logger.info("Wrote meta: %s", meta_path_for(cache_npz))


def load_embedding_cache(
    mod: Any,
    cache_npz: str,
    args: Any,
) -> Tuple[List[Any], CachedVectorExtractor, str]:
    meta_file = meta_path_for(cache_npz)
    if not os.path.isfile(cache_npz) or not os.path.isfile(meta_file):
        raise FileNotFoundError(
            "Embedding cache not found: %s (expected %s). Run 00_Model_code/00_build_probe_embedding_cache.py first."
            % (cache_npz, meta_file)
        )
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    validate_meta(meta, args)

    npz = np.load(cache_npz, allow_pickle=True)
    tokens = list(npz["tokens"])
    probabilities = npz["probabilities"]
    categories = list(npz["categories"])
    vectors = npz["vectors"]

    candidates: List[Any] = []
    vector_by_token: Dict[str, np.ndarray] = {}
    for i, tok in enumerate(tokens):
        vec = np.asarray(vectors[i], dtype=np.float32)
        candidates.append(
            mod.AnimalToken(
                token=str(tok),
                probability=float(probabilities[i]),
                vector=vec,
                category=str(categories[i]),
            )
        )
        vector_by_token[str(tok)] = vec

    extractor = CachedVectorExtractor(vector_by_token)
    candidate_source = str(meta.get("candidate_source", "cache"))
    logger.info(
        "Loaded embedding cache: %d tokens, dim=%d (no SentenceTransformer load)",
        len(candidates), int(vectors.shape[1]),
    )
    return candidates, extractor, candidate_source
