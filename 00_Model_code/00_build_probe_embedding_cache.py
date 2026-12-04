#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-time (or when probe_summary.json changes): embed the probe candidate pool and save to disk.

Example (from repo root):
  python3 00_Model_code/00_build_probe_embedding_cache.py \\
    --json-file 01_probe_assets/probe_summary.json \\
    --category-file 01_probe_assets/category_map.json \\
    --device cuda \\
    --out 01_probe_assets/probe_embeddings_5k.npz
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys

logger = logging.getLogger(__name__)

RUNNER_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(RUNNER_DIR)
PROBE_DIR = os.path.join(REPO_ROOT, "01_probe_assets")


def _load_base_module():
    path = os.path.join(RUNNER_DIR, "01_social_mh_base.py")
    spec = importlib.util.spec_from_file_location("social_mh_base_cache_build", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description="Build probe embedding cache (.npz).")
    parser.add_argument(
        "--json-file",
        default=os.path.join(PROBE_DIR, "probe_summary.json"),
    )
    parser.add_argument(
        "--category-file",
        default=os.path.join(PROBE_DIR, "category_map.json"),
    )
    parser.add_argument(
        "--out",
        default=os.path.join(PROBE_DIR, "probe_embeddings_5k.npz"),
    )
    parser.add_argument("--max-candidates", type=int, default=5000)
    parser.add_argument("--model-name", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--embed-batch", type=int, default=128)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    emb_path = os.path.join(RUNNER_DIR, "00_embedding_cache_io.py")
    emb_spec = importlib.util.spec_from_file_location("embedding_cache_io", emb_path)
    emb_mod = importlib.util.module_from_spec(emb_spec)
    emb_spec.loader.exec_module(emb_mod)
    build_candidates_and_vectors = emb_mod.build_candidates_and_vectors
    build_meta = emb_mod.build_meta
    save_embedding_cache = emb_mod.save_embedding_cache

    mod = _load_base_module()
    logger.info("Building embeddings for: %s", args.json_file)
    candidates, candidate_source, vectors = build_candidates_and_vectors(
        mod=mod,
        json_file=args.json_file,
        category_file=args.category_file,
        max_candidates=args.max_candidates,
        model_name=args.model_name,
        device=args.device,
        embed_batch=args.embed_batch,
    )
    meta = build_meta(
        probe_json=args.json_file,
        category_file=args.category_file,
        max_candidates=args.max_candidates,
        model_name=args.model_name,
        embed_batch=args.embed_batch,
        candidate_source=candidate_source,
        n_tokens=len(candidates),
        embed_dim=int(vectors.shape[1]),
    )
    save_embedding_cache(args.out, candidates, vectors, meta)
    logger.info("Done. Use simulate with: --embedding-cache %s", args.out)


if __name__ == "__main__":
    main()
