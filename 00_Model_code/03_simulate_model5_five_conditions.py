#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model 5 simulator for the five Experiment-2 conditions (per-condition T).

One Python process per prior row: the MiniLM embedding model is loaded once
and the candidate pool is embedded once; then ``5 x pairs_per_group`` dyads
are simulated in-process via :class:`SocialMHSampler` from
``01_social_mh_base.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import logging
import os
import random
import sys
from typing import Any, Dict, List, Optional, Set

import numpy as np

logger = logging.getLogger(__name__)

GROUP_ORDER = [
    "individual",
    "pair",
    "not_follow",
    "follow",
    "follow_the_leader",
]

RUNNER_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_MOD: Any = None


def _load_base_module():
    global _BASE_MOD
    if _BASE_MOD is not None:
        return _BASE_MOD
    path = os.path.join(RUNNER_DIR, "01_social_mh_base.py")
    spec = importlib.util.spec_from_file_location("social_mh_base_m4v2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _BASE_MOD = mod
    return mod


def _parse_forbid_categories(raw: str) -> Set[str]:
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    return set(vals) if vals else {"other"}


def _set_seeds(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


class _SharedExperimentContext:
    """Candidates + embedding model, built once per simulate invocation."""

    def __init__(self, mod: Any, args: argparse.Namespace) -> None:
        self.mod = mod
        self.args = args
        cache_path = getattr(args, "embedding_cache", None)

        if cache_path and str(cache_path).strip():
            emb_path = os.path.join(RUNNER_DIR, "00_embedding_cache_io.py")
            emb_spec = importlib.util.spec_from_file_location("embedding_cache_io", emb_path)
            emb_mod = importlib.util.module_from_spec(emb_spec)
            emb_spec.loader.exec_module(emb_mod)

            self.candidates, self.extractor, self.candidate_source = emb_mod.load_embedding_cache(
                mod, str(cache_path), args
            )
        else:
            with open(args.json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            candidates, _, _, self.candidate_source = mod.build_candidates_from_json(
                data, max_candidates=args.max_candidates
            )
            if args.category_file:
                with open(args.category_file, "r", encoding="utf-8") as f:
                    cat_map = json.load(f)
                candidates = mod.map_categories(candidates, cat_map)
            else:
                for t in candidates:
                    t.category = t.category or "other"

            self.extractor = mod.VectorExtractor(
                model_name=args.model_name,
                device=args.device,
                batch_size=args.embed_batch,
                normalize_embeddings=True,
            )
            self.candidates = self.extractor.extract_vectors(candidates)
            logger.info(
                "Shared pool ready: %d candidates (source=%s), device=%s",
                len(self.candidates), self.candidate_source, args.device,
            )

        self.forbid_categories = _parse_forbid_categories(args.forbid_categories)
        if cache_path and str(cache_path).strip():
            logger.info(
                "Shared pool ready: %d candidates (source=%s), from cache",
                len(self.candidates), self.candidate_source,
            )


def _omega_follow(args: argparse.Namespace) -> float:
    """Single Follow coupling strength (both speakers use ``weight`` in follow strategy)."""
    return float(args.weight_follower_follow)


def _dyad_settings(group_name: str, args: argparse.Namespace) -> Dict[str, Any]:
    if group_name == "individual":
        return {
            "mode": "individual",
            "temperature": float(args.T_individual),
            "p_anchor": 0.0,
            "strategy": "neutral",
            "weight": 1.0,
            "w_base": 1.0,
            "leader": "A",
        }
    if group_name == "pair":
        return {
            "mode": "pair",
            "temperature": float(args.T_pair),
            "p_anchor": float(args.p_anchor_pair),
            "strategy": "neutral",
            "weight": 1.0,
            "w_base": float(args.w_base),
            "leader": "A",
        }
    if group_name == "not_follow":
        return {
            "mode": "pair",
            "temperature": float(args.T_not_follow),
            "p_anchor": float(args.p_anchor_not_follow),
            "strategy": "not_follow",
            "weight": float(args.anti_omega),
            "w_base": 1.0,
            "leader": "A",
        }
    if group_name == "follow":
        return {
            "mode": "pair",
            "temperature": float(args.T_follow),
            "p_anchor": float(args.p_anchor_follow),
            "strategy": "follow",
            "weight": _omega_follow(args),
            "w_base": 1.0,
            "leader": "A",
        }
    if group_name == "follow_the_leader":
        return {
            "mode": "pair",
            "temperature": float(args.T_ftl),
            "p_anchor": float(args.p_anchor_ftl),
            "strategy": "follow_the_leader",
            "weight": float(args.weight_follower_ftl),
            "w_base": float(args.weight_leader_ftl),
            "leader": "A",
        }
    raise ValueError("Unknown group: %s" % group_name)


def _run_dyad_inprocess(
    ctx: _SharedExperimentContext,
    group_name: str,
    seed: int,
    quiet: bool,
) -> Dict[str, Any]:
    mod = ctx.mod
    args = ctx.args
    settings = _dyad_settings(group_name, args)
    _set_seeds(seed)

    sampler = mod.SocialMHSampler(
        vector_extractor=ctx.extractor,
        temperature=settings["temperature"],
        sigma_global=float(args.sigma_global),
        p_global=float(args.p_global),
        p_anchor=settings["p_anchor"],
        n_clusters=int(args.n_clusters),
        eps=float(args.eps),
        random_state=int(seed),
        forbid_categories=ctx.forbid_categories,
        forbid_init_and_output=True,
    )
    sampler.strategy = settings["strategy"]
    sampler.weight = float(settings["weight"])
    sampler.w_base = float(settings["w_base"])
    sampler.leader = settings["leader"]

    tokens = list(ctx.candidates)
    stdout_ctx = (
        contextlib.redirect_stdout(io.StringIO())
        if quiet
        else contextlib.nullcontext()
    )
    with stdout_ctx:
        samples, _trace, event_records, _ = sampler.sample(
            tokens,
            n_turns=int(args.n_turns),
            burn_in_turns=int(args.burn_in),
            keep_trace=False,
            mode=settings["mode"],
        )

    a_tokens = [t.token for t in samples["A"]]
    b_tokens = [t.token for t in samples["B"]]
    if not a_tokens and not b_tokens:
        raise RuntimeError(
            "Simulation produced no samples for group '%s' (seed=%s)." % (group_name, seed)
        )
    return {
        "events_A": event_records.get("events_A", []),
        "events_B": event_records.get("events_B", []),
        "samples_A": a_tokens,
        "samples_B": b_tokens,
    }


def _collect_pair_group_runs_inprocess(
    group_name: str,
    ctx: _SharedExperimentContext,
    seed_base: int,
    output_dir: Optional[str],
    pairs_per_group: int,
    quiet: bool,
    write_files: bool,
) -> List[Dict]:
    results: List[Dict] = []
    if write_files and output_dir:
        os.makedirs(output_dir, exist_ok=True)
    for rep_idx in range(pairs_per_group):
        seed = seed_base + rep_idx
        result = _run_dyad_inprocess(ctx, group_name, seed, quiet=quiet)
        if write_files and output_dir:
            out_file = os.path.join(output_dir, "%s_%03d.json" % (group_name, rep_idx))
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate Model 5 across the five Experiment-2 conditions."
    )
    parser.add_argument("json_file")
    parser.add_argument("--category-file", type=str, default=None)
    parser.add_argument("--pairs-per-group", type=int, default=29)
    parser.add_argument("--seed", type=int, default=1)

    parser.add_argument("--max-candidates", type=int, default=5000)
    parser.add_argument("--model-name", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--embed-batch", type=int, default=128)

    parser.add_argument("--sigma-global", type=float, required=True)
    parser.add_argument("--p-global", type=float, required=True)

    parser.add_argument("--T-individual", type=float, required=True)
    parser.add_argument("--T-pair", type=float, required=True)
    parser.add_argument("--T-not-follow", type=float, required=True)
    parser.add_argument("--T-follow", type=float, required=True)
    parser.add_argument("--T-ftl", type=float, required=True)

    parser.add_argument("--w-base", type=float, required=True)
    parser.add_argument("--anti-omega", type=float, required=True)

    parser.add_argument("--p-anchor-pair", type=float, required=True)
    parser.add_argument("--p-anchor-not-follow", type=float, required=True)
    parser.add_argument("--p-anchor-follow", type=float, required=True)
    parser.add_argument("--p-anchor-ftl", type=float, required=True)

    parser.add_argument(
        "--weight-follower-follow",
        type=float,
        required=True,
        help="omega_follow: category coupling in Follow (both speakers).",
    )
    parser.add_argument(
        "--weight-leader-follow",
        type=float,
        default=1.0,
        help="Legacy CLI slot; not used by follow strategy (kept for old prior rows).",
    )
    parser.add_argument("--weight-follower-ftl", type=float, required=True)
    parser.add_argument("--weight-leader-ftl", type=float, required=True)

    parser.add_argument("--n-clusters", type=int, default=8)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--forbid-categories", type=str, default="other")
    parser.add_argument("--n-turns", type=int, default=100)
    parser.add_argument("--burn-in", type=int, default=20)

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-dyad stdout from social_mh_base.",
    )
    parser.add_argument(
        "--save-pair-details",
        action="store_true",
        default=True,
        help="Persist pair-level JSON under pair_detail_dir.",
    )
    parser.add_argument(
        "--no-save-pair-details",
        dest="save_pair_details",
        action="store_false",
    )
    parser.add_argument(
        "--embedding-cache",
        type=str,
        default=None,
        help="Path to .npz from 00_build_probe_embedding_cache.py (skips MiniLM load/encode).",
    )
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s: %(message)s",
    )

    out_dir = os.path.dirname(args.out_json) or "."
    pair_detail_index: Dict[str, List[str]] = {}
    pair_detail_payloads: Dict[str, List[Dict]] = {}
    detail_root: Optional[str] = None

    logger.info("Engine: in-process (1 model load + 1 embed per prior row)")
    mod = _load_base_module()
    ctx = _SharedExperimentContext(mod, args)
    if args.save_pair_details:
        summary_stem = os.path.splitext(os.path.basename(args.out_json))[0]
        detail_root = os.path.join(out_dir, "%s_pair_details" % summary_stem)
        os.makedirs(detail_root, exist_ok=True)
        base_output_dir: Optional[str] = detail_root
    else:
        base_output_dir = None

    for group_idx, group_name in enumerate(GROUP_ORDER):
        group_seed = args.seed + (group_idx + 1) * 1000
        group_output_dir = (
            os.path.join(base_output_dir, group_name) if base_output_dir else None
        )
        pair_runs = _collect_pair_group_runs_inprocess(
            group_name=group_name,
            ctx=ctx,
            seed_base=group_seed,
            output_dir=group_output_dir,
            pairs_per_group=args.pairs_per_group,
            quiet=args.quiet,
            write_files=args.save_pair_details,
        )
        pair_detail_payloads[group_name] = pair_runs
        if args.save_pair_details and group_output_dir:
            pair_detail_index[group_name] = [
                os.path.join(group_output_dir, "%s_%03d.json" % (group_name, rep_idx))
                for rep_idx in range(args.pairs_per_group)
            ]
        logger.info("  done %-20s (%d dyads)", group_name, args.pairs_per_group)

    payload = {
        "model_id": 5,
        "model": "model5_instruction_sensitive_per_condition_T_wide",
        "groups": GROUP_ORDER,
        "pairs_per_group": args.pairs_per_group,
        "parameters": {
            "sigma_global": args.sigma_global,
            "p_global": args.p_global,
            "T_individual": args.T_individual,
            "T_pair": args.T_pair,
            "T_not_follow": args.T_not_follow,
            "T_follow": args.T_follow,
            "T_ftl": args.T_ftl,
            "w_base": args.w_base,
            "anti_omega": args.anti_omega,
            "p_anchor_pair": args.p_anchor_pair,
            "p_anchor_not_follow": args.p_anchor_not_follow,
            "p_anchor_follow": args.p_anchor_follow,
            "p_anchor_ftl": args.p_anchor_ftl,
            "omega_follow": args.weight_follower_follow,
            "weight_follower_follow": args.weight_follower_follow,
            "weight_follower_ftl": args.weight_follower_ftl,
            "weight_leader_ftl": args.weight_leader_ftl,
            "max_candidates": args.max_candidates,
            "n_turns": args.n_turns,
            "burn_in": args.burn_in,
            "seed": args.seed,
        },
        "pair_details": pair_detail_payloads,
        "pair_detail_dir": detail_root,
        "pair_detail_files": pair_detail_index,
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Saved Model 5 experiment summary to '%s'", args.out_json)


if __name__ == "__main__":
    main()
