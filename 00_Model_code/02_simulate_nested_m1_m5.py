#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Five-condition simulator for nested Models M1–M5 (moderate priors, same engine).

Uses the same in-process path as 03_simulate_model5_five_conditions.py (shared embedding cache).
Set --comparison-model to m1 | m2 | m3 | m4 | m5.
  m4: instruction-sensitive, shared T (full social weights)
  m5: instruction-sensitive, per-condition T
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import sys
from typing import Any, Dict, List

import importlib.util

logger = logging.getLogger(__name__)

_ENGINE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_simulate_model5_five_conditions.py")
_engine_spec = importlib.util.spec_from_file_location("engine_model5", _ENGINE_FILE)
eng = importlib.util.module_from_spec(_engine_spec)
_engine_spec.loader.exec_module(eng)

GROUP_ORDER = eng.GROUP_ORDER

_GROUP_SEED_STEP = 1000


def _temperature_shared(args: argparse.Namespace) -> float:
    ts = getattr(args, "T_shared", None)
    if ts is not None:
        return float(ts)
    return float(args.T_pair)


def _p_anchor_for_group(args: argparse.Namespace, group_name: str) -> float:
    g = group_name.replace("-", "_")
    if g == "follow_the_leader":
        return float(args.p_anchor_ftl)
    key = "p_anchor_%s" % g
    return float(getattr(args, key))


def _group_attr(args: argparse.Namespace, prefix: str, group_name: str) -> float:
    if prefix == "T" and group_name == "follow_the_leader":
        val = getattr(args, "T_ftl", None)
        if val is not None:
            return float(val)
    key = "%s_%s" % (prefix, group_name)
    val = getattr(args, key.replace("-", "_"), None)
    if val is not None:
        return float(val)
    return float(getattr(args, prefix))


def _dyad_settings_comparison(
    group_name: str, args: argparse.Namespace, comparison_model: str
) -> Dict[str, Any]:
    cm = comparison_model.lower()
    if cm == "m1":
        return {
            "mode": "individual",
            "temperature": float(args.T_individual),
            "sigma_global": _group_attr(args, "sigma_global", group_name),
            "p_global": _group_attr(args, "p_global", group_name),
            "p_anchor": 0.0,
            "strategy": "neutral",
            "weight": 1.0,
            "w_base": 1.0,
            "leader": "A",
        }

    if cm == "m2":
        return {
            "mode": "individual",
            "temperature": _group_attr(args, "T", group_name),
            "sigma_global": _group_attr(args, "sigma_global", group_name),
            "p_global": _group_attr(args, "p_global", group_name),
            "p_anchor": 0.0,
            "strategy": "neutral",
            "weight": 1.0,
            "w_base": 1.0,
            "leader": "A",
        }

    if cm == "m3":
        t_shared = _temperature_shared(args)
        if group_name == "individual":
            return {
                "mode": "individual",
                "temperature": t_shared,
                "sigma_global": float(args.sigma_global),
                "p_global": float(args.p_global),
                "p_anchor": 0.0,
                "strategy": "neutral",
                "weight": 1.0,
                "w_base": 1.0,
                "leader": "A",
            }
        w_pos = float(args.w_base)
        if group_name == "pair":
            return {
                "mode": "pair",
                "temperature": t_shared,
                "sigma_global": float(args.sigma_global),
                "p_global": float(args.p_global),
                "p_anchor": _p_anchor_for_group(args, group_name),
                "strategy": "neutral",
                "weight": 1.0,
                "w_base": w_pos,
                "leader": "A",
            }
        if group_name == "not_follow":
            return {
                "mode": "pair",
                "temperature": t_shared,
                "sigma_global": float(args.sigma_global),
                "p_global": float(args.p_global),
                "p_anchor": _p_anchor_for_group(args, group_name),
                "strategy": "not_follow",
                "weight": float(args.anti_omega),
                "w_base": 1.0,
                "leader": "A",
            }
        if group_name == "follow":
            return {
                "mode": "pair",
                "temperature": t_shared,
                "sigma_global": float(args.sigma_global),
                "p_global": float(args.p_global),
                "p_anchor": _p_anchor_for_group(args, group_name),
                "strategy": "follow",
                "weight": w_pos,
                "w_base": 1.0,
                "leader": "A",
            }
        if group_name == "follow_the_leader":
            return {
                "mode": "pair",
                "temperature": t_shared,
                "sigma_global": float(args.sigma_global),
                "p_global": float(args.p_global),
                "p_anchor": _p_anchor_for_group(args, group_name),
                "strategy": "follow_the_leader",
                "weight": w_pos,
                "w_base": w_pos,
                "leader": "A",
            }

    if cm in ("m4", "m5"):
        base = eng._dyad_settings(group_name, args)
        base["sigma_global"] = float(args.sigma_global)
        base["p_global"] = float(args.p_global)
        if cm == "m4":
            base["temperature"] = _temperature_shared(args)
        return base

    raise ValueError("Unknown comparison-model: %s" % comparison_model)


def _run_dyad_inprocess(
    ctx: eng._SharedExperimentContext,
    group_name: str,
    seed: int,
    quiet: bool,
    comparison_model: str,
) -> Dict[str, Any]:
    mod = ctx.mod
    args = ctx.args
    settings = _dyad_settings_comparison(group_name, args, comparison_model)
    eng._set_seeds(seed)

    sampler = mod.SocialMHSampler(
        vector_extractor=ctx.extractor,
        temperature=settings["temperature"],
        sigma_global=float(settings["sigma_global"]),
        p_global=float(settings["p_global"]),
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
        contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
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
            "Simulation produced no samples for group '%s' (seed=%s, model=%s)."
            % (group_name, seed, comparison_model)
        )
    return {
        "events_A": event_records.get("events_A", []),
        "events_B": event_records.get("events_B", []),
        "samples_A": a_tokens,
        "samples_B": b_tokens,
    }


def _collect_pair_group_runs_inprocess(
    group_name: str,
    ctx: eng._SharedExperimentContext,
    seed_base: int,
    output_dir: str | None,
    pairs_per_group: int,
    quiet: bool,
    write_files: bool,
    comparison_model: str,
) -> List[Dict]:
    results: List[Dict] = []
    for rep_idx in range(pairs_per_group):
        seed = seed_base + rep_idx
        result = _run_dyad_inprocess(
            ctx, group_name, seed, quiet, comparison_model
        )
        results.append(result)
        if write_files and output_dir:
            os.makedirs(output_dir, exist_ok=True)
            out_path = os.path.join(output_dir, "%s_%03d.json" % (group_name, rep_idx))
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
    return results


def _add_group_hy_args(parser: argparse.ArgumentParser) -> None:
    """Per-condition sigma/p overrides for M2 (T_* use main --T-* flags only)."""
    for g in GROUP_ORDER:
        parser.add_argument("--sigma-global-%s" % g, type=float, default=None)
        parser.add_argument("--p-global-%s" % g, type=float, default=None)


def _fill_group_defaults(args: argparse.Namespace) -> None:
    for g in GROUP_ORDER:
        gk = g.replace("-", "_")
        s_key = "sigma_global_%s" % gk
        p_key = "p_global_%s" % gk
        if getattr(args, s_key, None) is None:
            setattr(args, s_key, args.sigma_global)
        if getattr(args, p_key, None) is None:
            setattr(args, p_key, args.p_global)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate nested M1–M5 comparison (5 conditions, wide prior row)."
    )
    parser.add_argument("json_file")
    parser.add_argument(
        "--comparison-model",
        choices=["m1", "m2", "m3", "m4", "m5"],
        required=True,
    )
    parser.add_argument("--category-file", type=str, default=None)
    parser.add_argument("--pairs-per-group", type=int, default=29)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--T-shared", type=float, default=None, dest="T_shared")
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
    parser.add_argument("--w-base", type=float, default=10.0)
    parser.add_argument("--anti-omega", type=float, default=0.45)
    parser.add_argument("--p-anchor-pair", type=float, default=0.5)
    parser.add_argument("--p-anchor-not-follow", type=float, default=0.5)
    parser.add_argument("--p-anchor-follow", type=float, default=0.5)
    parser.add_argument("--p-anchor-ftl", type=float, default=0.5)
    parser.add_argument("--weight-follower-follow", type=float, default=20.0)
    parser.add_argument("--weight-leader-follow", type=float, default=1.0)
    parser.add_argument("--weight-follower-ftl", type=float, default=20.0)
    parser.add_argument("--weight-leader-ftl", type=float, default=10.0)
    parser.add_argument("--n-clusters", type=int, default=8)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--forbid-categories", type=str, default="other")
    parser.add_argument("--n-turns", type=int, default=100)
    parser.add_argument("--burn-in", type=int, default=20)
    parser.add_argument("--embedding-cache", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--save-pair-details", action="store_true", default=False)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    _add_group_hy_args(parser)
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s: %(message)s",
    )
    _fill_group_defaults(args)

    if args.pairs_per_group >= _GROUP_SEED_STEP:
        raise ValueError(
            "pairs_per_group (%s) must be < %s for non-overlapping dyad seeds."
            % (args.pairs_per_group, _GROUP_SEED_STEP)
        )

    cm = args.comparison_model.lower()
    model_labels = {
        "m1": "model1_baseline_sampling",
        "m2": "model2_social_influence_sampling",
        "m3": "model3_instruction_insensitive_social_anchor_sampling",
        "m4": "model4_instruction_sensitive_shared_T_wide",
        "m5": "model5_instruction_sensitive_per_condition_T_wide",
    }

    out_dir = os.path.dirname(args.out_json) or "."
    mod = eng._load_base_module()
    ctx = eng._SharedExperimentContext(mod, args)
    pair_detail_payloads: Dict[str, List[Dict]] = {}

    logger.info("Engine: comparison wide | model=%s | in-process", cm)
    for group_idx, group_name in enumerate(GROUP_ORDER):
        group_seed = args.seed + (group_idx + 1) * _GROUP_SEED_STEP
        pair_runs = _collect_pair_group_runs_inprocess(
            group_name=group_name,
            ctx=ctx,
            seed_base=group_seed,
            output_dir=None,
            pairs_per_group=args.pairs_per_group,
            quiet=args.quiet,
            write_files=args.save_pair_details,
            comparison_model=cm,
        )
        pair_detail_payloads[group_name] = pair_runs
        logger.info("  done %-20s (%d dyads)", group_name, args.pairs_per_group)

    payload = {
        "comparison_model": cm,
        "model": model_labels[cm],
        "engine": "inprocess_shared_pool",
        "groups": GROUP_ORDER,
        "pairs_per_group": args.pairs_per_group,
        "parameters": vars(args),
        "pair_details": pair_detail_payloads,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Saved comparison summary to '%s'", args.out_json)


if __name__ == "__main__":
    main()
