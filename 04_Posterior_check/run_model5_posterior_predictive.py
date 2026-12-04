#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model 5 independent posterior predictive simulations (PPC).

This is the *independent re-simulation* stage described in the paper:

    "Each accepted draw from the Model 5 rejection ABC was re-simulated to
     produce a posterior predictive distribution over each of the 10
     condition-level summary statistics."

It takes the 150 accepted posterior parameter draws exported from the
``abc()`` fit in ``Model5_rejection_abc.R`` (``fit$unadj.values`` + the
original simulation IDs) and runs a *new*, independent simulation of all
five Experiment-2 conditions for each draw.  The 16 model parameters are
never re-drawn and never adjusted; only the random seeds are new.

Engine reuse (no model mechanism is modified):
  * ``00_Model_code/01_social_mh_base.py``  -> ``SocialMHSampler``
  * ``00_Model_code/03_simulate_model5_five_conditions.py``
        -> ``_SharedExperimentContext``, ``_dyad_settings``,
           ``_run_dyad_inprocess``, ``_collect_pair_group_runs_inprocess``,
           ``GROUP_ORDER``, ``_set_seeds``
  * ``00_Model_code/00_embedding_cache_io.py``
        -> ``load_embedding_cache`` / ``validate_meta``

The precomputed embeddings in ``01_probe_assets/probe_embeddings_5k.npz``
(+ ``.meta.json``) are loaded ONCE in the parent process and shared by every
simulation.  No ``SentenceTransformer`` is instantiated, no animal name is
re-encoded and no language model is downloaded.  Before the run the cache
metadata is validated against ``probe_summary.json`` and
``category_map.json``; the cache files themselves are only read, never
written.

Summary statistics are a faithful port of the project's
``00_Model_code/pair_summary_lib.R`` (``summarize_pair_detail``, latency_cap
= 1000) and ``run_simulation_model5_narrow_prior.R``
(``flatten_payload_v2``).  ``--raw-events-out`` can dump raw pair events for
R cross-validation of that port.

Usage (from the repository root):

    python3 04_Posterior_check/run_model5_posterior_predictive.py

Outputs (all under 04_Posterior_check/):
    model5_posterior_predictive_simulations.csv   21,750 rows (150*5*29)
    model5_posterior_predictive_summary.csv      150 rows (10 stats / draw)
    ppc_partial/                                per-draw checkpoints
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import statistics
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Keep BLAS/OpenMP from oversubscribing when several worker processes are used.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

logger = logging.getLogger("model5_ppc")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
MODEL_CODE_DIR = os.path.join(REPO_ROOT, "00_Model_code")
ASSETS_DIR = os.path.join(REPO_ROOT, "01_probe_assets")

# ---------------------------------------------------------------------------
# Frozen simulation settings (identical to the Model 5 reference table).
# ---------------------------------------------------------------------------
PAIRS_PER_GROUP = 29
N_TURNS = 100
BURN_IN = 20
LATENCY_CAP = 1000
MAX_CANDIDATES = 5000
N_CLUSTERS = 8
EPS = 1e-12
FORBID_CATEGORIES = "other"
MODEL_NAME = "all-MiniLM-L6-v2"
DEVICE = "cpu"
EMBED_BATCH = 128

# New, independent, reproducible seeds.  They are disjoint from every seed
# used by the 3,000 original reference-table simulations (checked at startup).
PPC_SEED_BASE = 2026120300
PPC_SEED_STRIDE = 100000

PARAM_COLS = [
    "sigma_global", "p_global",
    "T_individual", "T_pair", "T_not_follow", "T_follow", "T_ftl",
    "w_base", "anti_omega",
    "p_anchor_pair", "p_anchor_not_follow", "p_anchor_follow", "p_anchor_ftl",
    "weight_follower_follow", "weight_follower_ftl", "weight_leader_ftl",
]

GROUP_ORDER = [
    "individual", "pair", "not_follow", "follow", "follow_the_leader",
]

STAT_COLS = [
    "individual_n_unique_mean", "pair_n_unique_mean", "not_follow_n_unique_mean",
    "follow_n_unique_mean", "follow_the_leader_n_unique_mean",
    "individual_FOP_mean", "pair_FOP_mean", "not_follow_FOP_mean",
    "follow_FOP_mean", "follow_the_leader_FOP_mean",
]

STAY_VALUES = {"<PASS>", "PASS", "stay", "STAY", ""}

# Populated once in the parent process; inherited by forked workers.
_CTX: Any = None
_SIM5: Any = None
_BASE: Any = None
_SHARED: Any = None
_CFG: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Module loading (always the project's own files)
# ---------------------------------------------------------------------------
def _load_module(name: str, path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load %s from %s" % (name, path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_project_modules() -> Tuple[Any, Any, Any]:
    sim5 = _load_module("model5_five_conditions_ppc",
                        os.path.join(MODEL_CODE_DIR, "03_simulate_model5_five_conditions.py"))
    cache_io = _load_module("embedding_cache_io_ppc",
                            os.path.join(MODEL_CODE_DIR, "00_embedding_cache_io.py"))
    base = sim5._load_base_module()   # 01_social_mh_base.py
    return sim5, cache_io, base


# ---------------------------------------------------------------------------
# Exact-equivalence performance optimisation of SocialMHSampler._prepare()
#
# Profiling one dyad (CPU, OMP_NUM_THREADS=1):
#   _prepare            0.91 s  (K-means 0.46 s; 5000x5000 d2 + K_global 0.25 s)
#   _retrieval_step     0.53 s  (category-bias re-built 4,376 times -> 0.31 s)
#
# The optimisations below remove the redundant work WITHOUT changing any
# number the sampler sees.  Verified bit-for-bit identical token sequences
# and event records for all five conditions and multiple seeds.
#
#  * d2 (5000x5000 semantic distance matrix) is computed ONCE from the
#    already-saved embeddings and shared by every simulation.
#  * K_global / Q_global depend only on sigma_global, which is constant
#    within a posterior draw -> built ONCE per draw, reused by its 145 pairs.
#  * pi_T depends only on the per-condition temperature -> cached per draw.
#  * Q_local / Q_mix rows are computed on demand and cached; the full
#    5000x5000 Q_local and Q_mix matrices are never materialised.
#  * category masks are precomputed once (the original compared a 5,000-row
#    object-dtype string array on every proposal).
#  * K-means keeps n_clusters=8, n_init=10 and random_state=per-dyad seed,
#    so cluster labels and the random-seed mechanism are unchanged.
#  * CUDA / MPS / Numba were considered but rejected: a different K-means or
#    BLAS backend would change cluster labels / float32 rounding and hence
#    break exact equivalence with the published simulator.
# ---------------------------------------------------------------------------
class SharedPrep:
    """Read-only quantities shared by all 21,750 dyads (built once, in parent)."""

    def __init__(self, candidates: List[Any], base: Any) -> None:
        self.tokens = list(candidates)
        self.E = np.asarray([t.vector for t in self.tokens], dtype=np.float32)
        # Exact same helper the original sampler uses, called exactly once.
        self.d2 = base.SocialMHSampler._build_squared_distances(self.E, "rbf-cosine")
        self.cats = np.array([t.category or "other" for t in self.tokens], dtype=object)
        self.probs = np.array([max(t.probability, 1e-20) for t in self.tokens],
                              dtype=np.float64)
        self.logp = np.log(self.probs)
        self.N = len(self.tokens)
        self._cat_masks: Dict[str, np.ndarray] = {}
        for c in set(str(x) for x in self.cats):
            self._cat_masks[c] = (self.cats == c)
        self._piT: Dict[float, np.ndarray] = {}
        self._weight_vectors: Dict[Tuple[str, float], np.ndarray] = {}

    def cat_mask(self, category: Any) -> Optional[np.ndarray]:
        if category is None:
            return None
        return self._cat_masks.get(str(category))

    def weight_vector(self, category: Any, omega: float) -> np.ndarray:
        """Cache the float64 weight array (was rebuilt on every proposal)."""
        key = (str(category), float(omega))
        w = self._weight_vectors.get(key)
        if w is None:
            w = np.ones(self.N, dtype=np.float64)
            mask = self.cat_mask(category)
            if mask is not None:
                w[mask] = float(omega)
            self._weight_vectors[key] = w
        return w

    def pi_T(self, temperature: float) -> np.ndarray:
        key = float(temperature)
        if key not in self._piT:
            logp = self.logp / key
            ex = np.exp(logp - np.max(logp))
            self._piT[key] = (ex / ex.sum()).astype(np.float32)
        return self._piT[key]


class DrawKernel:
    """Global proposal kernel for ONE posterior draw (145 pairs share it)."""

    def __init__(self, shared: SharedPrep, sigma_global: float, p_global: float) -> None:
        self.shared = shared
        self.p_global = float(p_global)
        sigma2 = (float(sigma_global) ** 2) + 1e-12
        K = np.exp(-shared.d2 / (2.0 * sigma2)).astype(np.float32)
        np.fill_diagonal(K, 0.0)
        self.K = K
        # _normalize_rows() in 01_social_mh_base.py uses (rowsum + 1e-12).
        self.qg_div = K.sum(axis=1) + 1e-12


def new_fast_sampler(base: Any, shared: SharedPrep, kernel: DrawKernel,
                     **kwargs: Any) -> Any:
    """Return a SocialMHSampler subclass instance with exact-equivalent laziness."""
    class _Fast(base.SocialMHSampler):
            def __init__(self, *a: Any, **kw: Any) -> None:
                self._shared = shared
                self._kernel = kernel
                self._labels: Optional[np.ndarray] = None
                self._row_cache: Dict[int, np.ndarray] = {}
                super().__init__(*a, **kw)

            def _prepare(self, tokens: List[Any]) -> None:
                tokens = self.vector_extractor.extract_vectors(tokens)
                self._tokens = tokens
                self._tok2idx = {t.token: i for i, t in enumerate(tokens)}
                self._cats = shared.cats
                self._pi_T = shared.pi_T(self.temperature)

                if self.forbid_init_and_output and len(self.forbid_categories) > 0:
                    am = np.array([c not in self.forbid_categories for c in shared.cats],
                                  dtype=bool)
                else:
                    am = np.ones(len(tokens), dtype=bool)
                self._allowed_mask = am
                self._allowed_idxs = np.where(am)[0].astype(int)
                if self.forbid_init_and_output and len(self._allowed_idxs) == 0:
                    raise ValueError("No allowed candidates left after forbidding categories")

                # K-means settings and random_state are identical to the original.
                km = base.KMeans(n_clusters=self.n_clusters, n_init=10,
                                 random_state=self.random_state)
                labels = km.fit_predict(shared.E).astype(int)
                self._labels = labels
                self.cluster_labels = labels
                # One boolean cluster mask per label (was recomputed per row).
                self._cluster_masks = {int(c): (labels == c)
                                       for c in np.unique(labels)}
                self._row_cache = {}
                # The full matrices are deliberately not built.
                self._Q_global = self._Q_local = self._Q_mix = None

            def _qmix_row(self, idx: int) -> np.ndarray:
                r = self._row_cache.get(idx)
                if r is not None:
                    return r
                kg = kernel.K[idx]
                qg = kg / kernel.qg_div[idx]
                mask = self._cluster_masks[int(self._labels[idx])]
                kl = np.array(kg * mask, dtype=np.float32, copy=True)
                kl[idx] = 0.0
                rsl = kl.sum()
                if rsl == 0.0:
                    kl = kg.copy()
                    rsl = kl.sum()
                    if rsl == 0.0:
                        kl = np.full(shared.N, 1.0 / shared.N, dtype=np.float32)
                        rsl = np.float32(1.0)
                ql = kl / (rsl + 1e-12)
                qm = ((1.0 - kernel.p_global) * ql + kernel.p_global * qg).astype(np.float32)
                self._row_cache[idx] = qm
                return qm

            def _apply_category_bias(self, probs: np.ndarray, target_category: Any,
                                     omega: float) -> np.ndarray:
                if target_category is None:
                    return probs
                w = shared.weight_vector(target_category, omega)
                q_row = probs * w
                s = float(q_row.sum())
                return q_row / s if s > 0 else probs

            def _proposal_row_biased_unmasked(self, cur_idx: int, target_category: Any,
                                              omega: float) -> Optional[np.ndarray]:
                row = self._qmix_row(cur_idx).copy()
                row[cur_idx] = 0.0
                s = float(row.sum())
                if s <= 0:
                    return None
                row = row / s
                row = self._apply_category_bias(row, target_category, omega)
                s2 = float(row.sum())
                if s2 <= 0:
                    return None
                return row / s2

            def _mh_accept_prob_unbiasedQ(self, cur_idx: int, prop_idx: int) -> float:
                pi_c = float(self._pi_T[cur_idx])
                pi_p = float(self._pi_T[prop_idx])
                q_f = float(self._qmix_row(cur_idx)[prop_idx])
                q_b = float(self._qmix_row(prop_idx)[cur_idx])
                den = pi_c * q_f + self.eps
                if den <= 0:
                    return 0.0
                return float(min(1.0, (pi_p * q_b) / den))

    return _Fast(**kwargs)


# ---------------------------------------------------------------------------
# Cache verification (before any simulation)
# ---------------------------------------------------------------------------
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_cached_extractor(ctx: Any) -> None:
    """Guard: the simulator must never instantiate SentenceTransformer.

    ``03_simulate_model5_five_conditions.py`` loads ``00_embedding_cache_io.py``
    under its own module name, so an ``isinstance`` check against a separately
    imported copy would be false.  Check the class name and its source file.
    """
    cls = type(ctx.extractor)
    if (cls.__name__ != "CachedVectorExtractor"
            or not hasattr(ctx.extractor, "vector_cache")
            or hasattr(ctx.extractor, "model")):
        raise RuntimeError("Embedding cache was not used: unexpected extractor %s"
                           % cls.__name__)
    if any(t.vector is None for t in ctx.candidates):
        raise RuntimeError("Candidate vectors were not loaded from the cache")


def _make_base_args() -> argparse.Namespace:
    return argparse.Namespace(
        json_file=os.path.join(ASSETS_DIR, "probe_summary.json"),
        category_file=os.path.join(ASSETS_DIR, "category_map.json"),
        embedding_cache=os.path.join(ASSETS_DIR, "probe_embeddings_5k.npz"),
        model_name=MODEL_NAME, device=DEVICE, embed_batch=EMBED_BATCH,
        max_candidates=MAX_CANDIDATES, n_clusters=N_CLUSTERS, eps=EPS,
        forbid_categories=FORBID_CATEGORIES,
        n_turns=N_TURNS, burn_in=BURN_IN, pairs_per_group=PAIRS_PER_GROUP,
        seed=PPC_SEED_BASE,
        # Placeholders; overwritten per draw from the accepted posterior CSV.
        sigma_global=0.0, p_global=0.0,
        T_individual=0.0, T_pair=0.0, T_not_follow=0.0, T_follow=0.0, T_ftl=0.0,
        w_base=0.0, anti_omega=0.0,
        p_anchor_pair=0.0, p_anchor_not_follow=0.0,
        p_anchor_follow=0.0, p_anchor_ftl=0.0,
        weight_follower_follow=0.0, weight_follower_ftl=0.0,
        weight_leader_ftl=0.0,
    )


def verify_cache(cache_io: Any, args: argparse.Namespace) -> Dict[str, str]:
    """Validate cache <-> probe_summary.json / category_map.json consistency."""
    cache_npz = args.embedding_cache
    meta_path = cache_io.meta_path_for(cache_npz)
    if not (os.path.isfile(cache_npz) and os.path.isfile(meta_path)):
        raise FileNotFoundError("Embedding cache or meta missing: %s / %s" % (cache_npz, meta_path))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # This is exactly the check performed by load_embedding_cache(); it
    # compares max_candidates, model_name, probe fingerprint and category
    # fingerprint.  It raises on any mismatch.
    cache_io.validate_meta(meta, args)

    with np.load(cache_npz, allow_pickle=True) as npz:
        n_tokens = int(npz["tokens"].shape[0])
        shape = tuple(int(v) for v in npz["vectors"].shape)
        tokens = list(npz["tokens"])
    if n_tokens != MAX_CANDIDATES or shape != (MAX_CANDIDATES, 384):
        raise ValueError("Unexpected embedding cache shape: %d tokens, vectors %s" % (n_tokens, shape))
    if len(set(str(t) for t in tokens)) != n_tokens:
        raise ValueError("Duplicate tokens in embedding cache (vocabulary order changed)")

    fingerprints = {
        "npz_sha256": _sha256(cache_npz),
        "meta_sha256": _sha256(meta_path),
        "probe_sha256": _sha256(args.json_file),
        "category_sha256": _sha256(args.category_file),
    }
    logger.info("Embedding cache verification PASSED")
    logger.info("  cache            : %s", cache_npz)
    logger.info("  meta             : %s", meta_path)
    logger.info("  tokens / dim     : %d / %s (order unchanged)", n_tokens, shape)
    logger.info("  probe fingerprint: %s", meta.get("probe_fingerprint"))
    logger.info("  category fingerp.: %s", meta.get("category_fingerprint"))
    logger.info("  npz sha256       : %s", fingerprints["npz_sha256"])
    logger.info("  meta sha256      : %s", fingerprints["meta_sha256"])
    logger.info("  source           : %s", meta.get("candidate_source"))
    return fingerprints


# ---------------------------------------------------------------------------
# Faithful port of pair_summary_lib.R::summarize_pair_detail()
# ---------------------------------------------------------------------------
def _is_stay(x: Any) -> bool:
    if x is None:
        return True
    if isinstance(x, float) and math.isnan(x):
        return True
    return str(x) in STAY_VALUES


def _as_float(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


def summarize_pair_detail(result: Dict[str, Any], latency_cap: int = LATENCY_CAP) -> Dict[str, Any]:
    """Port of ``summarize_pair_detail`` in 00_Model_code/pair_summary_lib.R."""
    rows: List[Dict[str, Any]] = []
    for speaker, key in (("A", "events_A"), ("B", "events_B")):
        for e in result.get(key, []):
            rows.append({
                "turn": int(e.get("event", 0)),
                "speaker": speaker,
                "animal_fixed": e.get("token"),
                "category_fixed": e.get("category"),
                "latency_turns": _as_float(e.get("latency_turns")),
                "moved": 1,
            })
    # dplyr::bind_rows(...) %>% arrange(turn, speaker)
    rows.sort(key=lambda r: (r["turn"], r["speaker"]))
    # filter(moved == 1, !is_stay(animal_fixed), !is_stay(category_fixed))
    rows = [r for r in rows if r["moved"] == 1
            and not _is_stay(r["animal_fixed"])
            and not _is_stay(r["category_fixed"])]

    cum = 0.0
    cum_latency: List[float] = []
    for r in rows:
        cum += r["latency_turns"]
        cum_latency.append(cum)
    truncated = bool(rows) and any(c > latency_cap for c in cum_latency)
    d_tr = [r for r, c in zip(rows, cum_latency) if c <= latency_cap]

    n_unique = float(len(set(r["animal_fixed"] for r in d_tr))) if d_tr else 0.0
    n_turns = len(d_tr)

    fop_mean = float("nan")
    if d_tr and len(set(r["speaker"] for r in d_tr)) == 2:
        cats = [r["category_fixed"] for r in d_tr]
        speakers = [r["speaker"] for r in d_tr]
        moved = [r["moved"] for r in d_tr]

        # individ_transition_spoken(turn, speaker, cat, moved)
        individ_trans = [0] * len(d_tr)
        last: Dict[str, Any] = {}
        for i, sp in enumerate(speakers):
            prev = last.get(sp)
            if moved[i] == 1 and not _is_stay(cats[i]):
                individ_trans[i] = 0 if prev is None else int(cats[i] != prev)
                last[sp] = cats[i]

        # others_last_spoken_cat(turn, speaker, cat, moved)
        last_a: Any = None
        last_b: Any = None
        partner_last: List[Any] = [None] * len(d_tr)
        for i, sp in enumerate(speakers):
            partner_last[i] = last_b if sp == "A" else last_a
            if moved[i] == 1 and not _is_stay(cats[i]):
                if sp == "A":
                    last_a = cats[i]
                else:
                    last_b = cats[i]

        trans_same = [
            1 if (individ_trans[i] == 1 and partner_last[i] is not None
                  and not _is_stay(cats[i]) and cats[i] == partner_last[i]) else 0
            for i in range(len(d_tr))
        ]

        # transition_baseline_spoken(cat, trans, speaker)
        cats_a = [c for c, s in zip(cats, speakers) if s == "A" and not _is_stay(c)]
        cats_b = [c for c, s in zip(cats, speakers) if s == "B" and not _is_stay(c)]
        eprob = [0.0] * len(d_tr)
        for i in range(len(d_tr)):
            if individ_trans[i] == 1 and not _is_stay(cats[i]):
                vec = cats_b if speakers[i] == "A" else cats_a
                eprob[i] = (sum(1 for c in vec if c == cats[i]) / len(vec)) if vec else float("nan")

        fops: List[float] = []
        for sp in ("A", "B"):
            idx = [i for i, s in enumerate(speakers) if s == sp]
            t = sum(individ_trans[i] for i in idx)
            t_same = sum(trans_same[i] for i in idx)
            e = sum(eprob[i] for i in idx)
            fops.append((t_same - e) / t if t > 0 else float("nan"))
        finite = [v for v in fops if math.isfinite(v)]
        fop_mean = float(statistics.fmean(finite)) if finite else float("nan")

    return {
        "truncated": truncated,
        "n_turns": n_turns,
        "n_unique": n_unique,
        "FOP_mean": fop_mean,
    }


def _finite_values(values: Iterable[Any]) -> List[float]:
    """Equivalent of R's safe_mean/safe_sd: drop NA / non-finite values."""
    out: List[float] = []
    for v in values:
        if v is None or v == "":
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            out.append(x)
    return out


def _safe_mean(values: Iterable[Any]) -> float:
    vals = _finite_values(values)
    return float(statistics.fmean(vals)) if vals else float("nan")


def _safe_sd(values: Iterable[Any]) -> float:
    vals = _finite_values(values)
    return float(statistics.stdev(vals)) if len(vals) >= 2 else float("nan")


def aggregate_draw(pair_rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Port of ``flatten_payload_v2`` group aggregation (R safe_mean/safe_sd)."""
    out: Dict[str, float] = {}
    for g in GROUP_ORDER:
        rows = [r for r in pair_rows if r["condition_code"] == g]
        for suffix, key in (
            ("truncated_rate", "truncated"),
            ("n_turns_mean", "n_turns"),
            ("n_turns_sd", "n_turns"),
            ("n_unique_mean", "n_unique"),
            ("n_unique_sd", "n_unique"),
            ("FOP_mean", "FOP_mean"),
            ("FOP_sd", "FOP_mean"),
        ):
            vals = [r[key] for r in rows]
            col = "%s_%s" % (g, suffix)
            out[col] = _safe_sd(vals) if suffix.endswith("_sd") else _safe_mean(vals)
    return out


# ---------------------------------------------------------------------------
# Draw input / seed verification
# ---------------------------------------------------------------------------
def load_draws(path: str) -> List[Dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in PARAM_COLS if c not in rows[0]] if rows else PARAM_COLS
    if missing:
        raise ValueError("Accepted-draws CSV missing parameter columns: %s" % missing)
    draws = []
    for r in rows:
        d = dict(r)
        d["draw_id"] = int(r["draw_id"])
        for c in PARAM_COLS:
            d[c] = float(r[c])
        # New independent, reproducible seed for this draw.  The accepted-draws
        # CSV is written by R before the simulation; the seed is generated here,
        # by the simulation entry point, and stored in every result file.
        seed = PPC_SEED_BASE + d["draw_id"] * PPC_SEED_STRIDE
        if r.get("ppc_seed") not in (None, "") and int(r["ppc_seed"]) != seed:
            raise ValueError("draw %d: ppc_seed in CSV disagrees with generator" % d["draw_id"])
        d["ppc_seed"] = seed
        draws.append(d)
    draws.sort(key=lambda d: d["draw_id"])
    if len(draws) != 150:
        raise ValueError("Expected 150 accepted posterior draws, got %d" % len(draws))
    if [d["draw_id"] for d in draws] != list(range(1, 151)):
        raise ValueError("draw_id must be exactly 1..150")
    return draws


def verify_params_unchanged(draws: List[Dict[str, Any]]) -> None:
    """Each draw's 16 parameters must equal its original reference-table row."""
    ref_path = os.path.join(REPO_ROOT, "02_simulated_data", "Model_5_abc_ref.csv")
    with open(ref_path, newline="", encoding="utf-8") as f:
        ref = {int(r["global_sim_id"]): r for r in csv.DictReader(f)}
    worst = 0.0
    for d in draws:
        rid = int(d["original_sim_id"])
        if rid not in ref:
            raise ValueError("original_sim_id %d not found in reference table" % rid)
        for c in PARAM_COLS:
            worst = max(worst, abs(float(ref[rid][c]) - d[c]))
    if worst > 1e-9:
        raise ValueError("Accepted draws do not match original parameters (max diff %g)" % worst)
    logger.info("Parameter invariance check PASSED: max |PPC param - ref param| = %.3g", worst)


def verify_seeds(draws: List[Dict[str, Any]]) -> None:
    """New seeds must be disjoint from all 3,000 original simulation seeds."""
    ref_path = os.path.join(REPO_ROOT, "02_simulated_data", "Model_5_abc_ref.csv")
    with open(ref_path, newline="", encoding="utf-8") as f:
        original = [int(r["seed"]) for r in csv.DictReader(f)]
    used_original = set()
    for s in original:
        for g in range(1, len(GROUP_ORDER) + 1):
            for rep in range(PAIRS_PER_GROUP):
                used_original.add(s + g * 1000 + rep)

    new_seeds = set()
    for d in draws:
        expected = PPC_SEED_BASE + d["draw_id"] * PPC_SEED_STRIDE
        seed = int(d["ppc_seed"])
        if seed != expected:
            raise ValueError("draw %d ppc_seed %d != expected %d" % (d["draw_id"], seed, expected))
        for g in range(1, len(GROUP_ORDER) + 1):
            for rep in range(PAIRS_PER_GROUP):
                new_seeds.add(seed + g * 1000 + rep)
    overlap = new_seeds & used_original
    if overlap:
        raise ValueError("New PPC seeds collide with original reference-table seeds: %d" % len(overlap))
    logger.info("Seed independence check PASSED: %d per-dyad PPC seeds, "
                "0 overlap with the 3,000 original simulation seeds", len(new_seeds))
    logger.info("  PPC --seed range: %d .. %d",
                min(new_seeds), max(new_seeds))


# ---------------------------------------------------------------------------
# One draw = 5 conditions x 29 pairs
# ---------------------------------------------------------------------------
PAIR_CSV_COLS = [
    "draw_id", "original_sim_id", "original_ref_row_id", "original_seed",
    "ppc_seed", "condition_code", "pair_index", "pair_seed",
    "truncated", "n_turns", "n_unique", "FOP_mean",
]


_CUR_DRAW_ID: int = -1
_CUR_KERNEL: Any = None


def _get_kernel(draw_id: int, sigma_global: float, p_global: float) -> DrawKernel:
    """One global proposal kernel per posterior draw, shared by its 145 pairs."""
    global _CUR_DRAW_ID, _CUR_KERNEL
    if _CUR_DRAW_ID != draw_id or _CUR_KERNEL is None:
        _CUR_KERNEL = DrawKernel(_SHARED, sigma_global, p_global)
        _CUR_DRAW_ID = draw_id
    return _CUR_KERNEL


def _run_dyad_fast(group_name: str, seed: int, args: argparse.Namespace,
                   kernel: DrawKernel) -> Dict[str, Any]:
    """Exact-equivalent replacement for sim5._run_dyad_inprocess()."""
    settings = _SIM5._dyad_settings(group_name, args)
    _SIM5._set_seeds(seed)
    sampler = new_fast_sampler(
        _BASE, _SHARED, kernel,
        vector_extractor=_CTX.extractor,
        temperature=settings["temperature"],
        sigma_global=float(args.sigma_global),
        p_global=float(args.p_global),
        p_anchor=settings["p_anchor"],
        n_clusters=int(args.n_clusters),
        eps=float(args.eps),
        random_state=int(seed),
        forbid_categories=_CTX.forbid_categories,
        forbid_init_and_output=True,
    )
    sampler.strategy = settings["strategy"]
    sampler.weight = float(settings["weight"])
    sampler.w_base = float(settings["w_base"])
    sampler.leader = settings["leader"]
    with contextlib.redirect_stdout(io.StringIO()):
        samples, _trace, event_records, _ = sampler.sample(
            list(_CTX.candidates),
            n_turns=int(args.n_turns),
            burn_in_turns=int(args.burn_in),
            keep_trace=False,
            mode=settings["mode"],
        )
    a_tokens = [t.token for t in samples["A"]]
    b_tokens = [t.token for t in samples["B"]]
    if not a_tokens and not b_tokens:
        raise RuntimeError("No samples for group '%s' (seed=%s)" % (group_name, seed))
    return {
        "events_A": event_records.get("events_A", []),
        "events_B": event_records.get("events_B", []),
        "samples_A": a_tokens,
        "samples_B": b_tokens,
    }


def _run_draw(task: Tuple[Dict[str, Any], bool]) -> Dict[str, Any]:
    draw, write_raw = task
    global _CTX, _SIM5, _CFG
    draw_id = draw["draw_id"]
    seed = int(draw["ppc_seed"])

    # The embedding cache and the 5000x5000 distance matrix are shared.  Only
    # the 16 parameters, the per-draw kernel and the seeds change.
    args = _CTX.args
    for c in PARAM_COLS:
        setattr(args, c, float(draw[c]))
    args.seed = seed

    kernel = None
    if _CFG["engine"] == "optimized":
        kernel = _get_kernel(draw_id, float(draw["sigma_global"]), float(draw["p_global"]))

    pair_rows: List[Dict[str, Any]] = []
    raw_payload: Dict[str, Any] = {
        "draw_id": draw_id,
        "parameters": {c: float(draw[c]) for c in PARAM_COLS},
        "pairs_per_group": PAIRS_PER_GROUP,
        "pair_details": {},
    }

    for gi, g in enumerate(_SIM5.GROUP_ORDER):
        group_seed = seed + (gi + 1) * 1000     # exactly as in sim5.main()
        if _CFG["engine"] == "optimized":
            runs = [
                _run_dyad_fast(g, group_seed + rep, args, kernel)
                for rep in range(PAIRS_PER_GROUP)
            ]
        else:
            runs = _SIM5._collect_pair_group_runs_inprocess(
                group_name=g, ctx=_CTX, seed_base=group_seed,
                output_dir=None, pairs_per_group=PAIRS_PER_GROUP,
                quiet=True, write_files=False,
            )
        if write_raw:
            raw_payload["pair_details"][g] = runs
        for rep, result in enumerate(runs):
            ps = summarize_pair_detail(result, latency_cap=LATENCY_CAP)
            pair_rows.append({
                "draw_id": draw_id,
                "original_sim_id": draw["original_sim_id"],
                "original_ref_row_id": draw["original_ref_row_id"],
                "original_seed": draw["original_seed"],
                "ppc_seed": seed,
                "condition_code": g,
                "pair_index": rep,
                "pair_seed": group_seed + rep,
                "truncated": int(ps["truncated"]),
                "n_turns": ps["n_turns"],
                "n_unique": ps["n_unique"],
                "FOP_mean": "" if not math.isfinite(ps["FOP_mean"]) else ps["FOP_mean"],
            })

    if len(pair_rows) != len(GROUP_ORDER) * PAIRS_PER_GROUP:
        raise RuntimeError("draw %d produced %d pairs (expected %d)" %
                           (draw_id, len(pair_rows), len(GROUP_ORDER) * PAIRS_PER_GROUP))

    partial_dir = _CFG["partial_dir"]
    os.makedirs(partial_dir, exist_ok=True)
    partial_path = os.path.join(partial_dir, "draw_%05d.csv" % draw_id)
    tmp_path = partial_path + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_CSV_COLS)
        w.writeheader()
        w.writerows(pair_rows)
    os.replace(tmp_path, partial_path)   # atomic checkpoint

    if write_raw:
        raw_dir = _CFG["raw_events_dir"]
        os.makedirs(raw_dir, exist_ok=True)
        with open(os.path.join(raw_dir, "draw_%05d_pair_events.json" % draw_id),
                  "w", encoding="utf-8") as f:
            json.dump(raw_payload, f, separators=(",", ":"), ensure_ascii=False)

    summary = {
        "draw_id": draw_id,
        "original_sim_id": draw["original_sim_id"],
        "original_ref_row_id": draw["original_ref_row_id"],
        "original_seed": draw["original_seed"],
        "ppc_seed": seed,
    }
    for c in PARAM_COLS:
        summary[c] = float(draw[c])
    summary.update(aggregate_draw(pair_rows))
    return summary


def _worker_init(ctx: Any, sim5: Any, base: Any, shared: Any,
                 cfg: Dict[str, Any]) -> None:
    """With 'fork' the parent's single loaded cache + d2 matrix are inherited.

    On platforms without fork ('spawn') a worker loads the same cache once,
    via the same ``00_embedding_cache_io.py`` path, and shares it across all
    draws assigned to that worker.  In neither case is a model downloaded or
    a token re-encoded.
    """
    global _CTX, _SIM5, _BASE, _CFG, _SHARED
    if ctx is None:
        sim5, cache_io, base = _load_project_modules()
        worker_args = _make_base_args()
        verify_cache(cache_io, worker_args)
        ctx = sim5._SharedExperimentContext(base, worker_args)
        _assert_cached_extractor(ctx)
        shared = SharedPrep(ctx.candidates, base)
    _CTX, _SIM5, _BASE, _CFG, _SHARED = ctx, sim5, base, cfg, shared
    logging.getLogger().setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------
SUMMARY_COLS = (
    ["draw_id", "original_sim_id", "original_ref_row_id", "original_seed", "ppc_seed"]
    + PARAM_COLS
    + ["%s_%s" % (g, s) for g in GROUP_ORDER
       for s in ("truncated_rate", "n_turns_mean", "n_turns_sd",
                 "n_unique_mean", "n_unique_sd", "FOP_mean", "FOP_sd")]
)


def write_outputs(out_dir: str, partial_dir: str,
                  summaries: List[Dict[str, Any]]) -> Tuple[str, str]:
    sim_path = os.path.join(out_dir, "model5_posterior_predictive_simulations.csv")
    summary_path = os.path.join(out_dir, "model5_posterior_predictive_summary.csv")

    partials = sorted(f for f in os.listdir(partial_dir) if f.startswith("draw_") and f.endswith(".csv"))
    n_pairs = 0
    with open(sim_path, "w", newline="", encoding="utf-8") as fout:
        w = csv.DictWriter(fout, fieldnames=PAIR_CSV_COLS)
        w.writeheader()
        for name in partials:
            with open(os.path.join(partial_dir, name), newline="", encoding="utf-8") as fin:
                rows = list(csv.DictReader(fin))
            if len(rows) != len(GROUP_ORDER) * PAIRS_PER_GROUP:
                raise RuntimeError("Checkpoint %s has %d pairs (expected %d)"
                                   % (name, len(rows), len(GROUP_ORDER) * PAIRS_PER_GROUP))
            for row in rows:
                w.writerow(row)
                n_pairs += 1
    if n_pairs != 150 * 5 * 29:
        raise RuntimeError("Expected 21,750 simulated pairs, found %d" % n_pairs)
    if len(summaries) != 150:
        raise RuntimeError("Expected 150 draw summaries, found %d" % len(summaries))

    summaries.sort(key=lambda d: d["draw_id"])
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLS)
        w.writeheader()
        for s in summaries:
            w.writerow({k: ("" if isinstance(s.get(k), float) and not math.isfinite(s[k])
                            else s.get(k, "")) for k in SUMMARY_COLS})
    return sim_path, summary_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _total_memory_bytes() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page = os.sysconf("SC_PAGE_SIZE")
        return int(pages) * int(page)
    except (AttributeError, ValueError, OSError):
        return 8 * 1024 ** 3   # conservative fallback


def _choose_workers(requested: int, engine: str) -> int:
    """Balance CPU count against per-worker memory (d2 is shared copy-on-write)."""
    cpu = max(1, os.cpu_count() or 1)
    # optimized: K_global (100 MB) + cached Q_mix rows (~80 MB) + interpreter
    # reference: three extra full 5000x5000 matrices (~400 MB)
    per_worker_mb = 350 if engine == "optimized" else 700
    mem_cap = max(1, _total_memory_bytes() // (per_worker_mb * 1024 ** 2))
    cap = min(cpu, mem_cap)
    workers = cap if requested <= 0 else min(requested, cap)
    logger.info("Worker selection: cpu=%d, mem_cap=%d, chosen=%d (engine=%s)",
                cpu, mem_cap, workers, engine)
    return max(1, workers)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draws", default=os.path.join(SCRIPT_DIR, "model5_accepted_posterior_draws.csv"))
    p.add_argument("--out-dir", default=SCRIPT_DIR)
    p.add_argument("--workers", type=int, default=0,
                   help="0 (default) = auto from CPU count and available memory.")
    p.add_argument("--engine", choices=["optimized", "reference"], default="optimized",
                   help="'optimized' is bit-identical to 'reference' but reuses the "
                        "precomputed distance matrix / per-draw kernel / lazy rows.")
    p.add_argument("--id-start", type=int, default=1)
    p.add_argument("--id-end", type=int, default=150)
    p.add_argument("--resume", action="store_true",
                   help="Skip draws whose per-draw checkpoint already exists.")
    p.add_argument("--raw-events-draws", type=int, default=0,
                   help="Dump raw pair events for the first N draws (for R cross-validation).")
    p.add_argument("--verify-only", action="store_true",
                   help="Only verify cache, parameters and seeds; run no simulation.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    t_start = time.time()

    logger.info("=== Model 5 independent posterior predictive simulations ===")
    logger.info("repo root: %s", REPO_ROOT)
    logger.info("settings: pairs_per_group=%d, n_turns=%d, burn_in=%d, "
                "latency_cap=%d, n_clusters=%d, max_candidates=%d, forbid=%s",
                PAIRS_PER_GROUP, N_TURNS, BURN_IN, LATENCY_CAP,
                N_CLUSTERS, MAX_CANDIDATES, FORBID_CATEGORIES)

    sim5, cache_io, base = _load_project_modules()
    base_args = _make_base_args()

    # 1) Cache consistency must be checked BEFORE any simulation.
    before = verify_cache(cache_io, base_args)

    # 2) Load the cache ONCE, into a single shared context.
    ctx = sim5._SharedExperimentContext(base, base_args)
    _assert_cached_extractor(ctx)
    logger.info("Shared context built once: %d candidates, extractor=%s "
                "(no SentenceTransformer, no re-encoding, no model download)",
                len(ctx.candidates), type(ctx.extractor).__name__)
    logger.info("Candidates and vectors are read-only; vocabulary order and "
                "semantic space are unchanged.")

    # 2b) Precompute the 5000x5000 semantic distance matrix ONCE.  With 'fork'
    #     it is shared copy-on-write by every worker / every simulation.
    t_prep = time.time()
    shared = SharedPrep(ctx.candidates, base)
    logger.info("Shared 5000x5000 semantic distance matrix + category masks + "
                "tempered-target cache built once in %.2fs (%.0f MB, read-only)",
                time.time() - t_prep, shared.d2.nbytes / 1024 ** 2)
    logger.info("Optimisation: d2 computed once; K_global/Q_global once per draw; "
                "pi_T once per condition per draw; Q_local/Q_mix rows lazy+cached; "
                "category masks precomputed; K-means settings/seed unchanged.")

    # 3) Accepted posterior draws and their (unchanged) parameters.
    draws = load_draws(args.draws)
    verify_params_unchanged(draws)
    verify_seeds(draws)

    if args.verify_only:
        logger.info("--verify-only: cache, parameters and seeds verified; no simulation run.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    partial_dir = os.path.join(args.out_dir, "ppc_partial")
    os.makedirs(partial_dir, exist_ok=True)
    cfg = {
        "partial_dir": partial_dir,
        "raw_events_dir": os.path.join(args.out_dir, "ppc_raw_events"),
        "engine": args.engine,
    }
    workers = _choose_workers(args.workers, args.engine)

    todo_all = [d for d in draws if args.id_start <= d["draw_id"] <= args.id_end]
    todo: List[Dict[str, Any]] = []
    cached_summaries: List[Dict[str, Any]] = []
    for d in todo_all:
        pp = os.path.join(partial_dir, "draw_%05d.csv" % d["draw_id"])
        if args.resume and os.path.isfile(pp):
            with open(pp, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if len(rows) == len(GROUP_ORDER) * PAIRS_PER_GROUP:
                s = {"draw_id": d["draw_id"],
                     "original_sim_id": d["original_sim_id"],
                     "original_ref_row_id": d["original_ref_row_id"],
                     "original_seed": d["original_seed"],
                     "ppc_seed": d["ppc_seed"]}
                for c in PARAM_COLS:
                    s[c] = float(d[c])
                for r in rows:
                    r["truncated"] = float(r["truncated"])
                    r["n_turns"] = float(r["n_turns"])
                    r["n_unique"] = float(r["n_unique"])
                    r["FOP_mean"] = float(r["FOP_mean"]) if r["FOP_mean"] != "" else float("nan")
                s.update(aggregate_draw(rows))
                cached_summaries.append(s)
                continue
        todo.append(d)

    logger.info("Draws to simulate now: %d (from checkpoint: %d)", len(todo), len(cached_summaries))
    tasks = [(d, d["draw_id"] <= args.id_start + args.raw_events_draws - 1) for d in todo]

    # 4) Run all simulations with one shared, already-loaded embedding cache.
    #    'fork' lets workers inherit that exact context without reloading it.
    import multiprocessing as mp
    summaries = list(cached_summaries)
    if tasks:
        try:
            mp_ctx = mp.get_context("fork")
            fork_used = True
        except ValueError:
            mp_ctx = mp.get_context("spawn")
            fork_used = False
        logger.info("Parallel workers: %d (start method: %s, engine: %s)", workers,
                    "fork (shared cache + d2 inherited)" if fork_used
                    else "spawn (cache loaded once per worker)", args.engine)
        with mp_ctx.Pool(processes=workers,
                         initializer=_worker_init,
                         initargs=(ctx if fork_used else None,
                                   sim5 if fork_used else None,
                                   base if fork_used else None,
                                   shared if fork_used else None, cfg)) as pool:
            done = 0
            for s in pool.imap_unordered(_run_draw, tasks):
                summaries.append(s)
                done += 1
                elapsed = time.time() - t_start
                eta = elapsed / max(1, done) * (len(tasks) - done)
                logger.info("  draw %3d/%3d done (draw_id=%d, sim_id=%s) elapsed=%.1fs eta=%.1fs",
                            done, len(tasks), s["draw_id"], s["original_sim_id"], elapsed, eta)

    # 5) Combine outputs.  Files are written only for the full 150-draw run.
    if args.id_start == 1 and args.id_end == 150:
        sim_path, summary_path = write_outputs(args.out_dir, partial_dir, summaries)
        logger.info("Wrote %s (21,750 simulated pairs)", sim_path)
        logger.info("Wrote %s (150 draws x 10 summary statistics)", summary_path)
    else:
        logger.info("Partial run (%d..%d): final CSVs not combined; checkpoints kept in %s",
                    args.id_start, args.id_end, partial_dir)

    # 6) The cache files must be byte-identical to what we started with.
    after = verify_cache(cache_io, base_args)
    for k in before:
        if before[k] != after[k]:
            raise RuntimeError("Embedding cache file changed during the run: %s" % k)
    logger.info("Cache unchanged after run (npz + meta + probe + category SHA256 identical).")
    logger.info("=== DONE in %.1fs ===", time.time() - t_start)


if __name__ == "__main__":
    main()
