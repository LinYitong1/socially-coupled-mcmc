#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("Error: 'sentence-transformers' not found. Install with: pip install sentence-transformers")
    sys.exit(1)

try:
    from sklearn.cluster import KMeans
except ImportError:
    print("Error: 'scikit-learn' not found. Install with: pip install scikit-learn")
    sys.exit(1)

logger = logging.getLogger(__name__)


# =====================================================
# Data structure
# =====================================================

@dataclass
class AnimalToken:
    token: str
    probability: float
    vector: Optional[np.ndarray] = None
    category: Optional[str] = None


# =====================================================
# Embedding extractor
# =====================================================

class VectorExtractor:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        batch_size: int = 128,
        normalize_embeddings: bool = True,
    ) -> None:
        logger.info("Loading embedding model '%s' on device '%s' ...", model_name, device)
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.vector_cache: Dict[str, np.ndarray] = {}
        logger.info("Embedding model loaded.")

    def extract_vectors(self, tokens: List[AnimalToken]) -> List[AnimalToken]:
        texts, idxs = [], []
        for i, t in enumerate(tokens):
            if t.token in self.vector_cache:
                t.vector = self.vector_cache[t.token]
            else:
                texts.append(t.token)
                idxs.append(i)

        if texts:
            logger.info("Encoding embeddings for %d tokens ...", len(texts))
            vecs = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize_embeddings,
            )
            for k, v in enumerate(vecs):
                i = idxs[k]
                self.vector_cache[texts[k]] = v
                tokens[i].vector = v

        return tokens


# =====================================================
# Candidate builder
# =====================================================

def build_candidates_from_json(
    data: dict,
    max_candidates: int = 2000,
) -> Tuple[List[AnimalToken], float, float, str]:
    """Build the candidate animal-token pool from a probe_summary.json file.

    Primary source: ``all_token_logits`` — the full-vocabulary next-token
    distribution returned by the LLM probe (already canonicalised upstream;
    see ``probe_summary.json``'s ``canonicalization`` section).

    Fallback source: ``topk_tokens`` — a small (~50-row) debug summary, only
    used if ``all_token_logits`` is missing. Reproduction of the manuscript
    always uses ``all_token_logits``.
    """
    llm_tokens = data.get("all_token_logits")
    source = "all_token_logits"
    if not llm_tokens:
        llm_tokens = data.get("topk_tokens")
        source = "topk_tokens"
    if not llm_tokens:
        logger.error("probe JSON contains neither 'all_token_logits' nor 'topk_tokens'.")
        sys.exit(1)

    aggregated = defaultdict(float)
    total_mass = 0.0

    for td in llm_tokens:
        raw = td.get("clean_token", td.get("clean", td.get("token", "")))
        if raw is None:
            continue
        raw = str(raw).strip()
        clean = raw.replace("▁", "").lower()

        prob = td.get("probability", td.get("prob"))
        if prob is None:
            continue
        p = float(prob)
        total_mass += p

        if clean and clean.isalpha() and len(clean) > 1:
            aggregated[clean] += p

    if not aggregated:
        logger.error("after filtering, no alphabetic tokens remain in probe JSON.")
        sys.exit(1)

    items = sorted(aggregated.items(), key=lambda kv: kv[1], reverse=True)
    top10_mass = sum(v for _, v in items[:10])

    limited = items[:max_candidates]
    mass_trunc = sum(v for _, v in limited)
    if mass_trunc <= 0.0:
        logger.error("truncated mass is non-positive; cannot normalize.")
        sys.exit(1)

    candidates = [AnimalToken(token=k, probability=v / mass_trunc) for k, v in limited]
    logger.info(
        "Using '%s' (aggregated): unique=%d, kept=%d, total_mass_raw=%.6f, top10_mass_raw=%.6f",
        source, len(items), len(candidates), total_mass, top10_mass,
    )
    return candidates, total_mass, top10_mass, f"{source} (aggregated/cleaned)"


def map_categories(tokens: List[AnimalToken], category_map: Dict[str, str]) -> List[AnimalToken]:
    cm = {str(k).lower(): str(v) for k, v in category_map.items()}
    for t in tokens:
        t.category = cm.get(t.token.lower(), t.category or "other")
    return tokens


# =====================================================
# FOP utilities
# =====================================================

def compute_fop(
    A_cats: List[str],
    B_cats: List[str],
    skip_other: bool = False,
    other: str = "other",
) -> Tuple[float, float, dict]:
    """Compute the Follow-on Probability (FOP) for a dyad (speakers A and B).

    For each speaker, FOP is the per-transition excess-over-chance probability
    of matching the partner's most recent category::

        FOP = (T_same - E) / T

    where ``T`` is the number of category transitions, ``T_same`` is the
    number of transitions whose new category matches the partner's reference
    category, and ``E`` is the expected count under the partner's empirical
    category-frequency distribution. The reference category is::

      - for A: B_{t-1}  (A speaks first; uses B's previous turn)
      - for B: A_{t}    (B speaks after A in the same round)

    If ``skip_other=True``, transitions involving the ``other`` category
    (either as new state or as the partner's reference) are excluded from
    ``T``, ``T_same`` and ``E`` (mask kept consistent to avoid bias).

    Returns
    -------
    (FOP_A, FOP_B, debug_info)
    """
    def _transitions(cats: List[str]) -> List[int]:
        return [0] + [1 if cats[i] != cats[i - 1] else 0 for i in range(1, len(cats))]

    A_trans = _transitions(A_cats)
    B_trans = _transitions(B_cats)

    A_others: List[Optional[str]] = [None] * len(A_cats)
    for t in range(1, len(A_cats)):
        A_others[t] = B_cats[t - 1] if (t - 1) < len(B_cats) else None

    B_others: List[Optional[str]] = [None] * len(B_cats)
    for t in range(len(B_cats)):
        B_others[t] = A_cats[t] if t < len(A_cats) else None

    def _compute_one_fop(
        cats: List[str],
        trans: List[int],
        others: List[Optional[str]],
        partner_seq: List[str],
    ) -> Tuple[float, dict]:
        if skip_other:
            partner_keep = [c for c in partner_seq if c not in (other, "<PASS>")]
        else:
            partner_keep = [c for c in partner_seq if c != "<PASS>"]

        if not partner_keep:
            return 0.0, {"T_same": 0, "T": 0, "E": 0.0}

        cnt = Counter(partner_keep)
        total = max(1, len(partner_keep))

        # Single mask applied to T, T_same, and E to keep the estimator unbiased.
        mask = []
        for i in range(len(cats)):
            ok = (trans[i] == 1)
            if cats[i] == "<PASS>" or others[i] == "<PASS>":
                ok = False
            elif skip_other:
                ok = ok and (cats[i] != other) and (others[i] not in (None, other))
            mask.append(ok)

        T = sum(mask)
        if T == 0:
            return 0.0, {"T_same": 0, "T": 0, "E": 0.0}

        T_same = sum(1 for i, ok in enumerate(mask) if ok and cats[i] == others[i])
        E = sum(cnt.get(cats[i], 0) / total for i, ok in enumerate(mask) if ok)

        FOP = (T_same - E) / T
        return float(FOP), {"T_same": T_same, "T": T, "E": E}

    FOP_A, dbg_A = _compute_one_fop(A_cats, A_trans, A_others, B_cats)
    FOP_B, dbg_B = _compute_one_fop(B_cats, B_trans, B_others, A_cats)

    dbg = {
        "A": dbg_A,
        "B": dbg_B,
        "definition": "FOP = (T_same - E) / T",
        "skip_other": skip_other,
    }
    return FOP_A, FOP_B, dbg


# =====================================================
# Social MH Sampler
# =====================================================

class SocialMHSampler:
    def __init__(
        self,
        vector_extractor: VectorExtractor,
        temperature: float = 1.0,
        sigma_global: float = 0.9,
        p_global: float = 0.5,
        n_clusters: int = 8,
        kernel: str = "rbf-cosine",
        eps: float = 1e-12,
        random_state: Optional[int] = None,
        forbid_categories: Optional[Set[str]] = None,
        forbid_init_and_output: bool = True,
        p_anchor: float = 1.0,
    ) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if not (0.0 <= p_global <= 1.0):
            raise ValueError("p_global must be in [0,1]")
        if not (0.0 <= p_anchor <= 1.0):
            raise ValueError("p_anchor must be in [0,1]")
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")

        self.vector_extractor = vector_extractor
        self.temperature = float(temperature)
        self.sigma_global = float(sigma_global)
        self.p_global = float(p_global)
        self.p_anchor = float(p_anchor)
        self.n_clusters = int(n_clusters)
        self.kernel = kernel
        self.eps = float(eps)
        self.random_state = random_state

        # forbid categories (task constraint): only applied at retrieval output and init
        self.forbid_categories: Set[str] = set((forbid_categories or set()))
        self.forbid_init_and_output = bool(forbid_init_and_output)

        # Strategy metadata
        self.strategy: str = "neutral"  # neutral|follow|not_follow|follow_the_leader
        self.weight: float = 1.0  # Multiplicative weight for partner's category (>=0). 1=neutral, >1 follow, <1 not-follow. Used in follow/not_follow (both speakers) and follow_the_leader (follower only).
        self.w_base: float = 1.0  # Base follow weight. Used in neutral (both speakers) and follow_the_leader (leader only). 1.0 = truly neutral.
        self.leader: str = "A"

        # internal state
        self._tokens: List[AnimalToken] = []
        self._tok2idx: Dict[str, int] = {}
        self._cats: Optional[np.ndarray] = None

        self._pi_T: Optional[np.ndarray] = None
        self._Q_global: Optional[np.ndarray] = None
        self._Q_local: Optional[np.ndarray] = None
        self._Q_mix: Optional[np.ndarray] = None
        self.cluster_labels: Optional[np.ndarray] = None

        # allow mask (computed after _prepare)
        self._allowed_mask: Optional[np.ndarray] = None
        self._allowed_idxs: Optional[np.ndarray] = None

        # diagnostics
        self.mh_accepts = np.zeros(2, dtype=np.int64)
        self.mh_total = np.zeros(2, dtype=np.int64)
        self.social_accepts = np.zeros(2, dtype=np.int64)
        self.social_total = np.zeros(2, dtype=np.int64)

        # proposal-level rejects
        self.proposal_history_rejects = np.zeros(2, dtype=np.int64)
        self.proposal_invalid_rejects = np.zeros(2, dtype=np.int64)

    @staticmethod
    def _build_squared_distances(E: np.ndarray, kernel: str) -> np.ndarray:
        if kernel != "rbf-cosine":
            raise ValueError(f"Unsupported kernel '{kernel}' (expected rbf-cosine).")
        sim = np.clip(E @ E.T, -1.0, 1.0)
        d2 = 2.0 - 2.0 * sim
        np.maximum(d2, 0.0, out=d2)
        return d2

    @staticmethod
    def _normalize_rows(K: np.ndarray) -> np.ndarray:
        rowsum = K.sum(axis=1, keepdims=True)
        zero_rows = (rowsum[:, 0] == 0.0)
        if np.any(zero_rows):
            N = K.shape[0]
            K[zero_rows, :] = 1.0 / float(N)
            rowsum = K.sum(axis=1, keepdims=True)
        return K / (rowsum + 1e-12)

    def _prepare(self, tokens: List[AnimalToken]) -> None:
        tokens = self.vector_extractor.extract_vectors(tokens)
        if not tokens:
            raise ValueError("No tokens to prepare.")

        self._tokens = tokens
        self._tok2idx = {t.token: i for i, t in enumerate(tokens)}
        self._cats = np.array([t.category or "other" for t in tokens], dtype=object)

        probs = np.array([max(t.probability, 1e-20) for t in tokens], dtype=np.float64)
        logp = np.log(probs) / self.temperature
        ex = np.exp(logp - np.max(logp))
        self._pi_T = (ex / ex.sum()).astype(np.float32)

        # allowed mask for output / init
        if self.forbid_init_and_output and len(self.forbid_categories) > 0:
            allowed_mask = np.array([c not in self.forbid_categories for c in self._cats], dtype=bool)
        else:
            allowed_mask = np.ones(len(tokens), dtype=bool)
        self._allowed_mask = allowed_mask
        self._allowed_idxs = np.where(allowed_mask)[0].astype(int)

        if self.forbid_init_and_output and (self._allowed_idxs is None or len(self._allowed_idxs) == 0):
            raise ValueError(f"No allowed candidates left after forbidding categories: {sorted(self.forbid_categories)}")

        E = np.asarray([t.vector for t in tokens], dtype=np.float32)
        d2 = self._build_squared_distances(E, self.kernel)

        # Global proposal
        sigma2_g = (self.sigma_global ** 2) + 1e-12
        K_global = np.exp(-d2 / (2.0 * sigma2_g)).astype(np.float32)
        np.fill_diagonal(K_global, 0.0)
        Q_global = self._normalize_rows(K_global)
        self._Q_global = Q_global

        # Clustering for local proposal
        N = len(tokens)
        logger.info("Clustering %d tokens into %d clusters (k-means) ...", N, self.n_clusters)
        km = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
        labels = km.fit_predict(E).astype(int)
        self.cluster_labels = labels

        # Local proposal: same kernel as global, restricted to within-cluster only
        K_local = K_global * (labels[:, None] == labels[None, :]).astype(np.float32)
        np.fill_diagonal(K_local, 0.0)

        rowsum_local = K_local.sum(axis=1)
        zero_rows = (rowsum_local == 0.0)
        if np.any(zero_rows):
            K_local[zero_rows, :] = K_global[zero_rows, :]

        Q_local = self._normalize_rows(K_local)
        self._Q_local = Q_local

        Q_mix = (1.0 - self.p_global) * Q_local + self.p_global * Q_global
        self._Q_mix = Q_mix.astype(np.float32)

        logger.info("Prepared: pi_T, Q_global, Q_local, Q_mix.")

    # ---------- helpers ----------
    def _is_allowed_idx(self, idx: int) -> bool:
        if self._allowed_mask is None:
            return True
        return bool(self._allowed_mask[idx])

    def _sample_init_allowed(self) -> int:
        """
        Sample an initial state from π_T but force it to be allowed.
        """
        assert self._pi_T is not None and self._allowed_idxs is not None

        if not self.forbid_init_and_output or len(self.forbid_categories) == 0:
            return int(np.random.choice(len(self._pi_T), p=self._pi_T))

        # rejection sampling from pi_T
        for _ in range(20000):
            idx = int(np.random.choice(len(self._pi_T), p=self._pi_T))
            if self._is_allowed_idx(idx):
                return idx

        # fallback: argmax among allowed
        allowed = self._allowed_idxs
        best = allowed[int(np.argmax(self._pi_T[allowed]))]
        return int(best)

    # ---------- category bias ----------
    def _apply_category_bias(self, probs: np.ndarray, target_category: Optional[str], omega: float) -> np.ndarray:
        if target_category is None:
            return probs
        assert self._cats is not None
        cats = self._cats

        w = np.ones(len(cats), dtype=np.float64)
        w[cats == target_category] = float(omega)

        q_row = probs * w
        s = float(q_row.sum())
        return q_row / s if s > 0 else probs

    # ---------- biased proposal kernel (UNMASKED) ----------
    def _proposal_row_biased_unmasked(
        self,
        cur_idx: int,
        target_category: Optional[str],
        omega: float,
    ) -> Optional[np.ndarray]:
        """
        Qb(.|cur) = rownorm( Q_mix[cur] * w(category) ), WITHOUT history mask.
        This is the kernel used in MH acceptance for retrieval.
        """
        assert self._Q_mix is not None
        row = self._Q_mix[cur_idx].copy()

        # forbid self-loop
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

    # ---------- MH accept probs ----------
    def _mh_accept_prob_unbiasedQ(self, cur_idx: int, prop_idx: int) -> float:
        """For social anchor: acceptance uses UNWEIGHTED Q_mix (as in Methods alpha_social)."""
        assert self._pi_T is not None and self._Q_mix is not None
        pi_c = float(self._pi_T[cur_idx])
        pi_p = float(self._pi_T[prop_idx])
        q_f = float(self._Q_mix[cur_idx, prop_idx])
        q_b = float(self._Q_mix[prop_idx, cur_idx])
        den = pi_c * q_f + self.eps
        if den <= 0:
            return 0.0
        return float(min(1.0, (pi_p * q_b) / den))

    def _mh_accept_prob_biasedQ(
        self,
        cur_idx: int,
        prop_idx: int,
        target_category: Optional[str],
        omega: float,
        Qb_forward: np.ndarray,
    ) -> float:
        """
        Correct MH acceptance for retrieval when proposal is Q_biased.
        alpha = min(1, pi(prop)*Qb(cur|prop) / (pi(cur)*Qb(prop|cur))).
        Uses UNMASKED Qb in both directions.
        """
        assert self._pi_T is not None

        q_f = float(Qb_forward[prop_idx])
        if q_f <= 0:
            return 0.0

        Qb_back = self._proposal_row_biased_unmasked(prop_idx, target_category, omega)
        if Qb_back is None:
            return 0.0
        q_b = float(Qb_back[cur_idx])
        if q_b <= 0:
            return 0.0

        pi_c = float(self._pi_T[cur_idx])
        pi_p = float(self._pi_T[prop_idx])
        den = pi_c * q_f + self.eps
        if den <= 0:
            return 0.0
        return float(min(1.0, (pi_p * q_b) / den))

    # ---------- steps ----------
    def _social_accept_step(
        self,
        speaker_idx: int,
        current_idx: int,
        social_prop_idx: int,
        history: Set[str],
    ) -> Tuple[int, bool]:
        """
        Social anchoring: always allowed (no history or forbidden check here).
        Only retrieval output is subject to no-repeat and forbidden checks.
        """
        self.social_total[speaker_idx] += 1

        alpha = self._mh_accept_prob_unbiasedQ(current_idx, social_prop_idx)
        acc = (np.random.rand() < alpha)
        if acc:
            self.social_accepts[speaker_idx] += 1
            return social_prop_idx, True
        return current_idx, False

    def _retrieval_step(
        self,
        speaker_idx: int,
        current_idx: int,
        history: Set[str],
        target_category: Optional[str],
        omega: float,
    ) -> Tuple[Optional[int], bool]:
        """
        One-shot proposal from UNMASKED Qb(.|current).
        - If proposal is forbidden or already in history: treat as MH attempt with alpha=0,
          return None (pass, no emission) to avoid repeating output.
        - Otherwise do standard MH accept using UNMASKED Qb forward/backward.
        Returns (prop_idx or None, accepted).
        """
        Qb_forward = self._proposal_row_biased_unmasked(current_idx, target_category, omega)
        
        # count EVERY retrieval proposal as an MH attempt (time cost includes invalid/history)
        self.mh_total[speaker_idx] += 1
        
        if Qb_forward is None:
            # nothing to propose; pass (no emission)
            return None, False

        # one-shot proposal
        prop = int(np.random.choice(len(Qb_forward), p=Qb_forward))

        # forbid categories => alpha = 0, pass (no emission)
        if self.forbid_init_and_output and (not self._is_allowed_idx(prop)):
            self.proposal_invalid_rejects[speaker_idx] += 1
            return None, False

        # no-repeat (history) => alpha = 0, pass (no emission)
        if self._tokens[prop].token in history:
            self.proposal_history_rejects[speaker_idx] += 1
            return None, False

        # valid proposal: MH accept using UNMASKED Qb
        alpha = self._mh_accept_prob_biasedQ(
            current_idx, prop, target_category, omega, Qb_forward
        )

        if np.random.rand() < alpha:
            self.mh_accepts[speaker_idx] += 1
            return prop, True

        # MH reject => pass (no emission)
        return None, False

    # ---------- main simulation ----------
    def sample(
        self,
        tokens: List[AnimalToken],
        n_turns: int = 100,
        burn_in_turns: int = 20,
        keep_trace: bool = False,
        mode: str = "pair",
    ) -> Tuple[Dict[str, List[AnimalToken]], List[dict], dict, dict]:
        if mode not in {"pair", "individual"}:
            raise ValueError("mode must be 'pair' or 'individual'")

        self._prepare(tokens)
        assert self._pi_T is not None

        curA = self._sample_init_allowed()
        curB = self._sample_init_allowed()
        last_speak_A = curA
        last_speak_B = curB

        history_global: Set[str] = set()
        history_A: Set[str] = set()
        history_B: Set[str] = set()

        # Seed history with initial spoken tokens (strict no-repeat)
        if mode == "pair":
            history_global.add(self._tokens[last_speak_A].token)
            history_global.add(self._tokens[last_speak_B].token)
        else:
            history_A.add(self._tokens[last_speak_A].token)
            history_B.add(self._tokens[last_speak_B].token)

        samples = {"A": [], "B": []}
        trace: List[dict] = []

        if mode == "pair":
            # ========== PAIR MODE: STRICT ALTERNATION + EVENT-BASED ===========
            # n_turns means: target number of successful emissions per speaker
            # Total events = 2 * n_turns (alternating A, B, A, B...)
            n_events_target = 2 * n_turns
            n_burn_events = 2 * burn_in_turns

            # Event-based recording (only record when truly emit)
            events_A: List[dict] = []
            events_B: List[dict] = []

            pass_count_A = 0
            pass_count_B = 0

            event_id = 0
            speaker = "A"  # A starts first

            max_iterations = (n_events_target + n_burn_events) * 1000
            iteration = 0

            while event_id < (n_burn_events + n_events_target) and iteration < max_iterations:
                iteration += 1
                collecting = (event_id >= n_burn_events)

                # Current speaker's state
                if speaker == "A":
                    sidx = 0
                    cur = curA
                    other_last_speak = last_speak_B
                    pass_count = pass_count_A
                else:
                    sidx = 1
                    cur = curB
                    other_last_speak = last_speak_A
                    pass_count = pass_count_B

                # Target category and omega for current speaker
                omega_turn = 1.0
                if speaker == "A":
                    last_cat_B = self._tokens[last_speak_B].category
                    if self.strategy == "neutral":
                        # neutral: base follow (same as leader)
                        target_cat = last_cat_B
                        omega_turn = self.w_base
                    elif self.strategy == "follow":
                        target_cat = last_cat_B
                        omega_turn = self.weight
                    elif self.strategy == "not_follow":
                        target_cat = last_cat_B
                        omega_turn = self.weight
                    elif self.strategy == "follow_the_leader":
                        if self.leader == "A":
                            # A is leader: base follow
                            target_cat = last_cat_B
                            omega_turn = self.w_base
                        else:
                            # A is follower: strong follow
                            target_cat = last_cat_B
                            omega_turn = self.weight
                    else:
                        target_cat = None
                        omega_turn = 1.0
                else:
                    last_cat_A = self._tokens[last_speak_A].category
                    if self.strategy == "neutral":
                        # neutral: base follow (same as leader)
                        target_cat = last_cat_A
                        omega_turn = self.w_base
                    elif self.strategy == "follow":
                        target_cat = last_cat_A
                        omega_turn = self.weight
                    elif self.strategy == "not_follow":
                        target_cat = last_cat_A
                        omega_turn = self.weight
                    elif self.strategy == "follow_the_leader":
                        if self.leader == "A":
                            # B is follower: strong follow
                            target_cat = last_cat_A
                            omega_turn = self.weight
                        else:
                            # B is leader: base follow
                            target_cat = last_cat_A
                            omega_turn = self.w_base
                    else:
                        target_cat = None
                        omega_turn = 1.0

                # With prob p_anchor, apply social MH step before retrieval; otherwise skip social (identity) and do retrieval.
                # Overall per-iteration kernel is a mixture of (K_social ∘ K_retrieval) and (I ∘ K_retrieval).
                do_anchor = (np.random.rand() < self.p_anchor)
                if do_anchor:
                    cur_after_soc, soc_ok = self._social_accept_step(sidx, cur, other_last_speak, history_global)
                else:
                    # Identity kernel: stay at current state (no social update this round)
                    # Still count as a social opportunity for per-iteration statistics
                    self.social_total[sidx] += 1
                    cur_after_soc, soc_ok = cur, False

                # Retrieval
                prop_idx, mh_ok = self._retrieval_step(sidx, cur_after_soc, history_global, target_cat, omega_turn)

                if prop_idx is None:
                    # PASS: accumulate latency, don't switch speaker
                    pass_count += 1
                    if speaker == "A":
                        curA = cur_after_soc
                        pass_count_A = pass_count
                    else:
                        curB = cur_after_soc
                        pass_count_B = pass_count
                    continue

                # SUCCESS: emit token
                speak_idx = prop_idx
                token = self._tokens[speak_idx].token
                category = self._tokens[speak_idx].category

                # Update history
                history_global.add(token)

                # Update speaker state
                if speaker == "A":
                    curA = speak_idx
                    last_speak_A = speak_idx
                    if collecting:
                        samples["A"].append(self._tokens[speak_idx])
                        events_A.append({
                            "event": event_id - n_burn_events,
                            "token": token,
                            "category": category,
                            "n_pass_before": pass_count,
                            "latency_turns": pass_count + 1,
                            "social_accepted": int(soc_ok),
                            "retrieval_accepted": int(mh_ok),
                            "target_category": target_cat,
                        })
                    pass_count_A = 0
                    speaker = "B"
                else:
                    curB = speak_idx
                    last_speak_B = speak_idx
                    if collecting:
                        samples["B"].append(self._tokens[speak_idx])
                        events_B.append({
                            "event": event_id - n_burn_events,
                            "token": token,
                            "category": category,
                            "n_pass_before": pass_count,
                            "latency_turns": pass_count + 1,
                            "social_accepted": int(soc_ok),
                            "retrieval_accepted": int(mh_ok),
                            "target_category": target_cat,
                        })
                    pass_count_B = 0
                    speaker = "A"

                event_id += 1

                # Early stop
                if len(history_global) >= len(self._tokens):
                    logger.info("All tokens recalled. Early stop at event %d.", event_id)
                    break

            if iteration >= max_iterations:
                logger.warning("Reached max iterations (%d), stopping.", max_iterations)

            event_records = {
                "events_A": events_A,
                "events_B": events_B,
            }
            return samples, trace, event_records, {}

        # ========== INDIVIDUAL MODE: STRICT ALTERNATION + EVENT-BASED ===========
        # Same mechanism as pair mode, but:
        # - Private histories (history_A, history_B)
        # - No social anchoring
        # - No partner-based strategy (each speaker retrieves independently)

        n_events_target = 2 * n_turns
        n_burn_events = 2 * burn_in_turns

        events_A: List[dict] = []
        events_B: List[dict] = []

        pass_count_A = 0
        pass_count_B = 0

        event_id = 0
        speaker = "A"  # A starts first

        max_iterations = (n_events_target + n_burn_events) * 1000
        iteration = 0

        while event_id < (n_burn_events + n_events_target) and iteration < max_iterations:
            iteration += 1
            collecting = (event_id >= n_burn_events)

            if speaker == "A":
                sidx = 0
                cur = curA
                hist = history_A
                pass_count = pass_count_A
            else:
                sidx = 1
                cur = curB
                hist = history_B
                pass_count = pass_count_B

            # Individual mode: no partner-conditioned bias, no social anchor.
            target_cat: Optional[str] = None
            omega_turn = 1.0
            cur_after_soc = cur
            soc_ok = False

            # Retrieval (uses private history)
            prop_idx, mh_ok = self._retrieval_step(sidx, cur_after_soc, hist, target_cat, omega_turn)

            if prop_idx is None:
                # PASS: accumulate latency, don't switch speaker
                pass_count += 1
                if speaker == "A":
                    curA = cur_after_soc
                    pass_count_A = pass_count
                else:
                    curB = cur_after_soc
                    pass_count_B = pass_count
                continue

            # SUCCESS: emit token
            speak_idx = prop_idx
            token = self._tokens[speak_idx].token
            category = self._tokens[speak_idx].category

            # Update private history
            hist.add(token)

            # Update speaker state
            if speaker == "A":
                curA = speak_idx
                last_speak_A = speak_idx
                if collecting:
                    samples["A"].append(self._tokens[speak_idx])
                    events_A.append({
                        "event": event_id - n_burn_events,
                        "token": token,
                        "category": category,
                        "n_pass_before": pass_count,
                        "latency_turns": pass_count + 1,
                        "social_accepted": 0,  # Always 0 in individual mode
                        "retrieval_accepted": int(mh_ok),
                        "target_category": target_cat,
                    })
                pass_count_A = 0
                speaker = "B"
            else:
                curB = speak_idx
                last_speak_B = speak_idx
                if collecting:
                    samples["B"].append(self._tokens[speak_idx])
                    events_B.append({
                        "event": event_id - n_burn_events,
                        "token": token,
                        "category": category,
                        "n_pass_before": pass_count,
                        "latency_turns": pass_count + 1,
                        "social_accepted": 0,  # Always 0 in individual mode
                        "retrieval_accepted": int(mh_ok),
                        "target_category": target_cat,
                    })
                pass_count_B = 0
                speaker = "A"

            event_id += 1

            # Early stop (individual mode: both histories can grow independently)
            if len(history_A) >= len(self._tokens) and len(history_B) >= len(self._tokens):
                logger.info("Both exhausted (individual mode). Early stop at event %d.", event_id)
                break

        if iteration >= max_iterations:
            logger.warning("Reached max iterations (%d), stopping.", max_iterations)

        event_records = {
            "events_A": events_A,
            "events_B": events_B,
        }
        return samples, trace, event_records, {}


# =====================================================
# CLI / main
# =====================================================

def _parse_csv_set(s: str) -> Set[str]:
    s = (s or "").strip()
    if not s:
        return set()
    parts = [p.strip() for p in s.split(",")]
    return {p for p in parts if p}

def write_events_csv(event_records: dict, out_csv: str) -> None:
    """
    Write event-based CSV: one row per emission event (combines A and B).
    PASS periods are accumulated into latency_turns.

    Columns:
      event, speaker, token, category, latency_turns, n_pass_before,
      social_accepted, retrieval_accepted, target_category
    """
    events_A = event_records.get("events_A", [])
    events_B = event_records.get("events_B", [])

    # Combine and sort by event ID
    all_events = []
    for e in events_A:
        all_events.append({**e, "speaker": "A"})
    for e in events_B:
        all_events.append({**e, "speaker": "B"})
    
    # Sort by event ID (for pair mode, alternates A/B; for individual, mixed)
    all_events.sort(key=lambda x: x.get("event", x.get("turn", 0)))

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "event_or_turn",
            "speaker",
            "token",
            "category",
            "latency_turns",
            "n_pass_before",
            "social_accepted",
            "retrieval_accepted",
            "target_category",
        ])
        for e in all_events:
            w.writerow([
                e.get("event", e.get("turn", 0)),
                e["speaker"],
                e["token"],
                e["category"],
                e["latency_turns"],
                e["n_pass_before"],
                e["social_accepted"],
                e["retrieval_accepted"],
                e.get("target_category", ""),
            ])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Social Metropolis-Hastings sampler (Models 1-4): "
                    "two single-chain MH samplers coupled by social anchoring."
    )

    # input
    parser.add_argument("json_file", nargs="?", default="probe_summary.json")
    parser.add_argument("--category-file", type=str, default=None)

    # candidates
    parser.add_argument("--max-candidates", type=int, default=5000)

    # embeddings
    parser.add_argument("--model-name", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--embed-batch", type=int, default=128)

    # target / proposals
    parser.add_argument("--temperature", type=float, default=5.0, help="Target temperature T for π_T.")
    parser.add_argument("--sigma-global", type=float, default=0.9, help="RBF bandwidth for proposal kernel (global and local use same kernel).")
    parser.add_argument("--p-global", type=float, default=0.5)
    parser.add_argument("--p-anchor", type=float, default=1.0, 
                        help="Probability of applying social anchor (mixture kernel: K = p_anchor * K_social + (1-p_anchor) * I). 1.0=always anchor, 0.0=never anchor.")
    parser.add_argument("--n-clusters", type=int, default=8)
    parser.add_argument("--eps", type=float, default=1e-12)

    # task constraint: forbidden category (checked only at retrieval output and init)
    parser.add_argument(
        "--forbid-categories",
        type=str,
        default="other",
        help="Comma-separated categories not allowed as output (retrieval) or initial state. Default: other (mandatory).",
    )

    # protocol
    parser.add_argument("--mode", choices=["pair", "individual"], default="pair")
    parser.add_argument("--n-turns", type=int, default=100)
    parser.add_argument("--burn-in", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None)

    # strategy
    parser.add_argument("--strategy", choices=["neutral", "follow", "not_follow", "follow_the_leader"], default="neutral")
    parser.add_argument("--weight", type=float, default=1.0,
                        help="Multiplicative weight for partner's category (>=0). 1=neutral, >1 follow, <1 not-follow.")
    parser.add_argument("--w-base", type=float, default=1.0,
                        help="Base follow weight: used in neutral strategy (both speakers) and follow_the_leader strategy (leader only). 1.0 = truly neutral.")
    parser.add_argument("--leader", choices=["A", "B"], default="A")

    # output
    parser.add_argument("--save-trace", action="store_true")
    parser.add_argument("--output-file", type=str, default="social_mh_results.json")
    parser.add_argument("--output-csv", type=str, default=None, help="Optional event-based CSV (one row per emission, includes latency).")

    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s: %(message)s",
    )

    if args.seed is not None:
        np.random.seed(args.seed)
        random.seed(args.seed)
        try:
            torch.manual_seed(args.seed)
        except Exception:
            pass
        logger.info("Seed set: %s", args.seed)

    forbid_categories = _parse_csv_set(args.forbid_categories) or {"other"}
    logger.info("forbid_categories = %s", sorted(forbid_categories))

    try:
        with open(args.json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info("Loaded '%s'", args.json_file)
    except Exception as e:
        logger.error("Error loading JSON: %s", e)
        sys.exit(1)

    candidates, total_mass_raw, top10_mass_raw, candidate_source = build_candidates_from_json(
        data, max_candidates=args.max_candidates
    )

    if args.category_file:
        try:
            with open(args.category_file, "r", encoding="utf-8") as f:
                cat_map = json.load(f)
            candidates = map_categories(candidates, cat_map)
            logger.info("Loaded category map '%s'", args.category_file)
        except Exception as e:
            logger.warning("Failed to load category file: %s", e)
            for t in candidates:
                t.category = t.category or "other"
    else:
        for t in candidates:
            t.category = t.category or "other"

    extractor = VectorExtractor(
        model_name=args.model_name,
        device=args.device,
        batch_size=args.embed_batch,
        normalize_embeddings=True,
    )

    sampler = SocialMHSampler(
        vector_extractor=extractor,
        temperature=args.temperature,
        sigma_global=args.sigma_global,
        p_global=args.p_global,
        p_anchor=args.p_anchor,
        n_clusters=args.n_clusters,
        kernel="rbf-cosine",
        eps=args.eps,
        random_state=args.seed,
        forbid_categories=forbid_categories,
        forbid_init_and_output=True,
    )
    sampler.strategy = args.strategy
    sampler.weight = args.weight
    sampler.w_base = args.w_base
    sampler.leader = args.leader

    samples, trace, event_records, _ = sampler.sample(
        candidates,
        n_turns=args.n_turns,
        burn_in_turns=args.burn_in,
        keep_trace=args.save_trace,
        mode=args.mode,
    )

    # Extract events
    events_A = event_records.get("events_A", [])
    events_B = event_records.get("events_B", [])
    
    # Samples: only emitted tokens
    A_tokens = [t.token for t in samples["A"]]
    B_tokens = [t.token for t in samples["B"]]
    all_tokens = A_tokens + B_tokens
    diversity = len(set(all_tokens))

    mh_rates = np.divide(sampler.mh_accepts, np.maximum(1, sampler.mh_total))
    social_rates = np.divide(sampler.social_accepts, np.maximum(1, sampler.social_total))

    attempts_per_word_A = sampler.mh_total[0] / max(1, len(A_tokens))
    attempts_per_word_B = sampler.mh_total[1] / max(1, len(B_tokens))
    
    # Event-based latency stats
    if events_A:
        latencies_A = [e["latency_turns"] for e in events_A]
        mean_latency_A = float(np.mean(latencies_A))
        median_latency_A = float(np.median(latencies_A))
    else:
        mean_latency_A = median_latency_A = 0.0
    
    if events_B:
        latencies_B = [e["latency_turns"] for e in events_B]
        mean_latency_B = float(np.mean(latencies_B))
        median_latency_B = float(np.median(latencies_B))
    else:
        mean_latency_B = median_latency_B = 0.0

    # Category counts: from emitted tokens
    per_cat = Counter([t.category for t in samples["A"] + samples["B"]])

    logger.info("=" * 60)
    logger.info("Social MH diagnostics (event-based, strict alternation)")
    logger.info("=" * 60)
    logger.info("Mode: %s", args.mode)
    if args.mode == "pair":
        logger.info("  - Shared history (strict no-repeat)")
        logger.info("  - Social anchoring enabled (p_anchor=%.2f)", args.p_anchor)
        if args.strategy == "follow_the_leader":
            logger.info(
                "  - Strategy: %s, Weight (follower): %s, W_base (leader): %s, Leader: %s",
                args.strategy, args.weight, args.w_base, args.leader,
            )
        elif args.strategy == "neutral":
            logger.info("  - Strategy: %s, W_base: %s", args.strategy, args.w_base)
        else:
            logger.info("  - Strategy: %s, Weight: %s", args.strategy, args.weight)
    else:
        logger.info("  - Private histories (A/B independent)")
        logger.info("  - NO social anchoring (pure retrieval chains)")
        logger.info("  - Strategy bias: OFF (individual mode is partner-blind)")
    logger.info("Forbidden categories: %s", sorted(forbid_categories))
    logger.info("Unique items (post burn-in): %d / %d", diversity, len(candidates))
    logger.info("Events emitted: A=%d, B=%d", len(events_A), len(events_B))
    logger.info("Samples length: A=%d, B=%d", len(A_tokens), len(B_tokens))
    logger.info(
        "MH acceptance A: %.2f%%  [%d/%d]",
        100 * mh_rates[0], sampler.mh_accepts[0], sampler.mh_total[0],
    )
    logger.info(
        "MH acceptance B: %.2f%%  [%d/%d]",
        100 * mh_rates[1], sampler.mh_accepts[1], sampler.mh_total[1],
    )
    logger.info("History-rejected proposals A: %d", int(sampler.proposal_history_rejects[0]))
    logger.info("History-rejected proposals B: %d", int(sampler.proposal_history_rejects[1]))
    logger.info("Forbidden-category rejected proposals A: %d", int(sampler.proposal_invalid_rejects[0]))
    logger.info("Forbidden-category rejected proposals B: %d", int(sampler.proposal_invalid_rejects[1]))
    if args.mode == "pair":
        logger.info(
            "Social acceptance A: %.2f%%  [%d/%d]",
            100 * social_rates[0], sampler.social_accepts[0], sampler.social_total[0],
        )
        logger.info(
            "Social acceptance B: %.2f%%  [%d/%d]",
            100 * social_rates[1], sampler.social_accepts[1], sampler.social_total[1],
        )
    else:
        logger.info("Social acceptance: N/A (individual mode, no social)")
    logger.info("MH attempts/word A: %.2f", attempts_per_word_A)
    logger.info("MH attempts/word B: %.2f", attempts_per_word_B)
    logger.info("Mean latency A: %.2f turns (median: %.0f)", mean_latency_A, median_latency_A)
    logger.info("Mean latency B: %.2f turns (median: %.0f)", mean_latency_B, median_latency_B)
    logger.info("Per-category counts:")
    for cat, cnt in per_cat.items():
        logger.info("  %s: %d", cat, cnt)

    # compute number of allowed candidates
    allowed_count = int(np.sum(sampler._allowed_mask)) if sampler._allowed_mask is not None else len(candidates)

    results = {
        "parameters": {
            "mode": args.mode,
            "n_turns": args.n_turns,
            "burn_in": args.burn_in,
            "seed": args.seed,
            "temperature": args.temperature,
            "sigma_global": args.sigma_global,
            "p_global": args.p_global,
            "p_anchor": args.p_anchor,
            "n_clusters": args.n_clusters,
            "eps": args.eps,
            "strategy": args.strategy,
            "weight": args.weight,
            "w_base": args.w_base,
            "leader": args.leader,
            "embed_model_name": args.model_name,
            "device": args.device,
            "embed_batch": args.embed_batch,
            "max_candidates": args.max_candidates,
            "candidate_source": candidate_source,
            "forbid_categories": sorted(forbid_categories),
            "allowed_candidate_count": allowed_count,
        },
        "input_mass": {
            "total_mass_raw": float(total_mass_raw),
            "top10_mass_raw": float(top10_mass_raw),
        },
        "diagnostics": {
            "mh_accepts": sampler.mh_accepts.tolist(),
            "mh_totals": sampler.mh_total.tolist(),
            "mh_rates": mh_rates.tolist(),
            "proposal_history_rejects": sampler.proposal_history_rejects.tolist(),
            "proposal_invalid_rejects": sampler.proposal_invalid_rejects.tolist(),
            "social_accepts": sampler.social_accepts.tolist(),
            "social_totals": sampler.social_total.tolist(),
            "social_rates": social_rates.tolist(),
            "mh_attempts_per_word": {"A": float(attempts_per_word_A), "B": float(attempts_per_word_B)},
            "mean_latency": {"A": float(mean_latency_A), "B": float(mean_latency_B)},
            "median_latency": {"A": float(median_latency_A), "B": float(median_latency_B)},
        },
        "performance_metrics": {
            "total_unique_items": int(diversity),
            "total_steps": int(len(all_tokens)),
            "per_category_counts": dict(per_cat),
        },
        "candidate_tokens": [t.token for t in candidates],
        "candidate_probabilities": [float(t.probability) for t in candidates],
        "cluster_labels": sampler.cluster_labels.tolist() if sampler.cluster_labels is not None else None,
        "samples_A": A_tokens,
        "samples_B": B_tokens,
        "samples_A_categories": [t.category for t in samples["A"]],
        "samples_B_categories": [t.category for t in samples["B"]],
        
        # Event-based records (only when truly emit, includes latency)
        "events_A": events_A,
        "events_B": events_B,
    }
    if args.save_trace:
        results["trace"] = trace

    try:
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info("Saved results to '%s'", args.output_file)
        if args.output_csv:
            try:
                write_events_csv(event_records, args.output_csv)
                logger.info("Saved event-based CSV to '%s'", args.output_csv)
            except Exception as e_csv:
                logger.error("Error saving CSV: %s", e_csv)
    except Exception as e:
        logger.error("Error saving results: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()