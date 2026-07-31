# =============================================================================
# 
#
# Copyright (c) 2026 Futurewei Technologies, Inc.
#
# All rights reserved.
# Licensed under the MIT License (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#      https://opensource.org/licenses/MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A 
# PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT 
# HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION 
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE 
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# =============================================================================

"""Public Qwen/store representation for morphology VQA teacher training.

Reads cached option-scoring samples.parquet files
(suite option_scoring_allq_logits_20260609; Qwen-only by default) and packs, per survey, per question:

    F  [G, C]    human vote fractions (0 where question not asked)
    P  [G, K, C] per-teacher option probabilities (renormalized, rows sum to 1)
    L  [G, K, C] log(P) (clipped)
    N  [G]       human vote count for the question (CD: total-votes column;
                 Euclid: smallest-denominator recovery from fractions, NaN if failed)
    pi [G]       P(question asked | human fractions) via the per-survey tree rules

plus survey-level: object_id, asked masks, eval-subset masks (random512 /
tree_balanced), depth map, and a build report with all consistency checks.

The decision trees differ slightly between surveys (where clumps/merging
attach), so pi uses per-survey parent rules, validated against the empirical
"votes exist" pattern in the build report.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SUITE = "option_scoring_allq_logits_20260609"
PRED_DIR = ROOT / "artifacts/results/vqa_option_scoring"
TESTSET_DIR = ROOT / "artifacts/processed/vqa_zero_shot"
STORE_DIR = ROOT / "artifacts/results/morphology_vqa_teacher/store"
LEGACY_STORE_DIR = ROOT / "artifacts/results/ensemble_transfer/store"

# The public main method only needs the Qwen teacher. By default, build the
# store from cached Qwen option-scoring logits plus the vote/hard-label columns
# in that parquet. Set GZ_REPRO_MODELS to a comma list only for private audits.
MODELS = [m for m in os.environ.get("GZ_REPRO_MODELS", "qwen35_9b").split(",") if m]
SURVEYS = [s for s in os.environ.get("GZ_REPRO_SURVEYS", "cosmic_dawn,euclid").split(",") if s]
SURVEY_RUN_TESTSET = {"cosmic_dawn": "cd_full", "euclid": "euclid_q1_random_cdsize"}

# `euclid_q1_random_cdsize` is a CD-size random subsample of Euclid Q1, drawn
# independently of the tree-balanced test set, so it only contains ~12% of the
# 1,168 Euclid tree-balanced galaxies. cosmic_dawn's run_testset (`cd_full`) is
# the entire CD survey and already contains 100% of the CD tree-balanced
# galaxies, so it needs no supplement. Filling the Euclid gap from the
# treebal-specific Qwen zero-shot run (which does cover all 1,168) keeps the
# tree-balanced test set fully evaluable without changing train_pool
# membership: the supplement rows are, by construction, exactly the test-set
# galaxies missing from the training-pool file, so `train_eval_rows` still
# excludes them from `train_pool` via the `held` mask -- only test-set
# coverage grows, distillation/selection over the pool is unaffected.
TREEBAL_SUPPLEMENT = {
    "euclid": PRED_DIR / "qwen35med_treebal_v0_qwen35_9b_treebal_t64_all_oracle_history" / "samples.parquet",
}

QUESTIONS = [
    "smooth-or-featured", "how-rounded", "disk-edge-on", "edge-on-bulge",
    "has-spiral-arms", "bar", "bulge-size", "spiral-winding",
    "spiral-arm-count", "problem", "artifact", "merging", "clumps",
]

OPTIONS = {
    "smooth-or-featured": ["smooth", "featured-or-disk", "problem"],
    "how-rounded": ["round", "in-between", "cigar-shaped"],
    "disk-edge-on": ["yes", "no"],
    "edge-on-bulge": ["rounded", "boxy", "none"],
    "has-spiral-arms": ["yes", "no"],
    "bar": ["strong", "weak", "no"],
    "bulge-size": ["dominant", "large", "moderate", "small", "none"],
    "spiral-winding": ["tight", "medium", "loose"],
    "spiral-arm-count": ["1", "2", "3", "4", "more-than-4", "cant-tell"],
    "problem": ["star", "zoom", "artifact"],
    "artifact": ["satellite", "scattered", "diffraction", "ray", "saturation", "other", "ghost"],
    "merging": ["none", "minor-disturbance", "major-disturbance", "merger"],
    "clumps": ["yes", "no"],
}

# Tree depth used for the path survival curve (merging/clumps come after the
# main branch finishes, so they sit at the deepest level).
DEPTH = {
    "smooth-or-featured": 0,
    "how-rounded": 1, "disk-edge-on": 1, "problem": 1,
    "edge-on-bulge": 2, "has-spiral-arms": 2, "bar": 2, "bulge-size": 2, "artifact": 2,
    "spiral-winding": 3, "spiral-arm-count": 3,
    "merging": 4, "clumps": 4,
}

TESTSETS = {
    "random512": TESTSET_DIR / "cd_euclid_qwen3vl_random512.parquet",
    "tree_balanced": TESTSET_DIR / "cd_euclid_tree_balanced_t64_max2048.parquet",
}

EPS = 1e-12


def _f(q: str, F: dict, opt: str) -> np.ndarray:
    return F[q][:, OPTIONS[q].index(opt)]


def compute_pi(survey: str, F: dict) -> dict:
    """P(question asked) per galaxy from human fractions, per-survey tree rules.

    A parent that was never asked has an all-zero fraction row, which makes
    every downstream pi 0 automatically.
    """
    G = F["smooth-or-featured"].shape[0]
    smooth = _f("smooth-or-featured", F, "smooth")
    feat = _f("smooth-or-featured", F, "featured-or-disk")
    prob = _f("smooth-or-featured", F, "problem")
    deo_yes = _f("disk-edge-on", F, "yes")
    deo_no = _f("disk-edge-on", F, "no")
    hsa_yes = _f("has-spiral-arms", F, "yes")
    prob_art = _f("problem", F, "artifact")

    pi = {
        "smooth-or-featured": np.ones(G),
        "how-rounded": smooth,
        "disk-edge-on": feat,
        "edge-on-bulge": feat * deo_yes,
        "has-spiral-arms": feat * deo_no,
        "bar": feat * deo_no,
        "bulge-size": feat * deo_no,
        "spiral-winding": feat * deo_no * hsa_yes,
        "spiral-arm-count": feat * deo_no * hsa_yes,
        "problem": prob,
        "artifact": prob * prob_art,
    }
    if survey == "cosmic_dawn":
        pi["merging"] = 1.0 - prob
        pi["clumps"] = feat
    else:  # euclid
        pi["merging"] = np.ones(G)
        pi["clumps"] = feat * deo_no
    return pi


def recover_vote_counts(F: dict, asked: dict, n_max: int = 80) -> dict:
    """Per (galaxy, question), smallest denominator n such that every fraction
    is ~ k/n. Returns NaN where unrecoverable or not asked."""
    out = {}
    for q in QUESTIONS:
        Fq = F[q]
        G = Fq.shape[0]
        N = np.full(G, np.nan)
        remaining = asked[q].copy()
        for n in range(1, n_max + 1):
            if not remaining.any():
                break
            scaled = Fq[remaining] * n
            ok = np.all(np.abs(scaled - np.round(scaled)) < 1e-6 * n + 1e-9, axis=1)
            idx = np.flatnonzero(remaining)[ok]
            N[idx] = n
            remaining[idx] = False
        out[q] = N
    return out


def store_path(survey: str) -> Path:
    preferred = STORE_DIR / f"{survey}.npz"
    if preferred.exists():
        return preferred
    legacy = LEGACY_STORE_DIR / f"{survey}.npz"
    if legacy.exists():
        return legacy
    return preferred


def hard_label_path(survey: str) -> Path:
    preferred = STORE_DIR / f"{survey}.hard.parquet"
    if preferred.exists():
        return preferred
    legacy = LEGACY_STORE_DIR / f"{survey}.hard.parquet"
    if legacy.exists():
        return legacy
    return preferred


def merge_treebal_supplement(df: pd.DataFrame, survey: str) -> tuple[pd.DataFrame, dict]:
    """Fill any tree-balanced test galaxies missing from the run-testset frame.

    Returns the (possibly extended) frame plus a small report dict. A no-op
    unless `survey` has a `TREEBAL_SUPPLEMENT` entry, the tree-balanced test
    parquet has been built locally, and there is an actual gap to fill.
    """
    info: dict = {"supplement_used": False, "rows_added": 0}
    supplement_path = TREEBAL_SUPPLEMENT.get(survey)
    treebal_path = TESTSETS["tree_balanced"]
    if (
        supplement_path is None
        or not supplement_path.exists()
        or not Path(treebal_path).exists()
        or len(MODELS) != 1
    ):
        # The supplement only carries Qwen columns; with >1 MODELS (private
        # multi-teacher audits via GZ_REPRO_MODELS) merging it would break the
        # cross-model object_id-alignment assert below, so skip it there.
        return df, info

    treebal_ids = set(
        pd.read_parquet(treebal_path, columns=["dataset", "object_id"])
        .loc[lambda t: t["dataset"] == survey, "object_id"]
        .astype(str)
    )
    have_ids = set(df["object_id"].astype(str))
    missing_ids = treebal_ids - have_ids
    if not missing_ids:
        return df, info

    supplement = pd.read_parquet(supplement_path)
    supplement = supplement[
        (supplement["dataset"] == survey) & supplement["object_id"].astype(str).isin(missing_ids)
    ]
    still_missing = missing_ids - set(supplement["object_id"].astype(str))
    if still_missing:
        raise ValueError(
            f"{survey}: {len(still_missing)} tree-balanced galaxies absent from both "
            f"{SUITE}_{MODELS[0]}_{SURVEY_RUN_TESTSET[survey]}_all_questions_plain and "
            f"the treebal supplement {supplement_path.name}"
        )
    missing_cols = set(df.columns) - set(supplement.columns)
    if missing_cols:
        raise ValueError(f"{survey}: treebal supplement is missing columns {sorted(missing_cols)}")
    supplement = supplement[df.columns]
    for col in df.columns:
        if str(df[col].dtype) != str(supplement[col].dtype):
            supplement[col] = supplement[col].astype(df[col].dtype)

    info = {"supplement_used": True, "rows_added": len(supplement), "supplement_path": str(supplement_path)}
    return pd.concat([df, supplement], ignore_index=True), info


def build_store(survey: str) -> dict:
    report = {"survey": survey, "checks": {}}
    run_testset = SURVEY_RUN_TESTSET[survey]

    dfs = {}
    for m in MODELS:
        p = PRED_DIR / f"{SUITE}_{m}_{run_testset}_all_questions_plain" / "samples.parquet"
        df = pd.read_parquet(p)
        if m == MODELS[0]:
            df, supplement_info = merge_treebal_supplement(df, survey)
            report["treebal_supplement"] = supplement_info
        df = df.sort_values("object_id").reset_index(drop=True)
        dfs[m] = df

    oid = dfs[MODELS[0]]["object_id"].to_numpy()
    for m in MODELS[1:]:
        assert (dfs[m]["object_id"].to_numpy() == oid).all(), f"object_id mismatch {m}"
    G = len(oid)
    report["n_galaxies"] = G

    # Human fractions must be identical across all model files (same GT). This
    # is vacuous for the default one-model/Qwen-only reproduction.
    vote_cols = [f"vote__{q}__{o}" for q in QUESTIONS for o in OPTIONS[q]]
    a = dfs[MODELS[0]][vote_cols].to_numpy(dtype=float)
    for m in MODELS[1:]:
        b = dfs[m][vote_cols].to_numpy(dtype=float)
        same = np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-12)
        report["checks"][f"votes_identical_{m}"] = bool(same)
        assert same, f"vote__ columns differ between {MODELS[0]} and {m}"

    F, P, L, asked = {}, {}, {}, {}
    base = dfs[MODELS[0]]
    for q in QUESTIONS:
        opts = OPTIONS[q]
        Fq = np.nan_to_num(base[[f"vote__{q}__{o}" for o in opts]].to_numpy(dtype=float))
        s = Fq.sum(axis=1)
        ask = s > 0.5
        # renormalize tiny float wobble on asked rows
        Fq[ask] = Fq[ask] / s[ask, None]
        bad = ask & (np.abs(s - 1.0) > 0.01)
        report["checks"].setdefault("fraction_sum_off_by_>1pct", {})[q] = int(bad.sum())
        F[q], asked[q] = Fq, ask

        Pq = np.empty((G, len(MODELS), len(opts)))
        for k, m in enumerate(MODELS):
            lp = dfs[m][[f"option_logprob__{q}__{o}" for o in opts]].to_numpy(dtype=float)
            z = lp - lp.max(axis=1, keepdims=True)
            pr = np.exp(z)
            pr /= pr.sum(axis=1, keepdims=True)
            pcol = dfs[m][[f"option_prob__{q}__{o}" for o in opts]].to_numpy(dtype=float)
            close = float(np.nanmax(np.abs(pr - pcol)))
            report["checks"].setdefault("renorm_vs_option_prob_maxdiff", {}).setdefault(q, {})[m] = close
            Pq[:, k, :] = pr
        P[q] = Pq
        L[q] = np.log(np.clip(Pq, EPS, 1.0))

    pi = compute_pi(survey, F)
    # Record this as a diagnostic only. Soft reachability is a continuous tree
    # probability, so low agreement with a thresholded human asked-mask is not
    # itself an error and must not emit a runtime warning.
    for q in QUESTIONS:
        agree = float(((pi[q] > 0.01) == asked[q]).mean())
        report["checks"].setdefault("pi_pos_vs_asked_agreement", {})[q] = agree

    # vote counts
    if survey == "cosmic_dawn":
        N = {}
        for q in QUESTIONS:
            col = f"{q}-cd_total-votes"
            N[q] = np.nan_to_num(base[col].to_numpy(dtype=float))
            N[q][~asked[q]] = np.nan
        # cross-check pi against N_q / N_root on asked rows
        root = np.nan_to_num(N["smooth-or-featured"], nan=0.0)
        diffs = {}
        for q in QUESTIONS:
            m = asked[q] & (root > 0) & ~np.isnan(N[q])
            if m.sum():
                diffs[q] = float(np.median(np.abs(N[q][m] / root[m] - pi[q][m])))
        report["checks"]["cd_median_|N_ratio - pi|"] = diffs
    else:
        N = recover_vote_counts(F, asked)
        rec = {q: float(np.isfinite(N[q][asked[q]]).mean()) if asked[q].any() else 1.0 for q in QUESTIONS}
        report["checks"]["euclid_N_recovery_rate"] = rec
        # GZ Euclid fractions are weighted aggregates, not k/N rationals: if
        # recovery fails broadly, the few "successes" are coincidences. Drop
        # them all so omega degrades cleanly to pi * 1.
        mean_rec = float(np.mean(list(rec.values())))
        if mean_rec < 0.5:
            N = {q: np.full(G, np.nan) for q in QUESTIONS}
            report["checks"]["euclid_N_decision"] = (
                f"recovery rate {mean_rec:.3f} < 0.5 -> N unavailable, omega = pi")

    # eval-subset masks. A test set whose parquet is absent (e.g. random512 is
    # not part of the default rebuild) degrades to an empty mask instead of
    # failing the whole store build.
    masks = {}
    for name, path in TESTSETS.items():
        if not Path(path).exists():
            masks[name] = np.zeros(G, dtype=bool)
            report.setdefault("testset_overlap", {})[name] = {
                "testset_n": 0, "in_store": 0, "missing": True}
            continue
        ts = pd.read_parquet(path, columns=["dataset", "object_id"])
        ids = set(ts.loc[ts["dataset"] == survey, "object_id"].astype(str))
        masks[name] = np.isin(oid.astype(str), list(ids))
        report.setdefault("testset_overlap", {})[name] = {
            "testset_n": len(ids), "in_store": int(masks[name].sum())}

    extras = {}
    if survey == "euclid" and "warning_galaxy_fails_training_cuts" in base.columns:
        extras["fails_training_cuts"] = base["warning_galaxy_fails_training_cuts"].to_numpy(dtype=bool)
    for m in MODELS:
        if "prompt_variant" in dfs[m].columns:
            report.setdefault("prompt_variants", {})[m] = dfs[m]["prompt_variant"].astype(str).unique().tolist()

    STORE_DIR.mkdir(parents=True, exist_ok=True)
    arrs = {"object_id": oid.astype(str)}
    for q in QUESTIONS:
        arrs[f"{q}__F"] = F[q]
        arrs[f"{q}__P"] = P[q]
        arrs[f"{q}__L"] = L[q]
        arrs[f"{q}__N"] = N[q]
        arrs[f"{q}__pi"] = pi[q]
        arrs[f"{q}__asked"] = asked[q]
    for name, m in masks.items():
        arrs[f"mask__{name}"] = m
    for name, v in extras.items():
        arrs[f"extra__{name}"] = v
    np.savez_compressed(STORE_DIR / f"{survey}.npz", **arrs)
    with open(STORE_DIR / f"{survey}.report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    return report


class Store:
    """Loaded per-survey store with convenient accessors."""

    def __init__(self, survey: str):
        self.survey = survey
        z = np.load(store_path(survey), allow_pickle=False)
        self.object_id = z["object_id"]
        self.G = len(self.object_id)
        self.F = {q: z[f"{q}__F"] for q in QUESTIONS}
        self.P = {q: z[f"{q}__P"] for q in QUESTIONS}
        self.L = {q: z[f"{q}__L"] for q in QUESTIONS}
        self.N = {q: z[f"{q}__N"] for q in QUESTIONS}
        self.pi = {q: z[f"{q}__pi"] for q in QUESTIONS}
        self.asked = {q: z[f"{q}__asked"] for q in QUESTIONS}
        self.masks = {"full": np.ones(self.G, dtype=bool)}
        for name in TESTSETS:
            self.masks[name] = z[f"mask__{name}"]
        self.extras = {}
        for key in z.files:
            if key.startswith("extra__"):
                self.extras[key[len("extra__"):]] = z[key]

    def omega(self, q: str) -> np.ndarray:
        """Fit/eval weight omega = pi * N  (N=1 where unknown), 0 where not asked."""
        n = np.where(np.isfinite(self.N[q]), self.N[q], 1.0)
        w = self.pi[q] * n
        w[~self.asked[q]] = 0.0
        return w
