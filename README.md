# Code and data for *Why are you following me? Exploring how group members jointly sample information and influence group performance*

This is the minimal public reproduction package: the code and the frozen data
needed to recompute every reported statistic and figure. It contains three
separate computations:

1. **Model comparison (Models 1–5)** — ABC random forests (ABC-RF) on ten condition-level means.
2. **Parameter inference (Model 5)** — rejection ABC on 3,000 frozen narrow-prior simulations; tolerance `0.05` accepts 150 posterior draws.
3. **Independent posterior predictive simulations (Model 5)** — each accepted draw is re-simulated with new random seeds over five conditions (150 × 5 × 29 = 21,750 pairs).

The posterior predictive checks (PPCs) and Figure 7 use only the third
computation. Their statistics are **not** the reference-table statistics of the
accepted rows.

## Quick start — reproduce all reported results

```bash
bash run_all.sh
```

From the repository root. This checks/installs the R packages, then runs the two
analysis tracks in a fixed order (`install_r_packages.R` →
`abcrf_prepare_training.R` → `abcrf.R` → `Model5_rejection_abc.R`), regenerating
the model-comparison tables, the PPC fit table, all four figures and their
captions. It starts from the frozen tables in `02_simulated_data/` and the
shipped posterior predictive results in `04_Posterior_check/`; **no Python, GPU
or re-simulation is required**. Windows users need a Bash environment (Git Bash,
MSYS2 or WSL). No fixed runtime is promised: the first run installs R packages.

## Uploading to a fresh, anonymised GitHub repository

This release contains **no git history**: there is no `.git` directory and the
zip contains no commit objects. `.gitignore` is a configuration file for the
new repository, not history. Create a new empty repository and make a single
initial commit so no previous author metadata is carried over:

```bash
unzip Social_LLM_MH_GitHub.zip
cd Social_LLM_MH_GitHub
git init
git add .
git -c user.name="Anonymous" -c user.email="anonymous@users.noreply.github.com" \
    commit -m "Initial public release: code and frozen reproduction data"
git remote add origin <URL-of-a-new-empty-repository>
git push -u origin main
```

Use a fresh, empty repository — do not clone or fork an existing one, and do
not copy any existing `.git` directory into this folder. `CITATION.cff` is
already anonymised (no author names, affiliations or contact details) and
`LICENSE` uses the neutral "The Authors". For stricter anonymisation, replace
the manuscript title in this README and in `CITATION.cff` with a neutral label.
After acceptance, restore the published author list and citation metadata.

## Repository layout

```
00_Model_code/          Python MH sampler, M1–M5 simulators, embedding-cache IO,
                        R summary helpers, batch drivers (documentation)
01_probe_assets/        Precomputed embeddings, source logits, category map,
                        metadata and README (Path B)
02_simulated_data/      Frozen prior / reference tables (ABC inputs)
03_Model_Compare/       ABC-RF model comparison scripts
04_Posterior_check/     Rejection ABC, independent PPC driver, figure scripts,
                        shipped PPC result tables
run_all.sh              One-shot reproduction from shipped data
README.md, LICENSE, CITATION.cff, requirements.txt, .gitignore
```

## Shipped data

| File | Rows | Role |
| ---- | ---- | ---- |
| `02_simulated_data/Model_1_5_prior.csv` | 2,500 | Moderate-prior parameter draws (documentation) |
| `02_simulated_data/Model_1_5_abcrf_ref.csv` | 2,127 | Simulated summary statistics for ABC-RF |
| `02_simulated_data/Model_5_abc_ref.csv` | 3,000 | Narrow-prior Model 5 simulations for rejection ABC |
| `04_Posterior_check/model5_accepted_posterior_draws.csv` | 150 | `abc()`-accepted draws (`fit$unadj.values`) with original IDs and 16 parameters |
| `04_Posterior_check/model5_posterior_predictive_simulations.csv` | 21,750 | Independent re-simulations, pair level |
| `04_Posterior_check/model5_posterior_predictive_summary.csv` | 150 | Per-draw ten condition-level statistics |
| `01_probe_assets/*` | — | Four precomputed probe assets (≈19.2 MB) used by Path B |

The 3,000 reference rows, the 1,720-row balanced training table, the 1,000 trees
and their seed, the tolerance and the 150 accepted parameter values are
unchanged by the independent PPC track. **Generated outputs** (the balanced
training table, ABC-RF vote weights, the ten-statistic fit table, all figures
and captions) are not shipped; `run_all.sh` recreates them. The precomputed
probe assets are shipped so that Path B can be reproduced without re-encoding
or downloading a language model — see `01_probe_assets/README.md`.

## Results

**ABC-RF vote share** (1,000 trees, balanced training set): M5 **79.3%**, M4
17.0%, M3 3.7%, M1/M2 0%; out-of-bag misclassification 0.1128. For the observed
human data, ABC-RF allocated Model 5 with posterior probability **0.8779** (a
different quantity from vote share). Vote shares can shift slightly with R /
`ranger` / `abcrf` versions.

**Posterior predictive coverage**: **7 of 10** observed condition-level means
fall inside the equal-tailed 95% posterior predictive interval, and **6 of 10**
inside the 95% empirical HDI. The misses are all Pr(Follow) conditions —
Nominal, Follow and Follow the Leader under the equal-tailed interval, plus Not
Follow under the HDI. No parameter, seed or accepted draw was re-filtered,
replaced or tuned to improve coverage. Full numbers are written to
`04_Posterior_check/model5_posterior_predictive_fit.csv` by `run_all.sh`.

**Figures** are generated into `03_Model_Compare/abcrf_model_compare/figures/`
and `04_Posterior_check/abc_ppc/figures/`; `fig_model5_ppc_2d.{png,pdf}` is
main-text Figure 7 and `fig_model5_posterior.{png,pdf}` is the Supplementary
Materials figure. In the 2-D PPC, `geom_smooth(method = "lm")` draws the **95%
confidence interval around the fitted regression line** — not a credible
interval and not a posterior predictive interval. The **95% posterior
predictive interval** for each statistic is tabulated in the fit table.
Captions refer to **Experiments 1 and 2**. Layout, colours, fonts, condition
order, axes, observed data and output formats are unchanged.

## Optional Path B — full independent re-simulation

```bash
# 1. Export the 150 accepted draws from abc()
PPC_EXPORT_ONLY=1 Rscript 04_Posterior_check/Model5_rejection_abc.R

# 2. Re-simulate all 150 draws using the shipped, read-only embedding cache
OMP_NUM_THREADS=1 python3 04_Posterior_check/run_model5_posterior_predictive.py --workers 3

# 3. Rebuild the PPC figures, intervals and fit table
Rscript 04_Posterior_check/Model5_rejection_abc.R
```

Step 2 is the only expensive command (≈ 2 h 26 min for 21,750 pairs with 3
workers in the environment used to produce the shipped CSVs). It keeps all 16
parameters fixed, uses new reproducible seeds (`2026120300 + draw_id × 100000`,
disjoint from every original seed), loads the precomputed embedding cache from
`01_probe_assets/` read-only (no `SentenceTransformer`, no re-encoding, no model
download), and never re-filters or re-tunes anything. `--resume` continues from
per-draw checkpoints; `--engine reference` reproduces the unoptimised sampler for
equivalence checks; `--verify-only` checks cache, parameters and seeds without
simulating. See `01_probe_assets/README.md` for the cache fingerprints.

`04_Posterior_check/verify_ppc_summary_with_r.R` recomputes draw 1's statistics
with the original R helper as a cross-check. It needs the draw-1 per-pair raw
event JSON, which is not distributed here; generate it with
`--raw-events-draws 1` in step 2, or request it from the authors.

## Data availability statement (draft for the manuscript)

> The code, frozen simulation tables, accepted posterior draws, posterior
> predictive results and precomputed probe assets supporting this article are
> publicly archived at `[REPOSITORY DOI / permanent URL]`. Participant-level
> human data (N = 118) are not shared because of the consent and
> confidentiality terms under which they were collected; the ten
> condition-level means used as ABC targets are hard-coded in the analysis
> scripts. The probe assets are derivatives of third-party language models and
> their redistribution terms are subject to author confirmation. No other
> restrictions apply.

**Before submission, the authors should:** (i) deposit this repository in a
permanent, citable repository (Zenodo, OSF or Dataverse) and put the resulting
DOI in place of the placeholder above — a personal or departmental webpage does
not qualify; (ii) give that link under the manuscript section heading
*Supplementary material*, as required by the journal, with a concise caption
for each deposited file; (iii) confirm the statement is consistent with the
journal's Data Availability Statement text that appears in the published
article. Under the journal's policy, all empirical papers must archive their
data on acceptance unless a compelling reason (e.g. confidentiality) applies;
the action editor is the final arbiter of such exceptions.

## Reproduction limits (stated as-is)

- **Frozen reference tables.** The tables in `02_simulated_data/` are the authors' original simulation output. The batch drivers in `00_Model_code/` document how prior rows map to simulator runs and how pair events become summary statistics, but they cannot rebuild the frozen tables: the filtering from 2,500 to 2,127 rows, the column-reduction step, the non-deterministic seeds of `Model_5_abc_ref.csv` and its `weight_leader_follow` column are not defined here. The statistical analyses do not depend on that step.
- **Human Experiment data.** Participant-level data are not distributed; the ten condition-level means used as ABC targets are hard-coded in `04_Posterior_check/Model5_rejection_abc.R` and `03_Model_Compare/abcrf.R`. Release timing and terms are for the authors to confirm.
- **Derived probe assets.** Shipped with this release and used only by Path B; see `01_probe_assets/README.md`. They are read-only and affect no reported result. Redistribution terms for these third-party-model derivatives still require author confirmation.
- **Environment.** R ≥ 4.2 (verified with 4.3.3); packages `abc`, `abcrf`, `dplyr`, `ggplot2`, `jsonlite`, `patchwork`, `readr`, `tidyr` are installed by `install_r_packages.R`. Python ≥ 3.10 (see `requirements.txt`) is needed only for Path B. Exact package versions were not frozen in this release.
- **No CI.** No GitHub Actions workflow is shipped; reproduction was verified locally with `bash run_all.sh`.

## Licence and items requiring author confirmation

Code is released under **MIT** (`LICENSE`, `Copyright (c) 2026 The Authors`).
Before public release, confirm:

- **Copyright holder** — `LICENSE` uses the placeholder "The Authors".
- **Citation metadata** — `CITATION.cff` is anonymised for peer review: author names, affiliations, contact details and the repository URL are withheld. After acceptance, restore the published author list, contact, `repository-code`, article `preferred-citation` (title, journal, volume, pages, DOI), `version` / `date-released`, emails and ORCIDs.
- **Data redistribution** — the four Gemma-2 / MiniLM-derived probe assets are now shipped with the repository. Confirm their licence terms permit redistribution, and that the frozen tables and simulation outputs may be redistributed. If the probe assets cannot be shared, remove them and use the rebuild procedure in `01_probe_assets/README.md`; Path A and every reported result are unaffected.
- **Double-blind review** — the journal uses double-anonymized peer review. This release is already anonymised: no `.git` history is bundled, `CITATION.cff` carries no author identity and `LICENSE` is neutral. Create a fresh repository with a single commit (see above) and optionally replace the manuscript title for stricter anonymisation.
- **Human data release** — confirm the repository URL and the timing/terms for releasing participant-level data.
