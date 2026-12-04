# Socially Coupled MCMC

Code and simulation data for modelling cognitive entanglement and collaborative memory retrieval using socially coupled MCMC.

## Overview

- Model comparison (Models 1–5) using ABC-RF.
- Parameter estimation for Model 5 using rejection ABC.
- Posterior predictive checks using independent simulations from accepted posterior draws.

## Quick start

Run the following commands from the repository root:

```bash
Rscript install_r_packages.R
bash run_all.sh
```

The supplied simulation data allow the reported analyses and figures to be reproduced without additional simulations.

## Repository layout

```text
00_Model_code/       Model implementation and simulation scripts
01_probe_assets/     Vocabulary, categories and semantic embeddings
02_simulated_data/   ABC reference tables
03_Model_Compare/    Model comparison
04_Posterior_check/  Parameter inference and posterior predictive checks
```

## Requirements

- R ≥ 4.2
- Python ≥ 3.10 (only required for re-simulation)
- Python dependencies are listed in `requirements.txt`.

## Data availability

The simulation data and posterior predictive results are included in this repository. The original ABC reference tables are provided as frozen simulation outputs.

Participant-level experimental data will be made publicly available upon publication.

## Licence

MIT License (`LICENSE`).
