# Socially Coupled MCMC

Code and simulation data for a socially coupled MCMC model of cognitive entanglement and collaborative memory retrieval.

## Reproducing the results

From the repository root, run:

```bash
bash run_all.sh
```

This reproduces the ABC-RF model comparison, rejection ABC parameter estimates, posterior predictive checks, and figures using the supplied simulation data. No additional simulations are required.

## Repository structure

| Directory | Contents |
|---|---|
| `00_Model_code/` | Model implementation and simulation scripts |
| `01_probe_assets/` | Precomputed embeddings and vocabulary data |
| `02_simulated_data/` | Prior samples and ABC reference tables |
| `03_Model_Compare/` | ABC-RF model comparison |
| `04_Posterior_check/` | Parameter estimation and posterior predictive checks |

## Posterior predictive simulations

Each of the 150 accepted Model 5 posterior parameter draws was independently re-simulated using new random seeds, with 29 pairs per condition across five conditions (21,750 simulated pairs in total).

To regenerate these simulations:

```bash
PPC_EXPORT_ONLY=1 Rscript 04_Posterior_check/Model5_rejection_abc.R

OMP_NUM_THREADS=1 python3 04_Posterior_check/run_model5_posterior_predictive.py --workers 3

Rscript 04_Posterior_check/Model5_rejection_abc.R
```

Precomputed embeddings are provided. No language model download or re-encoding is required.

## Requirements

- R ≥ 4.2
- Python ≥ 3.10 (only required for re-simulation)
- Python dependencies are listed in `requirements.txt`.

## Reproducibility

The reported analyses can be reproduced using the supplied reference tables and posterior predictive data. The historical ABC reference tables are provided as frozen simulation outputs; their exact original generation cannot be reproduced from the available scripts alone.

Participant-level experimental data are not included in this repository. The observed condition-level summary statistics used for model fitting are provided in the analysis scripts.

## Licence

The source code is released under the MIT License.
