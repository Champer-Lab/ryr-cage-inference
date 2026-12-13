# Models

Four state-space models are fitted to the same six cage populations. They share
the genotype transition and observation code and differ only in which fitness
terms are estimated.

| Internal ID | Name in the manuscript | Parameters | Extra term |
|---|---|---|---|
| `M1ER` | simple model | 6 | — |
| `M2ER` | G0 separate model | 7 | shared G0 gRNA-carrier multiplier |
| `Bdom` | Bdom model | 7 | background B-carrier fitness |
| `G0Bdom` | G0 + Bdom | 8 | both, in that order |

The first six parameters are identical in all four models:

| Parameter | Prior |
|---|---|
| `Cas9_C_per_copy_fitness` | log-uniform(0.25, 4) |
| `gRNA_D_per_copy_fitness` | log-uniform(0.25, 4) |
| `RYR_I_per_copy_fitness` | log-uniform(0.25, 4) |
| `parental_contribution_ratio_rho` | log-uniform(0.01, 5) |
| `embryo_gRNA_WT_to_R` | Uniform(0, 1) |
| `embryo_RYR_WT_to_R` | Uniform(0, 1) |

The two extensions add

| Parameter | Prior | Models |
|---|---|---|
| `background_B_carrier_fitness` | log-uniform(0.25, 10) | `Bdom`, `G0Bdom` |
| `shared_all_cages_G0_gRNA_carrier_factor` | log-uniform(0.25, 40) | `M2ER`, `G0Bdom` |

Ratio parameters are sampled on the log scale and the two embryo probabilities
on the logit scale, with the Jacobian included in the prior density.

## Implementation map

| Path | Role | Models |
|---|---|---|
| `gene_drive_pf/model.py` | genotype transition and observation primitives, identical in all four | all |
| `model_comparison/model_specs.py` | transforms, priors, panel dependence, parameter vectors | all |
| `model_comparison/full_pf.py`, `parallel_pf.py` | particle filter with the observation-guided proposal | all |
| `model_comparison/inference.py` | likelihood evaluator, chain runner, checkpointing | all |
| `model_comparison/pmmh_core.py` | fixed three-component Metropolis–Hastings kernel | all |
| `model_comparison/bayes_core.py` | Student-t proposals, ellipsoid fit, reciprocal evidence, R-hat and ESS | all |
| `model_comparison/germline.py` | gamete kernel construction | all |
| `background_pf.py`, `background_parallel.py` | particle filter with the unlinked background locus | `Bdom`, `G0Bdom` |
| `model.py` | model assembly | `M1ER`, `Bdom`, `G0Bdom` |
| `baseline_model.py` | the simple model reused as the background extension's base | `Bdom`, `G0Bdom` |
| `predictive.py` | forward simulation at fixed parameters | `Bdom`, `G0Bdom` |
| `prepare.py` | pilot run and proposal training | `M1ER`, `Bdom`, `G0Bdom` |
| `run_chain.py` | per-chain sampler | `M1ER`, `Bdom`, `G0Bdom` |
| `run_all.py` | six-hour launcher | `M1ER` |
| `run_20h.py`, `run_26h.py` | bounded launchers | `Bdom`, `G0Bdom` |
| `run_experiment.py`, `compare.py`, `gaussian_kernel.py` | paired proposal-kernel benchmark | `M2ER` |
| `diagnose.py` | per-model diagnostics | `M1ER`, `Bdom`, `G0Bdom` |
| `analysis/` | per-model report and the auxiliary evidence run | `Bdom`, `G0Bdom` |
| `tests/validate.py` | model-specific consistency checks | `Bdom`, `G0Bdom` |

The seven `model_comparison` modules are identical across the four model
directories, and so is `gene_drive_pf/model.py`; `Bdom` and `G0Bdom` also share
`background_parallel.py`. The duplication is intentional: the code was archived
per model, and each settings file records the hashes it was written with.
