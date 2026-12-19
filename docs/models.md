# Models

Four state-space models are fitted to the same six cage populations. They
share the genotype transition, observation likelihood and particle filter and
differ only in the fitness terms estimated.

| Internal ID | Name in the manuscript | Parameters | Extra term |
|---|---|---|---|
| `Simple` | Simple model | 6 | — |
| `G0-separate` | G0-separate model | 7 | shared G0 gRNA-carrier multiplier |
| `Bdom` | Bdom model | 7 | background B-carrier fitness |
| `G0+Bdom` | G0+Bdom | 8 | both, in that order |

## Parameters and priors

The first six parameters are identical in all four models:

| Parameter | Prior |
|---|---|
| `Cas9_C_per_copy_fitness` | log-uniform(0.25, 4) |
| `gRNA_D_per_copy_fitness` | log-uniform(0.25, 4) |
| `RYR_I_per_copy_fitness` | log-uniform(0.25, 4) |
| `parental_contribution_ratio_rho` | log-uniform(0.01, 5) |
| `embryo_gRNA_WT_to_R` | Uniform(0, 1) |
| `embryo_RYR_WT_to_R` | Uniform(0, 1) |

The extensions add:

| Parameter | Prior | Models |
|---|---|---|
| `background_B_carrier_fitness` | log-uniform(0.25, 10) | `Bdom`, `G0+Bdom` |
| `shared_all_cages_G0_gRNA_carrier_factor` | log-uniform(0.25, 40) | `G0-separate`, `G0+Bdom` |

Ratio parameters are sampled on the log scale and the two embryo probabilities
on the logit scale, with the Jacobian included in the prior density.

## Implementation map

| Path | Role |
|---|---|
| `ryr_cage/inference/specs.py` | `ModelSpec`, parameter transforms, priors and the four model definitions |
| `ryr_cage/genetics/transmission.py` | genotype transition and observation primitives |
| `ryr_cage/genetics/germline.py` | gamete kernel reconstruction from the documented rules |
| `ryr_cage/inference/full_pf.py` | three-locus particle-filter propagation |
| `ryr_cage/inference/parallel_pf.py` | particle-parallel execution and panel likelihood |
| `ryr_cage/inference/background_pf.py` | unlinked background locus and compact zygote-fusion targets |
| `ryr_cage/inference/background_parallel.py` | particle-parallel background likelihood |
| `ryr_cage/inference/evaluator.py` | unified evaluator used by scripts and samplers |
| `ryr_cage/inference/bayes.py` | Student-t proposals, diagnostics and reciprocal evidence |
| `ryr_cage/inference/pmmh.py` | fixed-proposal pseudo-marginal Metropolis–Hastings kernel |
| `ryr_cage/forecast.py` | forward simulations for background models |
| `ryr_cage/runtime.py` | CPU affinity, thread configuration and source fingerprints |
| `ryr_cage/archive.py` | registry, chain loading and output serialization |

## Genetic transitions

Meiosis is precomputed per sex and parental genotype in `transition_kernel.npz`.
At run time, gametes are drawn from the selected parental classes, embryo
editing converts wild-type haplotypes through `transform_haplotypes`, and
offspring genotype probabilities are formed directly from gamete pairs. The
background models use a compact one-hot zygote-fusion map (`-1` for lethal
pairs), constructed once per panel rather than materializing a dense
haplotype-pair-by-offspring tensor.

The gRNA–*RyR* female map distance is `d = 0.44 M`; the Kosambi mapping
function converts it to a recombination probability
`r = 0.5 * tanh(2d) = 0.3532096601986176`. The four gamete branches therefore
have probabilities `(1-r)/2 = 0.3233951699006912` for each parental haplotype
and `r/2 = 0.1766048300993088` for each recombinant haplotype. Male
recombination remains zero. `model_constants.json` records both the map
distance and the converted probability.
