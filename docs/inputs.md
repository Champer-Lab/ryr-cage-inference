# Required inputs

The four-model inputs of the archived run are part of this repository and live
at the paths below. The pipeline reads them in place; nothing is downloaded
automatically. If you analyse your own chains, drop them at the same paths and
update `model_registry.json` as described under *Chains*.

## Observation arrays

`models/<ID>/data/observations.npz` — one file per model, identical content:

| Array | Shape | Meaning |
|---|---|---|
| `marker_success` | 6 × 13 × 2 | counted carriers, axis 0 cage, axis 1 generation (G0–G12), axis 2 `[gRNA, Cas9]` |
| `marker_total` | 6 × 13 × 2 | individuals scored for each marker |
| `cohort_size` | 6 × 13 | adult cohort size |
| `ryr_counts` | 6 × 13 × 3 | *RyR* allele copies `[W, I, R]`, 100 per sequenced generation |

Notes that the code relies on:

- array order is gRNA first, Cas9 second;
- control cages encode Cas9 as zero positives with the gRNA total as denominator;
- `ryr_counts` is `-1` in the seven unsequenced generations and sums to 100 in
  the six sequenced ones.

No shipped stage rebuilds these arrays; they are inputs.

## Transition kernel

`models/<ID>/data/transition_kernel.npz`:

| Array | Shape | Meaning |
|---|---|---|
| `gametes` | 2 × 171 × 18 | gamete distribution per sex and genotype pair |
| `features` | 171 × 3 | Cas9, gRNA and *RyR* content of each pair |
| `active` | 171 | pair can occur |
| `pairs` | 171 × 2 | unordered pair of haplotype indices |
| `viable` | 171 | offspring is viable |
| `marker_category` | 171 | fluorescence category |
| `ryr_counts` | 171 × 3 | *RyR* copies per pair |
| `embryo_targets` | 18 × 4 | genotype after each combination of embryonic cuts |
| `wt_flags` | 18 × 2 | wild-type gRNA and *RyR* flags |
| `initial` | 3 | G0 composition |

The kernel is a precomputed product of the genetic rules in
`models/<ID>/model_comparison/germline.py` and of `model_constants.json`. The
original builder needed the source workbooks and is not part of this repository,
so the shipped copy is the only one.

## Chains

`models/<ID>/results/<ID>/chain_<i>.npz`, three per model:

| Array | Shape | Meaning |
|---|---|---|
| `z` | iterations × d | transformed parameter vector at every iteration |
| `panels` | iterations × 6 | log likelihood estimate per cage |
| `pf_seeds` | iterations × 6 | particle-filter seed per cage |
| `accepted` | iterations | Metropolis–Hastings accept flag |
| `kind` | iterations | proposal component: 0 random walk, 1 independent t, 2+ single coordinate |
| `pf_called` | iterations | the filter was evaluated |
| `zero_likelihood` | iterations | the estimate was zero |
| `step_seconds` | iterations | wall clock per iteration |
| `warmup` | scalar | iterations discarded as burn-in |
| `config_sha256` | scalar | hash of the settings file |

`models/<ID>/results/<ID>/settings_<i>.json` (the exact file names are listed in
`model_registry.json`) supplies the priors, particle counts, guide strength,
proposal mean and covariance, seed, burn-in and initial state. The
`source_hashes` block inside a settings file is provenance only: it records which
model files were present when the chain was written, and it is not enforced.

`model_registry.json` also stores the SHA-256 of the archived chains, and
`scripts/common.py` refuses to load a chain whose hash differs. When you analyse
your own chains — for example the output of `scripts/refit.py` — update or
remove the `chains[].sha256` entries, otherwise the loader stops with
`AssertionError`. That check exists so that the archived run cannot be mixed
with a different chain by accident.

## Auxiliary evidence records

The `evidence` mode reads

- `evidence/<ID>/archived_evidence.json` — the recorded fold-level estimates,
  support masses and chain hashes;
- `evidence/<ID>/support_fold_<fold>_radius_<factor>.npz` — the auxiliary
  filter draws (`flags`, `counts`, `guide`, and either `points`/`seeds` or the
  fitted `mean`/`chol`/`radius`/`logvolume`).

`models/G0Bdom/analysis/estimate_evidence.py` is the script that generates these
files from the chains. The same directories also hold run summaries
(`inputs.json`, `posterior_diagnostics.json`, `fresh_execution_summary.json`,
`status.json`, `evidence_partial.json`); the code does not read them.

## Outputs

`figures/`, `tables/`, `supplementary/`, `validation/` and the `derived/`
summaries are written by `reproduce.py` and are not tracked by git.
`derived/<ID>/predictive.npz` is the exception: it is an input, because it holds
the fixed-median forward simulations that the figures and the prediction-error
tables are built from.
