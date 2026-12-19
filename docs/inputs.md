# Required inputs

The archived inputs of the four-model run live under `models/<ID>/` and are
read in place. No shipped stage downloads data. When analysing new chains, put
them at the same paths and update `model_registry.json` as described below.

## Observation arrays

`models/<ID>/data/observations.npz` — one file per model, identical content.
The files in this worktree were corrected from the authoritative
`Amplicon_Sequencing_Source_Data.xlsm` `Summary` sheet; see
`models/observations_provenance.json` and
`scripts/correct_observations_from_summary.py`.

| Array | Shape | Meaning |
|---|---|---|
| `marker_success` | 6 × 13 × 2 | counted carriers, axis 0 cage, axis 1 generation (G0–G12), axis 2 `[gRNA, Cas9]` |
| `marker_total` | 6 × 13 × 2 | individuals scored for each marker |
| `cohort_size` | 6 × 13 | adult cohort size |
| `ryr_counts` | 6 × 13 × 3 | *RyR* allele copies `[W, I, R]`, 100 per sequenced generation |

Notes the code relies on:

- array order is gRNA first, Cas9 second;
- control cages encode Cas9 as zero positives with the gRNA total as denominator;
- `ryr_counts` is `-1` in the seven unsequenced generations and sums to 100 in
  the six sequenced ones.

The authoritative frequencies are normalized and apportioned to 100 by
largest-remainder rounding. Relative to the published Supplementary Table 5
inputs, only `ryr_counts[3,9]` (`control_1` / source `CK-1`, G9) changes:
`[43, 57, 0]` → `[41, 59, 0]` (columns `[M4755, I4755, NHEJ]`). All other
arrays and CSV columns are preserved verbatim, and the four models share
byte-identical corrected files.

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
`ryr_cage/genetics/germline.py` and of `model_constants.json`. The shipped copy
is the Kosambi-corrected kernel (female map distance `0.44 M`, recombination
probability `0.3532096601986176`). It is **not** the kernel used by the frozen
chains, which retain the earlier `r = 0.44` behavior.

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

`models/<ID>/results/<ID>/settings_<i>.json` (names are listed in
`model_registry.json`) supplies priors, particle counts, guide strength,
proposal parameters, seed, burn-in and initial state. The `source_hashes` block
is provenance only and is not enforced.

`ryr_cage.archive.load_chains` verifies each archived chain against the
SHA-256 in `model_registry.json` and the matching settings digest. For new
chains, update or remove `chains[].sha256` as documented in the pipeline.

**Historical warning:** all shipped chains were drawn before the observation
correction and with the old `r = 0.44` kernel. They are archived provenance
only and are not posterior samples from the corrected model.

## Auxiliary evidence records

The evidence stage reads:

- `evidence/<ID>/archived_evidence.json` — recorded fold-level estimates,
  support masses and chain hashes;
- `evidence/<ID>/support_fold_<fold>_radius_<factor>.npz` — auxiliary filter
  draws (`flags`, `counts`, `guide`, and either `points`/`seeds` or fitted
  `mean`/`chol`/`radius`/`logvolume`).

The same directories also hold historical run summaries that the current code
does not read.

The shipped auxiliary draws and evidence records are likewise historical:
they were generated from the old chains under the old observations/kernel.

## Outputs

`figures/`, `tables/`, `supplementary/`, `validation/` and the `derived/`
summaries are generated and not tracked. `derived/<ID>/predictive.npz` is the
exception: it is an input holding the fixed-median forward simulations used by
figures and prediction-error tables.
