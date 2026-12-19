# Pipeline

The package `ryr_cage` contains the numerical model and archived-data loader.
The thin entry points in `scripts/` assemble outputs or launch new inference;
all are callable on their own or through `reproduce.py`.

`reproduce.py` checks that observation arrays and the three chains of each
selected model are present, then runs the requested stage. It never starts a
long sampler by accident. With the archived inputs the default stage takes
about half a minute and writes figures, tables and the supplementary workbook.

## Stages

| Mode | What it does | Writes |
|---|---|---|
| `saved` | historical archive replay only: posterior summaries on the physical scale, R-hat, bulk/tail ESS, additional-discard sensitivity, correlations, posterior figures, fixed-median forward simulations, two-fold evidence, tables and supplementary workbook (**not corrected-model inference**) | `derived/`, `tables/`, `figures/`, `supplementary/`, `evidence/*/evidence.json` |
| `assemble` | only the table, figure and workbook stage | as above, minus model summaries |
| `predictions` | draws **new** forward simulations with new seeds, then rebuilds figures | `derived/*/predictive.npz` |
| `evidence` | recomputes support-corrected reciprocal estimates from chains and archived auxiliary draws | `evidence/*/evidence.json`, `derived/*/evidence.json` |
| `validate` | recomputes one saved particle-filter state from its recorded parameters and seed | `validation/checkpoint_<ID>.json` |

For the completed fresh chains (outside the historical archive), freeze the
plot-ready inputs and redraw the publication catalogue separately:

```bash
python scripts/prepare_fresh_results.py \
  --chains-root /path/to/fresh_chains \
  --evidence-root /path/to/final_evidence \
  --out fresh_derived
MPLCONFIGDIR=/tmp/mpl-ryr-fresh python \
  plotting/generate_publication_figures.py \
  --data-root fresh_derived --output figures
```

```bash
python reproduce.py                      # archived saved stage
python reproduce.py --mode evidence
python reproduce.py --models Simple Bdom
```

## What each stage calls

```
reproduce.py
├── scripts/analyze_model.py --model <ID>     ryr_cage.archive → diagnostics, figures, predictions
├── scripts/evidence_cached.py --model <ID>   ryr_cage.inference.bayes → reciprocal evidence
├── scripts/validate_checkpoint.py --model <ID>  ryr_cage.Evaluator
└── scripts/assemble.py                       tables, figures, supplementary workbook
```

`scripts/refit.py` starts or resumes a checkpointed fresh fixed-proposal PMMH
run in a caller-supplied output directory without touching archived chains.
It requires an explicit fresh seed and nonoverlapping logical CPU list; the
settings record source/data fingerprints, archived settings digest and the
repository manifest digest. Re-running the identical command resumes from
`chain.npz` after validating the stored settings digest and RNG state.
`scripts/replay_support.py` regenerates auxiliary support checks without
overwriting caches.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=8 \
python scripts/refit.py \
  --model G0+Bdom --chain 0 --steps 64000 --burnin 4000 --threads 8 \
  --cpus 0-7 --seed 20261214010 --out runs/new_chain0
```

Use `--check-only` to validate the archived proposal/priors, evaluator
construction and requested CPU affinity without creating outputs or starting a
particle filter. Production runs belong in fresh external directories with
their own logs and status files; never point `--out` at the archived
`models/<ID>/results/` directory.

`--steps` is the total iteration count including burn-in. `--burnin` optionally
overrides the archived warm-up for a fresh run without editing the archived
settings; for example `--steps 64000 --burnin 4000` retains 60,000 post-burn-in
iterations.

## Chain lengths

Each archived model has three independently seeded chains of slightly different
lengths. `ryr_cage.archive.load_chains` uses the longest common prefix after
burn-in, so all stages use the shortest retained chain while the files keep
their full recorded length.

## Determinism

The archived chains used the uncorrected female recombination probability
r=0.44 and the erroneous Supplementary Table 5 sequencing counts. The current
inputs contain the authoritative Summary counts and the Kosambi-corrected
kernel; this is a new model/likelihood combination and requires new chains
before posterior tables, evidence and forecasts can be interpreted. The
shipped chains, evidence caches and predictive files are historical and must
not be presented as corrected-model results.
Across machines the last one or two digits of some diagnostics can differ
because BLAS and libm reductions are not bit-identical; figure metadata can
also differ. `predictions` is stochastic by design and uses recorded seeds
rather than reproducing archived forecast draws.

## Resource use

`saved` starts no worker processes; its peak memory is about 400 MB with the
six chains loaded. `refit`, `replay_support` and `validate` evaluate the
particle filter with Numba and benefit from multiple cores. `refit.py` binds
CPU affinity explicitly and targets Linux hosts; logical CPUs must be disjoint
between concurrent chains. Use one Numba thread per dedicated physical core
when available, or benchmark the chosen logical-CPU allocation before a long
run.
