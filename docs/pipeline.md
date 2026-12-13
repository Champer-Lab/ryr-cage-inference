# Pipeline

`reproduce.py` is the only entry point. It checks that the observation arrays
and the three chains of every selected model are present, then runs the
requested stage; it never starts a long sampler by accident. With the committed archive the default stage takes about
30 seconds and writes the figures, the tables and the workbook.

## Stages

| Mode | What it does | Writes |
|---|---|---|
| `saved` | posterior summaries on the physical scale, R-hat, bulk and tail ESS, additional-discard sensitivity, correlations, posterior figures, fixed-median forward simulations, the two-fold evidence, tables and supplementary workbook | `derived/`, `tables/`, `figures/`, `supplementary/`, `evidence/*/evidence.json` |
| `assemble` | only the table, figure and workbook stage | as above, minus the model summaries |
| `predictions` | draws **new** forward simulations with new seeds, then rebuilds figures | `derived/*/predictive.npz` |
| `evidence` | recomputes the support-corrected reciprocal estimate from the chains and the archived auxiliary draws | `evidence/*/evidence.json`, `derived/*/evidence.json` |
| `validate` | recomputes one saved particle-filter state from its recorded parameters and seeds | `validation/checkpoint_<ID>.json` |

```bash
python reproduce.py                      # saved
python reproduce.py --mode evidence
python reproduce.py --models M1ER Bdom
```

## What each stage calls

```
reproduce.py
├── scripts/analyze_model.py --model <ID>     common.load_chains → diagnostics, figures, predictions
├── scripts/evidence_cached.py --model <ID>   bayes_core ellipse + reciprocal estimate
├── scripts/validate_checkpoint.py --model <ID>
└── scripts/assemble.py                       tables, figures, workbook
```

`scripts/refit.py` starts a fresh PMMH run from a stored proposal without
touching any existing chain. It reads that proposal through `load_chains`, so
the archived chains must be present; the new chain goes to the directory given
by `--out`. `scripts/replay_support.py` regenerates the auxiliary support
draws.

```bash
NUMBA_NUM_THREADS=8 python scripts/refit.py \
  --model G0Bdom --chain 0 --steps 50000 --threads 8 --out runs/new_chain0
```

## Chain lengths

The three chains of a model do not have the same length: each stopped at a wall
clock budget or, for G0 + Bdom, once the prespecified diagnostic thresholds were
met. `scripts/common.py` keeps the longest common prefix of the post-burn-in
chains, so every stage uses the shortest retained chain; the files keep their
full length.

## Determinism

`derived/` and `tables/` are written as JSON and CSV, so two runs of the same
stage on the same machine agree exactly. Across machines the last one or two
digits of some diagnostics can differ, because BLAS and libm reductions are not
bit-identical; figures differ in embedded metadata. Compared with the archived
run on the original Linux host, the regenerated values agree to floating-point
round-off: posterior quantiles to `1e-12`, fold-level log evidence to `1e-8`,
and the Bayes-factor matrix to `1e-9`.

`predictions` is stochastic by construction: it uses recorded new seeds, so it
does not reproduce the archived figures.

## Resource use

`saved` starts no worker processes; its peak memory is about 400 MB with the
six chains loaded. `refit`, `replay_support` and `validate` evaluate the particle filter with
numba and are the only stages that benefit from many cores. `refit.py` binds CPU
affinity and is written for Linux; the archived run used Linux.
