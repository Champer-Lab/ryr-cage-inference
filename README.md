# ryr-cage-inference

Analysis code and archived inputs for the manuscript *Genetic engineering of
insecticide susceptibility through gene drive*: a *Drosophila melanogaster*
cage experiment that estimated the fitness of a Cas9/gRNA gene-drive cassette,
of *RyR* resistance alleles, and of an unobserved genetic background, from
fluorescence and amplicon-sequencing observations over twelve generations.

The repository contains one canonical Python package (`ryr_cage`), the
corrected observation arrays, the historical posterior chains and the
historical auxiliary evidence draws. `python reproduce.py` rebuilds tables and
figures from the archived inputs in about half a minute; the outputs
themselves are generated, not committed.

## Supplementary Methods

[Read the PDF](supplementary_methods/main.pdf) · [LaTeX source](supplementary_methods/main.tex) · [Bibliography](supplementary_methods/references.bib)

To compile the document independently of the analysis, use a TeX distribution
with XeLaTeX, latexmk, Biber and the `biblatex-nature` style. From the repository
root, run:

```bash
cd supplementary_methods
latexmk -norc -r .latexmkrc -xelatex -outdir=build -Werror main.tex
```

The rebuilt PDF is `supplementary_methods/build/main.pdf`. The published PDF
and the archived analysis inputs are left unchanged.

## Quick start

```bash
git clone https://github.com/Champer-Lab/ryr-cage-inference
cd ryr-cage-inference
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements-dev.txt

python reproduce.py                # tables, figures, workbook
python -m pytest -q tests          # archive, compile, numerical and CLI checks
python -m ruff check .             # lint
python -m pyright                  # type checking
python scripts/update_manifest.py --check
```

The default stage never starts a sampler: it reads the archived chains and
caches. **Those archived chains and caches are historical and do not represent
the corrected model** (see below); they are retained for reproducibility of the
old snapshot only. `--mode predictions` draws new forward simulations and
`--mode validate` re-evaluates one particle-filter state. To start a new chain,
see `scripts/refit.py` in [docs/pipeline.md](docs/pipeline.md).

## Models

| Internal ID | Name in the manuscript | Parameters | Extra term |
|---|---|---|---|
| `Simple` | Simple model | 6 | — |
| `G0-separate` | G0-separate model | 7 | shared G0 gRNA-carrier multiplier |
| `Bdom` | Bdom model | 7 | background B-carrier fitness |
| `G0+Bdom` | G0+Bdom | 8 | both |

All four models use the same genetic transition, observation likelihood and
particle filter; they differ only through their `ModelSpec` and fitness terms.
See [docs/models.md](docs/models.md) for the priors and implementation map.

## Layout

```
ryr_cage/
  genetics/
    transmission.py     genotype transition, meiosis/fusion and observation primitives
    germline.py         gamete-kernel reconstruction from the documented rules
  inference/
    specs.py            priors, parameter transforms and the four model definitions
    evaluator.py        one likelihood evaluator for all four models
    full_pf.py          three-locus particle-filter propagation
    parallel_pf.py      fixed-block parallel execution and panel likelihood
    background_pf.py    unlinked background locus and compact zygote-fusion map
    background_parallel.py
    bayes.py            diagnostics and reciprocal-evidence numerics
    pmmh.py             fixed-proposal PMMH kernel
  archive.py            registry, archived chains, checksums and JSON output
  runtime.py            CPU affinity, Numba threads and source fingerprints
  forecast.py           forward simulation for background models
  paths.py              repository-relative locations

models/<ID>/            archived inputs only (no source code)
  data/                 corrected observation arrays, genetic constants, transition kernel
  input/                archived pilot chains and summaries
  results/<ID>/         three chains and their frozen settings
evidence/<ID>/          archived marginal-likelihood records and support caches
derived/<ID>/predictive.npz
                        fixed-median forward simulations used by the figures
plotting/              publication-style plotting catalogue (independent plates)
fresh_derived/          local fresh-chain plotting data bundle (generated, ignored)
raw/                    supplementary workbook template
scripts/                analysis, assembly, evidence and integrity entry points
tests/                  archive, package-contract, numerical and CLI checks
```

## Inputs and outputs

`models/*/data/`, `models/*/input/`, `models/*/results/`, `evidence/` and
`derived/*/predictive.npz` are inputs. Their array layout is documented in
[docs/inputs.md](docs/inputs.md). The four `models/*/data/observations.*` files
were corrected from the authoritative Amplicon `Summary` sheet
(`models/observations_provenance.json`); the only model-input count change is
`control_1` (`CK-1`), G9, `ryr_counts[3,9]`: `[43, 57, 0]` → `[41, 59, 0]`.
`ryr_cage.archive.load_chains` verifies each chain against the SHA-256 in
`model_registry.json` and each settings file against the `config_sha256` stored
in its chain. Historical `source_hashes` blocks are provenance only and are not
enforced.

`figures/`, `tables/`, `supplementary/`, `validation/` and the `derived/`
summaries are outputs. They are regenerated by `reproduce.py` and deliberately
not tracked.

The committed transition kernels use Kosambi-corrected female recombination
(map distance `0.44 M`, recombination probability `0.3532096601986176`). The
frozen chains, evidence caches and `derived/*/predictive.npz` were produced
with the earlier `r = 0.44` kernel **and the erroneous Supplementary Table 5
sequencing counts**. They are retained only as historical inputs; new chains
and newly generated evidence are required for inference under the corrected
observations and Kosambi kernel.

The manuscript, cover letter, journal figure PDFs and raw sequencing reads are
not part of this repository.

## Fresh-chain publication figures

The manuscript-grade plotting code is organized in `plotting/`
(`publication_figure_common.py`, `plates/*.py`, and
`generate_publication_figures.py`). It reads a frozen-derived bundle rather than
rerunning inference. To prepare the completed fresh chains and redraw all
figures:

```bash
python scripts/prepare_fresh_results.py \
  --chains-root /path/to/fresh_chains \
  --evidence-root /path/to/final_evidence \
  --out fresh_derived
MPLCONFIGDIR=/tmp/mpl-ryr-fresh python \
  plotting/generate_publication_figures.py \
  --data-root fresh_derived --output figures
```

The bundle contains per-model posterior summaries, retained physical chains,
new evidence records, and 20 fixed-median forward simulations. Every plate
writes vector PDF and 300 dpi PNG outputs plus a manifest. See
`plotting/README.md` for the complete layout and conventions.

## Environment

Python 3.11–3.13 with the pinned versions in `requirements.txt`
(numpy 2.1.3, scipy 1.17.1, numba 0.65.1, matplotlib 3.11.2, openpyxl 3.1.5).
The archived run used Linux; `scripts/refit.py` binds CPU affinity and is
written for Linux hosts. Continuous integration checks Python 3.11 and 3.13.

### Regression snapshots

The Linux x86-64 checks for `Bdom` and `G0+Bdom` use the six values per model
in [the Linux snapshot](tests/data/panels_linux_x86_64.json). Both Python
versions reported identical full-precision values in
[run 50508661460](https://github.com/Champer-Lab/ryr-cage-inference/actions/runs/50508661460)
at commit `4c0d6df`. All other cases use the original `golden_*.json` values.
The comparison uses `rtol=0`, `atol=1e-9` throughout. These snapshots detect
changes in software output; they do not explain the discrepancy with the
original reference or independently validate the scientific results.

## License

Code is MIT ([LICENSE](LICENSE)); the observation arrays, chains and cached
draws are CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)).

## Issues

If a stage fails, open an issue with the model id, the stage and the traceback.
