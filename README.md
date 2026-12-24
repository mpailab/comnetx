# ComNetX — IEEE Access manuscript and research repository

The current IEEE Access manuscript and its complete source/evidence packages
are available in the fixed distribution linked below. This research checkout
also preserves the earlier conference sources and execution code; use the
versioned packages to reproduce the journal article.

The submitted ICDM manuscript remains frozen in `article/`. Journal revision
work is staged separately in `journal/ieee-access/` so that conference-specific
build scripts and the provenance of the existing measurements remain intact.

Historical anonymous repository link from the ICDM submission:
`https://anonymous.4open.science/r/comnetx-792B`

## Current IEEE Access manuscript

The revised evaluation reports the size of the Leiden quotients and compares full and local S²CAG with retaining the same initial partition.
[Manuscript PDF, source and reproducibility archive](https://github.com/mpailab/comnetx/tree/ieee-access-r0-20261109/artifacts/ieee-access).

The versioned ZIP files provide the sources for the 15-page article and its
77 references. The working `journal/ieee-access/` directory in this checkout
contains an earlier development snapshot. Use the linked source ZIP for the submission version.

## What Is Included

- `article/`: submitted ICDM source, PDF, figures, and the baseline inclusion audit.
- `journal/ieee-access/`: clean workspace and curated revision notes for the
  IEEE Access manuscript and its evidence audit.
- `results/icdm-2026-1/`: canonical normalized measurement bundle used by the article.
- `src/`: ComNetX optimizer, launcher, metrics, dataset loading, and active baseline wrappers.
- `baselines/`: external code needed for the included empirical methods: DMoN,
  FLMIG, MAGI, MFC-TopoReg, PRGPT, and S2CAG.
- `scripts/paper/`: reproducibility utilities for ICDM configs, result packaging,
  figure regeneration, targeted cut metrics, workload profiling, and article checks.
- `.devcontainer/`, `Dockerfile`, `docker-compose.yml`: lightweight Python 3.10
  development container for syntax checks, smoke tests, unit tests, and figure regeneration.

## Quick Start

For the additional IEEE Access experiments on existing graphs, run
`bash scripts/paper/run_maintenance.sh` from the prepared Slurm checkout.
The [server guide](docs/maintenance-server-ru.md) describes the depth and radius
grid, paired controls, input files, timings and recovery from interruptions.

Start the dev container service:

```bash
docker compose up -d app
docker compose exec app bash
```

Inside the container:

```bash
make setup
make verify
```

`make verify` is deliberately lightweight. It compiles the reduced code tree,
runs smoke/unit tests, and regenerates the two article figures from
`results/icdm-2026-1`.

## Article And Measurements

The canonical measurement bundle is documented in:

```bash
results/icdm-2026-1/README.md
results/icdm-2026-1/manifest.json
```

Regenerate the paper figures from the committed measurement bundle:

```bash
python scripts/paper/plot_workload_speedup.py
python scripts/paper/plot_topology_ablation_pareto.py
```

Full article verification is available when LaTeX and Poppler tools are
installed:

```bash
python scripts/paper/verify_icdm_article.py
```

## Experiment Configs

Generate reviewer-facing experiment configs:

```bash
python scripts/paper/generate_icdm_configs.py
```

Run one generated config with explicit dataset paths:

```bash
python scripts/launch.py conf/paper_icdm/main_topology.json \
  --paths-config datasets-info/paths/astra.json
```

The committed dev container covers daily checks, not the full GPU research
stack. Full baseline reruns can require optional packages, GPU-specific wheels,
and the external datasets listed in the article.

## Paired S²CAG measurements

Run the server campaign with one command (20 pairs / 40 processes):

```bash
bash scripts/paper/run_s2cag.sh --paths-config datasets-info/paths/cn69.json
```

The script creates its own Python environment on the first launch, runs the
confirmatory series directly, and writes validated comparisons automatically.
See [server instructions](docs/s2cag-paired-reruns-ru.md) for paths, background
execution, and output files.

## Growth sweep and CPU replays

Run the six-graph Leiden parameter sweep and the CPU replays sequentially on
the same server. On a Slurm login node use `bash scripts/paper/run_revision.sh --slurm`
to submit a container job. Inside an existing allocation with the image
already running, omit `--slurm`. The script resumes
verified jobs and produces `output/revision-server.zip`. See the
[server instructions and timing definitions](docs/revision-server-ru.md).
