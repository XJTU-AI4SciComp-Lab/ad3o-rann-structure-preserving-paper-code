# Cohomology-Aware Randomized Trial Spaces Paper Code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25594032.svg)](https://doi.org/10.5281/zenodo.25594032)

This repository contains the paper code for **Cohomology-Aware Randomized Trial Spaces for Structure-Preserving PDE Approximation**.

It provides six numerical experiments on the role of harmonic components in structure-preserving PDE approximation using randomized neural networks (RaNNs).

## Paper Information

- Title — Cohomology-Aware Randomized Trial Spaces for Structure-Preserving PDE Approximation
- Authors — Haixin Wang and Fei Wang
- Affiliation — Xi'an Jiaotong University
- Publication status — Manuscript
- Repository — [GitHub](https://github.com/XJTU-AI4SciComp-Lab/ad3o-rann-structure-preserving-paper-code)
- Software version — v1.0.2
- Release date — December 24, 2026
- Zenodo DOI — [10.5281/zenodo.25594032](https://doi.org/10.5281/zenodo.25594032)

## Method Summary

A trial space can satisfy a local divergence or curl constraint and still miss fields with nonzero circulation or flux. The experiments compare direct and structure-preserving approximations and examine how adding harmonic fields changes the error. The solvers adapt the scales of randomized features and fit their coefficients by linear least squares. The Stokes example uses a weak formulation. The other five examples use strong-form collocation.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── environment.yml
├── config/
├── src/
│   └── methods/
│       ├── ad/
│       ├── adsp/
│       └── ad3o/
├── examples/
│   ├── annulus_hodge/
│   ├── oseen_two_hole/
│   ├── two_wire/
│   ├── stokes_disk/
│   ├── periodic_brinkman/
│   └── mhd_shell/
├── experiments/
│   ├── annulus_hodge/
│   ├── oseen_two_hole/
│   ├── two_wire/
│   ├── stokes_disk/
│   ├── periodic_brinkman/
│   └── mhd_shell/
├── data/
├── results/
├── figures/
├── tests/
└── docs/
```

## Installation

Create the Conda environment from the repository root.

```bash
conda env create -f environment.yml
conda activate ad3o-rann-structure-preserving-paper-code
```

Alternatively, install the dependencies with pip in a Python 3.11 or 3.12 environment.

```bash
python -m pip install -r requirements.txt
```

PyTorch is required. The commands below use the CPU for Stokes and the first visible GPU for the other cases. For CPU-only runs, replace `--device cuda:0` with `--device cpu`. For GPU runs, use a CUDA-enabled PyTorch build compatible with your driver.

## Quick Start

Run a small Stokes example from the repository root. The solver prints the velocity and pressure errors.

```bash
python -m examples.stokes_disk.run --config config/stokes_disk.json --device cpu --method AD3O-RaNN --m-u 40 --m-p 20 --seed 2026 --no-plot
```

The other five examples have the following entry points.

```bash
python -m examples.annulus_hodge.run --config config/annulus_hodge.json --device cuda:0 --no-plot
python -m examples.oseen_two_hole.run --config config/oseen_two_hole.json --device cuda:0 --no-plot
python -m examples.two_wire.run --config config/two_wire.json --device cuda:0 --no-plot
python -m examples.periodic_brinkman.run --config config/periodic_brinkman.json --device cuda:0 --no-plot
python -m examples.mhd_shell.run --config config/mhd_shell.json --device cuda:0 --no-plot
```

Run the regression tests with

```bash
python -m unittest discover -s tests -v
```

## Reproduce Results

Run the commands from the repository root. The six lines in each block correspond to Tables 1–6 and Figures 1–6 in paper order. Append `--dry-run` to preview the settings without solving.

### Tables

```bash
python -m experiments.annulus_hodge.reproduce_table --device cuda:0 --no-plot
python -m experiments.oseen_two_hole.reproduce_table --device cuda:0 --no-plot
python -m experiments.two_wire.reproduce_table --device cuda:0 --no-plot
python -m experiments.stokes_disk.reproduce_table --device cpu --no-plot
python -m experiments.periodic_brinkman.reproduce_table --device cuda:0 --no-plot
python -m experiments.mhd_shell.reproduce_table --device cuda:0 --no-plot
```

Each table script uses seeds 2026–2030 and replaces the two CSV files for its case, even for a filtered run. Save previous results separately.

### Figures

The figure scripts solve the selected cases at seed 2026. They require no table CSVs.

```bash
python -m experiments.annulus_hodge.reproduce_fig --device cuda:0
python -m experiments.oseen_two_hole.reproduce_fig --device cuda:0
python -m experiments.two_wire.reproduce_fig --device cuda:0
python -m experiments.stokes_disk.reproduce_fig --device cpu
python -m experiments.periodic_brinkman.reproduce_fig --device cuda:0
python -m experiments.mhd_shell.reproduce_fig --device cuda:0 --variable B
```

The full sweeps can take hours and require substantial memory. The paper reports two Intel Xeon Gold 6530 CPUs and an NVIDIA GeForce RTX 5090 GPU.
## Folder Description

- `src/` provides shared sampling, linear solvers, error evaluation and plotting.
- `src/methods/ad/` implements direct randomized features.
- `src/methods/adsp/` implements structure-preserving features.
- `src/methods/ad3o/` provides lifting, harmonic and field construction routines.
- `examples/` contains the six problem definitions, solvers and single-run scripts.
- `experiments/` contains the table and figure scripts.
- `config/` stores the sampling rules, widths, seeds and solver settings.
- `data/` describes how the examples generate their inputs.
- `results/` stores CSV tables and reusable numerical harmonic bases.
- `figures/` stores the generated field plots.
- `tests/` contains CPU regression tests.

## Data

No external dataset is required. The examples generate their inputs from the problem definitions and sampling rules in `examples/`, `src/` and `config/`.

## Results

Table scripts write seed-level results and summary CSVs to [`results/`](results/README.md). Figure scripts write PNG files to [`figures/`](figures/README.md).

## Citation

If you use this code, please cite both the accompanying manuscript and the archived software release.

### Manuscript

```bibtex
@unpublished{wang_cohomology_rann,
  title  = {Cohomology-Aware Randomized Trial Spaces for Structure-Preserving {PDE} Approximation},
  author = {Wang, Haixin and Wang, Fei},
  note   = {Manuscript, Xi'an Jiaotong University}
}
```

### Software

Wang, H., and Wang, F. (2026). *AD3O-RaNN for Structure-Preserving PDE Approximation — Paper Code* (v1.0.2). Zenodo. https://doi.org/10.5281/zenodo.25594032

```bibtex
@software{wang_ad3o_rann_2026,
  author    = {Wang, Haixin and Wang, Fei},
  title     = {{AD3O-RaNN} for Structure-Preserving {PDE} Approximation --- Paper Code},
  version   = {v1.0.2},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25594032},
  url       = {https://doi.org/10.5281/zenodo.25594032}
}
```

Machine-readable citation metadata are provided in [`CITATION.cff`](CITATION.cff).

Machine-readable citation metadata are provided in [`CITATION.cff`](CITATION.cff).

## License

This project uses the BSD 3-Clause License. See [`LICENSE`](LICENSE).

## Contact

Fei Wang  
School of Mathematics and Statistics, Xi'an Jiaotong University.
