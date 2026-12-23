# Figures

The scripts in `experiments/` generate field plots directly from the configured solves. No table CSVs are required.

Run the following commands from the repository root for Figures 1–6, respectively.

```bash
python -m experiments.annulus_hodge.reproduce_fig --device cuda:0
python -m experiments.oseen_two_hole.reproduce_fig --device cuda:0
python -m experiments.two_wire.reproduce_fig --device cuda:0
python -m experiments.stokes_disk.reproduce_fig --device cpu
python -m experiments.periodic_brinkman.reproduce_fig --device cuda:0
python -m experiments.mhd_shell.reproduce_fig --device cuda:0 --variable B
```

Generated figures are saved in figures/<case>/. For Figures 2, 4, and 5, the velocity components and pressure are combined in a single PNG file.

