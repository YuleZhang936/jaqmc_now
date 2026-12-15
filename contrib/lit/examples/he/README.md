# He z-axis LIT input example

The z-axis electric-dipole scan covers 0.750 to 1.500 Ha in steps of
0.001 Ha, including both endpoints. The Lorentzian half-width is 0.01 Ha.
The ground-state and response inputs are [ground.yml](config/ground.yml)
and [lit.yml](config/lit.yml).

All generated files are written under `runs/he_lit` by default. Set
`JAQMC_LIT_RUN_ROOT` to use a different output directory.

## Install

From the JaQMC repository root:

```bash
python -m pip install -e .
python -m pip install -e contrib/lit
```

The `jaqmc lit` command should then be visible in `jaqmc --help`.

## Validate the inputs without GPUs

```bash
jaqmc molecule train \
  --yml contrib/lit/examples/he/config/ground.yml \
  --dry-run

jaqmc lit run \
  --yml contrib/lit/examples/he/config/lit.yml \
  --dry-run
```

## Run the calculation

The configuration uses 1024 response walkers per visible device and a
751-point frequency grid. Eight GPUs give a global batch of 8192 walkers.
The full calculation is expensive.

```bash
contrib/lit/examples/he/scripts/run_calculation.sh
```

The script refuses to overwrite an existing run. The ground-state checkpoints
and logs are in `runs/he_lit/ground`. The following files are in
`runs/he_lit/lit`.

| File | Contents | Updated |
| --- | --- | --- |
| `lit_spectrum.csv` | Raw LIT, broadened response, statistical error and diagnostics | Each completed scan point |
| `lit_spectrum.png` | Broadened response plotted against excitation energy | Each completed scan point |
| `lit_spectrum.npz` | Complete raw spectrum, diagnostics and jackknife statistics | After all 751 points |

The warm start and adaptive continuation precede the first CSV row.
Every 100 iterations the optimizer logs cumulative wall time (`elapsed_s`)
and time spent on held-out evaluations (`heldout_s`) for this stage.
Source distillation and warm start also log the first update to capture
compilation costs.
During the scan the log reports each new measurement and the largest
sampled response so far. The CSV and NPZ include the number of iterations
executed, seconds per point before output and elapsed time since LIT began.
The plot contains only completed points.
The live files survive an interruption but do not store optimizer state.

Use `CUDA_VISIBLE_DEVICES` to select devices.

The default run generates an automatic molecular reference. A custom basis
uses a standalone reference instead. For example, an aug-cc-pVTZ reference
can be prepared and supplied to a separate ground-state run:

```bash
jaqmc molecule reference prepare \
  --output runs/he_lit_custom_basis/reference \
  --run \
  system.module=atom \
  system.symbol=He \
  solver.basis=aug-cc-pVTZ

jaqmc molecule train \
  --yml contrib/lit/examples/he/config/ground.yml \
  reference=runs/he_lit_custom_basis/reference/reference.npz \
  workflow.save_path=runs/he_lit_custom_basis/ground
```

Pass the resulting checkpoint to `jaqmc lit run` with
`lit.ground.checkpoint_path=runs/he_lit_custom_basis/ground`. The
[molecular reference documentation](../../../../docs/systems/molecule/reference.md)
covers other basis sets and solver options.
