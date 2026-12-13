# He z-axis LIT input example

This directory contains the inputs and executable scripts for an end-to-end He
electric-dipole LIT calculation. No checkpoints, raw spectra, logs, fitted
results, tables, reports, or figures are checked in.

## Contents

- `config/ground.yml`: He ground-state training configuration.
- `config/nes.yml`: static five-state NES-VMC and full-band derivative response.
- `config/nes_second.yml`: ten states with nested first- and second-order spaces.
- `config/lit.yml`: joint frequency training with frozen-space Galerkin refits and z-axis spectrum output.
- `config/invert.yml`: one-pole, constant-background inversion configuration.
- `scripts/run_calculation.sh`: ground-state and LIT GPU calculation.
- `scripts/reproduce_postprocessing.sh`: inversion, tables, report, and figures.
- `scripts/post.py`: deterministic report and plotting code.
- `scripts/nes_states.py` computes the projected state-only control on the
  saved derivative samples.

The shell scripts write under `runs/he_lit` by default. Set
`JAQMC_LIT_RUN_ROOT` to use a different output directory.

## Install

From the JaQMC repository root:

```bash
python -m pip install -e .
python -m pip install -e "contrib/lit[reproduction]"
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

jaqmc lit run \
  --yml contrib/lit/examples/he/config/nes.yml \
  --dry-run

jaqmc lit run \
  --yml contrib/lit/examples/he/config/nes_second.yml \
  --dry-run

jaqmc lit invert \
  --yml contrib/lit/examples/he/config/invert.yml \
  --dry-run
```

## Compare orbital derivatives on the same ten-state network

```bash
jaqmc lit run --yml contrib/lit/examples/he/config/nes_second.yml \
  lit.nes.walkers=1024 lit.nes.steps=30000 'lit.nes.second_order_columns=[512]' \
  workflow.save_path=runs/he_nes_second

jaqmc lit run --yml contrib/lit/examples/he/config/nes_second.yml \
  lit.nes.checkpoint=runs/he_nes_second/nes_network.npz \
  workflow.save_path=runs/he_nes_nested
```

The second command skips training. It evaluates the first-order baseline
and prefixes of 512, 1,024 and 2,048 second derivatives on common samples.
The preset specifies 50,000 updates and 20,480 joint walkers for a fresh
training run without overrides. The [method guide](../../docs/index.md#second-order-screening)
describes the screening cost, archive keys and held-out residuals.

The [isolated peak example](../../docs/index.md#resolving-an-isolated-peak)
uses this checkpoint with singlet and odd parity projection, folded
spectrum selection and scrambled Sobol integration.

## Compare singlet and odd-parity response spaces

With a saved ten-state network the same calculation can be repeated
for all three symmetry settings without further training.

```bash
for sector in none singlet singlet_odd; do
  jaqmc lit run --yml contrib/lit/examples/he/config/nes_second.yml \
    lit.nes.checkpoint=runs/he_nes_second/nes_network.npz \
    lit.nes.projection="$sector" lit.nes.diagnostic_samples=65536 \
    workflow.save_path="runs/he_$sector"
  python contrib/lit/examples/he/scripts/nes_states.py \
    --checkpoint runs/he_nes_second/nes_network.npz \
    --spectrum "runs/he_$sector/lit_spectrum.npz" \
    --output "runs/he_$sector/states.csv"
done
```

The [projection guide](../../docs/index.md#symmetry-projection-of-a-frozen-network)
explains how the ground and derivative columns transform. In particular,
the raw roots in the odd-response run describe the even ground sector.
The dipole spectrum and its spin diagnostics come from the odd sector.
The control contracts the first derivatives with the saved orbital
weights to recover the ten response-sector amplitudes. It fits them
alongside the source using the archived overlap and action matrices.
`states.csv` contains the validation norm squared and relative full
residual for both fits at each frequency. The checkpoint must be the
one used for that spectrum.

## Run the static five-state calculation

The NES workflow starts from the He geometry and HF orbitals. The YAML
specifies 50,000 energy updates with 20,480 joint walkers. A short run
can override those settings while retaining the same fit and validation
sample counts.

```bash
jaqmc lit run --yml contrib/lit/examples/he/config/nes.yml \
  lit.nes.walkers=1024 lit.nes.steps=10000 workflow.save_path=runs/he_nes_pilot
```

The output includes `nes_network.npz` and `lit_spectrum.npz`. The
[method guide](../../docs/index.md#static-nes-vmc-and-frozen-orbital-derivatives)
describes the archived matrices and independent estimates.

## Run the frequency-trained calculation

The response covers the first He dipole peak near 0.77975 Ha. It trains
24 FermiNets on 41 frequencies from 0.750 to 0.810 Ha and evaluates 241
frequencies spaced by 0.00025 Ha, with a Lorentz half-width of 0.003 Ha.
The fixed z-dipole source supplies the 25th basis function. The checkpoint
supplies the ground wavefunction and its geometry.

```bash
contrib/lit/examples/he/scripts/run_calculation.sh
```

The script refuses to overwrite an existing run. Its primary outputs are:

- `runs/he_lit/ground`: ground-state checkpoints and logs.
- `runs/he_lit/lit`: resolved response configuration and `lit_spectrum.npz`.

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

## Run the postprocessing

After the GPU calculation finishes:

```bash
contrib/lit/examples/he/scripts/reproduce_postprocessing.sh
```

This reads `runs/he_lit/lit/lit_spectrum.npz` and creates the inversion fit,
CSV tables, Markdown report, and PNG/PDF figures under `runs/he_lit/post`.
The inversion uses one pole, a constant background, ordinary unweighted least
squares, and the same 0.750–0.810 Ha first-peak window.
