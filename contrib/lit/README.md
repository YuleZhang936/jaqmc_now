# Molecular LIT

## Neural response from one ground state

The [residual ion study](examples/closed_shell/all_electron/README.md)
compares paired electron motion, a trained all-electron FermiNet and
long-range channels on He, H₂ and LiH. The
[method guide](docs/index.md#electron-removal-and-the-residual-ion)
explains the two variational estimates and the independent residual.

The [six-system study](examples/closed_shell/neural_packets/README.md)
fits the ground from molecular geometry and trains the dipole response
directly. The [method guide](docs/index.md#one-ground-state-and-a-shared-neural-response)
describes the real-space approximation and its limitations.

## Neural response from ten NES states

The [paired initialization experiment](examples/closed_shell/nes_packets/README.md)
compares different HF seeds with the same real-space response training.
The [method guide](docs/index.md#training-a-neural-dipole-response-across-a-band)
derives the dipole optimization and describes its independent verification.

## Broadband CISD spectra

The [molecular benchmark](examples/cisd/README.md) computes a full frequency
grid from the geometry, without a neural checkpoint. The [method guide](docs/index.md#molecular-spectra-from-singles-and-doubles)
explains the orbital approximation, optional continuum estimate, and scaling.

## Static NES-VMC

The ten-state He example compares the first orbital derivatives with
nested sets of double row replacements. This smaller run keeps the
1,201-point grid and selects the first 512 additional columns.

~~~bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run --yml contrib/lit/examples/he/config/nes_second.yml \
  lit.nes.walkers=1024 lit.nes.steps=30000 'lit.nes.second_order_columns=[512]' \
  workflow.save_path=runs/he_nes_second
~~~

The [method guide](docs/index.md#static-nes-vmc-and-frozen-orbital-derivatives)
describes the first-order preset, frozen checkpoint reuse, column
selection, two independent fits and five validation groups.

## Joint frequency training

`jaqmc lit run` learns independent many-electron FermiNets and rational
frequency coefficients from the driven dipole equation. It freezes the
learned spatial functions, fits two independent projected Hamiltonians,
and measures the spectrum at each frequency using fresh configurations.

~~~bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run --yml contrib/lit/examples/he/config/lit.yml \
  lit.ground.checkpoint_path=runs/he_lit/ground workflow.save_path=runs/he_lit/response
~~~

The output records the trained rational response, both projected refits,
blind norm spectra, residuals, and statistical errors for each stage.
[Theory and configuration](docs/index.md) · [Four-system measurements](examples/closed_shell/frequency_response.md)
