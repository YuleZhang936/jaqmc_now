# Molecular neural Galerkin LIT

## Static NES-VMC

The He preset trains a shared five-state FermiNet, infers its physical
ground state, and builds the dipole response from 650 frozen last-layer
derivatives and the centered source. This short calculation uses the full
1,201-point output grid and a reduced static training budget.

~~~bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run --yml contrib/lit/examples/he/config/nes.yml \
  lit.nes.walkers=1024 lit.nes.steps=10000 workflow.save_path=runs/he_nes_pilot
~~~

The [method guide](docs/index.md#static-nes-vmc-and-frozen-orbital-derivatives)
describes the larger training budget, the two independent fits and the
five validation groups.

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
