# Frequency-domain neural Galerkin LIT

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
