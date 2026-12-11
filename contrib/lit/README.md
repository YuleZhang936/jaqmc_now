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

The `variational_bounds` method learns new FermiNet directions with paired
difference and log-ratio objectives. It reports the lower and upper LIT
functionals, the harmonic estimate, response norm and direct residual on
independent configurations. The He example runs from the frozen 25-column
space. [Variational bounds and reproduction](docs/index.md#two-sided-variational-bounds)

Frozen-space coefficient, sampling and basis-extension controls run through
`jaqmc lit diagnose`. On He the 25-dimensional projection falls below the
verified 38-pole minimum for 2% accuracy across the reference grid.
Exposing all 384 frozen determinants gives the continuum additional poles,
while the first-line response remains sensitive to the fit.
[Experimental controls](docs/index.md#controlled-frequency-experiments) · [He measurements and reproduction](examples/closed_shell/frequency_controls.md#what-limits-the-he-spectrum)
