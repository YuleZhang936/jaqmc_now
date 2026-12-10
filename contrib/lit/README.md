# Orbital response for molecular NQS–LIT

`jaqmc lit run` takes a trained real FermiNet and builds a response space
from its signed full-determinant orbital derivatives and the three dipole
sources. Each frequency and polarization has its own complex coefficients.
The first experiment requires zero neural optimization steps.

~~~bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run --yml contrib/lit/examples/he/config/lit.yml \
  lit.ground.checkpoint_path=runs/he_lit/ground workflow.save_path=runs/he_lit/response
~~~

The output records independent fits, the stationary and norm spectra, and
the measured strong-equation residual. `validation_pool` identifies the
evaluation stage and `protocol_passed` records final acceptance.
[Theory and protocol](docs/index.md) · [Four-system measurements](examples/closed_shell/orbital_response.md)
