# JaQMC molecular NQS-LIT

The contributed `jaqmc lit run` command computes the electric-dipole Lorentz
integral transform from a trained molecular NQS ground state. It uses a shared
antisymmetric response space for all requested complex frequencies. Nuclear
charges, coordinates, spin populations and the wavefunction architecture come
from the ground run. The physical scope is real closed-shell parents, fixed
nuclei, an all-electron Coulomb Hamiltonian and a single outgoing electron.

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run lit.ground.checkpoint_path=runs/h2/ground \
  'lit.omega.values=[0.46,0.47,0.70]' workflow.save_path=runs/h2/lit
```

The archive includes independent full-space residuals for assessing each
point. CPU line fitting is available through `jaqmc lit invert`. The numerical
method and its limits are described in [the package guide](docs/index.md).
Inputs and measurements for He, Li⁺, H₂ and Be are in
[the closed-shell validation example](examples/closed_shell/README.md).
