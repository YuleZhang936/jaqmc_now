# Frequency-shared molecular NQS–LIT

`jaqmc lit run` trains a single bank of many-electron FermiNet functions on a
complete frequency grid. Three physical dipole sources are retained in the
bank. A small Galerkin solve supplies complex coefficients at every frequency.
Both the network and its orbital envelopes learn from the full Coulomb
equation evaluated on independent coefficient and loss samples.

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run --yml contrib/lit/examples/he/config/lit.yml \
  lit.ground.checkpoint_path=runs/he_lit/ground workflow.save_path=runs/he_lit/response
```

The spectrum archive records the stationary tensor, response norm, full
residual and five blind-group diagnostics. A run that exhausts its training
budget also writes a diagnostic spectrum at the requested half-width.
Check `protocol_passed` before interpreting spectral lines.
[Theory and protocol](docs/index.md) · [Molecular measurements and reproduction](examples/closed_shell/README.md)
